"""Regression checks for a frozen readout audit. Does not instantiate a policy."""

import json

import numpy as np
import pytest

from anthropocene_rl.three_graph import return_audit as a


def test_public_delta_and_crew_are_separate():
    assert a.material(0, 10, 2) == a.material(5, 1, 2) == 0
    assert a.material(6, 5, 2) == 0.5
    assert a.material(1, 10, 0) == 1
    with pytest.raises(ValueError):
        a.material(-1, 1, 0)
    s = np.array([[0.5, 0.2, 0.6, 0.9], [-1.0, -1.0, -1.0, 0.3]])
    z = a.corrected(s, (0, 1, 2), 0.25)
    np.testing.assert_allclose(z[:, 1] - z[:, 0], 0.25)
    np.testing.assert_allclose(z[:, 2] - z[:, 0], s[:, 2] - s[:, 0])
    np.testing.assert_array_equal(z[:, [1, 3]], s[:, [1, 3]])
    masked = a.corrected(s, (0, 1, 0), 0.5)
    np.testing.assert_allclose(masked[:, 1] - masked[:, 0], 0.5)
    np.testing.assert_array_equal(masked[:, 2], s[:, 2])
    with pytest.raises(ValueError, match="twins"):
        a.corrected(s, (1, 1, 0), 0.5)


def test_ties_and_additive_vs_joint_effects():
    np.testing.assert_allclose(a.mixture(np.array([[1.0, 1.0, 0.0]])), [[0.5, 0.5, 0]])
    with pytest.raises(ValueError):
        a.mixture(np.array([0.0, np.nan]))
    y = np.tile([0.0, 1.0, 1.0, 0.0], 5)
    z = np.zeros((3, 20))
    ix = np.arange(20)
    v = a.projection(y, z, ix)
    np.testing.assert_allclose(v["gap"], 0.5)
    np.testing.assert_allclose(v["replace_additive"], 0.5)
    np.testing.assert_allclose(v["replace_residual"], 0, atol=1e-12)
    np.testing.assert_allclose(v["oracle_additive_only"], 0.5)
    y = np.repeat([0.0, 1.0, 0.0, 0.0, 0.0], 4)
    v = a.projection(y, z, np.repeat([0, 1, 0, 0, 0], 4))
    np.testing.assert_allclose(v["gap"], 0.5)
    np.testing.assert_allclose(v["replace_staff"], 0)
    np.testing.assert_allclose(v["replace_residual"], 0.5)
    with pytest.raises(AssertionError):
        a.projection(y, z, np.zeros(20, dtype=int))


def test_correcting_a_component_does_not_peek_at_other_dimensions():
    rng = np.random.default_rng(73)
    s = rng.standard_normal((4, 20))
    m = a.terms(s)
    np.testing.assert_allclose(m[3] + m[4], s)
    for i in range(3):
        for j in range(i + 1, 3):
            np.testing.assert_allclose((m[i] * m[j]).mean(1), 0, atol=1e-9)
    np.testing.assert_allclose((m[4] * m[3]).mean(1), 0, atol=1e-9)


def test_published_controls_replay():
    r = a.report(a.ROOT)
    assert r == json.loads((a.ROOT / "return-audit.json").read_text())
    g = r["supply"]["groups"]["all"]
    assert g["n"] == 163 and r["supply"]["orders"] == 2606
    assert r["supply"]["groups"]["material_change"]["n"] == 49
    np.testing.assert_allclose(r["supply"]["material_mae"], 0.0227567, atol=1e-7)
    for arch in ("graph", "flat", "combined"):
        for seed in ("73", "79"):
            p = g["individual"][arch + "_joint_" + seed]
            assert p["positive_changed"] == 0
            np.testing.assert_allclose(p["raw_fill"], p["full"])
    s = r["services"]
    assert s["people"] == 224797 and s["groups"]["material_change"]["n"] == 76
    assert s["full_coverage"] == 171 and s["changed_outlook"] == 0
    np.testing.assert_allclose(
        s["groups"]["person"]["mean"]["graph_services_cost"]["first_choice"], 0.9911, atol=6e-5
    )
