"""Recompute native shortfalls from the same observed orders with ties and duplicates."""

import json
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import proposal_shortfall as p

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_nested_gap_audit_preserves_earlier_policy_means():
    doc = json.loads((OUT / "shortfall-nested.json").read_text())
    assert p.audit(OUT, "nested") == doc
    src = json.loads((OUT / "forecast-fresh.json").read_text())
    for i, name in enumerate(src["names"]):
        prior = None
        for level in p.fresh.c.LEVELS:
            panel = np.array(doc["records"][f"{level}/{name}"]["all"])
            expected = src["levels"][level]["all"]["achieved"][i]
            np.testing.assert_allclose(panel[:, 7], expected, atol=1e-7, rtol=0)
            if prior is not None:
                assert np.all(panel[:, 3] <= prior)
            prior = panel[:, 3]


def test_ties_are_clipped_before_averaging_and_selection_is_separate():
    # Question one straddles native, question two has no sufficient action.
    y = np.array([[2, 8], [6, 4], [4, 4]])
    z = np.array([[1, 1], [1, 2], [0, 2]])
    native = np.array([4, 10])
    result = p.paired(y, z, native)
    np.testing.assert_allclose(result, [[4, 2, 1, 0, 0, 1, 1, 4], [10, 2, 6, 2, 4, 0, 0, 4]])
    p.validate_effects(result)
    # A tied duplicate is a second draw in the four-draw study.
    ids = [0, 1, 2, 0]
    repeated = p.paired(y[ids], z[ids], native)
    assert repeated[0, 2] == pytest.approx(4 / 3)
    assert repeated[0, 6] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="alignment"):
        p.paired(y[1:], z, native)
    with pytest.raises(ValueError, match="nonfinite"):
        p.paired(y, z, native.astype(float) * np.nan)


def test_multiple_rankers_and_menu_permutation():
    y = np.array([[2], [5], [1]])
    z = np.stack((y, -y), axis=0)
    b = np.array([6])
    r = p.paired(y, z, b)
    assert r.shape == (2, 1, len(p.COLUMNS))
    assert r[:, 0, 2].tolist() == [1, 5]
    assert r[:, 0, 3].tolist() == [1, 1]
    flipped = p.paired(y[::-1], z[:, ::-1], b)
    np.testing.assert_array_equal(r[:, :, 2:], flipped[:, :, 2:])
    with pytest.raises(ValueError, match="impossible"):
        p.validate_effects(-r)


def test_saved_shortfall_and_fresh_tie_accounting():
    doc = json.loads((OUT / "shortfall-four.json").read_text())
    assert p.audit(OUT, "four") == doc
    samples = json.loads((OUT / "redraw.json").read_text())
    assert samples["decisions"] == 384
    for key in p.draw.q.KINDS:
        forecast = (
            key.removesuffix("joint") + "cost"
            if key.endswith("_joint")
            else "trees"
            if key in ("previous", "equal")
            else key
        )
        records = [doc["records"][f"{key}/{forecast}/{s}"]["all"] for s in p.RUNS]
        measured = np.mean(records, axis=0)
        assert np.all(measured[:, 3] <= measured[:, 1])
        np.testing.assert_allclose(measured[:, 2], measured[:, 3:6].sum(1), atol=2e-9)
        j = samples["rankers"].index(forecast)
        source = samples["catalogs"][key + "/4"]["all"]
        for i, name in enumerate(doc["fields"]):
            ref = source[name]
            chosen = ref["best"] - ref["scored"][j][samples["columns"].index("regret")]
            assert measured[i, 7] == pytest.approx(chosen, abs=1.1e-7)
