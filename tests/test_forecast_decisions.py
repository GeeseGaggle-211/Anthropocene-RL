"""The policy probability of an order and its realized value have different units."""

import json

import numpy as np
import pytest

from anthropocene_rl.three_graph import forecast_decisions as f


def test_redistribute_with_third_place_tie_and_singleton():
    p = np.array([[0.7, 0.15, 0.1, 0.05], [0.05, 0.35, 0.1, 0.5]])
    z = np.array([[2, 0, 0, 0], [1, 0, 1, 3]])
    masses = f.assign(p, z)
    np.testing.assert_allclose(masses, [[0.7, 0.1, 0.1, 0.1], [0.225, 0.05, 0.225, 0.5]])
    np.testing.assert_allclose(masses.sum(-1), 1)
    k = [1, 3, 2, 0]
    np.testing.assert_allclose(f.assign(p[:, k], z[:, k]), masses[:, k])
    np.testing.assert_allclose(f.assign(np.ones((2, 1)), np.zeros((2, 1))), 1)
    with pytest.raises(ValueError):
        f.assign(p, z[1])


def test_same_order_sharper_policy_and_rank_reversal_are_distinct():
    y = np.array([1.0, 4.0])
    scores = np.log([[0.25, 0.75], [0.75, 0.25], [0.25, 0.75]])
    changed = np.log([[0.1, 0.9], [0.25, 0.75], [0.25, 0.75]])
    a = f.compare(y, scores, changed)
    np.testing.assert_allclose(a["gain"], [0.45, 1.5, 0], atol=1e-12)
    np.testing.assert_allclose(a["rank"], [0, 1.5, 0], atol=1e-12)
    np.testing.assert_allclose(a["mass"], [0.45, 0, 0], atol=1e-12)
    np.testing.assert_allclose(a["moved"], [0.15, 0.5, 0])
    np.testing.assert_array_equal(a["no_overlap"], [False, True, False])
    b = f.compare(y, changed, scores)
    for key in ("gain", "rank", "mass"):
        np.testing.assert_allclose(a[key], -b[key], atol=1e-12)
    metrics = f.evaluate(y[:, None], scores[:, :, None])
    np.testing.assert_allclose(metrics["best_mass"][:, 0], [0.75, 0.25, 0.75])
    np.testing.assert_allclose(metrics["greedy"][:, 0], [0, 3, 0])
    np.testing.assert_allclose(metrics["sampled"][:, 0], [0.75, 2.25, 0.75])


def test_probability_depends_on_logits_only_and_permutations_leave_value_unchanged():
    g = np.random.default_rng(73)
    z = g.normal(size=(2, 3, 9)).round(1)
    neutral = z + 710
    y = g.uniform(size=(3, 9))
    order = g.permutation(9)
    u = f.compare(y, z, neutral)
    np.testing.assert_allclose(u["gain"], 0, atol=1e-12)
    np.testing.assert_allclose(f.softmax(neutral), f.softmax(z), atol=1e-12)
    u = f.compare(y, z, -z)
    v = f.compare(y[:, order], z[:, :, order], -z[:, :, order])
    for k in u:
        np.testing.assert_allclose(u[k], v[k], atol=1e-12)
    one = f.compare(np.ones_like(y), z, -z)
    np.testing.assert_allclose(one["gain"], 0, atol=1e-12)
    with pytest.raises(ValueError):
        f.compare(y, z, np.full_like(z, -np.inf))


def test_partly_overlapping_ties_use_a_shared_order_and_flat_questions_have_no_active_mass():
    y = np.array([2.0, 1.0, 1.0])
    d = np.array([[1.0, 1.0, 0.0]])
    g = np.array([[0.0, 1.0, 1.0]])
    audit = f.compare(y, d, g)
    assert audit["top_changed"][0] and not audit["no_overlap"][0]
    np.testing.assert_allclose(audit["switched"], [2 / 3])
    scores = np.zeros((len(f.NAMES), 4, len(f.GOALS)))
    values = np.zeros((4, len(f.GOALS)))
    values[0, 0] = 1
    panel = f.analyze(
        values,
        scores,
        np.array([3, 1]),
        {k: np.ones(2, bool) for k in f.PANELS},
        np.array([1.0, 4.0]),
    )["all"]
    assert panel["informative"] == [1, 0, 0, 0]
    assert panel["random_mass_active"] == [pytest.approx(1 / 3), None, None, None]
    assert panel["best_mass_active"][0] == panel["random_mass_active"]
    assert panel["best_mass"][0][0] == pytest.approx(2 / 3)
    json.dumps(panel, allow_nan=False)


def test_actor_probabilities_and_replay_from_both_published_menus():
    out = f.q.r.OUTPUT
    files = [out / (name + ".npz") for name in f.SOURCES]
    raw = f.report(*(f.q.r.arrays(file) for file in files))
    saved = json.loads((out / (f.KEY + ".json")).read_text())
    assert saved.pop("sha256") == {file.name: f.fresh.checksum(file) for file in files}
    assert saved == raw
    assert raw["counts"] == dict(all=384, towns=144, maps=240, Archipelagos=80)
    for name, menus in raw["menus"].items():
        for panel, table in menus.items():
            gap = np.array(table["gain"])
            np.testing.assert_allclose(gap, np.array(table["rank"]) + table["mass"], atol=2e-10)
            assert np.all(np.array(table["top_changed"]) >= np.array(table["no_overlap"]))
            assert np.all(np.array(table["top_changed"]) >= np.array(table["switched"]))
            assert np.all(np.array(table["switched"]) >= np.array(table["no_overlap"]))
            for k in ("moved", "best_mass", "top_changed"):
                assert np.all((np.array(table[k]) >= 0) & (np.array(table[k]) <= 1))
            for k in ("sampled", "greedy", "entropy"):
                assert np.all(np.array(table[k]) >= 0)
            if panel == "all":
                src = "preview" if name == "edits" else "forecast-fresh"
                original = json.loads((out / (src + ".json")).read_text())
                rows = (
                    original["panels"]["all"]
                    if src == "preview"
                    else original["levels"][name]["all"]
                )
                labels = original["methods"] if src == "preview" else original["names"]
                expected = [rows["loss"][labels.index(key)] for key in raw["modes"]]
                np.testing.assert_allclose(table["greedy"], expected, atol=2e-8)
