"""Verify fixed opening budgets and the program-omission comparisons."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from anthropocene_rl.three_graph import transition_omit_report as report
from anthropocene_rl.three_graph import transition_omit_support as support

fit, f, t, c = report.fit, report.f, report.t, report.c
out = f.DEFAULT_OUT


def test_focal_style_removed_everywhere_and_strength_index_preserved():
    names = fit.p.FIT
    for i, program in enumerate(report.STYLES):
        cols = fit.columns(names, program)
        assert len(cols) == len(set(cols)) == 7
        selected = [names[j] for j in cols]
        assert selected[0] == "hold" and program not in selected
        assert selected[i + 1] == fit.p.REPEAT[i]
        assert set(report.STYLES) - set(selected) == {program}
    with pytest.raises(ValueError, match="unknown"):
        fit.columns(names, "Herder")


def test_only_scheduled_opening_inputs_and_successors_reach_fit():
    b = fit.Without(out, "pastoral")
    ix = b.slots("varied")
    assert b.names[ix[2]] == "steady/1"
    x = b.materialize("varied")
    z, scale = b.supervision("varied")
    assert x.shape[:2] == z.shape[:2] == (1283, 7)
    assert np.isfinite(x).all()
    # Poison every unused column, including requests and outcomes.
    unused = sorted(set(range(len(b.names))) - set(ix))
    b.data["request"][:, unused] = np.nan
    b.data["y"][:, unused] = 1e8
    np.testing.assert_equal(x, b.materialize("varied"))
    changed, norm = b.supervision("varied")
    np.testing.assert_equal(changed, z)
    np.testing.assert_equal(norm, scale)
    original = f.Panel(out, False, False)
    for seed in f.SEEDS:
        np.testing.assert_equal(b.samples(seed), original.samples(seed))
    with pytest.raises(ValueError, match="varied"):
        b.slots("narrow")


def test_public_equality_includes_forecast_slots_and_every_semantic_record():
    a = np.zeros((3, 2, 56, 26), dtype=np.float32)
    a[1, 1, -1, -1] = 0.5
    a[2, 1, 0, 0] = 0.5
    q = report.keys(a)
    np.testing.assert_equal(q[:, 0] == q[:, 1], [True, False, False])
    assert q[1, 1] != q[2, 1]


def test_binary_never_selects_using_actual_size_or_another_checkpoint():
    actual = np.array([3.0, -4.0, 0.0, 9.0, 1.0, np.nan])
    forecast = np.array([0.0, 0.1, 0.2, -1.0, 3.0, 1.0])
    choose, regret = report.binary(actual, forecast)
    np.testing.assert_equal(choose, [False, True, True, False, True, True])
    np.testing.assert_equal(regret, [3, 4, 0, 9, 0, np.nan])
    with pytest.raises(ValueError, match="misaligned"):
        report.binary(actual, actual)


def test_binary_errors_keep_all_cells_and_reproduce_earlier_comparisons():
    data = c.read(out / "omission-scores.json.gz")
    original = c.read(out / "decision-matching.json.gz")
    assert data["strengths"] == original["strengths"] and data["inputs"] == original["inputs"]
    comparison = data["totals"]
    for group in ("narrow", "varied", "zero"):
        for name, records in comparison[group].items():
            for j, row in enumerate(records["maps"]):
                check = report.summary(list(row.values()))
                before = original["results"][name][j]["all"]
                np.testing.assert_allclose(
                    [check["matched"], check["swapped"]],
                    [before["error"], before["swapped"]],
                    atol=1e-10,
                )
                assert check["n"] == 821 * 6
    train = f.Panel(out, False, False)
    test = f.Panel(out, False, True)
    assert data["support"] == report.overlap(train, test)
    for style in report.STYLES:
        digest = fit.fingerprint(train.sha, train.names, style)
        meta = data["metadata"][style]
        assert len(meta) == 13
        assert {x["data"] for x in meta.values()} == {digest}


def test_each_observation_contributes_once_to_omitted_and_five_times_to_retained():
    doc = c.read(out / "omission-scores.json.gz")
    raw = doc["totals"]
    assert len(raw["varied"]) == 15
    for key in raw["varied"]:
        for scope in report.SCOPES:
            for h in range(4):
                omitted = report.compare(raw, key, scope, h, "omitted")
                retained = report.compare(raw, key, scope, h, "retained")
                ref = report.compare(raw, key, scope, h, "varied")
                for k in ("n", "active"):
                    assert omitted[k] == ref[k] and retained[k] == 5 * omitted[k]
                for k in ("size", "continuity"):
                    assert omitted[k] == pytest.approx(ref[k]) and retained[k] == pytest.approx(
                        ref[k]
                    )
    with (out / "omission.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(list(report.csv_rows(doc))) == 3416


def test_every_binary_decision_reconciles_to_inspection_population():
    doc = c.read(out / "omission-scores.json.gz")
    test = f.Panel(out, False, True)
    people = test.data["y"][..., t.INDEX["people"]][:, report.matching.slots(test)]
    gain = report.score.diff(people)
    p = out / "omission-choices.npz"
    assert report.d.digest(p) == doc["choices"]
    with np.load(p, allow_pickle=False) as records:
        np.testing.assert_equal(records["programs"], report.STYLES)
        for group, items in doc["totals"].items():
            for name, row in items.items():
                decision = records[group + "/" + name]
                assert decision.shape == gain.shape and decision.dtype == bool
                for tag, mask in (("maps", ~test.town), ("towns", test.town)):
                    miss = np.maximum(gain[mask], 0) - gain[mask] * decision[mask]
                    expected = np.array([[v["regretSum"] for v in h.values()] for h in row[tag]])
                    np.testing.assert_equal(np.nansum(miss, axis=0).T, expected)
                # The alternate future price policy cannot affect an opening choice.
                np.testing.assert_equal(
                    decision[test.town & ~test.data["switched"]], decision[test.data["switched"]]
                )


def test_distinguish_missing_directions_pairs_and_whole_patterns():
    seen = np.array(
        [[1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 1, 0]], dtype=bool
    )
    queries = np.array(
        [[1, 0, 0, 0, 1], [1, 0, 0, 1, 0], [1, 1, 1, 0, 0], [0, 1, 1, 0, 0]], dtype=bool
    )
    np.testing.assert_equal(
        support.covers(seen, queries), [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]
    )
    orders = np.zeros((1, 3, 56, 26))
    orders[0, 1, 0, 0] = -1
    orders[0, 2, 0, 0] = 1
    orders[0, 2, 0, -1] = 3
    signs = support.directions(orders)
    np.testing.assert_equal(signs[:, :2], [[1, 0], [0, 1]])
    assert signs.sum() == 2


def test_support_counts_and_actual_missed_population_reproduce(tmp_path):
    for name in (
        "decision-fit.npz",
        "decision-inspection.npz",
        "decision-fit.json.gz",
        "decision-inspection.json.gz",
        "omission-choices.npz",
        "omission-scores.json.gz",
    ):
        (tmp_path / name).symlink_to((out / name).resolve())
    support.run(tmp_path)
    doc = c.read(out / "omission-support.json.gz")
    assert doc == c.read(tmp_path / "omission-support.json.gz")
    assert doc["training"]["fields"]["toFields"]["owners"] == 5
    assert doc["training"]["varied"]["toFields"]["owners"] == 169
    assert doc["directions"]["fields"]["omitted"]["maps"] == [821, 137, 22]
    v = doc["fields"]
    for parts in (
        ("other", "stewards"),
        ("other", "emptied", "partial"),
        ("young", "middle", "old"),
    ):
        assert sum(v[key]["n"] for key in parts) == v["all"]["n"] == 821
        for name, row in v["all"]["scores"].items():
            assert sum(v[key]["scores"][name]["total"] for key in parts) == row["total"]
    assert v["stewards"]["n"] == 115 and v["emptied"]["n"] == 45
