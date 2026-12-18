"""Reconcile fixed first settlements and comparisons under two later policies."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from anthropocene_rl.three_graph import transition_handoff_report as report

r = report.trial
out = r.h.f.DEFAULT_OUT


def test_sign_switch_requires_two_realized_nonzero_differences():
    x = np.array([[3.0, 4.0, 5.0, 6.0, 3.0, 4.0, np.nan]])
    y = np.array([[3.0, 2.0, 5.0, 3.0, 8.0, np.nan, 5.0]])
    q = report.switches(x, y)
    assert (q["n"], q["both"], q["reversals"], q["originalOnly"], q["nativeOnly"]) == (
        4,
        2,
        1,
        1,
        1,
    )
    pair = report.paired(x, y, np.zeros_like(x), np.zeros_like(x))
    assert pair["common"]["effect"]["n"] == pair["native"]["effect"]["n"] == 4
    assert pair["native"]["rank"]["n"] == 0


def test_missing_threshold_is_censored_and_shared_openings_are_not_counted_twice():
    q = dict(
        start=11,
        year=2,
        steps=[
            dict(
                start=11,
                duration=201,
                people={"9": 21},
                flows=dict(yearsLived=800, welfareYears=400),
            )
        ],
    )
    assert report.at(q, 100) == dict(people=21, welfare=0.5, elapsed=100.5, turns=1)
    assert report.at(q, 300) is None
    a = report.a.stats([None, report.at(q, 100)], [report.at(q, 100), report.at(q, 100)])
    assert (a["n"], a["ties"]) == (1, 1)


def test_handoff_first_matches_the_exact_deployed_or_scripted_order_and_population():
    paths = r.c.read(out / "calendar-handoff.json.gz")
    archive = r.c.read(out / "calendar-handoff-scores.json.gz")
    episodes = report.index(paths)
    assert len(episodes) == 192
    assert len({(q["key"], q["steps"][0]["requests"]) for q in paths}) == len(paths)
    assert archive["paths"] == r.d.digest(out / "calendar-handoff.json.gz")
    assert archive["selected"] == r.d.digest(out / "calendar-paths.json.gz")
    assert archive["anchors"] == r.d.digest(out / "calendar-anchors.json.gz")
    anchors = r.c.read(out / "calendar-anchors.json.gz")
    assert report.verify_sources(episodes, out) == anchors
    original = r.c.read(out / "calendar-paths.json.gz")
    for q in original:
        key = q["key"], r.SELECTED + q["policy"] + "/" + str(q["distance"])
        episode = episodes[key]
        assert episode["checkpoint"] == q["checkpoint"]
        expected = q["continuation"]["steps"][0]
        assert expected["identity"] == episode["steps"][0]["identity"]
        assert q["submissions"] == episode["steps"][0]["requests"]
    for q in anchors["trajectories"]:
        if q["program"] in r.p.HELD:
            key = q["key"], report.alias(q["program"], 600)
            assert episodes[key]["steps"][0] == q["steps"][0]
    priors = {q["key"]: q for q in r.c.read(out / "calendar-inspection.json.gz")["openings"]}
    b = r.h.f.Panel(out, False, True).data
    for key in anchors["keys"]:
        rows = np.flatnonzero(b["key"] == key)
        for physical, name in enumerate(r.p.HELD):
            episode = episodes[key, r.PROFILE + name]
            start = episode["steps"][0]
            link = priors[key]["branches"][name.replace("/", "-")]
            assert [start["requests"]] == link["signatures"]
            for j in rows:
                opt = list(b["branch"][j]).index(physical)
                assert start["people"][str(b["owner"][j])] == b["y"][j, opt, 0, report.IX]
    assert report.comparisons(episodes, anchors) == archive["results"]


def test_stale_opening_or_selection_prevents_an_archived_comparison(tmp_path):
    dataset = report.index(r.c.read(out / "calendar-handoff.json.gz"))
    selected = next(v for (key, name), v in dataset.items() if name.startswith(r.SELECTED))
    selected["steps"][0]["identity"] = "different"
    with pytest.raises(ValueError, match="first settlement"):
        report.verify_sources(dataset, out)
    for name in ("calendar-anchors.json.gz", "calendar-distance.json.gz"):
        (tmp_path / name).symlink_to((out / name).resolve())
    r.c.dump(tmp_path / "calendar-paths.json.gz", [])
    with pytest.raises(ValueError, match="different archives"):
        report.verify_sources(dataset, tmp_path)


def test_native_continuation_changes_only_labels_and_respects_common_support():
    data = r.c.read(out / "calendar-handoff-scores.json.gz")
    episodes = report.index(r.c.read(out / "calendar-handoff.json.gz"))
    check = report.evaluate(episodes, out)
    for key, value in check.items():
        assert data[key] == value
    assert len(data["predictors"]) == 31
    study = r.c.read(out / "calendar-scores.json.gz")
    for name, rows in data["predictors"].items():
        for j, q in enumerate(rows):
            old = study["results"][name]["values"][j]["native"]
            common = q["common"]
            assert common["effect"]["n"] == q["native"]["effect"]["n"] == data["changes"][j]["n"]
            assert common["rank"]["n"] == q["native"]["rank"]["n"]
            if common["rank"]["n"] == old["owners"]:
                assert common["rank"]["regret"] == pytest.approx(old["populationChoice"]["regret"])
                assert common["effect"]["error"] == pytest.approx(old["peopleEffect"]["error"])


def test_posthoc_reasons_cover_exactly_the_censored_native_transitions():
    paths = r.c.read(out / "calendar-handoff.json.gz")
    failures = [q for q in paths if q["error"]]
    audit = r.c.read(out / "calendar-handoff-errors.json.gz")
    assert audit["source"] == r.d.digest(out / "calendar-handoff.json.gz")
    assert audit["rows"] == sum(q["error"]["at"] for q in failures)
    for row, item in zip(failures, audit["observations"], strict=True):
        assert item["requests"] == row["steps"][0]["requests"]
        assert item["key"] == row["key"] and item["aliases"] == row["aliases"]
        assert item["at"] == row["error"]["at"] and item["turn"] == row["steps"][-1]["turn"] + 1
        assert item["error"] and item["message"]
        assert item["standing"] >= sum(item["invalid"].values())
        assert dict(Counter(q["reason"] for q in item["transitions"])) == item["invalid"]


def test_diagnostic_site_association_only_uses_the_submitted_opening():
    data = r.c.read(out / "calendar-handoff-scores.json.gz")
    paths = report.index(r.c.read(out / "calendar-handoff.json.gz"))
    assert len(data["destinations"]) == len(paths)
    for row in data["destinations"]:
        path = paths[row["key"], row["label"]]
        assert row["requests"] == path["steps"][0]["requests"]
        assert row["owners"] == len(path["initial"])
        assert 0 <= row["away"] <= row["pastoral"] <= row["owners"]
        assert row["refusal"] == (path["error"] is not None)
    assert sum(q["refusal"] for q in data["destinations"]) == len(
        r.c.read(out / "calendar-handoff-errors.json.gz")["observations"]
    )
