"""Distinguish a shared shortfall from different failures with the same average."""

import json
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import shared_errors as s

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def read(key):
    return json.loads((OUT / (key + ".json")).read_text())


def test_average_loss_can_be_identical_without_shared_errors():
    x = np.ones((2, 11, 1))
    # Only architecture varies. All actors average one unit of error,
    # but one or more is always right. Trees miss both by half a unit.
    x[0, :6, 0] = [0, 0, 1, 1, 2, 2]
    x[1, :6, 0] = [2, 2, 1, 1, 0, 0]
    x[:, -1, 0] = 0.5
    report = s.overlap(x)
    np.testing.assert_array_equal(x[:, :6].mean(0), 1)
    np.testing.assert_array_equal(report["common"], 0)
    np.testing.assert_array_equal(report["initialization"], 0)
    np.testing.assert_allclose(report["architecture"], 4 / 3)
    x[:, :6, 0] = [1, 3, 1, 3, 1, 3]
    report = s.overlap(x)
    np.testing.assert_array_equal(report["common"], 1)
    np.testing.assert_array_equal(report["with_tree"], 0.5)
    np.testing.assert_array_equal(report["initialization"], 2)
    np.testing.assert_array_equal(report["architecture"], 0)
    with pytest.raises(ValueError):
        s.overlap(-x)


def test_native_shortfall_clips_before_ties_and_signed_targets_are_supported():
    y = np.array([[2.0, -5.0], [6.0, -3.0]])
    mask = np.ones((1, 2, 2))
    result = s.outcomes(y, np.array([4.0, -2.0]), mask)
    np.testing.assert_array_equal(result["deficit"], [[1.0, 2.0]])
    np.testing.assert_array_equal(result["unavailable"], [0.0, 1.0])
    np.testing.assert_array_equal(result["top"], [[2.0, 1.0]])
    assert result["hit"].all()
    with pytest.raises(ValueError):
        s.outcomes(y, np.array([4.0, -2.0]), mask * 0)


def test_same_opening_replay_and_bounds_on_every_panel():
    report = s.replay(OUT)
    assert report == read(s.KEY)
    for key in ("visibility", "movement", "conditional"):
        for panel in report[key].values():
            for treatment, v in panel.items():
                if treatment == "changes":
                    continue
                assert np.all(np.array(v["no_best"]) <= v["all_miss"])
                assert np.all(np.array(v["all_miss"]) <= v["changing"])
                for field in ("top", "sample", "native"):
                    if field not in v:
                        continue
                    z = {k: np.asarray(y) for k, y in v[field].items()}
                    assert np.all(z["with_controls"] <= z["with_tree"])
                    assert np.all(z["with_tree"] <= np.minimum(z["tree"], z["common"]))
                    assert np.all(z["common"] <= z["mean"])
                    if field == "native":
                        assert np.all(z["unavailable"] <= z["with_controls"])
            for title, transition in panel["changes"].items():
                a, b = [panel[k] for k in title.split(" to ")]
                for source, count, amount in [
                    (a, "recovered", "reduced"),
                    (b, "introduced", "increased"),
                ]:
                    np.testing.assert_array_equal(
                        source["no_best"], np.array(transition["both"]) + transition[count]
                    )
                    np.testing.assert_allclose(
                        source["top"]["common"],
                        np.array(transition["remainder"]) + transition[amount],
                        rtol=0,
                        atol=2e-9,
                    )


def test_same_as_separate_decision_and_clipped_native_reports():
    report = read(s.KEY)
    decisions = read("forecast-decisions")
    comparison = read("shortfall-nested")
    for task, name in (("original", "edits"), ("wide", "wide")):
        for tag in ("all", "maps", "towns"):
            panel = report["visibility"][task + "/" + tag]
            for view, data in panel.items():
                if view == "changes":
                    continue
                keys = [f"{a}_{view}_policy_{u}" for a, u in s.FITS]
                ix = [decisions["modes"].index(j) for j in keys]
                for rule, other in (("top", "greedy"), ("sample", "sampled")):
                    previous = np.array(decisions["menus"][name][tag][other])[ix]
                    np.testing.assert_allclose(
                        previous.mean(0), data[rule]["mean"], atol=2e-9, rtol=0
                    )
                if task == "wide" and tag == "all":
                    physical = np.array([comparison["records"]["wide/" + j][tag] for j in keys])
                    np.testing.assert_allclose(
                        physical.mean(0)[:, 2], data["native"]["mean"], atol=2e-9, rtol=0
                    )
                    np.testing.assert_allclose(
                        physical.mean(0)[:, 3], data["native"]["unavailable"], atol=2e-9, rtol=0
                    )


@pytest.mark.parametrize(
    ("key", "source"), [("movement", "movement-returns"), ("conditional", "conditional-returns")]
)
def test_underlying_held_choices_match_including_unmet_demand(key, source):
    report = read(s.KEY)[key]
    old = read(source)
    names = old.get("names", old.get("methods"))
    for label, panel in report.items():
        task, tag = label.split("/")
        prev = old["groups"][task][tag]
        count = 6 if key == "conditional" else 4
        sign = np.array([1, 1, 1, 1, 1, -1])[:count]
        for view, v in panel.items():
            if view == "changes":
                continue
            ids = [f"{view}/{arm}_policy_{u}" for arm, u in s.FITS]
            assert v["changing"] == prev["changing"][:count]
            for rule, method, models in (
                ("top", "achieved", names),
                ("sample", "sample", old["policies"]),
            ):
                selected = np.array(prev[method])[[models.index(k) for k in ids], :count]
                gap = (np.asarray(prev["best"][:count]) - selected.mean(0)) * sign
                np.testing.assert_allclose(v[rule]["mean"], gap, rtol=0, atol=1.2e-8)


def test_four_way_optimum_depends_on_which_questions_vary():
    with np.load(OUT / "forecast-fresh.npz", allow_pickle=False) as inputs:
        amounts = inputs["truth"]
        widths = inputs["limits"][:, -1]
    changing = simultaneous = both = 0
    for start, n in zip(widths.cumsum() - widths, widths, strict=True):
        y = amounts[start : start + n]
        varies = bool((np.ptp(y, 0) > 1e-7).all())
        joint = bool(((y.max(0) - y <= 1e-7).all(1)).any())
        changing += varies
        simultaneous += joint
        both += joint and varies
    assert (len(widths), changing, simultaneous, both) == (384, 41, 149, 0)
