"""Hold economic choices fixed and verify ownership, labels and civic comparisons."""

from __future__ import annotations

import copy
import csv

import numpy as np
import pytest

from anthropocene_rl.three_graph import transition_civic_report as report

panel, g, trial, f = report.panel, report.g, report.trial, report.f
out = f.DEFAULT_OUT


def test_civic_request_only_touches_listed_targets():
    pairs = [("settlement:5", name, value) for name in g.POLICY for value in range(3)]
    choices = dict(
        orders=[dict(Entity=5, Kind=k, Target=0) for k in g.POLICY] + [dict(Entity=6, Kind="NoOp")],
        hunts={6: "Abstain"},
        plans=[dict(Camp=5, Work=[dict(Activity="Housing")])],
    )
    before = copy.deepcopy(choices)
    assert g.change(choices, pairs, "hold") == before
    for slot in g.slots(True)[1:]:
        proposal = g.change(choices, pairs, slot)
        assert proposal["plans"] == before["plans"] and proposal["hunts"] == before["hunts"]
        assert proposal["orders"][-1] == before["orders"][-1]
        for row, code, expected in zip(
            proposal["orders"][:3], slot, ((1, 2), (1, 2), (2, 1)), strict=True
        ):
            assert row["Target"] == (expected["LH".index(code)] if code != "0" else 0)
    assert choices == before
    with pytest.raises(ValueError, match="unavailable"):
        g.change(choices, [], "00L")
    with pytest.raises(ValueError, match="unscheduled"):
        g.change(choices, pairs, "H0H")
    with pytest.raises(ValueError, match="missing instruction"):
        g.change(dict(choices, orders=choices["orders"][1:]), pairs, "H00")


@pytest.mark.parametrize("axis", range(3))
def test_crossed_contrast_keeps_two_other_instructions_fixed(axis):
    names = g.slots(True)
    for group in (False, True):
        pairs = report.pairs(axis, group)
        assert len(pairs) == (4 if group else 1)
        other = set()
        for i, j in pairs:
            a, b = names[i], names[j]
            assert a[axis] == "L" and b[axis] == "H"
            assert a[:axis] + a[axis + 1 :] == b[:axis] + b[axis + 1 :]
            other.add(a[:axis] + a[axis + 1 :])
        assert other == ({"LL", "LH", "HL", "HH"} if group else {"00"})


def test_physical_mean_uses_only_fitting_ages_and_observed_fields():
    y = np.zeros((3, 7, 2, 1))
    y[0, 2, :, 0] = [2, 10]
    y[1, 2, :, 0] = [6, np.nan]
    y[2, 2, :, 0] = [13, 16]
    years = np.array([9, 9, 24])
    ref = report.mean_control(y, years, np.array([24, 9]))
    np.testing.assert_equal(ref[:, 0, :, 0], [[13, 16], [4, 10]])
    np.testing.assert_equal(ref[:, 1:], 0)
    with pytest.raises(ValueError, match="unobserved"):
        report.mean_control(y, years, np.array([54]))
    a = report.native_error(
        np.array([1.0, -1.0, 0.0, np.nan]), np.array([1.0, 0.0, 3.0, -11.0]), "people"
    )
    assert (a["n"], a["active"], a["correct"], a["tied"]) == (3, 2, 1, 1)
    assert a["error"] == pytest.approx(4 / 3)


def test_substitution_does_not_change_unrelated_training_menus():
    columns = [0, 2, 4]
    keys = ("hashes", "request", "y", "years")
    base = {k: np.arange(15).reshape(3, 5) for k in keys}
    idx = np.array([0, 2])
    choices = {k: np.array([[0, 1, 1], [10, 2, 2]]) for k in keys}
    trial.substitute(base, dict(index=idx, **choices), columns)
    for k in keys:
        np.testing.assert_equal(base[k], [[0, 1, 1], [5, 7, 9], [10, 2, 2]])
    assert len(trial.fits(False)) == len(trial.fits(True)) == 13
    assert len(list(trial.scheduled(False))) == 39


@pytest.mark.parametrize("physical", [False, True])
def test_published_policy_menus_and_calendar_boundaries(physical):
    primary = f.Panel(out, physical, False)
    fit = trial.Mixed(out, physical)
    study = f.Panel(out, physical, True)
    extra, checksum = panel.load(out, study)
    for seed in f.SEEDS:
        np.testing.assert_equal(fit.samples(seed), primary.samples(seed))
    assert len(extra["index"]) == (52 if physical else 199)
    assert len(fit.index) == (69 if physical else 286)
    assert not set(fit.data["key"]) & set(study.data["key"])
    old = np.setdiff1d(np.arange(fit.n), fit.index)
    for key in ("hashes", "request", "years", "y"):
        np.testing.assert_equal(
            fit.data[key][old], primary.data[key][old][:, primary.slots("varied")]
        )
    tag = panel.prefix(physical)
    info = g.c.read(out / (tag + "-scores.json.gz"))
    assert info["inputs"] == [fit.primary, fit.source, study.sha, checksum]
    assert info["support"] == report.overlap(primary, fit, study, extra)
    assert len(info["metadata"]) == 39
    for group, run in trial.scheduled(physical):
        item = info["metadata"][trial.label(group, run)]
        assert item["data"] == (fit.sha if group == trial.EDIT else fit.primary)
        assert item["run"] == run.__dict__
        assert item["physical"] == physical
    if physical:
        for current in (study, primary):
            cal, _ = panel.load(out, current)
            first = f.Panel(out, False, current.inspection)
            short, _ = panel.load(out, first)
            idx = short["index"]
            keep = np.char.find(first.data["key"][idx], "-6-native") >= 0
            for key in ("key", "owner"):
                np.testing.assert_equal(current.data[key][cal["index"]], first.data[key][idx[keep]])
            for key in ("years", "y"):
                np.testing.assert_equal(cal[key][:, :, 0], short[key][keep, :, -1])
            for key in ("hashes", "request"):
                np.testing.assert_equal(cal[key], short[key][keep])
            assert np.all(cal["years"] >= np.array([100, 300, 600]))


@pytest.mark.parametrize("physical", [False, True])
def test_all_reported_individual_and_joint_effects_recover_from_raw_forecasts(physical):
    tag = panel.prefix(physical)
    info = g.c.read(out / (tag + "-scores.json.gz"))
    file = out / (tag + "-estimates.npz")
    assert g.d.digest(file) == info["predictions"]
    with np.load(out / (tag + "-inspection.npz"), allow_pickle=False) as data:
        y = data["y"][..., report.INDEX]
    with np.load(file, allow_pickle=False) as z:
        assert set(z.files) == set(info["results"]) | {"targets"}
        assert len(info["results"]) == 47
        assert tuple(z["targets"]) == report.TARGETS
        for name, values in info["results"].items():
            arg = "constant" if name == "fitting-mean" else "forecast"
            assert values == report.compare(y, **{arg: z[name]})
    with (out / "civic-effects.csv").open(newline="") as stream:
        records = [row for row in csv.DictReader(stream) if row["timing"] == f.study(physical)]
    assert len(records) == 47 * 18 * len(info["horizons"])
    assert len({(r["run"], r["horizon"], r["policy"], r["comparison"]) for r in records}) == len(
        records
    )
    for row in records:
        key = row["policy"] + "/" + row["comparison"]
        j = info["horizons"].index(int(row["horizon"]))
        values = info["results"][row["run"]][j][key]
        assert float(row["error"]) == pytest.approx(values["stratification"]["error"])
        assert int(row["n"]) == values["stratification"]["n"]
        assert float(row["population_mae"]) == pytest.approx(values["people"]["error"])
        assert float(row["splits_mae"]) == pytest.approx(values["splits"]["error"])


@pytest.mark.parametrize("physical", [False, True])
def test_original_menu_retention_uses_the_primary_tie_rule(physical):
    tag = panel.prefix(physical)
    info = g.c.read(out / (tag + "-scores.json.gz"))
    choices = out / (tag + "-choices.npz")
    assert info["choices"] == g.d.digest(choices)
    b = f.Panel(out, physical, True)
    with (
        np.load(choices, allow_pickle=False) as ranks,
        np.load(out / (f.study(physical) + "-people.npz"), allow_pickle=False) as prior,
    ):
        assert set(ranks.files) == set(info["menus"])
        raw = b.data["y"][~b.town, :, :, f.t.INDEX["people"]]
        for name in ranks.files:
            picks = ranks[name]
            if not name.startswith("separate-"):
                source = "common-persistence-full-0" if name == "persistence" else name
                np.testing.assert_equal(picks, prior[source].argmax(1))
            received = np.take_along_axis(raw, picks[~b.town, None, :], axis=1)[:, 0]
            loss = raw.max(1) - received
            for h, label in enumerate(info["menus"][name]["maps"]):
                assert loss[:, h].mean() == pytest.approx(label["populationChoice"]["regret"])
