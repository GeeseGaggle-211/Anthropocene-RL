"""Standing orders inherit the original triple. Earlier public features and fits stay fixed."""

from __future__ import annotations

import copy
import csv
from itertools import permutations
from types import SimpleNamespace as Stub

import numpy as np
import pytest

from anthropocene_rl.three_graph import transition_renewal_report as report

data, study, f = report.data, report.study, report.f
g, run, c = data.g, data.run, data.c
out = f.DEFAULT_OUT


def example(home=15):
    view = Stub(
        candidates=[
            Stub(subject=f"settlement:{home}", family=kind, fields=[Stub(value=v)])
            for kind in g.POLICY
            for v in (0, 1, 2)
        ],
        address=home,
    )
    program = dict(
        orders=[dict(Entity=8, Kind="NoOp")]
        + [dict(Entity=home, Kind=k, Target=0) for k in reversed(g.POLICY)],
        plans=[dict(Camp=home, Work=[dict(Kind="Housing")], Trade=[dict(Price=1.5)])],
        hunts={8: "Abstain"},
    )
    return view, program


def test_edit_preserves_materials_trade_and_every_unrelated_instruction():
    view, base = example()
    before = copy.deepcopy(base)
    changed = run.replace(view, base, (2, 0, 1))
    assert base == before
    assert {k: v for k, v in base.items() if k != "orders"} == {
        k: v for k, v in changed.items() if k != "orders"
    }
    assert changed["orders"][0] == before["orders"][0]
    assert run.triple(changed) == (2, 0, 1)
    with pytest.raises(ValueError, match="unavailable"):
        run.replace(view, base, (2, 3, 0))
    with pytest.raises(ValueError, match="one of each"):
        run.triple(dict(base, orders=base["orders"][:-1]))
    with pytest.raises(ValueError, match="one of each"):
        run.triple(dict(base, orders=base["orders"] + [base["orders"][1]]))


def test_daughter_receives_founder_policy_on_her_first_active_turn(monkeypatch):
    views = {}
    programs = {}
    for who, address in ((7, 15), (12, 18), (19, 22)):
        views[who], programs[address] = example(address)
    monkeypatch.setattr(run.book, "camp_id", lambda x: x.address)
    monkeypatch.setattr(run.p, "continue_policy", lambda x: programs[x.address])
    parents = {15: 7, 18: 12, 22: 7}
    settings = {7: (2, 1, 1), 12: (0, 2, 0)}
    orders, audit = run.renewed(views, parents, settings, {15, 18})
    assert run.triple(orders[19]) == run.triple(orders[7]) == settings[7]
    assert run.triple(orders[12]) == settings[12]
    assert orders[19]["orders"][1]["Entity"] == 22
    assert audit["daughter"] == 1 and audit["reissued"] == audit["different"] == 3
    assert [audit[k] for k in g.POLICY] == [2, 3, 2]


def test_check_settings_distinguishes_birth_from_policy_after_deciding(monkeypatch):
    monkeypatch.setattr(run.book, "camp_id", lambda x: x.address)
    monkeypatch.setattr(run.p, "values", lambda x: x)
    parent = Stub(
        address=15,
        entities={
            "settlement:15": {"fissionPolicy": 2},
            "settlement:15/civic": {"focus": 1, "admission": 2},
        },
    )
    daughter = Stub(address=22, entities={"settlement:22": {"fissionPolicy": 0}})
    q = run.check_settings({7: parent, 19: daughter}, {15: 7, 22: 7}, {7: (1, 2, 2)}, {15})
    assert q["new/FissionPolicy/different"] == 1
    assert q["new/CivicFocus/missing"] == 1
    assert q["existing/CivicFocus/seen"] == 1 and not q["existing/CivicFocus/different"]


def test_wrong_physical_profile_map_rejected():
    names = ["stay", "first", "second"]
    assert data.local(dict(zip(names, ["stay", "second", "first"], strict=True)), names, names) == [
        0,
        2,
        1,
    ]
    with pytest.raises(ValueError, match="non-bijective"):
        data.local({"stay": "stay", "first": "first", "second": "first"}, names, names)


def test_cross_schedule_support_uses_only_measured_pairs():
    a, b = report.paired(np.array([0, 3, np.nan]), np.array([1, np.nan, 0]))
    np.testing.assert_equal(a, [0, np.nan, np.nan])
    np.testing.assert_equal(b, [1, np.nan, np.nan])


def test_expected_shuffle_respects_world_pair_and_missing_outcomes():
    y = np.array([[1, 3], [5, 6], [7, np.nan], [150, 210]], float)
    z = np.array([[1, 4], [5, 6], [6, 999], [145, 222]], float)
    worlds = np.array(["a", "a", "a", "b"])
    errors = []
    for i in (0, 1):
        for w in ("a", "b"):
            at = (worlds == w) & np.isfinite(y[:, i])
            all_errors = [np.abs(y[at, i] - values) for values in permutations(z[at, i])]
            errors.extend(np.mean(all_errors, axis=0))
    assert report.permutation_error(y, z, worlds) == pytest.approx(np.mean(errors))
    assert report.permutation_error(np.full_like(y, np.nan), z, worlds) is None


def test_endpoint_orientation_and_additive_control():
    y = np.zeros((2, 15, 1, 3))
    y[:, 7, 0, 0] = -0.4
    y[:, 14, 0, 0] = 0.2
    fixed = np.zeros((2, 3, 1, 3))
    fixed[..., 0] = 0.2
    a = report.effects(y, np.array([0, 0]), fixed=fixed)[0]["all/LLL-HHH"]["stratification"]
    assert a["actual"] == pytest.approx(0.6)
    assert a["error"] == pytest.approx(0)
    assert a["sd"] == pytest.approx(0)
    assert report.spread(np.array([np.nan, -2, 2])) == 2
    assert report.spread(np.array([np.nan])) is None


@pytest.mark.parametrize("inspection", [False, True])
def test_every_opening_is_paired_and_uses_the_correct_physical_review(inspection):
    batch, extra, labels, meta = data.load(out, inspection)
    suffix = "inspection" if inspection else "fit"
    expected = (52, 15) if inspection else (279, 7)
    assert labels["y"].shape == (*expected, 3, 45)
    prior = {}
    for prefix in ("calendar", "civic-calendar"):
        old = c.read(out / f"{prefix}-{suffix}.json.gz")["openings"]
        prior.update({x["key"]: x for x in old})
    keys = batch.data["key"][labels["index"]]
    seen = set()
    for entry in meta["openings"]:
        key = entry["key"]
        assert key not in seen and key in prior
        seen.add(key)
        for attr in ("config", "checkpoint"):
            assert entry[attr] == prior[key][attr]
        assert len(entry["branches"]) == expected[1]
        for slot, receipt in entry["branches"].items():
            assert receipt["signatures"] == prior[key]["branches"][slot]["signatures"]
            stats = receipt["renewal"]
            assert stats["attempted"] >= stats["reissued"]
            assert (stats["attempted"] == stats["reissued"]) == (receipt["error"] is None)
            assert stats["reissued"] == receipt["submitted"] - int((keys == key).sum())
            assert stats["daughter"] <= stats["reissued"]
        mask = keys == key
        if key.endswith("-native"):
            right = np.tile(np.arange(expected[1]), (mask.sum(), 1))
        else:
            right = batch.data["branch"][mask, : expected[1]]
        np.testing.assert_equal(labels["branch"][mask], right)
    assert seen == set(keys)
    assert sum(len(a["branches"]) for a in meta["openings"]) == (45 if inspection else 112)
    np.testing.assert_equal(np.isfinite(labels["years"]), np.isfinite(labels["y"][..., 0]))
    assert extra["y"].shape == labels["y"].shape


def test_same_inputs_and_scales_under_standing_instructions():
    before = data.prior.Mixed(out, True)
    after = data.Renewed(out)
    study.verify(before, after)
    assert before.sha != after.sha
    assert not np.array_equal(before.data["y"], after.data["y"], equal_nan=True)
    with pytest.raises(ValueError, match="unexpected"):
        after.supervision("narrow")


def test_recompute_both_directions_and_matched_difference_from_published_predictions(tmp_path):
    for pattern in ("calendar-*", "civic-calendar-*", "renewal-*"):
        for file in out.glob(pattern):
            if file.name not in ("renewal-scores.json.gz", "renewal-effects.csv"):
                (tmp_path / file.name).symlink_to(file.resolve())
    values = report.evaluate(tmp_path)
    assert c.read(tmp_path / "renewal-scores.json.gz") == c.read(out / "renewal-scores.json.gz")
    with (out / "renewal-effects.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(list(report.csv_rows(values)))
    for tag in study.TARGETS:
        checks = values["byPolicy"][tag]
        for phase in study.TARGETS:
            for kind in (
                "transformer",
                "graph",
                "flat",
                "combined",
                "attention-average",
                "ridge",
                "trees",
            ):
                key = f"{phase}-{kind}-full-73"
                assert len(checks["menus"][key]) == 3
                assert checks["results"][key][-1]["CivicFocus/factorial"]["stratification"]["n"] > 0
        assert checks["menus"]["persistence"][-1]["stateN"] > 0
    for row in values["changes"]["zero-change"]:
        pair = row["all/LLL-HHH"]["stratification"]
        assert pair["error"] == pair["size"]
