"""Focal staffing dose, eligibility, replay and decision tests."""

from __future__ import annotations

import copy
import csv
from types import SimpleNamespace

import numpy as np
import pytest

from anthropocene_rl.three_graph import transition_steward_report as report

data, work, f, t, c = report.data, report.work, report.f, report.t, report.c
out = f.DEFAULT_OUT


def case(herder=True, floor=2):
    plan = dict(
        Camp=12,
        Idle=1,
        Grounds=[],
        Extraction=[],
        Work=[dict(Good="Housing", Quantity=3)],
        Intent=dict(
            Assignments=[
                dict(Role=a, Population=n)
                for a, n in (("Steward", 13), ("Farmer", 19), ("Gatherer", 1))
            ],
            Labor=dict(ExpansionFarmers=floor, TradeValues=[dict(Good="Wood")]),
        ),
    )
    order = dict(plans=[plan], orders=[dict(Kind="CivicFocus", Target=2)])
    full = copy.deepcopy(order)
    full["plans"][0]["Intent"]["Assignments"] = [
        dict(Role="Farmer", Population=32),
        dict(Role="Gatherer", Population=1),
    ]
    full["plans"][0]["Work"] = []
    roles = ["Farmer", "Steward"] + (["Herder"] if herder else [])
    view = SimpleNamespace(
        candidates=[
            SimpleNamespace(subject="settlement:12", family="assign", target=k) for k in roles
        ],
        entities={k: SimpleNamespace(concept=k) for k in roles},
    )
    return view, order, full


@pytest.mark.parametrize("herder", [True, False])
def test_quarter_transfers_keep_peers_projects_and_foreign_coordinates(herder):
    view, opening, fields = case(herder)
    before = copy.deepcopy(opening)
    orders, size = work.programs(view, opening, fields)
    assert size == 13 and work.portions(size) == (3, 6, 9, 13)
    assert len(orders) == (17 if herder else 9)
    for j, proposal in enumerate(orders):
        if j:
            src, dst = work.POLICIES[(j - 1) // 4]
            n = work.portions(size)[(j - 1) % 4]
            change = work.counts(proposal)
            change.subtract(work.counts(before))
            assert change == {k: (n if k == dst else -n if k == src else 0) for k in change}
            assert change[src] == -n and change[dst] == n
        restored = copy.deepcopy(proposal)
        restored["plans"][0]["Intent"]["Assignments"] = before["plans"][0]["Intent"]["Assignments"]
        assert restored == before
    assert opening == before


def test_reject_infeasible_or_ambiguous_staffing_rules():
    with pytest.raises(ValueError, match="crew size"):
        work.programs(*case(floor=7))
    with pytest.raises(ValueError, match="four distinct"):
        work.portions(3)
    view, opening, fields = case()
    fields["plans"][0]["Intent"]["Assignments"][0]["Population"] -= 1
    with pytest.raises(ValueError, match="unexpected fields"):
        work.programs(view, opening, fields)


def test_ties_padding_and_failure_censoring_never_choose_from_outcomes():
    y = np.array([[5.0, 7.0, np.nan], [5.0, 4.0, 8.0], [6.0, np.nan, 3.0], [2.0, 6.0, 3.0]])
    z = np.array([[0.0, 0.0, 100.0], [0.0, 3.0, 2.0], [0.0, 2.0, 4.0], [0.0, 1.0, 2.0]])
    allowed = np.ones_like(z, dtype=bool)
    allowed[0, -1] = False
    answer = report.choose(y, z, allowed)
    assert answer["n"] == 3 and answer["choice"] == 3
    assert answer["frequencies"] == [1, 1, 1]
    assert answer["regret"] == pytest.approx((2 + 4 + 3) / 3)
    assert answer["worse"] == answer["better"] == answer["held"] == 1
    assert answer["reference"] == pytest.approx((2 + 3 + 4) / 3)
    with pytest.raises(ValueError, match="score"):
        report.choose(y, y, allowed)


def test_equal_worker_menus_and_pair_orientation():
    eligible = np.arange(17) < np.array([[9], [17]])
    choice = report.menu(eligible, 3)
    np.testing.assert_equal(np.where(choice[0])[0], [0, 3, 7])
    np.testing.assert_equal(np.where(choice[1])[0], [0, 3, 7, 11, 15])
    pairs = {k: (i, j) for k, i, j in report.comparisons()}
    assert pairs["same-donor/2"] == (10, 2) and pairs["same-recipient/4"] == (16, 12)
    assert len(pairs) == 24
    with pytest.raises(ValueError, match="crew"):
        report.menu(eligible, 7)


@pytest.fixture(scope="module")
def inspected():
    panel = f.Panel(out, False, True)
    return panel, *data.load(out, panel)


def test_all_focal_openings_have_replay_and_consistent_masking(inspected):
    panel, bundle, source = inspected
    idx = bundle["index"]
    assert len(idx) == 115 and not panel.town[idx].any()
    groups = report.cohorts(panel, bundle)
    assert [groups[k].sum() for k in ("emptied", "herder", "stocked")] == [45, 86, 78]
    assert source["counts"]["owners"] == 115
    assert source["counts"]["histories"] == 21
    assert source["counts"]["uniqueJoint"] == 21 + 8 * (115 + 86)
    assert len({r["receipts"][0]["identity"] for r in source["records"]}) == 21
    ids = [a["joint"] for row in source["records"] for a in row["receipts"][1:]]
    assert len(ids) == 1608
    np.testing.assert_equal(bundle["active"].sum(1), np.where(groups["herder"], 17, 9))
    changed = bundle["request"][0, bundle["active"][0]].copy()
    changed[1, data.r.IX["market"], 0] += 1
    with pytest.raises(ValueError, match="different order"):
        data.verify_crew(changed, bundle["size"][0])


def test_only_public_orders_determine_membership(inspected):
    panel, bundle, _ = inspected
    array = panel.data
    minimal = {key: array[key] for key in ("names", "request", "key")}
    np.testing.assert_equal(work.positions(minimal), bundle["index"])
    assert {int(k.split("-")[0]) for k in array["key"][bundle["index"]]} == {83}
    assert all("-Towns-" not in k for k in array["key"][bundle["index"]])
    np.testing.assert_equal(bundle["y"][:, 0], array["y"][bundle["index"], 0, 0])


def test_each_ensemble_and_direction_uses_the_same_support(inspected):
    _, bundle, _ = inspected
    meta = c.read(out / "steward-predictions.json.gz")["metadata"]
    pred = dict(report.results(out, meta, bundle))
    assert len(pred) == 61 and len(meta) == 52
    for group in data.GROUPS:
        for seed in f.SEEDS:
            graph, attention, both = [
                pred[f.Run(k, group, seed).name]
                for k in ("graph", "transformer", "attention-average")
            ]
            np.testing.assert_equal(both, (graph + attention) / 2)
        for kind in ("blind", "mean"):
            z = pred[f.Run(kind, group, f.SEEDS[0]).name]
            assert np.max(np.abs(z - z[:, :1])[bundle["active"]]) == 0
    y = bundle["y"][..., report.PEOPLE]
    for k, z in pred.items():
        row = report.choose(y, z[..., report.PEOPLE], bundle["active"])
        actual = np.where(bundle["active"], y, -np.inf)
        pick = np.where(bundle["active"], z[..., report.PEOPLE], -np.inf).argmax(1)
        regret = actual.max(1) - actual[np.arange(len(pick)), pick]
        full = (~bundle["active"] | np.isfinite(y)).all(1)
        assert row["regret"] == pytest.approx(regret[full].mean())
        if k == "persistence":
            assert row["held"] == row["n"]


def test_publish_every_control_and_regrade_from_frozen_files():
    doc = c.read(out / "steward-scores.json.gz")
    assert doc == report.tally(out)
    with (out / "steward-effects.csv").open() as stream:
        records = list(csv.DictReader(stream))
    rows = list(report.rows(doc))
    assert len(rows) == len(records) == 61 * 24 * 5
    assert records == [{k: ("" if v is None else str(v)) for k, v in row.items()} for row in rows]
    for name, model in doc["results"].items():
        for key, pair in model["comparisons"].items():
            base = doc["results"]["persistence"]["comparisons"][key]
            for field, metrics in pair.items():
                assert (
                    metrics["active"] == base[field]["active"] and metrics["n"] == base[field]["n"]
                )
                assert metrics["positive"] + metrics["negative"] == metrics["active"]
        if name == "persistence" or "-blind-" in name or "-mean-" in name:
            assert model["choices"]["all"]["0"]["gain"] == 0


def test_only_matching_published_joint_orders_and_model_hashes_are_graded(inspected):
    _, _, source = inspected
    train = f.Panel(out, False, False)
    meta = c.read(out / "steward-predictions.json.gz")["metadata"]
    bad = copy.deepcopy(source)
    bad["records"][0]["receipts"][0]["joint"] = "different"
    with pytest.raises(ValueError, match="different reference"):
        report.verify_sources(out, train, bad, meta)
    meta["fields-transformer-full-73"]["sha256"] = meta["varied-transformer-full-73"]["sha256"]
    with pytest.raises(ValueError, match="different trained"):
        report.verify_sources(out, train, source, meta)
