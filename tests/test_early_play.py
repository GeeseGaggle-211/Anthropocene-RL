"""Verify the frozen early cohorts and the sign of their physical forecasts."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import early_report as report

e, f, op = report.e, report.f, report.op


def test_physical_food_cover_excludes_excess_and_distinguishes_a_shrinking_requirement():
    first = dict(required=12.0, missing=4.0, consumed=13.0)
    second = dict(required=6.0, missing=1.0, consumed=5.0)
    assert report.food_amounts([first, second]) == dict(
        first_food_required=12.0,
        first_food_covered=8.0,
        first_food_missing=4.0,
        food_required=18.0,
        food_covered=13.0,
        food_missing=5.0,
    )
    assert (
        report.food_amounts([second])["food_covered"] < report.food_amounts([first])["food_covered"]
    )
    for change in (dict(missing=13), dict(missing=-1), dict(consumed=7), dict(consumed=np.nan)):
        with pytest.raises(ValueError, match="food ledger"):
            report.food_amounts([dict(first, **change)])
    with pytest.raises(ValueError, match="missing food"):
        report.food_amounts([])


def test_partition_is_exhaustive_without_turning_optimizer_starts_into_worlds():
    counts = Counter(k for block, kind in report.BATCHES for k in e.subset(block, kind))
    assert len(e.ORIGINS) == 3 and {r[1] for r in e.ORIGINS} == {6}
    assert set(counts) == set(e.METHODS) and len(counts) == 136 and max(counts.values()) == 1
    for block in e.BLOCKS:
        assert len(e.subset(block, "neural")) == 6
        assert len(e.subset(block, "control")) == 5
    assert len(e.subset(e.EXTRA, "neural")) == 48
    assert len(e.subset(e.EXTRA, "control")) == 22
    for name, task in e.METHODS.items():
        assert name.startswith("sample_") == bool(task.seed)
        if task.seed:
            assert task.seed in (73, 79) and task.model in ("flat", "graph", "combined")
            assert name.endswith(f"-{task.seed}")
    with pytest.raises(ValueError, match="mixed"):
        e.Frozen(None, e.subset(e.EXTRA, "neural") + e.subset(e.EXTRA, "control"), f.ANCHORED)


def test_minimum_unmet_need_uses_negative_forecast_and_already_oriented_policy():
    needs = e.Method(e.EXTRA, "first_missing", "rule")
    foods = e.Method(e.EXTRA, "first_food", "rule")
    approx = np.array([[0, 20, 20, 3], [0, 5, 5, 1]])
    np.testing.assert_array_equal(e.control_score(approx, needs), [-3, -1])
    np.testing.assert_array_equal(e.control_score(approx, foods), [20, 5])
    regressor = torch.tensor([[1, 12, 1, 0, 8, 4], [0, 16, 0, 0, 6, 3]])
    simple = needs._replace(model="trees")
    np.testing.assert_array_equal(e.control_score({"trees": regressor}, simple), [-4, -3])
    np.testing.assert_array_equal(
        e.control_score({"trees": regressor}, simple._replace(target="people")), [8, 6]
    )
    task = e.Method(e.EXTRA, "first_missing", "graph", "pooled", 79)
    key = (task.model, task.seed, task.lesson)
    logits = {key: np.array([[1, 4, 1, 1, 0, -1], [6, 2, 1, 2, 1, 1]])}
    np.testing.assert_array_equal(e.Frozen.predict(None, task, {}, logits), [-1, 1])


def test_actual_first_program_is_replayed_with_the_same_distribution_and_frame():
    shape, age = e.ORIGINS[0]
    orders = [dict(owner=42, action=k) for k in ("A", "B")]
    member = dict(owner=42, orders=orders, slots=[0] * len(e.d.SLOTS), original=2, queries=0)
    table = [dict(origin=dict(shape=shape, t=age), source=f.ANCHORED, cells=[member])]
    names = (e.subset(e.EXTRA, "neural")[0], e.subset(e.EXTRA, "control")[0])
    scores = np.tile([[0.0], [1.0]], (1, 2))
    trials = list(op.emit(table, scores, methods=names))
    assert len(trials) == 2
    slots = dict.fromkeys(e.d.SLOTS, 0)
    for j, ((start, src, name), (digest, trace)) in enumerate(trials):
        order, details = f.sample_order(name, (orders, slots, 2, 0), scores[:, j], shape, age, 42)
        assert start == (shape, age) and src == f.ANCHORED
        assert digest == e.w.pc.signature({42: order})
        assert dict(details, profile=src) == trace["42"]
        if j:
            assert details["index"] == 1 and details["probability"] == 1
        else:
            assert details["probability"] < 1
    with pytest.raises(ValueError, match="controllers"):
        list(op.emit(table, scores, methods=[names[0], names[0]]))


def test_no_truth_or_reordered_program_in_stored_batches():
    shape, age = e.ORIGINS[0]
    member = dict(orders=[1, 2], slots=[0])
    table = [dict(origin=dict(shape=shape, t=age), source=f.ANCHORED, cells=[member])]
    rows = {k: np.ones((2, 1)) for k in ("x", "ledger", "preview", *e.d.ACTORS, *e.data.EXT)}
    rows.update(
        digest=np.array([e.w.pc.signature(k) for k in member["orders"]]),
        sizes=np.array([2]),
        slots=np.array([[0]]),
        state=np.ones((1, 1)),
        stream=np.array([83]),
    )
    assert len(list(e.panels(table, rows))) == 1
    for field in ("truth", "native"):
        with pytest.raises(ValueError, match="must be public"):
            list(e.panels(table, dict(rows, **{field: SimpleNamespace()})))
    with pytest.raises(ValueError, match="offers"):
        list(e.panels(table, dict(rows, digest=rows["digest"][::-1])))
