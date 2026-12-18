"""Work priority, request substitution and the conditional opportunity value of a worker."""

import gzip
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import work_order_report as report

c = report.d.c
d = report.d
p = d.p
q = report.q
OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def test_joint_ties_follow_the_same_role_order():
    a = np.array([1, 1, 0, 1], bool)
    b = np.array([1, 0, 1, 1], bool)
    left = np.array([1, 1, 0, 0], bool)
    right = np.array([1, 0, 1, 0], bool)
    values = []
    for order in itertools.permutations(range(len(a))):
        i = next(j for j in order if a[j])
        j = next(j for j in order if b[j])
        values.append([left[i] & right[j], i != j])
    out = report.joint_ties(a[None], b[None], left, right)
    np.testing.assert_allclose(np.array(out).flatten(), np.mean(values, 0))
    assert report.joint_ties(a[None], a[None], left, right)[1][0] == 0
    assert d.orders.alternatives(list("abcde")) == ([*"edcba"], ["a", "c"], ["b", "d"])
    assert d.orders.alternatives(["a"]) == (["a"], [], [])


def test_conditional_selection_and_irreducible_blind_gap():
    tied_truth = np.array([[5, 5, 1, 1, 1], [5, 1, 1, 1, 1], [1, 5, 1, 1, 1]], float)[:, :, None]
    tied_pred = np.array([[1, 1, 1, 1, 1], [5, 1, 1, 1, 1], [1, 5, 1, 1, 1]], float)[
        None, :, :, None
    ]
    harmless = report.menu(tied_truth, tied_pred)["contrasts"]["cancel"]
    assert harmless["stable"][0] and harmless["false"][0, 0] == 0 and harmless["flip"][0, 0] == 1
    answers = np.array([[3, 5, 1, 1, 4], [7, 1, 7, 4, 1]], float)[:, :, None]
    z = np.stack([answers, np.zeros_like(answers)])
    out = report.menu(answers, z)
    assert out["contrasts"]["substitution"]["switch"][0]
    assert out["contrasts"]["priority"]["stable"][0]
    part = out["contrasts"]["cancel"]
    assert part["bound"][0] == 2
    assert part["hit"][0, 0] == 1 and part["hit"][1, 0] == 0
    assert part["false"][1, 0] == 0
    assert part["loss"][0, 0] == 0 and part["loss"][1, 0] == 2
    np.testing.assert_allclose(out["regret"][0], 0)


@pytest.mark.skipif(not PROBE, reason="native work orders")
def test_public_eligibility_and_matched_native_replay(tmp_path):
    common, crew, path = (tmp_path / k for k in ("common", "crew", "work"))
    common.mkdir()
    collect = d.orders
    parts = []
    for seed in (73, 83):
        c.u.settle(common, PROBE, seed, n=2)
        c.collect(crew, PROBE, seed, c.u.TOWN, limit=2)
        if seed == 83:
            c.collect(
                path,
                PROBE,
                seed,
                c.u.TOWN,
                limit=2,
                proposer=collect.propose,
                validator=collect.verify,
            )
            cases = list(collect.records(path, c.u.TOWN))
        else:
            with gzip.open(c.filename(crew, seed, c.u.TOWN), "rt") as f:
                cases = list(map(json.loads, f))
        items = []
        for (row, raw), cell in zip(c.u.towns(common, seed, n=2), cases, strict=True):
            assert cell["shift"] > 0
            meta = (c.u.TOWN, raw["panel"], raw["t"], raw["owner"], seed)
            items.append((d.core.restricted(row, cell), cell, meta))
        if seed == 73:
            samples, spec, _ = p.net.specification([x[0] for x in items])
            simple = d.linear.Controls(samples, spec)
            actors = {}
            for arm in q.ARMS:
                torch.manual_seed(73)
                actors[arm + "_joint_73"] = p.actor(arm, "joint", spec)
        raw = d.encode(items, spec, actors, simple, seed == 83)
        assert not raw["links"][:, 1].any() and raw["links"][:, 0].any()
        raw.update(
            names=np.array(d.vocabulary(spec)),
            fields=np.array(d.d.FIELDS),
            conditions=np.array(d.orders.LISTS[: 2 if seed == 73 else 5]),
        )
        q.check(raw, seed == 83)
        parts.append(raw)
    train, held = parts
    assert set(report.control.controls(train, held)) == {
        "zero",
        "role",
        "trees_averaged",
        "trees_local",
        "ridge_averaged",
        "ridge_local",
        "workload",
    }
    order = list(q.batches(torch.tensor(train["sizes"]), 1))
    for k in actors:
        a, b = (q.inputs(raw, k) for raw in parts)
        for mode in q.VARIANTS:
            y, h = q.fit(a, b, 73, mode, order)
            assert np.isfinite(h).all() and y.shape == held["truth"].shape and np.isfinite(y).all()
            if mode == "state":
                np.testing.assert_allclose(y[:, 0], y[:, 1], rtol=1e-6, atol=1e-6)
            for block in np.split(y, held["sizes"].cumsum()[:-1]):
                np.testing.assert_allclose(block.mean(0), 0, atol=1e-6)


def test_published_work_order_predictions():
    data = report.r.arrays(OUT / "work-orders.npz")
    doc = json.loads((OUT / "work-orders.json").read_text())
    prior = report.r.arrays(OUT / "crew.npz")
    assert doc["reference"] == d.core.checksum(OUT / "crew.npz")
    assert len(doc["training"]) == 24
    for k, v in report.summary(data, prior).items():
        assert doc[k] == v
    with pytest.raises(ValueError):
        report.validate(dict(data, absent=data["work"] + 1), prior)
