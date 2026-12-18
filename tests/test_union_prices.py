"""Eligibility, price interpretation, and public mixed-training replay."""

import copy
import gzip
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import inventory_probe as p
from anthropocene_rl.three_graph import inventory_report as inv
from anthropocene_rl.three_graph import participation_probe as part
from anthropocene_rl.three_graph import participation_report as audit
from anthropocene_rl.three_graph import price_collect as price
from anthropocene_rl.three_graph import union_collect as u
from anthropocene_rl.three_graph import union_probe as mix
from anthropocene_rl.three_graph import union_report as report

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")
NATIVE = pytest.mark.skipif(not PROBE, reason="native direct-control engine")


def test_budget_is_chosen_before_labels():
    samples = [(i, dict(t=i // 4, owner=i, labels=[i * 3])) for i in range(12)]
    selected = mix.half(samples, 73, "Continents")
    for _, q in samples:
        q.pop("labels")
    assert selected == mix.half(samples, 73, "Continents")
    assert [sum(x["t"] == t for _, x in selected) for t in range(3)] == [2] * 3
    assert len(mix.half(samples, 73, u.TOWN)) == 6
    with pytest.raises(ValueError, match="unbalanced"):
        mix.half(samples[:7], 73, "Continents")


def test_cost_and_price_under_ties_and_overlapping_interventions():
    y = np.array(
        [[[2.0, 3.0, 2.0, 3.0], [6.0, 1.0, 2.0, 7.0]], [[4.0, 4.0, 4.0, 4.0], [0.0, 0.0, 0.0, 0.0]]]
    )
    uniform = inv.choices(y, np.zeros_like(y))
    np.testing.assert_array_equal(uniform["within"], [[1, 1], [0, 0]])
    np.testing.assert_array_equal(uniform["whole"], [5, 0])
    np.testing.assert_array_equal(uniform["literal"], [4, 0])
    np.testing.assert_array_equal(uniform["tied_within"], [[0.5, 3], [0, 0]])
    np.testing.assert_array_equal(uniform["tied_whole"], [3.75, 2])
    np.testing.assert_array_equal(uniform["tied_literal"], [2, 2])
    np.testing.assert_array_equal(inv.choices(y, y)["extra"], [1, 0])
    z = torch.arange(24.0).reshape(8, 3)
    centered = p.same_program(z)
    assert torch.equal(centered[:4], centered[4:])
    assert not torch.any(centered.reshape(2, 4, 3).sum(1))
    terms = dict(Good="Food", V=8.0, N=3.0, K=1.0, Floor=2.0, Exponential=True)
    body = {"plans": [{"Camp": 5, "Intent": {"Labor": {"TradeValues": [terms]}}}]}
    for x in (0, 5, 600):
        stock = {"settlement:5": {"Food": x}}
        for m in price.MODES:
            alternative = price.change(body, stock, m)
            schedule = next(price.policies(alternative))[1]
            assert schedule["N"] == (3 + x if m in ("wider", "both") else 3)
            assert schedule["Floor"] == 2
            assert schedule["V"] <= 8 * math.exp(price.CAP)
            if m == "both" or (m == "marginal" and x / 3 <= price.CAP):
                assert schedule["V"] * math.exp(-x / schedule["N"]) == pytest.approx(8.0)
            else:
                assert schedule["V"] == 8 * (math.exp(price.CAP) if m == "marginal" else 1)
    assert terms["V"] == 8 and terms["N"] == 3


def test_rank_versus_fresh_with_deduplication():
    names = mix.METHODS
    assert len(names) == len(set(names)) == 68
    n = len(report.J)
    y = np.zeros((5, n))
    y[:, report.J["first_people"]] = [1, 2, 1, 2, 2]
    y[:, report.J["first_food"]] = [9, 4, 7, 1, 3]
    ids = np.array([[i % 2, i % 3] for i in range(len(names))])
    raw = dict(
        panel=np.array([u.TOWN, "Continents"]),
        regime=np.array(["mix", "Continents"]),
        species=np.array(["a+b", ""]),
        time=np.array([0, 0]),
        owner=np.array([2, 0]),
        counts=np.array([2, 3]),
        sizes=np.array([2, 3]),
        methods=np.array(names),
        fields=np.array(mix.p.ld.FIELDS),
        primary=np.array(report.PRIMARY),
        side=np.array(report.old.SIDE),
        indices=ids,
        outputs=y,
        truth=y,
        behavior=np.zeros((5, len(report.old.SIDE))),
        native=y[:2],
        population=np.array([50, 100]),
        traces=np.zeros((2, len(names), 2)),
        forecast=y[None, :, report.TOP],
        scorers=np.array(["perfect"]),
    )
    result = report.tables(raw)
    assert result[u.TOWN]["teacher"]["first_people"] == 2.0
    assert result["maps"]["teacher"]["first_food"] == 3.0
    assert result["all"]["ranked"]["perfect"]["regret_first_food"] == 0.0
    assert result["mixed_herds"]["count"] == 1
    with pytest.raises(ValueError, match="bad selected"):
        report.tables(dict(raw, indices=ids + 1))


@NATIVE
def test_paired_slot_and_repeated_settlement(tmp_path):
    packed = subprocess.check_output(["dotnet", PROBE, "--participation", "rolling", "1"])
    with gzip.open(tmp_path / "rolling.jsonl.gz", "wb") as f:
        f.write(packed)
    a = part.history(tmp_path, n=1)
    assert a.shape == (part.live.PERIODS, 1, 2, 2, len(part.MARKET))
    np.testing.assert_array_equal(a[:2, :, 0], a[:2, :, 1])
    assert np.all(a[..., 0, audit.V["received"]] == 0)


@NATIVE
def test_common_opening_prices_and_conditional_actor(tmp_path):
    for name in ("union", "common", "units"):
        (tmp_path / name).mkdir()
    seed = 73
    for name, zero in (("union", True), ("common", False)):
        u.settle(tmp_path / name, PROBE, seed, n=1, zero=zero)
    _, a = next(u.towns(tmp_path / "union", seed, n=1, zero=True))
    q, b = next(u.towns(tmp_path / "common", seed, n=1))
    values, receipts = part.town_pair(a, b)
    assert len(values) == len(q.y) + 1
    np.testing.assert_array_equal(receipts[:, 0, len(part.TALLY)], 0)
    with pytest.raises(ValueError, match="same town"):
        part.town_pair(a, dict(b, requests=b["requests"][1:]))
    label = mix.p.teacher(q.view, seed, u.TOWN, dict(b, owner=0))
    assert label.profile in range(len(u.c.PROFILES))
    train, spec, _ = mix.p.batches_for([q], {id(q.view): label})
    for arm in p.net.base.ARMS:
        x = mix.p.actor(arm, "joint", spec)
        result = [dict(lookup={}, requests=[], traces={})]
        tag = arm + "_joint_73"
        with torch.no_grad():
            mix.publish([b], result, u.TOWN, "towns", spec, {tag: x})
        assert result[0]["traces"]["towns_" + tag]["index"] == 0
    assert len(train) == 1
    path = tmp_path / "units"
    price.emit(path, PROBE, seed, n=1)
    with gzip.open(price.file(path, seed, False), "rt") as f:
        item = json.loads(next(f))
    corrupted = copy.deepcopy(item)
    corrupted["settled"]["labels"][0]["firstPeople"] += 1
    with pytest.raises(ValueError, match="replay"):
        p.decode(b, corrupted)
    example = next(p.read(path, seed, n=1))
    raw = inv.cases([example], False)
    assert inv.opening(raw)["totals"]["programs"] == len(u.c.PROFILES)
    batches, spec, _ = p.setup([example.row])
    batch, y = batches[0]
    assert len(y) == len(b["requests"]) * 4
    refined = dict(
        raw,
        methods=np.array(["oracle"]),
        predictions=raw["truth"][None, :, :, :, [inv.Y[k] for k in inv.TARGETS]],
    )
    assert inv.tables(refined)["charges"]["0.75"]["overall"]["methods"]["oracle"]["whole"] == 0
    for arm in p.net.base.ARMS:
        for mode in p.REGIMES:
            model = p.Forecast(arm, mode, spec)
            sum(model.objective(batch, y)).backward()
            assert all(x.grad is None or x.grad.isfinite().all() for x in model.parameters())
            shared, extra = model.predict(batch)
            assert shared.shape == extra.shape == y.shape
            unchanged, other = model.predict(p.strip(batch, spec["price"]))
            assert torch.equal(shared, unchanged)
            assert torch.equal(extra, other) == (mode == "plain")
    # The supplied good attaches only to the scoring record.
    assert all(not k.startswith("supplier") for k in spec["columns"])


def test_published_union():
    raw = audit.r.arrays(OUT / "union.npz")
    doc = json.loads((OUT / "union.json").read_text())
    assert report.tables(raw) == doc["tables"]
    assert doc["tables"]["all"]["count"] == 384
    assert len(raw["scorers"]) == 68
    assert [doc["training"][k]["openings"] for k in mix.CURRICULA] == [320, 320, 320, 640]


def test_published_participation():
    x = audit.r.arrays(OUT / "participation.npz")
    published = json.loads((OUT / "participation.json").read_text())
    for k, v in audit.report(x, audit.r.arrays(OUT / "rolling.npz")).items():
        assert v == published[k]
    with gzip.open(OUT / "participation.json.gz", "rt") as f:
        assert audit.native(list(map(json.loads, f))) == published["wego"]


@pytest.mark.parametrize("fresh", [False, True])
def test_published_price_tables(fresh):
    name = "inventory-fresh" if fresh else "inventory"
    raw = audit.r.arrays(OUT / (name + ".npz"))
    published = json.loads((OUT / (name + ".json")).read_text())
    for k, v in inv.tables(raw).items():
        assert v == published[k]
    assert len(raw["truth"]) == 144
    if not fresh:
        assert len(raw["methods"]) == 34 and len(published["training"]) == 12
    assert len(raw["drafts"]) == (68 if fresh else 12)
