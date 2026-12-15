"""A staffing link may depend on observations, never on transfer labels at action time."""

import copy
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import crew_collect as c
from anthropocene_rl.three_graph import crew_play as play
from anthropocene_rl.three_graph import crew_probe as q
from anthropocene_rl.three_graph import crew_report as report
from anthropocene_rl.three_graph import crew_score as score

p = q.p
d = q.d
OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def test_reserve_complete_plan():
    plan = dict(
        Intent=dict(
            Assignments=[
                dict(Role=k, Population=10) for k in ("Fisher", "Farmer", "Gatherer", "Stonecutter")
            ],
            Labor=dict(ExpansionFarmers=0.5, MaterialGatherers=1.7),
        ),
        Grounds=[{"request": 6}],
        Idle=6,
        Extraction=[dict(Role="Gatherer"), dict(Role="Stonecutter")],
        Work=[{"key": 1}],
    )
    assert c.availability(plan) == dict(Fisher=9, Farmer=9, Gatherer=2, Stonecutter=0)
    body = dict(plans=[plan])
    with pytest.raises(ValueError, match="crew size"):
        c.intervention(body, 0, "Fisher", "Farmer", 10, False)
    result = c.intervention(body, 0, "Gatherer", "Fisher", 2, True)
    assert plan["Work"] and not result["plans"][0]["Work"]
    assert c.availability(result["plans"][0]) == dict(
        Fisher=11, Farmer=9, Gatherer=0, Stonecutter=0
    )


@pytest.mark.skipif(not PROBE, reason="native game")
def test_matched_native_transfer_and_forecast_gradient(tmp_path):
    path = tmp_path / "crew"
    common = tmp_path / "common"
    common.mkdir()
    c.u.settle(common, PROBE, 73, n=2)
    c.collect(path, PROBE, 73, c.u.TOWN, limit=2)
    examples = list(d.cells(path, 73, c.u.TOWN, c.u.towns(common, 73, n=2)))
    rows, teachers, effects = [], {}, {}
    for row, raw, cell, effect in examples:
        assert cell["shift"] > 0 and effect is not None
        torch.testing.assert_close(
            effect.effect.mean(0), torch.zeros(len(d.FIELDS)), atol=1e-6, rtol=0
        )
        modified = copy.deepcopy(cell)
        modified["requests"][0]["plans"][0]["Idle"] += 1
        with pytest.raises(ValueError, match="intervention"):
            d.check(row, raw, modified, 73, c.u.TOWN)
        altered = dict(raw, labels=[])
        menu = c.propose(row.view, raw, altered, 73, c.u.TOWN)
        assert all(cell[k] == v for k, v in menu.items())
        teachers[id(row.view)] = p.teacher(row.view, 73, c.u.TOWN, dict(raw, owner=0))
        effects[id(row.view)] = effect
        rows.append(row)
    setup = d.prepare(rows, teachers, effects)
    [(b, y, offset, labels, layout, truth)], spec, _ = setup
    assert truth.weight.sum().item() == pytest.approx(1)
    assert len(set(layout.camp.tolist())) == 2
    assert layout.keys[layout.reference[-1]][2] == "Gatherer"
    other_views = [
        replace(v, candidates=tuple(a for a in v.candidates if a.family != "assign"))
        for v in b.graph.views
    ]
    unstaffed = replace(b, graph=p.c.lc.pack(other_views, b.graph.registry))
    empty = d.locate(unstaffed.graph)
    assert not empty.keys and empty.size == 0
    staff = score.features(setup[0], spec, score.fit_roles(setup[0]))
    estimates = score.regression(staff, staff)
    assert set(estimates) == {"zero", "trees", "role", "ridge", "ridge_local"}
    for prediction in estimates.values():
        assert torch.isfinite(prediction).all() and prediction.shape == truth.value.shape
    shuffled = copy.deepcopy(examples[0][1])
    for k in ("Candidates", "Entities", "Edges"):
        shuffled["view"][k].reverse()
    other = p.ld.decode(shuffled)
    [(b2, _)] = p.ld.batches([other], p.d.Registry(spec["names"]), spec["columns"], spec["acts"])
    l2 = d.locate(b2.graph)
    for arm in p.a.base.ARMS:
        torch.manual_seed(73)
        base = p.actor(arm, "joint", spec)
        old = base.logits(b, base.observe(b), offset).detach()
        for mode in q.VARIANTS:
            torch.manual_seed(73)
            actor = q.Actor(arm, mode, spec)
            obs = actor.observe(b)
            first = actor.logits(b, obs, offset)
            assert torch.equal(old, first.detach())
            forecast = actor.effects(b, obs, layout)
            z = actor.effects(unstaffed, actor.observe(unstaffed), empty)
            assert z.shape == (0, len(d.FIELDS))
            alone = actor.effects(b2, actor.observe(b2), l2)
            root = list(b.graph.views).index(rows[0].view)
            ids = [layout.keys.index((root, home, k)) for _, home, k in l2.keys]
            torch.testing.assert_close(forecast[ids], alone, atol=3e-5, rtol=3e-5)
            assert torch.allclose(layout.average(forecast), torch.zeros_like(forecast), atol=1e-6)
            synthetic = torch.randn_like(forecast, requires_grad=True)
            with torch.no_grad():
                actor.correction.weight.fill_(0.03)
            change = actor.shift_staff(old, layout, synthetic) - old
            if mode == "separate":
                assert not torch.any(change)
            else:
                mask = torch.ones_like(old, dtype=torch.bool)
                mask[layout.action, 1] = False
                assert torch.any(change) and not torch.any(change[mask])
                assert not torch.any(change[layout.action[layout.reference]])
                change.square().sum().backward()
                assert synthetic.grad is None and actor.correction.weight.grad.abs().sum() > 0
            actor.zero_grad(set_to_none=True)
            losses = actor.losses(b, y, offset, labels, layout, truth)
            sum(losses).backward()
            assert all(z.isfinite() for z in losses)
            assert all(w.grad is None or w.grad.isfinite().all() for w in actor.parameters())
    q.train(path, 73, setup, repeats=1, arms=("flat",), variants=("linked",))
    live, _ = q.load(path, "flat_linked_73")
    muted, _ = q.load(path, "flat_muted_73")
    assert live.active and not muted.active
    assert all(torch.equal(v, muted.state_dict()[k]) for k, v in live.state_dict().items())
    with torch.no_grad():
        cases = list(d.mix.play.draw(b, "flat_joint_73", live, [b"a", b"b"]))
        replay = list(play.draw(b, live, [b"a", b"b"]))
        for (a, t), (z, u) in zip(cases, replay, strict=True):
            assert a == z and t["logp"] == u["logp"] and t["draws"] == u["draws"]
        assert len(cases) == 2 and all(row[1]["draws"] for row in cases)


def test_controlled_work_changes_the_winner_and_ties_are_fair():
    lower = np.array([[[0.1], [0.3]], [[0.9], [0.1]]])
    oracle, cost, _ = score.decision(lower, np.stack([lower, np.zeros_like(lower)]), ["deaths"])
    np.testing.assert_allclose(oracle[0], 0.1)
    np.testing.assert_allclose(cost[:, 3, 0], [1, 0.5])
    np.testing.assert_allclose(cost[:, 0, 0], [0, 0.25])
    y = np.array([[[10, 2], [1, 4]], [[6, 1], [3, 1]]], float)
    prediction = np.stack([y, np.zeros_like(y), np.repeat(y.mean(1, keepdims=True), 2, 1)])
    oracle, cost, errors = score.decision(y, prediction)
    np.testing.assert_allclose(oracle[2], [1, 0])
    np.testing.assert_array_equal(oracle[4], [1, 0])
    np.testing.assert_allclose(cost[0, 0], 0)
    np.testing.assert_allclose(cost[1, 0], oracle[1])
    np.testing.assert_allclose(cost[2, 0], oracle[2])
    np.testing.assert_allclose(errors[2], 0)
    np.testing.assert_allclose(score.decision(y[::-1], prediction[:, ::-1])[1], cost)
    fake = dict(
        traces={"a": dict(index=0, workers=2, shift=0.4), "b": dict(index=1, workers=2, shift=0)},
        requests=[
            dict(
                orders=[],
                plans=[
                    dict(
                        Camp=2,
                        Intent=dict(
                            Assignments=[
                                dict(Role="Fisher", Population=j),
                                dict(Role="Farmer", Population=8 - j),
                            ]
                        ),
                    )
                ],
            )
            for j in (0, 5)
        ],
        labels=[0, 1],
    )
    pair = report.pair(fake, "a", "b")
    assert pair[:7] == [2, 0.4, True, True, 5, True, True] and not any(pair[7:])
    fake["requests"][1]["plans"][0]["Intent"]["Labor"] = {"ExpansionFarmers": 2}
    fields = dict(zip(report.AUDIT, report.pair(fake, "a", "b"), strict=True))
    assert fields["additional_order"] and fields["expansion"] and not fields["other"]
    fake["requests"][1]["plans"][0]["Intent"]["Labor"]["TradeValues"] = [2]
    assert report.pair(fake, "a", "b")[report.AUDIT.index("other")]
    fake["traces"]["b"]["workers"] = 0
    with pytest.raises(ValueError):
        report.pair(fake, "a", "b")


def test_published_job_interventions():
    raw = score.r.arrays(OUT / "crew.npz")
    doc = json.loads((OUT / "crew.json").read_text())
    assert len(raw["sizes"]) == 384 and len(raw["opening"]) == 23 and len(raw["published"]) == 17
    assert len(doc["fit"]["training"]) == 18 and doc["fit"]["jobs"] > doc["fit"]["train"]
    for k, v in score.summary(raw).items():
        assert doc[k] == json.loads(json.dumps(v))
    with pytest.raises(ValueError):
        score.validation(dict(raw, sizes=raw["sizes"] + 1))
    selected = score.r.arrays(OUT / "crew-direct.npz")
    report_doc = json.loads((OUT / "crew-direct.json").read_text())
    old = score.r.arrays(OUT / "union.npz")
    assert (
        len(selected["methods"]) == 24 and report.join(selected, old, raw) == report_doc["groups"]
    )
    for k, v in report_doc["source"].items():
        assert v == score.checksum(OUT / f"{k}.npz")
    with pytest.raises(ValueError):
        report.join(dict(selected, indices=selected["indices"] + 1), old, raw)
