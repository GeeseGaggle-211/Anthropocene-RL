"""Test the direct actor and independently rerank all held requests."""

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.decision_interface import (
    Candidate,
    Draw,
    Entity,
    EntityKind,
    Field,
    Observation,
)
from anthropocene_rl.three_graph import landscape_collect as collect
from anthropocene_rl.three_graph import landscape_data as data
from anthropocene_rl.three_graph import opportunity_report as common
from anthropocene_rl.three_graph import proposal_collect as pc
from anthropocene_rl.three_graph import proposal_probe as actor
from anthropocene_rl.three_graph import proposal_report as report

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_manual_incidental_hunt_has_one_active_draw_and_an_exact_score():
    who = "party:6"
    nodes = {who: Entity(EntityKind.PARTY, "party", "owned", (Field("population", "people", 6.0),))}
    actions = (Candidate(who, "NoOp", who, (), ()),)
    v = Observation(3, 30.0, 10.0, 1.0, 20.0, (20.0, 10.0), nodes, (), actions)
    g = actor.pack([v], actor.Registry.fit([v]))
    raw = torch.zeros(1, actor.WIDTH, requires_grad=True)
    label = actor.Target(
        0, (), (Draw("party:6/incidental", ("Abstain", "Opportunistic"), (1.0,), 0.0),)
    )
    body, logp, n = actor.sample(v, g, 0, raw, b"", label)
    assert n == 1 and body["hunts"] == {6: "Opportunistic"}
    assert float(logp.detach()) == pytest.approx(-np.log(2))
    logp.backward()
    assert raw.grad[0, 1] == 0.5 and int(raw.grad.count_nonzero()) == 1
    with pytest.raises(ValueError, match="missing draw"):
        actor.sample(v, g, 0, raw, b"", actor.Target(0, (), ()))


def test_union_deduplicates_and_rejects_inconsistent_replay():
    one = dict(orders=[], plans=[], hunts={4: "Abstain"})
    old = dict(requests=[one], labels=[1], view={"q": True}, t=1, owner=3)
    new = dict(
        view_hash=pc.signature(old["view"]),
        t=1,
        owner=3,
        traces={a: [0, 0.0, 0] for a in report.ACTORS},
        requests=[json.loads(json.dumps(one))],
        labels=[1],
        execution=[{"ok": 1}],
        novel=0,
    )
    merged, idx, events, _ = report.merge(old, new)
    assert len(merged["requests"]) == 1 and idx == [0] and events["ok"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        report.merge(old, dict(new, labels=[2]))
    with pytest.raises(ValueError, match="opening"):
        report.merge(old, dict(new, owner=5))


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native lab")
def test_regenerate_and_score_direct_teachers_without_looking_at_labels(tmp_path):
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    path = tmp_path / "probe.gz"
    collect.collect(probe, path, 73, "Pangaea", [0, 7], 1)
    with gzip.open(path, "rt") as f:
        raw = [json.loads(line) for line in f]
    rows = [data.decode(x) for x in raw]
    labels = {
        id(r.view): actor.teacher(r.view, 73, x, int(r.y[:, 0].argmax()))
        for x, r in zip(raw, rows, strict=True)
    }
    (batch,), spec, _ = actor.net.specification(rows)
    b, y = batch
    offsets = torch.cat([actor.prior(v) for v in b.graph.views])
    for arm in actor.base.ARMS:
        model = actor.Actor(arm, "joint", spec)
        trace = [labels[id(v)] for v in b.graph.views]
        a, m, loss = model.losses(b, y, offsets, trace)
        assert torch.isfinite(torch.stack((a, m, loss))).all()
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        sample = model.logits(b, model.observe(b), offsets).detach()
        with torch.no_grad():
            rev = model.logits(b, model.observe(b), offsets)
        torch.testing.assert_close(sample, rev)
        for i, v in enumerate(b.graph.views):
            body, logp, count = actor.sample(v, b.graph, i, sample, b"held", trace[i])
            item = next(u for u in rows if u.view is v)
            target = raw[next(j for j, u in enumerate(rows) if u is item)]["requests"][
                int(item.y[:, 0].argmax())
            ]
            assert pc.signature(body) == pc.signature(target) and torch.isfinite(logp) and count > 0


def test_score_frozen_actor_and_menus_again():
    raw = common.arrays(OUT / "proposals.npz")
    original = common.arrays(OUT / "world.npz")
    result = json.loads((OUT / "proposals.json").read_text())
    n, y, p = report.extract(raw, 1)
    np.testing.assert_array_equal(n, original["sizes"])
    np.testing.assert_array_equal(y, original["truth"])
    np.testing.assert_allclose(p, original["primary"], rtol=1e-5, atol=1e-5)
    assert report.single(raw) == result["direct"]
    for j, k in enumerate(("original", "fresh", "union"), 1):
        assert report.rank(raw, j) == result[k]
    assert tuple(raw["actors"]) == report.ACTORS
    assert np.isfinite(raw["samples"]).all() and np.all(raw["samples"][:, :, 2] >= 0)
    assert np.all(raw["shift"] >= 0) and np.all(raw["shift"] <= 1)
    assert result["union"]["ceiling"] >= max(result[k]["ceiling"] for k in ("original", "fresh"))
