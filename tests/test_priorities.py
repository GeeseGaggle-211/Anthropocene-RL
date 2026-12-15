"""The priority is public, and the actor cannot choose a realized transfer."""

import copy
import os

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import goal_data as d
from anthropocene_rl.three_graph import goal_play as play
from anthropocene_rl.three_graph import goal_probe as policy

p = d.p
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def test_composite_codes_and_keyed_priority_cycle():
    assert len(d.QUERIES) == 10 and len(d.TASKS) == 8
    assert torch.equal(torch.stack([d.goal(k) for k in d.TASKS]), torch.eye(8))
    for k in d.EXTRA:
        vector = d.goal(k)
        assert torch.isclose(vector.sum(), torch.tensor(1.0))
        assert [g for g, x in zip(d.TASKS, vector, strict=True) if x] == list(d.EXTRA[k])
    target = d.Label(3, tuple(d.TASKS), None, None)
    assert {target.target(i)[1] for i in range(8)} == set(d.TASKS)
    with pytest.raises(ValueError):
        d.goal("private_income")
    assert len(play.METHODS) == 206


def test_request_path_does_not_observe_the_plan_and_separate_cuts_the_cost_gradient():
    from types import SimpleNamespace

    g = SimpleNamespace(size=2, action_owner=torch.tensor([0, 0, 1, 1]))
    b = SimpleNamespace(owner=torch.tensor([0, 0, 1]))
    x = policy.Input(
        torch.randn(2, 64), torch.randn(4, 3), torch.randn(4, p.a.WIDTH), torch.randn(3, 64)
    )
    ask = torch.stack([d.goal("residents"), d.goal("lake")])
    for variant in policy.VARIANTS:
        adapter = policy.Adapter(variant, 3, {})
        assert torch.equal(adapter.logits(x, g, ask), x.original)
        with torch.no_grad():
            adapter.shift.weight.fill_(0.01)
        logits = adapter.logits(x, g, ask)
        assert torch.equal(logits, adapter.logits(x, g, ask.flip(0))) == (variant == "blind")
        x.order.mul_(-1)
        assert torch.equal(logits, adapter.logits(x, g, ask))
        absolute, cost = adapter.heads(x, b)
        cost.square().sum().backward(retain_graph=True)
        assert all(t.grad is None for t in adapter.state.parameters()) == (variant == "separate")
        assert all(t.grad is not None for t in adapter.contrast.parameters())
        absolute.sum().backward()
        assert all(t.grad is not None for t in adapter.state.parameters())
        with pytest.raises(ValueError, match="public task"):
            adapter.logits(x, g, 2 * ask)


@pytest.mark.skipif(not PROBE, reason="paired opening replay")
def test_prices_and_sources_share_the_same_first_results(tmp_path):
    (tmp_path / "common").mkdir()
    here = tmp_path / "priorities"
    here.mkdir()
    rows = []
    for tag, food in (("common", False), ("priorities", True)):
        path = tmp_path / tag
        d.mix.u.settle(path, PROBE, 73, n=2, food=food)
        rows.append(list(d.mix.u.towns(path, 73, n=2)))
    training = []
    targets = {}
    for (earlier, base), (row, raw) in zip(*rows, strict=True):
        assert row.view == earlier.view and {k: v for k, v in raw.items() if k != "sources"} == base
        y, ledger = d.outcomes(row.view, raw)
        assert y.shape == (len(row.y) + 1, 8) and ledger.shape == (len(y), 2, 9)
        n = d.p.ld.FIELDS.index("first_people")
        np.testing.assert_allclose(y[1:, 0], row.y[:, n].numpy(), rtol=1e-6)
        label = d.teacher(row, raw, 73, d.mix.u.TOWN)
        assert len(label.targets) == 8
        assert label.profiles.tolist() == [q.profile for q in label.targets]
        light = d.teacher(row, raw, 73, d.mix.u.TOWN, replay=False)
        assert torch.equal(label.profiles, light.profiles) and not light.targets
        training.append(row)
        targets[id(row.view)] = label
        altered = copy.deepcopy(raw)
        altered["sources"][1][0]["terrestrial"] += 100
        with pytest.raises(ValueError, match="does not reconcile"):
            d.outcomes(row.view, altered)
        with pytest.raises(ValueError, match="fitting only"):
            d.teacher(row, raw, 83, d.mix.u.TOWN)
    root = tmp_path / "common" / "pooled"
    root.mkdir()
    prepared = d.prepare(training, targets)
    batches, spec, _ = prepared
    for arm in play.ARMS:
        actor = p.actor(arm, "joint", spec)
        tag = f"{arm}_joint_73"
        torch.save(dict(tag=tag, spec=spec, weights=actor.state_dict()), root / f"{tag}.pt")
    policy.train(here, 73, prepared, epochs=1)
    policies = {}
    for arm in play.ARMS:
        prior = policy.controller(here, arm, 73)
        adapters = {}
        for v in policy.VARIANTS:
            actor, _, adapter, record = policy.restore(here, f"{arm}_{v}_73", prior)
            assert not actor.training and len(record["history"]) == 1
            assert not any(q.requires_grad for q in actor.parameters())
            adapters[v] = adapter
        for init in play.STARTS:
            policies[arm, init] = (actor, adapters)
    public = [{k: raw[k] for k in ("t", "owner", "view")}]
    baselines = play.controls(batches * 4, spec)
    (result,) = play.orders(public, d.mix.u.TOWN, spec, baselines, policies)
    assert set(result["traces"]) == set(play.METHODS)
    assert 0 < len(result["requests"]) < len(play.METHODS)
    with pytest.raises(ValueError, match="public queries"):
        play.orders([raw], d.mix.u.TOWN, spec, baselines, policies)
