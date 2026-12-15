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


def test_graded_repeat_probability_and_catalog_ties():
    from anthropocene_rl.three_graph import goal_report as report

    y = np.array([[2.0, 3.0], [2.0, 7.0], [1.0, 4.0], [0.0, 5.0], [0.0, 5.0]])
    z = np.array([[3.0, 8.0], [2.0, 7.0], [3.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    sizes = np.array([3, 2])
    m = report.menus(y, z, sizes)
    np.testing.assert_allclose(m["uniform"], [[1 / 3, 7 / 3], [0, 0]])
    np.testing.assert_allclose(m["regret"], [[0.5, 4], [0, 0]])
    m2 = report.menus(y, z + 4, sizes)
    np.testing.assert_allclose(m["centered_mae"], m2["centered_mae"])
    np.testing.assert_allclose(report.menus(y, y, sizes)["regret"], 0)
    different = report.menus(y[::-1], z[::-1], sizes[::-1])
    for metric in m:
        np.testing.assert_allclose(m[metric], different[metric][::-1])
    with pytest.raises(ValueError, match="invalid menu"):
        report.menus(y, z, np.array([3, 1]))


def test_request_contrast_and_lottery_without_pairing_different_starts():
    from anthropocene_rl.three_graph import goal_report as report

    cols = len(report.J)
    x = np.zeros((2, 2, cols))
    x[0, :, report.J["fishing"]] = [2, 6]
    x[1, :, report.J["products"]] = [1, 1]
    baseline = np.zeros_like(x)
    baseline[:, :, report.J["products"]] = 2
    code = report.CODES[-1]
    result = report.compare(x, baseline, code, np.array([False, True]))
    assert result["individual"] == [1, -0.5] and result["gain"] == 0.25
    assert result["where_variable"] == 0.75
    assert result["positive"] == 1 and result["negative"] == 2
    assert report.compare(x, x, code, np.zeros(2, bool))["where_variable"] is None
    assert len(report.g.DIRECT) == 226 and len(set(report.g.RANKERS)) == 41
    assert set(report.FRESH) <= {
        k
        for k, _ in report.g.redraw.menus(
            dict(counts=np.array([1]), indices=np.zeros((20, 1, 4), dtype=int))
        )
    }


def test_published_economic_priorities():
    import json

    from anthropocene_rl.three_graph import goal_report as report

    out = report.g.OUTPUT
    files = ("priorities-menu", "priorities-fresh", "priorities-direct", "union", "redraw")
    tables = report.tables(*(report.r.arrays(out / (k + ".npz")) for k in files))
    saved = json.loads((out / "priorities.json").read_text())
    refs = saved.pop("sha256")
    assert refs == {k + ".npz": report.g.lr.checksum(out / (k + ".npz")) for k in files}
    assert saved.pop("inputs")
    assert saved == json.loads(json.dumps(tables, allow_nan=False))
    audit = saved["mixed_support"]
    j = saved["tasks"].index("fishing")
    assert (audit["all"]["draws"], audit["all"]["repeated"]) == (768, 311)
    assert audit["all"]["same_top"]["graph"][j] == 755
    assert audit["towns"]["same_top"]["graph"][j] == 288
    for k in ("all", "maps", "towns"):
        raw = saved["fresh"]["diverse"]["groups"][k]["regret"]
        np.testing.assert_allclose(
            raw["graph_conditional_cost"][j],
            audit[k]["distinct"]["graph_conditional_cost"][j],
            atol=1e-7,
        )


def test_population_weights_keep_a_large_opening_and_close_tie_distinct():
    from anthropocene_rl.three_graph import goal_report as report

    base = np.ones((3, 2))
    z = np.array([[0.0, 2.0], [1.0, 1 + 1e-9], [4.0, 0.0]])
    w = np.array([1, 1, 18])
    results = report.sensitivity(z, base, w)
    np.testing.assert_allclose(results["weighted"], [3.65, 0.15])
    assert results["better"] == [1, 1] and results["worse"] == [1, 1]
    assert results["largest"] == [4, 2]
    with pytest.raises(ValueError):
        report.sensitivity(z, base, w[:-1])
