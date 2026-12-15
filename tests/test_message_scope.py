"""Graph message destinations and the matched actor budgets."""

import gzip
import json
import os

import pytest
import torch

from anthropocene_rl.three_graph import crew_data as crew
from anthropocene_rl.three_graph import crew_play as play
from anthropocene_rl.three_graph import message_scope as scope

p = scope.p
mix = scope.mix
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def test_delivery_partitions_owners_domains_and_kinds():
    o = torch.tensor([0, 1, 0, 0, 1, 1])
    d = torch.tensor([0, 0, 0, 1, 0, 0])
    k = torch.tensor([2, 1, 3, 3, 1, 2])
    values = torch.tensor([[0.0], [5.0], [10.0], [4.0], [7.0], [9.0]], requires_grad=True)
    for mode, expected in (("kind", [0, 6, 10, 4, 6, 9]), ("domain", [5, 7, 5, 4, 7, 7])):
        hook = scope.delivery(o, d, k, mode)
        out = hook(None, (values,))[0]
        torch.testing.assert_close(out.flatten(), torch.tensor(expected).float())
        (grad,) = torch.autograd.grad(out[0], values)
        assert not grad[o == 1].any() and not grad[d == 1].any()


@pytest.mark.skipif(not PROBE, reason="native actions")
def test_same_inputs_and_logit_paths(tmp_path):
    common = tmp_path / "common"
    common.mkdir()
    mix.u.settle(common, PROBE, 73, n=2)
    rows = []
    by_view = {}
    for row, raw in mix.u.towns(common, 73, n=2):
        rows.append(row)
        by_view[id(row.view)] = p.teacher(row.view, 73, mix.u.TOWN, dict(raw, owner=0))
    prepared = p.batches_for(rows, by_view)
    [(b, y, offset, targets)], spec, _ = prepared
    for arm in scope.GRAPH:
        torch.manual_seed(73)
        prior = p.actor(arm, "joint", spec)
        scores = prior.logits(b, prior.observe(b), offset[1])
        for variant in scope.SCOPES:
            torch.manual_seed(73)
            actor = scope.create(arm, variant, spec)
            assert scope.counts(actor) == scope.counts(prior)
            for k, z in prior.state_dict().items():
                assert torch.equal(actor.state_dict()[k], z)
            changed = actor.logits(b, actor.observe(b), offset[1])
            assert not torch.allclose(changed, scores)
            assert torch.equal(changed, actor.logits(b, actor.observe(b), offset[1]))
            assert all(not layer.mix._forward_pre_hooks for layer in actor.graph.cross)
            sum(actor.losses(b, y, offset[1], targets)).backward()
            assert all(x.grad is None or x.grad.isfinite().all() for x in actor.parameters())
            # Packing a second public view with matching semantic roles cannot
            # change the first owner's results.
            one = next(r for r in rows if r.view is b.graph.views[0])
            [(single, _)] = p.ld.batches(
                [one], p.d.Registry(spec["names"]), spec["columns"], spec["acts"]
            )
            n = len(one.view.candidates)
            alone = actor.logits(single, actor.observe(single), offset[1][:n])
            torch.testing.assert_close(changed[:n], alone, atol=3e-5, rtol=3e-5)
        wide = scope.match_width("wide_" + arm, spec)
        for v, target in zip(scope.counts(wide), scope.counts(prior), strict=True):
            assert abs(v - target) < 0.01 * target
        sum(wide.losses(b, y, offset[1], targets)).backward()
        assert all(x.grad is not None and x.grad.isfinite().all() for x in wide.parameters())
    scope.train(tmp_path, 73, prepared, repeats=1)
    actor, _ = scope.restore(tmp_path, "graph_domain_73")
    assert actor.scope == "domain"


@pytest.mark.skipif(not PROBE, reason="native actions")
def test_multi_actor_draft_with_default_and_staffing_sampler(tmp_path):
    common = tmp_path / "common"
    common.mkdir()
    mix.u.settle(common, PROBE, 83, n=1)
    [(row, raw)] = mix.u.towns(common, 83, n=1)
    _, spec, _ = p.net.specification([row])
    registry = p.d.Registry(spec["names"])
    width = len(crew.fields(registry))
    spec["crew"] = dict(
        scale=torch.ones(len(crew.FIELDS)),
        groups=crew.GROUPS,
        fields=crew.fields(registry),
        avg=torch.zeros(len(crew.GROUPS), width),
        sd=torch.ones(len(crew.GROUPS), width),
    )
    kinds = {f"{a}_73": (a, "joint", 73) for a in p.a.base.ARMS}

    def load(path, tag):
        return play.q.Actor(kinds[tag][0], "linked", spec), dict(spec=spec)

    for name, sampler in (("with", play.draw), ("default", None)):
        path = tmp_path / name
        path.mkdir()
        torch.manual_seed(73)
        mix.paired_actors(path, [mix.u.TOWN], kinds, load, sampler)
        with gzip.open(path / "drafts-Towns.gz", "rt") as f:
            [item] = list(map(json.loads, f))
        assert set(item["traces"]) == set(kinds)
        assert item["view_hash"] == raw["view_hash"]
        assert all(("workers" in v) == (sampler is not None) for v in item["traces"].values())
        if sampler is not None:
            first = item
        else:
            assert first["requests"] == item["requests"]


def test_same_scores_and_matched_references():
    import numpy as np

    from anthropocene_rl.three_graph import message_scope_report as report

    # Two initializations, two openings and two offers.
    x = np.arange(8, dtype=float).reshape(2, 2, 2, 1)
    z = np.stack([x, -x, x * 0])
    g = report.gains(x, z)
    assert g.shape == (3, 2, 2, 1)
    assert np.all(g[0] == 0) and np.all(g[1] == 1) and np.all(g[2] == 0.5)
    info = report.compare(
        g,
        ["graph_cost", "graph_kind_cost", "graph_domain_cost"],
        np.ones(2, dtype=bool),
        forecast=True,
    )
    assert info["paired"][1]["increases"] == [[2], [2]]
    assert info["paired"][2]["decreases"] == [[0], [0]]


def test_published_scope_results():
    from anthropocene_rl.three_graph import message_scope_report as report

    root = report.r.OUTPUT
    sources = [report.r.arrays(root / (name + ".npz")) for name in ("scope", "union", "redraw")]
    doc = json.loads((root / "scope.json").read_text())
    for k, v in report.report(*sources).items():
        assert v == doc[k]
    for tag, row in doc["capacity"].items():
        active = 0 if tag.startswith("flat_") else 3 * 64**2
        assert row["zero_prior_weights"] == active
        assert row["actor"] - active == row["actor_excluding_hidden_matrix"]
