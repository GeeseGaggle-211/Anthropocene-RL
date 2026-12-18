"""Paired auxiliary losses must not change actor supervision, sampling or masks."""

import gzip
import json
import os
from pathlib import Path

import pytest
import torch

from anthropocene_rl.three_graph import actor_loss_report as r
from anthropocene_rl.three_graph import landscape_collect as collect
from anthropocene_rl.three_graph import proposal_probe as a

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_excluded_terms_have_no_gradient():
    for mode in r.a.MODES:
        terms = [torch.tensor(float(i), requires_grad=True) for i in range(3)]
        a.objective(mode, *terms).backward()
        assert [(x.grad is not None) for x in terms] == [
            mode in ("detached", "joint"),
            mode != "imitate",
            True,
        ]
        assert all(x.grad is None or x.grad.item() == 1 for x in terms)
    with pytest.raises(ValueError, match="supervision"):
        a.objective("invalid", None, None, None)


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="native inputs")
def test_gradient_paths_share_the_same_action_likelihood(tmp_path):
    torch.set_num_threads(1)
    path = tmp_path / "actor.gz"
    collect.collect(os.environ["ANTHROPOCENE_CAPITAL_PROBE"], path, 73, "Pangaea", [0, 7], 1)
    with gzip.open(path, "rt") as f:
        data = [json.loads(x) for x in f]
    rows = [a.d.decode(x) for x in data]
    targets = {
        id(row.view): a.teacher(row.view, 73, x, int(row.y[:, 0].argmax()))
        for x, row in zip(data, rows, strict=True)
    }
    ((b, y),), spec, _ = a.net.specification(rows)
    teachers = [targets[id(v)] for v in b.graph.views]
    offset = torch.cat([a.prior(v) for v in b.graph.views])

    def active(part):
        return any(q.grad is not None and q.grad.abs().sum() > 0 for q in part.parameters())

    for arm in a.base.ARMS:
        first = None
        for mode in r.a.MODES:
            torch.manual_seed(73)
            model = a.actor_for(arm, mode, spec)
            loss = model.losses(b, y, offset, teachers)
            if first is None:
                first = torch.stack(loss).detach()
            else:
                assert torch.equal(first, torch.stack(loss).detach())
            a.objective(mode, *loss).backward()
            assert active(model.heads) == (mode != "imitate")
            assert active(model.absolute) == (mode in ("joint", "detached"))
            assert active(model.plan) == (mode != "imitate")
            assert active(model.apply_row if arm == "flat" else model.graph)
            model.zero_grad(set_to_none=True)
            model.losses(b, y, offset, teachers)[1].backward()
            assert active(model.heads)
            assert active(model.plan) == (mode != "detached")


def test_published_actor_effects():
    doc = json.loads((OUT / "actor-losses.json").read_text())
    ref = r.r.arrays(OUT / "proposals.npz")
    data = r.r.arrays(OUT / "actor-losses.npz")
    for k, v in r.summarize(ref, data).items():
        assert doc[k] == v
    assert doc["source"] == r.checksum(OUT / "proposals.npz")
    assert len(data["models"]) == 24 and len(data["likelihood"]) == 240
    data["likelihood"][0, 0] = ref["sizes"][0]
    with pytest.raises(ValueError, match="teacher slot"):
        r.summarize(ref, data)
