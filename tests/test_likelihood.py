"""Verify that only the intended training coefficients change."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import likelihood_probe as l
from anthropocene_rl.three_graph import likelihood_report as r

PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")
OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_gate_and_destination_gradient_coefficients():
    g = torch.tensor([1.0, 2.0, 3.0, 0.0], requires_grad=True)
    lower = torch.tensor([0.0, 1.0, 2.0, 0.0], requires_grad=True)
    n = torch.tensor([1, 2, 100, 0])
    scale = n.double().mean()
    for mode in l.VARIANTS:
        loss = l.imitation(mode, g + lower, n, g, scale)
        assert loss[-1] == 0
        a, b = torch.autograd.grad(loss.sum(), (g, lower))
        if mode == "constant":
            torch.testing.assert_close(a, torch.ones_like(a) / scale)
            torch.testing.assert_close(a, b)
        else:
            torch.testing.assert_close(a, torch.ones_like(a))
            torch.testing.assert_close(b, 1 / n.clamp_min(1))
    with pytest.raises(ValueError):
        l.imitation("constant", lower, n, g, float("nan"))


@pytest.mark.skipif(not PROBE, reason="paired economic probe")
def test_upper_probability_is_actual_factor_and_all_arms_restore(tmp_path):
    l.m.u.settle(tmp_path, PROBE, 73, n=8)
    rows = []
    labels = {}
    for row, raw in l.m.u.towns(tmp_path, 73, n=8):
        rows.append(row)
        labels[id(row.view)] = l.p.teacher(row.view, 73, l.m.u.TOWN, dict(raw, owner=0))
    prepared = l.p.batches_for(rows, labels)
    assert l.mean_length(prepared[0]) == sum(
        len(x.raw) + len(x.extra) for x in labels.values()
    ) / len(rows)
    count = 0
    for b, _, offsets, target in prepared[0]:
        z = offsets[1].clone().requires_grad_(True)
        part = l.upper(b.graph, z, target)
        for i, (v, t) in enumerate(zip(b.graph.views, target, strict=True)):
            trace = []
            _, lp, _ = l.a.sample(v, b.graph, i, z, b"", t, capture=trace.append)
            terms = [
                x for x in trace[0].raw if x.slot.endswith("/ordinary") and "Economy" in x.support
            ]
            count += len(terms)
            assert float(part[i].detach()) == pytest.approx(-sum(x.log_prob for x in terms))
            assert lp.isfinite()
        if part.requires_grad:
            grad = torch.autograd.grad(part.sum(), z)[0]
            assert not grad[:, 1:].any()
            assert grad.isfinite().all()
    assert count
    l.fit(tmp_path, 73, prepared, repeats=1)
    for name, (_, _, seed) in l.METHODS.items():
        if seed != 73:
            continue
        model, state = l.restore(tmp_path, name)
        assert len(state["history"]) == 1
        assert all(w.isfinite().all() for w in model.parameters())
        batch = prepared[0][0][0]
        n = len(batch.graph.views)
        with torch.no_grad():
            results = list(l.m.play.draw(batch, "graph_joint_73", model, [b"held"] * n))
        assert len(results) == n and all(r["draws"] > 0 for _, r in results)


def test_published_likelihood_and_matched_orders():
    doc = json.loads((OUT / "likelihood.json").read_text())
    raw, prior, gates = (
        r.g.r.arrays(OUT / name) for name in ("likelihood.npz", "union.npz", "gate-weight.npz")
    )
    for name in ("union.npz", "gate-weight.npz"):
        assert r.checksum(OUT / name) == doc["sha256"][name]
    assert len(raw["time"]) == 384
    assert set(doc["history"]) == set(l.METHODS)
    for name, value in r.report(raw, prior, gates).items():
        assert json.loads(json.dumps(value)) == doc[name]
    with pytest.raises(ValueError, match="opening"):
        r.report(dict(raw, time=raw["time"] + 1), prior, gates)
    shifted = raw["upper"].copy()
    shifted[0, 0, np.flatnonzero(gates["mask"][0])[0]] += 3
    with pytest.raises(ValueError, match="unnormalized"):
        r.report(dict(raw, upper=shifted), prior, gates)
