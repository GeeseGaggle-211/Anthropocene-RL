"""Group balance, public references, physical losses and untouched competing orders."""

import json

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import herd_prior_report as h

d, p = h.d, h.p


def test_group_weights_and_tied_optima():
    role = torch.tensor([7, 7, 1, 1, 1, 3, 3, 3, 3])
    owner = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1])
    group, w, rows = p.layout(role, owner)
    torch.testing.assert_close(rows, torch.tensor([0.125, 0.125, *([1 / 12] * 3), *([0.125] * 4)]))
    torch.testing.assert_close(w.sum(), torch.tensor(1.0))
    with pytest.raises(ValueError, match="spans"):
        p.layout(role, torch.arange(len(role)))
    y = torch.zeros(len(role), 2)
    y[2:4, 1] = 1
    logits = torch.zeros(len(role), 3, requires_grad=True)
    loss = p.target_loss(logits, y, group, w)
    # Only the three-way head has a nontrivial best set, with two equal winners.
    torch.testing.assert_close(loss, torch.tensor(3.0).log() / 4)
    loss.backward()
    assert not logits.grad[[0, 1, 5, 6, 7, 8]].any()
    assert (logits.grad[4] > 0).all()
    assert (logits.grad[2:4] < 0).all()
    torch.testing.assert_close(logits.grad[2], logits.grad[3])


def test_residual_baseline_and_gradients():
    gen = torch.Generator().manual_seed(73)
    x = torch.randn((16, 13), generator=gen)
    y = torch.rand((16, 2), generator=gen)
    old = torch.rand((16, 2), generator=gen)
    who = torch.arange(4).repeat_interleave(4)
    idx = p.layout(torch.arange(8).repeat_interleave(2), who)
    norm = p.m.norm(x, y - old, idx[0], len(idx[1]), targets=p.p.values)
    net = p.network(norm)
    terms = p.objective(net, x, y, old, idx, residual=True)
    assert torch.isfinite(terms).all()
    terms.sum().backward()
    assert all(
        q.grad is not None and torch.isfinite(q.grad).all()
        for n, q in net.named_parameters()
        if not n.startswith("returns.")
    )
    with torch.no_grad():
        for q in net.parameters():
            q.zero_()
        net.level.zero_()
    choice, level, margin = p.predict(net, x, old, True)
    np.testing.assert_array_equal(level, old)
    np.testing.assert_array_equal(margin, old)
    assert not choice.any()
    with pytest.raises(ValueError):
        p.fit(None, {}, 83)
    with pytest.raises(ValueError):
        p.fit(None, dict(stream=[79, 83]), 79)


def test_public_filter_preserves_censored_forecast_and_no_outcomes():
    n = 4
    a = {k: np.zeros((n, 4)) for k in d.KEYS}
    a.update(
        sizes=np.array([n]),
        off=np.zeros(n, int),
        cells=np.zeros((n, 17)),
        hints=np.array([[0.0, 0.0], [0.4, -0.2], [0.5, -0.1], [1.0, -1.2]]),
        truth=np.full((n, 2), np.nan),
        which=[-1, 8, 4, 0],
    )
    a["cells"][:, -2] = 0.5
    x = d.public(a)
    assert set(x) == set(d.KEYS)
    expected = [[0.5, 1], [0.1, 0.8], [0, 0.9], [0, 0]]
    np.testing.assert_allclose(d.prior(x), expected)
    y = dict(x)
    y["cells"] = x["cells"].copy()
    y["cells"][0, 7] = 1
    with pytest.raises(ValueError):
        d.public(y)


def test_saved_prior_reconstruction_and_matched_baselines():
    out = d.OUT
    doc = json.loads((out / "herd-prior.json").read_text())
    source = out / "target-transfer.npz"
    assert doc["reference"] == h.s.checksum(source)
    assert len(doc["history"]) == 24
    a = h.r.r.arrays(source)
    z = h.r.r.arrays(out / "herd-prior.npz")
    assert len(z["physical"]) == 49
    expanded = h.report(a, z)
    for k, v in expanded.items():
        assert v == doc[k]
    baseline = json.loads((out / "target-transfer.json").read_text())
    for k in ("all", "low"):
        for n in h.BASELINES:
            assert doc["groups"][k]["selected"][n] == baseline["groups"][k]["selected"][n]
        assert not np.any(doc["comparisons"]["rough"][k])
