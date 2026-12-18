"""Check the matched auxiliary heads and the public estimate of animal liquidation."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import accounting_probe as a
from anthropocene_rl.three_graph import accounting_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_cosine_preserves_loss_and_contrasts():
    rotation = a.cosine()
    torch.testing.assert_close(rotation @ rotation.T, torch.eye(a.N), atol=2e-7, rtol=1e-6)
    x = torch.randn((11, a.N), generator=torch.Generator().manual_seed(73))
    owner = torch.tensor([0] * 4 + [1] * 2 + [2] * 5)

    def center(q):
        return a.h.p.center(q, owner, 3)

    torch.testing.assert_close(center(x @ rotation.T), center(x) @ rotation.T)
    torch.testing.assert_close(x.square().sum(1), (x @ rotation.T).square().sum(1))
    torch.testing.assert_close(x, x @ rotation.T @ rotation)


def test_culling_uses_target_opening_counts_and_species():
    t = np.array([0, 10, 30, 40])
    counts = dict(cattle=10, goat=20)
    yield_food = dict(cattle=150, goat=60)
    np.testing.assert_array_equal(r.cull(counts, yield_food, t), [0, 1800, 0, 0])
    np.testing.assert_array_equal(r.cull({}, {}, t), np.zeros(4))
    with pytest.raises(ValueError):
        r.cull(counts, yield_food, np.array([-1]))
    with pytest.raises(KeyError):
        r.cull(counts, {"cattle": 1}, t)


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="native inputs")
def test_same_parameters_primary_loss_and_extra_gradient():
    def read(flag):
        cmd = ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], flag, "73", "mix", "2"]
        return list(map(json.loads, subprocess.check_output(cmd).splitlines()))

    rows = [
        a.h.decode(old, new)
        for old, new in zip(read("--opportunity"), read("--harvest"), strict=True)
    ]
    fit, spec, _ = a.h.setup(rows)
    b, y, _ = fit[0]
    for arm in a.h.p.ARMS:
        torch.manual_seed(73)
        m = a.h.Forecast(arm, "sources", spec)
        primary = m.objective(b, y, None)[:2]
        for v in a.VARIANTS:
            torch.manual_seed(73)
            net = a.Forecast(arm, v, spec)
            for k, q in m.named_parameters():
                assert torch.equal(q, net.get_parameter(k))
            for output, expected in zip(net.predict(b), m.predict(b), strict=True):
                assert torch.equal(output, expected[:, : a.N])
            u, w, extra = net.objective(b, y, None)
            assert torch.equal(u, primary[0]) and torch.equal(w, primary[1])
            assert extra.item() > 0
            extra.backward()
            assert torch.count_nonzero(net.shared[-1].weight.grad[a.N :])
            assert torch.count_nonzero(net.cost[-1][-1].weight.grad)
            assert torch.count_nonzero(net.plan[0].weight.grad)
            altered = y.clone()
            altered[:, a.N :] = 0
            changed = net.objective(b, altered, None)[2]
            assert torch.equal(changed, extra) == (v == "repeated")


def test_public_accounting_archive():
    raw = r.r.arrays(OUT / "accounting.npz")
    previous = r.r.arrays(OUT / "harvest.npz")
    doc = json.loads((OUT / "accounting.json").read_text())
    assert r.checksum(OUT / "harvest.npz") == doc["source"]
    assert len(raw["policies"]) == 24 and len(doc["training"]) == 12
    for k, v in r.report(previous, raw).items():
        assert doc[k] == v
    assert doc["liquidation"]["oracle"]["missed"] == 0
    invalid = dict(raw, estimated=np.full_like(raw["estimated"], -1.0))
    with pytest.raises(ValueError, match="invalid public"):
        r.liquidation(previous, invalid)
