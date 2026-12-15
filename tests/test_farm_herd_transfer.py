"""Checks for causal features and full-information policy optimization."""

import json
import os
import subprocess

import pytest
import torch

from anthropocene_rl.three_graph.farm_herd_probe import TEST, read
from anthropocene_rl.three_graph.farm_herd_transfer import (
    TREATMENTS,
    extra_inputs,
    loss_for,
    outcomes,
    prepare,
)
from anthropocene_rl.three_graph.graph import Registry


def test_coarse_projection_uses_only_prior_flows_and_proposed_staff():
    a = dict(farmers=110, herders=3, crop=100, animal=20, nutrition=1, forage=0)
    b = dict(a, farmers=122, crop=130)
    cmd = torch.zeros(8, 4)
    cmd[2, 1] = cmd[3, 2] = 1.2
    current, history, projection = [extra_inputs([a, b], cmd, t) for t in TREATMENTS]
    assert current.count_nonzero() == 0
    assert torch.equal(history[:, :-2], projection[:, :-2])
    assert history[:, -2:].count_nonzero() == 0
    torch.testing.assert_close(
        projection[[2, 3], -2:].expm1(), torch.tensor([[13.0, 2.0], [10.0, 10.0]])
    )
    with pytest.raises(ValueError):
        extra_inputs([a, b, a], cmd, "history")


def test_gradient_and_common_offset():
    y = torch.arange(8, dtype=torch.float64)[None]
    for stage in ("pre", "policy", "retained"):
        scores = torch.zeros_like(y, requires_grad=True)
        loss = loss_for(scores, y, stage)
        torch.testing.assert_close(loss, loss_for(scores + 1, y + 20, stage))
        loss.backward()
        assert scores.grad[0, 0] > 0 > scores.grad[0, 7]


@pytest.mark.skipif(not os.getenv("RUN_FARM_TRANSFER"), reason="opt-in native panel")
def test_native_panel(tmp_path):
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    data = subprocess.check_output(["dotnet", probe, "--farm-transfer", str(TEST)])
    (tmp_path / f"{TEST}.jsonl").write_bytes(data)
    rows = read(tmp_path, TEST)
    y, pop = outcomes(rows)
    assert y.shape == (80, 8) and torch.isfinite(y).all() and pop.min() > 0
    assert all(json.loads(line)["automatic"] >= 0 for line in data.splitlines())
    registry = Registry.fit(r.view for r in rows)
    for i in range(0, len(rows), 10):
        group = rows[i : i + 10]
        b = prepare(group, registry, "projection")
        for r in group:
            # No branch outcome or baseline return may enter the encoding.
            del r.trace["branches"], r.trace["automatic"]
        other = prepare(group, registry, "projection")
        for x, z in zip(b[1:], other[1:], strict=True):
            torch.testing.assert_close(x, z)
