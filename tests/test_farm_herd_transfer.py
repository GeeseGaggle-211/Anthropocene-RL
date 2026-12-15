"""Checks for causal features and full-information policy optimization."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

from anthropocene_rl.three_graph.farm_herd_probe import ARMS, PLANS, TEST, pairs, read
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
    archived = records()
    for r, evidence in zip(rows, archived, strict=True):
        assert r.trace["audit"] == evidence["audit"]
        assert sum(t["received"] for t in r.trace["audit"]) == pytest.approx(r.trace["automatic"])
        observed = [sum(t["food"] for t in b) for b in r.trace["branches"]]
        assert observed == pytest.approx(evidence["food"])
        assert r.trace["prior"] == evidence["prior"]
    registry = Registry.fit(r.view for r in rows)
    for i in range(0, len(rows), 10):
        group = rows[i : i + 10]
        b = prepare(group, registry, "projection")
        for r in group:
            # No branch outcome or baseline return may enter the encoding.
            del r.trace["branches"], r.trace["automatic"], r.trace["audit"]
        other = prepare(group, registry, "projection")
        for x, z in zip(b[1:], other[1:], strict=True):
            torch.testing.assert_close(x, z)


DATA = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder"


def records():
    return [json.loads(line) for line in (DATA / "farm-herd-native.jsonl").read_text().splitlines()]


def test_metrics_against_native_receipts():
    report = json.loads((DATA / "farm-herd-native.json").read_text())
    assert report["held"] == TEST and TEST not in report["train"]
    assert tuple(report["plans"]) == PLANS
    assert set(report["runs"]) == {f"{arm}/{t}" for arm in ARMS for t in TREATMENTS}
    rows = records()
    assert len(rows) == report["roots"] == 80
    assert [r["index"] for r in rows] == list(range(80))
    assert all(len(r["audit"]) == 3 and len(r["prior"]) == 2 for r in rows)
    pop = torch.tensor([r["population"] for r in rows])
    auto = torch.tensor([sum(t["received"] for t in r["audit"]) for r in rows]) / pop
    y = (torch.tensor([r["food"] for r in rows], dtype=torch.float64) / pop[:, None]).float()
    best = y.amax(1)
    assert float(auto.mean()) == pytest.approx(report["automatic"])
    assert float(best.mean()) == pytest.approx(report["menu_best"])
    for name, stages in report["runs"].items():
        assert set(stages) == {"pre", "policy", "retained"}
        for stage, stats in stages.items():
            scores = torch.tensor([r["scores"][name][stage] for r in rows])
            assert scores.shape == y.shape and torch.isfinite(scores).all()
            greedy = y[torch.arange(len(rows)), scores.argmax(1)]
            expected = (torch.softmax(scores / 2, dim=1) * y).sum(1)
            assert stats["roots_outside_menu"] == int((auto > best + 1e-4).sum())
            assert stats["pair_mae"] == pytest.approx(
                float((pairs(scores) - pairs(y)).abs().mean())
            )
            for key, values in (("greedy", greedy), ("expected", expected)):
                assert stats[f"{key}_regret"] == pytest.approx(
                    float((best - values).mean()), abs=1e-5
                )
                assert stats[f"{key}_minus_automatic"] == pytest.approx(
                    float((values - auto).mean())
                )
