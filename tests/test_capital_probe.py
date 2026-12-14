"""Verify the published small diagnostic without running a fit or opening new worlds."""

import json
from pathlib import Path

import pytest
import torch

from anthropocene_rl.three_graph.capital_probe import (
    ORDERS,
    PROJECTS,
    TEST,
    TRAIN,
    Budget,
    greedy,
    lifts,
    score,
)

DATA = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder"


def test_shared_budget_and_priority_pairs():
    # Only one unit of shared labor. Fill exactly the first job in each order.
    b = Budget(1.0, 10.0, 10.0, 0.0, (1.0,) * 3, (1.0,) * 3)
    y = torch.tensor([[greedy(b, (1.0,) * 3, o) for o in ORDERS]])
    torch.testing.assert_close(lifts(y), torch.ones(1, 6))
    torch.testing.assert_close(y.sum(-1), torch.ones(1, 6))
    assert score(y, y)["priority_lift_mae_pp"] == 0
    assert score(torch.zeros_like(y), y)["priority_lift_mae_pp"] == 100


def test_evidence_recomputes():
    report = json.loads((DATA / "capital.json").read_text())
    rows = [json.loads(line) for line in (DATA / "capital.jsonl").read_text().splitlines()]
    assert tuple(report["train"]) == TRAIN and report["validation"] == TEST and TEST not in TRAIN
    assert len(rows) == report["validation_roots"] == 12
    assert len({(r["regime"], r["index"]) for r in rows}) == len(rows)
    y = torch.tensor([r["paid_fraction"] for r in rows])
    assert y.shape == (12, len(ORDERS), len(PROJECTS))
    assert torch.all((y >= 0) & (y <= 1))
    for name, metrics in report["scores"].items():
        pred = torch.tensor([r["predictions"][name] for r in rows])
        actual = score(pred, y)
        for k in ("fill_mae_pp", "priority_lift_mae_pp"):
            assert actual[k] == pytest.approx(metrics[k], abs=0.0002)
        for regime, values in report["regimes"].items():
            mask = [r["regime"] == regime for r in rows]
            assert score(pred[mask], y[mask])["fill_mae_pp"] == pytest.approx(
                values[name], abs=0.0002
            )
    for row in rows:
        rule = [greedy(Budget(**row["budget"]), row["requested"], o) for o in ORDERS]
        torch.testing.assert_close(
            torch.tensor(rule), torch.tensor(row["predictions"]["greedy_budget"])
        )
