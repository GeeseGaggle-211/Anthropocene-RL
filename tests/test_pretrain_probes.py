"""Pretrain receipt integrity, label separation and replayable scores."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

from anthropocene_rl.three_graph import civic_probe as civic
from anthropocene_rl.three_graph import trade_probe as trade
from anthropocene_rl.three_graph import workforce_probe as workforce
from anthropocene_rl.three_graph.decode import control

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder"


def records(name):
    return [json.loads(line) for line in (EVIDENCE / f"{name}.jsonl").read_text().splitlines()]


@pytest.mark.parametrize(
    ("name", "module"),
    [("workforce", workforce), ("civic", civic), ("civic-cross", civic), ("trade", trade)],
)
def test_reports_recompute(name, module):
    expected = json.loads((EVIDENCE / f"{name}.json").read_text())
    assert module.summarize(records(name)) == expected


def test_workforce_continuity():
    for row in records("workforce"):
        live = row["live"]
        assert live["native"][0] == live["replay"][0]
        for path in live.values():
            assert len(path) == 3
            pop = workforce.population(live["native"][0]["action"])
            for step in path:
                assert workforce.population(step["action"]) == pop
                assert (
                    0 <= step["action"]["expansion"] <= step["action"]["workers"].get("Farmer", 0)
                )
                pop = step["population"]


def test_civic_holdout_and_one_observation_budget():
    for row in records("civic-cross"):
        actions = torch.tensor(row["actions"])
        assert len(actions.unique(dim=0)) == 43
        for model in row["models"].values():
            observed = []

            def observe(i, record=row, log=observed):
                log.append(i)
                return torch.tensor(record["delta"][i])

            actual = civic.trials(
                torch.tensor(model["delta"]), civic.CROSS_GOALS[0], observe, actions
            )
            assert observed == [actual[0]]
            assert actual[0] != actual[1]
            assert actual == model["trials"][0]


def test_trade_controls_follow_native_decoder():
    raw = torch.arange(3 * (len(trade.CONTROLS) + 1), dtype=torch.float) / 100
    gate, v, n, protect, floor = trade.controls(raw).tolist()
    assert [gate, v] == pytest.approx([raw[0].item(), torch.nn.functional.softplus(raw[1]).item()])
    assert n == control(raw, "quantity-scale")[1].item()
    assert [protect, floor] == control(raw, "floor")[:2].tolist()
    plan = trade.proposal(1, [[1, 3, 0, -1, 5], [-1, 4, 0, 1, 5]])
    assert plan["terms"] == [dict(Good=0, V=3, N=1, K=1, Exponential=True, Floor=0)]


def test_trade_private_twins_and_physical_settlement():
    rows = records("trade")
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["stock"] == b["stock"]
        for arm in trade.ARMS:
            for x, y in zip(a["models"][arm]["trials"], b["models"][arm]["trials"], strict=True):
                assert [t["terms"] for t in x[:2]] == [t["terms"] for t in y[:2]]
    for r in rows:
        for j in range(0, 12, 4):
            closed, opened = r["scripts"][j + 1], r["scripts"][j + 3]
            assert closed["net"] == [0, 0] and closed["trades"] == 0
            assert min(opened["net"]) < 0 < max(opened["net"])
            assert opened["stock"] != closed["stock"]


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native probe")
def test_trade_native_input_isolation_and_replay(tmp_path):
    probe = Path(os.environ["ANTHROPOCENE_CAPITAL_PROBE"])
    with (tmp_path / "trade-83.jsonl").open("w") as f:
        subprocess.run(["dotnet", str(probe), "--trade-data", "83"], stdout=f, check=True)
    roots = trade.read(tmp_path, 83)
    plans = [[r["branches"][j]["action"] for j in (1, 7, 10)] for r in roots]
    replay = trade.execute(probe, plans, roots)
    for r, steps in zip(roots, replay, strict=True):
        assert steps == [r["branches"][j] for j in (1, 7, 10)]
        for j in (0, 4, 8):
            # Match on staffing. First-year wear varies across workforces.
            assert all(b["first"] == r["branches"][j]["first"] for b in r["branches"][j : j + 4])
    pair = roots[:2]
    reg = trade.Registry.fit(r["view"] for r in pair)
    b, s, l0 = trade.encode(pair, reg)
    rules, t, _, goal = trade.targets(pair, s, l0)
    for arm in trade.ARMS:
        model = trade.Trader(arm, reg, b[-1].size(1))
        f, a = model(b, rules, t, goal)
        changed, unchanged = model(b, rules, t + 1, goal)
        assert torch.equal(a, unchanged) and not torch.equal(f, changed)
        assert torch.equal(f, model(b, rules, t, goal + 1)[0])
