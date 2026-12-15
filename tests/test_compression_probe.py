"""Check factor isolation, paired inputs and transfer to irregular programs."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import compression_probe as models
from anthropocene_rl.three_graph import compression_report as r
from anthropocene_rl.three_graph import opportunity_baselines as base
from anthropocene_rl.three_graph import opportunity_report as original
from anthropocene_rl.three_graph import transfer_data as t

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_same_market_rule_and_explicit_unseen_fallback():
    # The frozen transfer fit saw only two goods. A market with no
    # neighbors must never index outside support or use the held label.
    k = len(r.d.GOODS)
    s = torch.eye(k)[:2]
    a = torch.ones(2, 1)
    o = torch.arange(2)
    y = torch.tensor([[2.0], [8.0]])
    train = (s, a, o, y, [])
    unseen = (torch.eye(k)[-1:], a[:1], o[:1])
    with pytest.raises(ValueError, match="no comparable"):
        base.nearest(train, unseen)
    assert base.nearest(train, unseen, allow_unseen=True).item() == 5
    known = (s, a, o)
    assert torch.equal(base.nearest(train, known), base.nearest(train, known, allow_unseen=True))


def test_cross_selections_reproduce_grid_prices_and_rankings():
    n = [16, 19]
    random = np.random.default_rng(73)
    y = random.normal(size=(sum(n), len(r.p.MEASURES)))
    q = random.normal(size=(sum(n), len(t.FIELDS)))
    orders = r.choices(torch.tensor(q), n)
    raw = dict(sizes=np.array(n), truth=y, markets=np.array([0, 9]))
    values, known = r.irregular_scores({k: x[None] for k, x in orders.items()}, raw)
    assert known.tolist() == [True, False]
    proxy = np.zeros_like(y)
    proxy[:, [0, 4, 5, 6]] = q[:, [0, 5, 6, 7]]
    for i, (a, b) in enumerate(zip(np.split(y, n[:1]), np.split(proxy, n[:1]), strict=True)):
        result, _ = original.decision(a, b)
        for name, old in (
            ("labor", "grid"),
            ("price", "price"),
            ("novel_charge", "novel_charge"),
            ("mixed", "mixed"),
            ("all", "all"),
            ("mixed_top3", "top3"),
        ):
            assert values[name][0, i] == pytest.approx(result[old])


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native lab")
def test_compression_does_not_change_the_base_network_or_its_forecast_inputs():
    cmd = ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], "--transfer", "73", "1"]
    group = list(map(json.loads, subprocess.check_output(cmd, text=True).splitlines()))
    cube = t.decode(group)
    fit, spec, _ = t.setup([cube], True)
    stats = models.scales(fit)
    b, y, x = fit[0]
    for arm in r.p.ARMS:
        torch.manual_seed(73)
        original0 = r.original.Forecast(arm, "paired", spec)
        torch.manual_seed(73)
        m = models.TestForecast(arm, "reconstruct", spec, stats)
        for name, w in original0.state_dict().items():
            torch.testing.assert_close(m.state_dict()[name], w, rtol=0, atol=0)
        for u, v in zip(original0.predict(b, x), m.predict(b, x * 0), strict=True):
            torch.testing.assert_close(u, v, rtol=0, atol=0)
        loss = m.losses(b, y)[3]
        loss.backward()
        assert any(z.grad is not None for z in m.state.parameters())
        assert all(z.grad is None for z in m.multipliers.parameters())
        assert all(z.grad is None for z in m.cost.parameters())


@pytest.mark.parametrize("view", ["public", "band"])
def test_published_compression_and_full_unseen_panels(view):
    raw = original.arrays(OUT / f"compression-{view}.npz")
    doc = json.loads((OUT / f"compression-{view}.json").read_text())
    assert len(raw["state_names"]) == 36 and len(raw["cross_names"]) == 78
    for field, summary in r.reports(raw, view, OUT).items():
        assert doc[field] == summary
    assert [doc["cross"][k]["states"] for k in r.PANELS] == [224] * 3
    if view == "band":
        old = original.arrays(OUT / "representations.npz")
        names = old["names"].tolist()
        for name, pred in zip(raw["state_names"], raw["state_prediction"], strict=True):
            if name + "/state" in names:
                np.testing.assert_array_equal(old["prediction"][names.index(name + "/state")], pred)
    else:
        assert "capacity" not in doc["states"]["graph_both_73"]["accuracy"]
