"""Native market invariants, held data separation and action diagnostics."""

import json
import os
from pathlib import Path

import pytest
import torch

from anthropocene_rl.three_graph import market_probe as market
from anthropocene_rl.three_graph import price_probe as price

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder"


def rows(name):
    return list(map(json.loads, (EVIDENCE / f"{name}.jsonl").read_text().splitlines()))


@pytest.mark.parametrize(("name", "module"), [("market", market), ("price", price)])
def test_market_reports_recompute(name, module):
    expected = json.loads((EVIDENCE / f"{name}.json").read_text())
    assert json.loads(json.dumps(module.summarize(rows(name)))) == expected


def test_forecasts_and_proposals_blind_to_private_twins():
    records = rows("market")
    for a, b in zip(records[::2], records[1::2], strict=True):
        assert (a["stock"], a["lean"]) == (b["stock"], b["lean"])
        for arm in market.ARMS:
            x, y = a["models"][arm], b["models"][arm]
            assert x["plans"] == y["plans"]
            assert x["predictions"] == y["predictions"]
    prices = rows("price")
    for a, b in zip(prices[::2], prices[1::2], strict=True):
        for arm in a["models"]:
            assert a["models"][arm]["public"] == b["models"][arm]["public"]


def test_opportunity_cost_and_balanced_accounts():
    for r in rows("market"):
        assert all(b["competing"] == 0 for b in r["alone"])
        actual = [b for model in r["models"].values() for b in model["actual"]]
        for b in r["common"] + r["alone"] + actual:
            assert sum(x[1] for x in b["legs"]) == pytest.approx(b["imports"])
            assert sum(x[2] for x in b["legs"]) == pytest.approx(b["exports"])
            assert b["exports"] + b["housing"] + b["left"] == pytest.approx(r["stock"], abs=1e-6)
        for j in (0, 6, 12):
            blocked = r["common"][j]
            assert blocked["exports"] == 0
            assert all(b["housing"] <= blocked["housing"] + 1e-6 for b in r["common"][j : j + 6])


def test_interventions_touch_only_one_term_and_respect_missing_curves():
    plan = market.quote(2, 3, 5)
    base, bid, keep = market.variants(plan, 20)
    assert base == market.quote(2, 3, 5)
    assert bid == market.quote(2, 6, 5)
    assert keep == market.quote(2, 3, 10)
    omitted = {"rule": 0, "terms": []}
    assert market.variants(omitted, 20) == [omitted] * 3


def test_retry_only_observes_selected_attempt():
    pred = torch.tensor([[5.0, 1.0, 3.0], [1.0, 1.0, 2.0], [3.0, 1.0, 1.0]])
    seen = []

    def observe(i):
        seen.append(i)
        return pred[i] + 1

    first, other, retry = market.retry(pred, 5, 2, observe)
    assert seen == [first] and first not in (other, retry)


def test_price_split_and_paired_targets():
    assert set(price.FIT).isdisjoint(price.HELD)
    assert price.OBSERVE not in (*price.FIT, *price.HELD)
    assert set(price.TRANSFER).isdisjoint(price.VALUES)
    label = torch.tensor([[[2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [6.0, 0.0, 0.0]]])
    loss, acc = price.ranking(label, label)
    reverse, wrong = price.ranking(-label, label)
    assert acc == 1 and wrong == 0 and loss < reverse
    assert price.regrets(label, label)["mean"] == 0
    assert price.ranking(label, torch.zeros_like(label))[0] == 0


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native probe")
def test_native_market_replay():
    probe = Path(os.environ["ANTHROPOCENE_CAPITAL_PROBE"])
    records = rows("market")
    assert len(market.views(probe, market.TEST)) == len(records)
    plans = [market.scripts(r["stock"])[12:18] + r["models"]["graph"]["plans"][:3] for r in records]
    actual = market.invoke(probe, market.TEST, "execute", plans)
    for r, result in zip(records, actual, strict=True):
        assert result == r["common"][12:18] + r["models"]["graph"]["actual"][:3]
