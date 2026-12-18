"""Counterparty blindness, stock interventions and physical shortages."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import food_risk as q
from anthropocene_rl.three_graph import food_risk_report as r
from anthropocene_rl.three_graph import opportunity_report as old

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_clairvoyance_is_never_used_by_a_blind_ranking():
    # At this job there is no way to condition on the ask. Choosing the
    # known first offer gives 4, the best blind alternative also gives 4.
    truth = np.array([[[[8.0, 0.0], [0.0, 8.0], [3.0, 3.0], [3.0, 3.0], [3.0, 3.0], [3.0, 3.0]]]])
    expected = truth.mean(-1)
    gap = r.ceilings(truth)
    assert gap["hidden_whole"][0] == 4
    assert gap["whole"][0] == 4
    assert gap["hidden_within"][0, 0] == 4
    assert r.performances(truth, expected)["whole"][0] == 0
    assert r.performances(truth, -expected)["within"][0, 0] == 1
    with pytest.raises(ValueError, match="seller-dependent"):
        r.performances(truth, truth)


def test_withheld_and_default_are_different():
    schedule = {
        "Good": "HandTools",
        "V": 2.0,
        "N": 2.0,
        "K": 1.0,
        "Floor": 0.0,
        "Exponential": True,
    }
    submitted = {"plans": [{"Camp": 1, "Intent": {"Labor": {"TradeValues": [schedule]}}}]}
    available = {"settlement:1": {"Food": 100.0, "Wood": 40.0, "HandTools": 3.0}}
    assert q.changed(submitted, available, "provisional") == submitted

    def offers(key):
        return {x["Good"]: x for h, x in q.price.policies(q.changed(submitted, available, key))}

    assert set(offers("closed")) == {"Wood", "Food", "HandTools"}
    assert offers("closed")["Food"]["V"] == offers("closed")["Wood"]["V"] == 0
    assert offers("strong")["HandTools"] == schedule
    assert offers("strong")["Food"]["V"] == pytest.approx(5 * offers("modest")["Food"]["V"])
    for k in q.MODES:
        assert q.changed({"plans": []}, available, k) == {"plans": []}


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="native market")
def test_stock_siblings_and_blind_scoring(tmp_path):
    q.collect(tmp_path, os.environ["ANTHROPOCENE_CAPITAL_PROBE"], 0, 1)
    raw, examples, _ = r.pack(tmp_path, False, roots=1)
    for item in examples:
        assert not item.row.y.any()
        assert not item.row.native.any()
        assert not item.row.counts
    t = raw["truth"]
    assert t.shape == (1, 3, 12, 6, 2, len(r.J))
    assert len(examples) == 3
    forecasts = np.zeros((1, 1, 3, 12, 6, len(r.inv.P)))
    forecasts[0, ..., r.inv.P["consumed"]] = t[..., r.J["consumed"]].mean(-1)
    summary = r.tables(dict(raw, methods=np.array(["oracle"]), predictions=forecasts))
    for key in (*r.BANDS, "all"):
        stats = summary[key]["performance"]["consumption"]["methods"]["oracle"]
        assert stats["within"] == stats["whole"] == 0
    bad = t.copy()
    bad[..., 0, 0, r.J["firstPeople"]] += 1
    with pytest.raises(ValueError, match="publication"):
        r.validate(dict(raw, truth=bad))


@pytest.mark.parametrize("fresh", [False, True])
def test_published_risk(fresh):
    name = "risk-fresh" if fresh else "risk"
    doc = json.loads((OUT / (name + ".json")).read_text())
    raw = old.arrays(OUT / (name + ".npz"))
    assert len(raw["truth"]) == 48
    assert doc["groups"] == r.tables(raw)
    assert doc["groups"]["all"]["decisions"] == 144
    if fresh:
        for k in ("native", "stock", "panel", "species"):
            np.testing.assert_array_equal(raw[k], old.arrays(OUT / "risk.npz")[k])
    else:
        assert len(raw["methods"]) == 34
