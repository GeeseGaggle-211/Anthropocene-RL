"""Verify paired crews, lagged settlements, skills and unseen offers on the sailing engine."""

import copy
import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import maritime_probe as m
from anthropocene_rl.three_graph import maritime_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def assemble(raw, scores):
    parts = [r.outcomes(x, raw) for x in scores.values()]
    raw.update(
        policies=np.array(list(scores)), **{k: np.stack([z[k] for z in parts]) for k in parts[0]}
    )
    return r.report(raw)


def test_conflicting_price_and_conditional_discovery(monkeypatch):
    monkeypatch.setattr(m, "N", 2)
    flags = np.tile(np.arange(16), 2)
    market = np.repeat([0, 1], 16)
    fields = np.array(m.FIELDS)
    truth = np.zeros((32, m.PICKS, m.BIDS, len(fields)))
    truth[:, 4, :, 0] = 7
    truth[flags & 1 == 0, 2, :, r.COL["Sailing"]] = 1
    truth[market == 0, :, 1:, r.COL["received_food"]] = 3
    truth[market == 1, :, 1:, r.COL["received_pots"]] = 4
    truth[:, :, 1:, r.COL["paid"]] = 2
    high = truth.copy()
    high[:, :, 1:, r.COL["paid"]] = 8
    raw = dict(
        truth=truth,
        high=high,
        fields=fields,
        market=market,
        flags=flags,
        native=truth[:, 0, 0],
        flows=np.zeros((32, 1, 1, 3, 8)),
        closed=np.zeros(32),
    )
    result = assemble(raw, {"oracle": truth, "base_73": truth, "base_79": truth * 0})
    assert result["choices"]["all"]["methods"]["oracle"]["crew"] == 0
    assert result["choices"]["novel"]["methods"]["base"]["crew"] == 3.5
    assert result["skills"]["Sailing"]["openings_with_choice"] == 16
    assert result["skills"]["Sailing"]["models"]["base"]["discovery_hit"] == 0.5
    assert result["skills"]["Netmaking"]["models"]["base"]["discovery_hit"] is None
    for market, bound, incorrect in (("Food", 0.75, 3), ("Pots", 1, 2)):
        terms = result["offers"][market]["0.75"]
        assert terms["bound"] == bound and terms["conflict"] == 160
        assert terms["methods"]["oracle"]["expensive"] == incorrect
        assert terms["methods"]["oracle"]["ordinary"] == 0
    raw["high"][2, 0, 0, 3] = 1
    with pytest.raises(ValueError, match="opt out"):
        r.report(raw)


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_COASTAL_PROBE"), reason="native coastal fixture")
def test_native_crew_technology_and_trade_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "N", 2)
    for flag, name in [("--market", "83"), ("--supplier", "high-83")]:
        data = subprocess.check_output(
            ["dotnet", os.environ["ANTHROPOCENE_COASTAL_PROBE"], flag, "83", "2"]
        )
        with gzip.open(tmp_path / (name + ".jsonl.gz"), "wb") as f:
            f.write(data)
    samples, raw = r.trials(tmp_path)
    assert len(samples) == 32
    result = assemble(raw, {"oracle": raw["truth"]})
    assert all(
        result["receipts"][k] > 0 for k in ("offshore", "received_pots", "received_food", "dairy")
    )
    assert result["choices"]["novel"]["methods"]["oracle"]["crew"] == 0
    assert result["trade_food_nonzero"] == 0
    assert result["closed"] == 960
    row = next(m.records(tmp_path, 83))
    with pytest.raises(ValueError, match="unbalanced"):
        m.bind(
            samples[0].view,
            row["view"]["Population"],
            "Food",
            dict(row["actions"][0], Crew=[0] * 6),
        )
    broken = copy.deepcopy(row)
    broken["outcomes"][0][1]["offshore"] = 1000000
    with pytest.raises(ValueError):
        m.decode(broken)
    broken = copy.deepcopy(row)
    broken["outcomes"][1][0]["FoodReceived"] += 1
    with pytest.raises(ValueError, match="future offer"):
        m.decode(broken)
    # A withheld alternative, fixture ID or realized production may never be a feature.
    row["closed"] = None
    row["i"] += 1
    row["outcomes"][1][2]["stock"] += 1
    x = m.decode(row)
    assert x.public == samples[0].public and x.view == samples[0].view
    assert x.flat == samples[0].flat and not x.y.equal(samples[0].y)


def test_coastal_archives_recompute():
    raw = r.r.arrays(OUT / "coastal-market.npz")
    doc = json.loads((OUT / "coastal-market.json").read_text())
    assert len(raw["policies"]) == 42 and len(doc["training"]) == 18
    for k, x in r.report(raw).items():
        assert doc[k] == x
    assert doc["proposals"] == 15360
    assert doc["closed"] == 7680
    assert doc["choices"]["novel"]["states"] == 160
    assert doc["offers"]["Food"]["0.75"]["conflict"] > 0
    assert doc["trade_food_nonzero"] == 0
    assert np.all(raw["flows"][..., 0] <= raw["flows"][..., 1] + 1e-5)


@pytest.mark.skipif(not os.getenv("RUN_MARITIME_REPLAY"), reason="full coastal replay")
@pytest.mark.parametrize(
    ("flag", "s"), [("--market", 73), ("--market", 79), ("--market", 83), ("--supplier", 83)]
)
def test_native_coastal_replay(flag, s):
    doc = json.loads((OUT / "coastal-market.json").read_text())
    name = ("high-" if flag == "--supplier" else "") + str(s) + ".jsonl.gz"
    cmd = ["dotnet", os.environ["ANTHROPOCENE_COASTAL_PROBE"], flag, str(s), str(m.N)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        digest = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        assert proc.wait() == 0
    assert digest == doc["sha256"][name]
