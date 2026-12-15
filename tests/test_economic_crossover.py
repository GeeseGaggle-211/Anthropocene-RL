"""Causal reversals in the presence of coarse public measurements."""

import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import gradient_probe as g
from anthropocene_rl.three_graph import gradient_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_information_bound_keeps_multiplicity_and_prices_separate():
    x = np.array([[4.0, 0.0], [1.0, 2.0], [0.0, 7.0], [9.0, 1.0]])
    groups = np.array([0, 0, 0, 1])
    # A common action earns nine across the first three instead of thirteen.
    assert r.lower_bound(x, groups) == 1
    by_job = np.stack([x, x * 4], 1)
    assert r.lower_bound(by_job, groups) == pytest.approx(2.5)
    assert r.lower_bound(x, np.arange(4)) == 0
    with pytest.raises(ValueError, match="unmatched"):
        r.lower_bound(x, np.array([1, 1, 1, 2]))


def test_hidden_reversal_cannot_be_forecast_from_public_information():
    x = np.array([[10.0, -12.0, -40.0], [20.0, 16.0, -25.0]])
    groups = np.array([[0, 0, 1], [2, 2, 3]])
    band = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]])
    q = r.compare(
        [10, 50, 200],
        x,
        np.array([[[-2.0, -2.0, -2.0], [9.0, 9.0, -4.0]]]),
        band,
        ["public"],
        groups,
    )
    assert q["hidden"] == 1 and q["reversals"] == 2 and q["starts"] == 2
    assert q["floor"] == pytest.approx(10 / 6)
    assert q["mean"]["public"]["both"] == 0.5
    assert q["mean"]["public"]["false_flip"] == 0
    assert q["mean"]["public"]["excess"] == 0
    with pytest.raises(ValueError, match="hidden"):
        r.compare([10, 50, 200], x, x[None], band, ["leak"], groups)


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="native inspection inputs")
def test_grid_keeps_order_quantities_fixed(tmp_path):
    path = tmp_path / "grid.gz"
    with gzip.open(path, "wb") as f:
        cmd = ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], "--herd-gradient", "83", "1"]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
            for line in proc.stdout:
                f.write(line)
            assert proc.wait() == 0
    rows, raw = g.read(path, n=1)
    assert raw["group"].size == 64 and 1 < len(rows) < 64
    with gzip.open(path, "rt") as f:
        item = json.loads(next(f))
    q = item["source"]
    before = g.public_key(q)
    fixed = json.dumps(g.orders(q))
    q["field"] += 77
    q["branches"][0]["y"]["people"] += 11
    assert before == g.public_key(q)
    q["branches"][0]["tokens"][0]["x"][0] += 1
    assert before != g.public_key(q) and fixed != json.dumps(g.orders(q))
    a, b = g.rank(np.zeros((len(rows), g.N)), np.ones((len(rows), g.N)), len(rows))
    raw.update(scores=a[None], bids=b[None], policies=np.array(["fixed"]))
    r.validate(raw)
    y = raw["truth"][..., r.J["complete"]].astype(float).mean(-1)
    result = r.offer_loss(raw, y)
    assert result["public_records"] == len(rows)
    assert result["mean"]["fixed"]["excess"] >= 0


def test_published_crossover_reconstruction():
    raw = r.r.arrays(OUT / "crossover.npz")
    earlier = OUT / "herd-food.npz"
    doc = json.loads((OUT / "crossover.json").read_text())
    assert len(raw["policies"]) == 85
    assert doc["reference"] == g.checksum(earlier)
    assert doc["sha256"] == str(raw["digest"])
    for k, x in r.report(raw, r.r.arrays(earlier)).items():
        assert doc[k] == x
    assert doc["decisions"]["states"] == 2048
    raw["bids"][0, 0, 0] = 3
    with pytest.raises(ValueError, match="invalid crossover"):
        r.validate(raw)


@pytest.mark.skipif(not os.getenv("RUN_CROSSOVER_REPLAY"), reason="full replay")
def test_native_replay():
    cmd = [
        "dotnet",
        os.environ["ANTHROPOCENE_CAPITAL_PROBE"],
        "--herd-gradient",
        "83",
        str(g.STARTS),
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        result = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        assert proc.wait() == 0
    assert result == json.loads((OUT / "crossover.json").read_text())["sha256"]
