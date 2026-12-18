"""Check signed decisions, passive food, exact replay and transfer predictions."""

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import herd_food as f

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_two_correct_directions_and_scarce_decisions():
    y = np.asarray([[4, -4], [-3, 3], [1, -1], [4, 9], [0, 1]])
    p = np.stack([y, -y, np.ones_like(y), np.zeros_like(y), np.tile([-5, 3], (5, 1))])
    out = f.cross(y, p, 1, np.array([True, False, False, False, True]), list("abcde"))
    assert out["changed"] == out["roots"] == out["identical"] == 2
    assert out["active"] == 3 and out["hidden"] == 1
    a, b, c, d, e = [out["mean"][k] for k in "abcde"]
    assert a["both"] == 1 and a["gap"] == 0
    assert b["both"] == c["both"] == d["both"] == 0
    assert e["both"] == 0.5 and e["false_flip"] == 1
    assert b["gap"] == 2 * d["gap"] == np.abs(y).mean()
    with pytest.raises(ValueError, match="unaligned"):
        f.cross(y, p, 1, np.array([True]), list("abcde"))


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="native inputs")
def test_inputs_and_native_flows_match():
    def one(flag):
        cmd = ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], flag, "73", "1"]
        return json.loads(subprocess.check_output(cmd).splitlines()[0])

    before, after = one("--herds"), one("--herd-food")
    row, flows = f.decode(before, after)
    assert row == f.h.d.decode(before, labelled=False)
    assert flows.shape == (49, len(f.h.FIELDS))
    after["source"]["index"] = -1
    with pytest.raises(ValueError, match="different decision"):
        f.decode(before, after)
    after["source"] = copy.deepcopy(before)
    after["periods"][1][0]["marine"] += 100
    with pytest.raises(ValueError, match="unreconciled"):
        f.decode(before, after)


def test_both_sources_and_archives():
    doc = json.loads((OUT / "herd-food.json").read_text())
    baseline = f.r.arrays(OUT / "herds.npz")
    raw = f.r.arrays(OUT / "herd-food.npz")
    assert doc["reference"] == f.checksum(OUT / "herds.npz")
    assert doc["offers"]["programs"] == 98304
    assert len(raw["policies"]) == 42
    for k, v in f.report(baseline, raw).items():
        assert doc[k] == v
    assert doc["herds"]["original"]["fields_herd_away_vs_farm"]["changed"] == 802
    source = json.loads((OUT / "herds.json").read_text())["sections"]["all"]["mean"]
    for k, v in doc["herds"]["sections"]["all"]["mean"].items():
        assert v["local"] == source[k]["menu"] and v["bid"] == source[k]["price"]
    broken = dict(raw, truth=raw["truth"].copy())
    broken["truth"][..., 0] += 2
    with pytest.raises(AssertionError):
        f.check(baseline, broken)


@pytest.mark.skipif(not os.getenv("RUN_HERD_FOOD_REPLAY"), reason="complete source replay")
def test_all_herd_flows_replay():
    cmd = [
        "dotnet",
        os.environ["ANTHROPOCENE_CAPITAL_PROBE"],
        "--herd-food",
        "83",
        str(f.cattle.HELD),
    ]
    doc = json.loads((OUT / "herd-food.json").read_text())
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        digest = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        assert proc.wait() == 0
    assert digest == doc["sha256"]
