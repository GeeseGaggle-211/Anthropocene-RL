"""Input dependencies, binding of competing projects and verified realization."""

import copy
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.decision_interface import Observation
from anthropocene_rl.three_graph import landscape_data as ld
from anthropocene_rl.three_graph import opportunity_report as common
from anthropocene_rl.three_graph import priority_report as priority
from anthropocene_rl.three_graph import route_probe as route
from anthropocene_rl.three_graph import supply_collect as collect
from anthropocene_rl.three_graph import supply_probe as p
from anthropocene_rl.three_graph import supply_report as report

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_only_local_deliveries_count_against_goal():
    root = {"focus": "Housing", "quantity": 10, "camp": 3}
    receipt = {"Camp": 3, "Good": "Housing", "Output": 5, "Requested": 10, "ExportOutput": 4}
    assert p.target(root, [receipt, {**receipt, "Camp": 4, "Output": 12}]) == [0.1, 1, 0, 0]
    assert p.target(root, [{**receipt, "ExportOutput": 5}]) == [0, 0, 0, 0]
    with pytest.raises(ValueError, match="wrong quantity"):
        p.target(root, [{**receipt, "Requested": 5}])
    with pytest.raises(ValueError, match="wrong quantity"):
        p.target(root, [{**receipt, "ExportOutput": 6}])


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native lab")
def test_input_orders_submit_identical_labor_and_record_all_limits():
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    cmd = ["dotnet", probe, "--landscape-supplies", "73", "Pangaea", "7", "1"]
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        root = json.loads(proc.stdout.readline())
        owner = root["owner"]
        key = hashlib.sha256(f"supplies/73/Pangaea/7/{owner}".encode()).digest()
        v = Observation.decode(root["view"])
        case = collect.script(v, key, True)
        assert case["focus"] == "Housing"
        assert set(case["slots"]) == set(p.SLOTS)
        programs = case["requests"]
        catalog = ld.Catalog(v)
        for q in programs:
            catalog.program(q, Counter())
        print(json.dumps(programs), file=proc.stdin, flush=True)
        result = json.loads(proc.stdout.readline())
        assert proc.wait() == 0

    def plan(name):
        q = programs[case["slots"][name]]
        return next(t for t in q["plans"] if t["Camp"] == case["camp"])

    full = plan("cell7")
    reverse = plan("reversed")
    assert full["Intent"] == reverse["Intent"]
    assert full["Extraction"] == reverse["Extraction"]
    assert full["Work"] == reverse["Work"][1:] + reverse["Work"][:1]
    assert sorted(full["Work"], key=lambda x: x["Good"]) == sorted(
        reverse["Work"], key=lambda x: x["Good"]
    )
    assert plan("ahead")["Intent"] == plan("compete")["Intent"]
    assert plan("food")["Work"] == []
    raw = dict(**case, **result, owner=owner, t=7, view_hash=p.signature(root["view"]))
    # Round-trip to normalize integer keys in the collection protocol.
    trial = p.encode(dict(root, native=result["native"]), json.loads(json.dumps(raw)), "Pangaea")
    assert trial.constraints["attempts"] > 0
    assert "objective/Housing" in trial.row.public
    assert torch.all((trial.row.y[:, 0] >= 0) & (trial.row.y[:, 0] <= 1))
    assert trial.row.y[case["slots"]["food"], 0] == 0
    corrupt = copy.deepcopy(raw)
    corrupt["funding"][case["slots"]["cell7"]].reverse()
    with pytest.raises(ValueError, match="priority"):
        p.encode(dict(root, native=result["native"]), corrupt, "Pangaea")


def test_verify_supply_curves_and_prediction_scores():
    raw = common.arrays(OUT / "supplies.npz")
    saved = json.loads((OUT / "supplies.json").read_text())
    assert tuple(raw["fields"]) == p.FIELDS and tuple(raw["slots"]) == p.SLOTS
    assert raw["truth"].shape == (raw["sizes"].sum(), len(p.FIELDS))
    assert np.isfinite(raw["forecasts"]).all()
    for size, lookup in zip(raw["sizes"], raw["action"], strict=True):
        assert set(lookup[lookup >= 0]) == set(range(size))
    for k, v in {**report.score(raw), **report.interventions(raw)}.items():
        assert saved[k] == v
    assert saved["groups"]["all"]["competing"] > 0
    assert set(raw["panel"].tolist()) == set(ld.SHAPES)
    assert all(
        f"{arm}_joint" in saved["groups"]["active"]["mean"] for arm in ("graph", "flat", "combined")
    )
    invalid = raw["action"].copy()
    invalid[0, 0] = -1
    with pytest.raises(ValueError, match="missing common"):
        report.interventions(dict(raw, action=invalid))


def test_priority_counts_and_displacement_are_from_the_same_owner_and_opening():
    raw = common.arrays(OUT / "supplies.npz")
    meta = common.arrays(OUT / "priority.npz")
    saved = json.loads((OUT / "priority.json").read_text())
    assert priority.report(raw, meta) == saved
    assert saved["greater"] == 49
    assert saved["zero"] == 112
    assert saved["mean"]["shared_material"]["sensitivity"] == pytest.approx(42 / 49)
    with pytest.raises(ValueError, match="different order panel"):
        priority.report(raw, dict(meta, pairs=meta["pairs"][::-1]))


def test_all_four_site_menus_are_accounted_for_and_respect_ceilings():
    raw = common.arrays(OUT / "routes.npz")
    saved = json.loads((OUT / "routes.json").read_text())
    result = route.evaluate(raw)
    assert result == {k: v for k, v in saved.items() if k != "sha256"}
    assert len(saved["cases"]) == 4 and saved["routes"] == 1115
    assert len(set(zip(raw["time"], raw["owner"], strict=True))) == 4
    assert result["positive"] <= result["admission"] <= result["unblocked"]
    assert all(x["original"] == 0 for x in result["cases"])
    idx = raw["ceiling"].argmax()
    limits = raw["limits"].copy()
    limits[idx, 0] = True
    with pytest.raises(ValueError, match="admission"):
        route.evaluate(dict(raw, limits=limits))
    with pytest.raises(ValueError, match="incomplete census"):
        route.evaluate(dict(raw, fill=raw["fill"][:-1]))
