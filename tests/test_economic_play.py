"""A single acting policy yields the same requests as a batch of proposers."""

import json
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import economic_play_report as results

p = results.p
OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_economic_deployments_replay_with_unchanged_predecessors():
    paths = [OUT / f"{n}.json.gz" for n in ("economic-play", "wego", "anchor-play")]
    doc = json.loads((OUT / "economic-play.json").read_text())
    assert {f.name: results.checksum(f) for f in paths} == doc.pop("sha256")
    rows, old, controls = map(results.w.load, paths)
    assert len(rows) == len(results.w.ORIGINS) * len(p.TAGS)
    assert json.loads(json.dumps(results.summary(rows, old, controls))) == doc


def test_idle_and_material_count_once_within_gatherers():
    items = {"idle": 2, "labor/Gatherer": 8, "labor/Fisher": 2, "gather": 4.5}
    z = results.a.labor({"log": [{"audit": items}]})
    assert z["managed"] == 10
    assert z["assigned_gatherers"] == 0.8
    assert z["collecting"] == 0.45
    assert z["material_gathering"] == 0.15
    assert z["idle"] == 0.2
    assert z["fishing"] == 0.2
    with pytest.raises(ValueError):
        results.a.labor({"log": [{"audit": dict(items, idle=4)}]})


def test_all_initializations_have_named_ordinary_controls_and_matched_contrasts():
    names = [k for stage in p.STAGES.values() for k in stage]
    assert sorted(p.TAGS.values()) == sorted(names)
    for arm in p.g.p.a.ARMS:
        for left, right in results.comparisons(arm):
            for version in (left, right):
                for seed in p.p.d.TRAINING:
                    key = p.method(f"{version}_{seed}")
                    assert p.TAGS[key] == f"{version}_{seed}"
                    assert results.w.controller(key) == "economic-" + version


def test_matched_start_order_and_exclusion_of_unpaired_values():
    x = results.paired(np.array([[1, -3, 0], [0, 1, 2]]))
    assert x["by_origin"] == [[1, 0], [-3, 1], [0, 2]]
    assert x["increases"] == 3 and x["decreases"] == 1
    with pytest.raises(ValueError):
        results.paired(np.zeros((1, 2)))


def test_project_types_separate_maintenance_from_housing_and_construction():
    z = results.investments(
        dict(
            intervals=[
                dict(construction=dict(CivicMaintenance=2, CanalMaintenance=4, Housing=4, Pots=10)),
                dict(construction=dict(CivicMaintenance=1, CanalConstruction=8, Housing=0.1)),
            ]
        )
    )
    assert z["project_turns"] == 3 and z["maintenance_turns"] == 3
    assert z["Housing"] == 2 and z["CanalMaintenance"] == 1
    assert z["SanitationMaintenance"] == 0 and z["WeirConstruction"] == 0


def test_unchanged_controls_checked_before_scoring():
    experiments, prior = [], []
    for shape, t in results.w.ORIGINS:
        for tag in p.m.FIXED:
            view = dict(origin=dict(shape=shape, t=t), terminal="matched")
            key = next(k for k, v in p.a.NAMES.items() if v == tag)
            experiments.append(dict(**view, name=p.method(tag)))
            prior.append(dict(**view, name=key))
    assert results.parity(experiments, prior) == len(prior)
    experiments[0]["terminal"] = "other"
    with pytest.raises(ValueError, match="replay"):
        results.parity(experiments, prior)
