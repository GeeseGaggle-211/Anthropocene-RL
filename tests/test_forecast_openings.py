"""Isolate access to settlement forecasts and the choice of the first joint order."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import forecast_switches as s

op = s.op
OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_all_opening_submissions_are_bound_to_public_variants():
    doc = json.loads((OUT / (s.KEY + ".json")).read_text())
    assert s.replay(OUT) == doc
    cells = doc["panels"]
    assert cells["all"]["menus"]["owners"] == 193
    early = cells["unserved"]
    assert early["menus"]["owners"] == early["menus"]["same_menu"] == 33
    assert early[op.f.FOLDER] == early[op.f.ANCHORED]
    for rule in early["generator"].values():
        assert rule["program"] == rule["plans"] == rule["ordinary"] == 0
    for source in op.TREATMENTS:
        for choice in cells["all"][source].values():
            if "program" in choice:
                assert (
                    0
                    <= choice["staffing"]
                    <= choice["plans"]
                    <= choice["program"]
                    <= choice["actions"]
                )
                assert 0 <= choice["ordinary"] <= choice["program"]
            else:
                assert 0 <= choice["changed"] <= choice["booked"]


def test_balance_of_requested_staff_and_public_estimates():
    data = json.loads((OUT / (s.access.KEY + ".json")).read_text())
    assert data["access"]["6"] == dict(
        owners=48,
        residents=2206,
        people=3919,
        enabled=15,
        no_residents=0,
        no_capability=33,
        no_parties=0,
        unserved_people=2664,
    )
    assert data["menus"]["fit"]["unserved"] == 88
    assert data["menus"]["held"]["unserved"] == 69
    for root in data["evidence"]:
        for entries in root["actors"].values():
            assert (
                sorted(
                    k
                    for k, item in entries["homes"].items()
                    if item["population"] > 0 and any(item[n] for n in s.access.FLAGS)
                )
                == entries["eligible"]
            )
    table, z = op.read(OUT)
    assert len(table) == 2 * len(op.wr.ORIGINS)
    assert z.shape == (8994, 84)
    cell = next(x for q in table for x in q["cells"] if x["queries"] > 0)
    plan = cell["orders"][cell["slots"][0]]
    x = copy.deepcopy(plan)
    x["plans"][0]["Intent"]["Assignments"][0]["Population"] += 1
    with pytest.raises(ValueError, match="staffing"):
        s.description(x, cell["staff"])
    with pytest.raises(ValueError, match="score"):
        op.validate(table, z[:-1])
    with pytest.raises(ValueError, match="repeated"):
        op.validate(table[::-1], z)
    with pytest.raises(ValueError, match="estimate"):
        op.cell_check(dict(cell, queries=cell["queries"] + 1))
    broken = copy.deepcopy(data["evidence"])
    broken[0]["actors"].popitem()
    with pytest.raises(ValueError, match="owner"):
        s.access.summary(table, broken)


def test_replay_checks_request_and_exact_owner_trace():
    table, z = op.read(OUT)
    source = op.TREATMENTS[0]
    root = table[0]
    n = sum(len(x["orders"]) for x in root["cells"])
    all_decisions = list(op.emit([root], z[:n]))
    assert len(all_decisions) == len(op.f.POLICIES)
    for (_, _, method), (digest, meta) in all_decisions:
        fields = dict(requests=digest, metadata=meta)
        current = dict(name=method, log=[fields])
        op.check(current, source, (digest, meta))
        with pytest.raises(ValueError, match="differs"):
            op.check(current, source, ("changed", meta))
        assert s.play.metadata(current, source)["owners"] == len(root["cells"])
    first = next(iter(meta.values()))
    broken = copy.deepcopy(first)
    broken["probability"] = np.nan
    bad = dict(name=method, log=[dict(metadata={"0": broken})])
    with pytest.raises(ValueError, match="choice"):
        s.play.metadata(bad, source)


def test_no_projection_does_not_mean_no_decision_or_people():
    v = dict(
        sizes=np.array([2, 3]),
        preview=np.array([[0], [0], [0], [1], [0]]),
        truth=np.zeros((5, len(op.d.FIELDS))),
    )
    v["truth"][[1, 4], op.d.FIELDS.index("first_food")] = [0.5, 1.0]
    v["truth"][0, op.d.FIELDS.index("first_people")] = 1e-8
    assert s.access.variation(v) == dict(
        openings=2, unserved=1, changed=dict(first_people=0, first_food=1, first_missing=0)
    )
