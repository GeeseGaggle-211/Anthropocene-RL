"""Replay public action coverage from the distinct economic archives."""

import json
from pathlib import Path

from anthropocene_rl.three_graph import coverage as c


def test_order_skill_and_production_coverage():
    out = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"
    observed = c.assemble(out)
    assert observed == json.loads((out / "coverage.json").read_text())
    assert observed["labels"] == 78
    assert len(observed["work"]) == 20
    assert all(v["towns_two_turns"] > 0 for v in observed["work"].values())
    assert sum(v["positive"] > 0 for v in observed["work"].values()) == 10
    assert sum(v["requested"] > 0 for v in observed["work"].values()) == 19
    assert observed["actions"]["craft/WeirConstruction"]["towns"] == [213, 331]
    assert observed["actions"]["craft/WeirConstruction"]["fit"] == [0, 0]
    assert all(a > 0 and b > 0 for a, b in observed["hunts"].values())
    assert observed["skills"]["FishWeirs"]["towns_two_turns"] == 1503
    assert not any(observed["skills"]["Sailing"].values())
