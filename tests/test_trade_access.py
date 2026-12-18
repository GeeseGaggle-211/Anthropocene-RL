"""Slot reassignment cannot alter the public requests under audit."""

import json
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import trade_access as audit

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_cyclic_short_and_repeated_choices():
    assert set(audit.orders("herd", 64)) == set(range(48))
    assert len(set(audit.orders("horizon", 32))) == 32
    trades = np.array([[[0, 4], [1, 3]], [[0, 6], [0, 6]]])
    result = audit.effect(trades, ("received", "people"), np.array([4, 6]))
    assert result["changed"] == 1 and result["original"]["people"] == 1.0
    assert result["ordinary"]["people"] == 0.875
    assert result["openings_trading"] == [0, 1]


def test_published_access():
    raw = audit.r.arrays(OUT / "access.npz")
    doc = json.loads((OUT / "access.json").read_text())
    assert doc["tables"] == audit.tables(raw, OUT)
    for k, x in audit.SOURCES.items():
        assert doc["source"][k] == audit.report.checksum(OUT / (x + ".npz"))
    other = dict(raw, horizon_choice=raw["horizon_choice"] + 1)
    with pytest.raises(AssertionError):
        audit.check(other, "horizon", {})
