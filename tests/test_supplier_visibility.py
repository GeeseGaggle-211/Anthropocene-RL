"""Row-level checks on identifying changes in acceptable bids."""

import json
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import supplier_visibility as v

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_first_max_changes_do_not_imply_different_quotes_are_required():
    value = np.array([[[[2.0, 2.0, 0.0], [2.0, 1.0, 0.0]], [[0.0, 2.0, 2.0], [0.0, 3.0, 2.0]]]])
    _, different, common = v.q.conflicts(value)
    assert different.tolist() == [[False, True]]
    # The middle bid loses one on the first path and zero on the other.
    assert common.tolist() == [[0.0, 0.5]]
    with pytest.raises(ValueError, match="unpaired"):
        v.q.conflicts(value[:, 0])


def test_public_memory_limits_and_archive():
    source = OUT / "supplier.npz"
    raw = v.s.r.arrays(source)
    doc = json.loads((OUT / "supplier-visibility.json").read_text())
    responses = json.loads((OUT / "supplier-response.json").read_text())
    assert doc["reference"] == responses["reference"] == v.s.checksum(source)
    assert doc["sha256"] == json.loads((OUT / "supplier.json").read_text())["sha256"]["83"]
    same = np.asarray(doc["same"])
    results = v.report(raw, same)
    assert doc["results"] == results
    assert results["hidden"] == 85 and results["incompatible"] == 88
    assert v.q.report(raw) == responses["tables"]
    same[0, 0, 0] = False
    with pytest.raises(ValueError, match="unpublished"):
        v.report(raw, same)
