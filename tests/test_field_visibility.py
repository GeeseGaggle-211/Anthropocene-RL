"""Check the identity of neighboring public decisions and the archived contrasts."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import field_visibility as v

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def village(*, productivity=1, food=1, cultivation=0.4, source="visible"):
    row = dict(
        Kind=7,
        Provenance=source,
        Fields=[
            dict(Name=k, Unit="band." + k, Value=value)
            for k, value in (
                ("productivity", productivity),
                ("food", food),
                ("cultivation", cultivation),
            )
        ],
    )
    return dict(
        view=dict(Entities=[row]), good=1, change=False, past=[], branches=[dict(tokens=[1])]
    )


def test_coarsen_only_visible_cultivated_values_without_mutating_the_query():
    q = village()
    original = copy.deepcopy(q)
    a, b, c = v.signatures(q)
    assert q == original
    assert v.signatures(village(food=2))[0] == a
    assert v.signatures(village(food=2))[1] != b
    assert v.signatures(village(productivity=2))[1] == b
    assert v.signatures(village(productivity=2))[0] != a
    assert v.signatures(village(productivity=4, food=0))[2] == c
    for kwargs in (dict(cultivation=0), dict(source="remembered")):
        assert v.signatures(village(**kwargs))[2] != v.signatures(village(food=0, **kwargs))[2]
    q["branches"][0]["tokens"].append(7)
    assert v.signatures(q)[2] != c


def test_stable_and_reversed_pairs():
    changes = dict(
        hide_food=np.array([[0, 0, 1, 1, 2, 3]]),
        hide_productivity=np.array([[0, 1, 1, 1, 2, 3]]),
        hide_both=np.array([[0, 0, 0, 0, 0, 1]]),
    )
    ids = np.array([[0, 1, 2, 2, 3, 4]])
    result = v.relations(ids, changes)
    assert [
        np.where(result[k])[1].tolist()
        for k in ("only_food", "only_productivity", "equal", "both", "other")
    ] == [[0], [1], [2], [3], [4]]
    with pytest.raises(ValueError, match="coarsening"):
        v.relations(ids, dict(changes, hide_food=ids * 0))
    y = np.array([[10.0, -5.0, -3.0, 4.0]])
    scores = np.array([[[2.0, -2.0, -2.0, 0.0]]])
    report = v.sensitivity(np.ones((1, 3), bool), y, scores, ["public"])
    assert report["switches"] == 2 and report["stable"] == 1
    assert report["mean"]["public"]["right"] == 0.5
    assert report["mean"]["public"]["false"] == 0


def test_published_mask_comparison():
    source = OUT / "crossover.npz"
    doc = json.loads((OUT / "field-visibility.json").read_text())
    assert doc["reference"] == v.checksum(source)
    computed = v.report(v.r.arrays(source), v.r.arrays(OUT / "field-visibility.npz"))
    assert dict(doc, **computed) == doc
    parts = [
        computed["comparisons"][k]
        for k in ("only_food", "only_productivity", "equal", "both", "other")
    ]
    assert sum(s["pairs"] for s in parts) == 1792
    assert sum(s["switches"] for s in parts) == 184
    assert computed["comparisons"]["equal"]["switches"] == 6
    assert computed["floors"]["original"]["distinct"] == 872
