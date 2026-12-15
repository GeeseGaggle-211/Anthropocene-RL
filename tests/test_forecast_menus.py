"""The public reference is a feature, never an implicit extra action."""

import json

import numpy as np
import pytest

from anthropocene_rl.three_graph import forecast_report as f

c = f.c


def test_generated_hunt_compares_by_request():
    fresh = {"orders": [], "plans": [], "hunts": {2: 0, 10: 1}}
    stored = json.loads(json.dumps(fresh))
    assert f.reference_match(fresh, stored)
    stored["hunts"]["2"] = 1
    assert not f.reference_match(fresh, stored)


def fixture():
    n = len(c.METHODS)
    ids = np.zeros(n, dtype=int)
    for i, end in enumerate(c.ENDS):
        ids[end - 1] = i + 1
    k = len(f.d.GOALS)
    return dict(
        fields=np.array(f.d.GOALS),
        methods=np.array(c.METHODS),
        limits=np.array([[2, 3, 4]]),
        ids=ids[None, :],
        native=np.ones((1, k)),
        reference=np.array([4]),
        owner=np.array([2]),
        t=np.array([8]),
        panel=np.array(["Archipelagos"]),
        population=np.array([5]),
        receipt_disagreements=np.array([1]),
        truth=np.repeat(np.array([[2.0], [3.0], [5.0], [1.0]]), k, axis=1),
        score=np.repeat(np.array([[[0.0], [2.0], [2.0], [3.0]]]), k, axis=2),
        names=np.array(["selector"]),
        physical=np.array([False]),
    )


def test_additional_opportunity_can_coexist_with_worse_decisions():
    raw = fixture()
    assert len(set(c.METHODS)) == len(c.METHODS)
    doc = f.report(raw)
    assert doc["receipt_disagreements"] == 1
    prior, extended, wide = [doc["levels"][v]["all"] for v in c.LEVELS]
    np.testing.assert_allclose(prior["achieved"], 3)
    np.testing.assert_allclose(extended["achieved"], 4)
    np.testing.assert_allclose(extended["ceiling_gain"], 2)
    np.testing.assert_allclose(wide["ceiling_gain"], 0)
    np.testing.assert_allclose(wide["gain"], -3)
    np.testing.assert_allclose(wide["hurts"], 1)
    raw["ids"][0, 0] = 3
    with pytest.raises(ValueError, match="non-nested"):
        f.report(raw)
