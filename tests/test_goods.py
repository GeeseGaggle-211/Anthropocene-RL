"""A partner-side intervention must never select a different public proposal."""

import json
import os

import numpy as np
import pytest

from anthropocene_rl.three_graph import goods_report as q

c = q.c
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def test_one_decision_for_conflicting_high_offers():
    # Different goods reward opposite bids. Equal predictions preserve both.
    y = np.array([[[[1.0, 4.0]], [[6.0, 1.0]]]])
    z = np.array([[[[2.0, 1.0]]], [[[3.0, 3.0]]], [[[2.0, 4.0]]]])
    weights = q.weights(np.array([0]), 2)
    v = q.regret(y, z, weights["balanced"])
    assert v["informed"].item() == 5 and v["common"].item() == 3.5
    assert v["ambiguity"].item() == 1.5
    np.testing.assert_array_equal(v["loss"][:, 0, 0], [0, 0.5, 1])
    np.testing.assert_array_equal(q.regret(y, z, weights["original"])["loss"][:, 0, 0], [3, 1.5, 0])
    np.testing.assert_array_equal(q.regret(y, z, weights["other"])["loss"][:, 0, 0], [0, 2.5, 5])
    with pytest.raises(ValueError):
        q.regret(y, z, weights["other"] * 2)


@pytest.mark.skipif(not PROBE, reason="direct simulation")
def test_same_buyer_works_at_every_offer(tmp_path):
    common = tmp_path / "common"
    units = tmp_path / "units"
    common.mkdir()
    units.mkdir()
    c.c.u.settle(common, PROBE, 83, n=1)
    c.c.emit(units, PROBE, 83, n=1)
    raw = c.collect(tmp_path / "goods", PROBE, n=1)
    base = q.unit.cases(list(c.p.read(units, 83, n=1)), False)
    q.validate(raw, base, False)
    assert raw["truth"].shape == (1, 9, 12, 4, len(c.FIELDS))
    assert raw["mastery"][0, :5].all()
    corrupted = raw["truth"].copy()
    corrupted[0, 1, 0, 0, q.Y["first_food"]] += 1
    with pytest.raises(AssertionError):
        q.validate(dict(raw, truth=corrupted), base, False)


def test_published_supplier_swaps():
    out = q.r.OUTPUT
    data = q.r.arrays(out / "goods.npz")
    other = {k: data.get("fresh_" + k, v) for k, v in data.items() if not k.startswith("fresh_")}
    doc = json.loads((out / "goods.json").read_text())
    base = q.r.arrays(out / "inventory.npz")
    ix = q.validate(data, base, False)
    q.validate(other, q.r.arrays(out / "inventory-fresh.npz"), True)
    assert q.direct_results(other, ix) == doc["direct"]
    assert q.rank(data, base, ix) == doc["price"]
    assert doc["decisions"] == 144 and doc["suppliers"] == 9
