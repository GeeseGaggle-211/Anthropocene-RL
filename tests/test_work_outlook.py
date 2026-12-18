"""Keep quantity estimates separate from native receipts and actual labor choices."""

import json
import os
from copy import deepcopy

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import work_outlook_report as report

m, b, q = report.m, report.b, report.q
d, c, w = b.d, b.c, b.w
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def test_split_pots_and_public_midpoint():
    x = np.zeros((2, 2, len(d.GOODS), 6))
    x[0, 0, b.POT[0]] = [3, 4, 0, 4, 1, 2]
    x[0, 0, b.POT[1]] = [1, 4, 0, 4, 1, 2]
    x[0, 0, d.GOODS.index("WeirConstruction")] = [2, 2, 2, 4, 1, 2]
    x[1, 0, b.POT[1]] = [5, 5, 0, 8, 12, 23]
    features, mid = b.bands(x)
    np.testing.assert_array_equal(mid[0, 0], [0, 3, 1, 2, 0, 1, 1, 1])
    assert np.isclose(mid[1, 0, 3], 0.8)
    assert not features[:, 1].any()
    broken = x.copy()
    broken[0, 0, b.POT[0], 2] += 1
    with pytest.raises(AssertionError):
        b.bands(broken)
    with pytest.raises(ValueError, match="invalid request"):
        bad = x.copy()
        bad[0, 0, 0, 4:] = 4
        b.bands(bad)


def test_request_control_sees_no_estimate_or_outcome():
    n = 2
    x = np.zeros((n, 2, len(d.GOODS), 6))
    x[0, 0, 0] = [2, 2, 0, 3, 1, 2]
    x[1, 0, 0] = [2, 2, 0, 0, 0, 0]
    features, mid = b.bands(x)
    raw = dict(
        bands=features,
        rule_mid=mid,
        truth=np.zeros_like(mid),
        state_test=np.zeros((2, 1), np.float32),
        order_test=np.zeros((2, 2, 1), np.float32),
        links=np.zeros((2, 2, 2), np.float32),
        people=np.zeros((2, 1), np.float32),
        sizes=np.array([2]),
    )
    empty, z = m.additional(raw, "none")
    assert not empty.any() and not z.any()
    known, z = m.additional(raw, "request")
    assert not z.any() and known.count_nonzero() == 6
    torch.testing.assert_close(known[0], known[1])
    seen, z = m.additional(raw, "bands")
    assert not z.any() and not torch.equal(seen[0], seen[1])
    touch, base = m.inputs(raw, "test", "correction")
    assert np.isclose(base[0, 0, 3], 0.375)
    np.testing.assert_allclose(touch["y"].numpy() + base, 0)
    for treatment in m.SEEN:
        x1, r1 = m.inputs(raw, "test", treatment)
        x2, r2 = m.inputs(dict(raw, truth=np.ones_like(mid) * 100), "test", treatment)
        torch.testing.assert_close(x1["x"], x2["x"])
        np.testing.assert_array_equal(r1, r2)
    with pytest.raises(ValueError):
        m.additional(raw, "private")


def test_packages_bound_to_requested_account_and_camp():
    request = dict(plans=[dict(Camp=6, Work=[dict(Good="Cloth", Quantity=2)])])
    menu = dict(shift=1, plan=0, requests=[request], index=[[0]], camp=6)
    reply = [[dict(Camp=6, items=dict(Cloth=[1, 3, 4, 5, 6, 7, 8, 9]))]]
    ok = w.public_rows(menu, reply)
    np.testing.assert_array_equal(ok[0, 0, d.GOODS.index("Cloth")], [2, 2, 1, 3, 6, 7])
    with pytest.raises(ValueError, match="wrong forecast"):
        w.public_rows(dict(menu, camp=7), reply)
    with pytest.raises(ValueError, match="non-public"):
        w.public_rows(menu, [[dict(**reply[0][0], realized=3)]])


@pytest.mark.skipif(not PROBE, reason="native order projection")
def test_replay_matching_opening_and_no_fit_on_inspection(tmp_path, monkeypatch):
    common, crew, delivery, path = [
        tmp_path / k for k in ("common", "crew", "delivery", "fulfillment")
    ]
    common.mkdir()
    path.mkdir()
    seed = 73
    town = c.u.TOWN
    monkeypatch.setitem(c.u.COUNT, seed, 1)
    c.u.settle(common, PROBE, seed, n=1)
    c.collect(crew, PROBE, seed, town)
    c.collect(delivery, PROBE, seed, town, supplies=True)
    w.prepare(path, PROBE, seed, town)
    w.resolve(path, PROBE, seed, town)
    ((example, amounts),) = list(b.samples(path, seed, town))
    assert amounts.shape[1] == 4
    public = b.r.arrays(w.filename(path, seed, town))["public"]
    np.testing.assert_array_equal(public[..., 0], amounts[..., 0])
    assert not public[:, 1].any()
    items = deepcopy(example[1])
    with pytest.raises(ValueError, match="fitting only"):
        w.practice(items, 83, town, 0, 2)
    with pytest.raises(ValueError, match="training forecasts"):
        w.resolve(path, PROBE, 83, town)


def test_calibration_uses_one_pottery_account_per_requesting_opening():
    x = np.zeros((5, 1, len(d.GOODS), 6))
    x[:, 0, b.POT[0]] = [2, 4, 0, 4, 0, 0]
    x[:, 0, b.POT[1]] = [2, 4, 0, 4, 0, 0]
    y = np.zeros((5, 1, len(d.GOODS), len(d.VALUES)))
    y[:2, 0, b.POT, d.VALUES.index("Output")] = 1
    stats = report.accounts(x, y, np.array([2, 3]), np.array([True, True]))
    assert list(stats) == ["Pots"]
    assert stats["Pots"]["requests"] == 2
    assert stats["Pots"]["projected"] == 0.5
    assert stats["Pots"]["actual"] == 0.25
    assert stats["Pots"]["unrealized"] == 0.5
    assert stats["Pots"]["covered"] == 1


def test_saved_requests_and_receipt_level_choice_losses():
    source = b.r.OUTPUT / "delivery.npz"
    base = b.r.arrays(source)
    doc = json.loads((b.r.OUTPUT / f"{report.KEY}.json").read_text())
    raw = b.r.arrays(b.r.OUTPUT / f"{report.KEY}.npz")
    assert doc["reference"] == d.d.core.checksum(source)
    assert len(doc["history"]) == len(q.SEEDS) * len(q.ARMS) * len(m.SEEN) * 2
    assert len(doc["rankers"]) == 42
    for k, v in report.summary(raw, base).items():
        assert doc[k] == v
    with pytest.raises(ValueError, match="unmatched"):
        report.summary(dict(raw, methods=raw["methods"][::-1]), base)
