"""Public field arithmetic and the separate spatial transfer check."""

import json

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import uneven_report as f

u = f.u
p = f.p
d = f.d
out = f.r.OUTPUT


def test_decompose_field_exposure_without_changing_backbone():
    held = torch.ones(2, d.N, 6)
    local = p.ledger(torch.ones(2, 35 + len(d.PUBLIC)), torch.ones(2, d.N, len(d.d.ACTION_NAMES)))
    before = local.clone()
    controls = (local, torch.ones(2, d.N, 2))
    a, b, c, e = (p.join(held, controls, m) for m in (*p.COMPONENTS, "summary", "ledger"))
    assert torch.equal(a + b - c, e)
    assert torch.equal(before, local)
    assert a[:, :, 6:41].all() and not a[:, :, -52:-2].any()
    assert not b[:, :, 6:41].any() and b[:, :, -52:-2].all()
    with pytest.raises(ValueError, match="inspection"):
        d.run(None, 73, None, extra_inspection=[])


def test_unequal_fields_are_matched_by_total_and_native_opening():
    for i, scale in enumerate([np.ones(6), u.FACTORS, u.FACTORS[::-1]]):
        data = dict(
            slot=2,
            layout=i,
            potential=scale * 208,
            opening={"periods": [7, 8]},
            periods=[[7, 9]],
            source=dict(
                index=0,
                field=208,
                grass=20,
                species=u.g.HOLD[0],
                dairy=False,
                q=0.4,
                branches=[{}] * d.N,
            ),
        )
        u.fixture(data, 0, i, 208, 0, False)
        with pytest.raises(ValueError):
            u.fixture(dict(data, slot=0), 0, i, 208, 0, False)
        with pytest.raises(ValueError):
            u.fixture(dict(data, opening={"periods": [8, 9]}), 0, i, 208, 0, False)
        with pytest.raises(AssertionError):
            u.fixture(dict(data, potential=scale * 207), 0, i, 208, 0, False)


def test_identical_fields_can_hide_a_switch():
    raw = {
        "policies": np.array(["test"]),
        "compact": np.zeros((2, 37)),
        "state": np.zeros((2, 3)),
        "action": np.zeros((2, d.N, 4)),
        "group": np.zeros((u.ROOTS, 2, 1), int),
    }
    y = np.ones(raw["group"].shape) * 2
    y[:, 1] = -3
    table = f.compare(raw, y, np.zeros((1, *y.shape)), np.zeros_like(y), 0, 1)
    assert table["hidden"] == table["reversals"] == u.ROOTS
    assert table["change"]["over_one"] == u.ROOTS
    assert table["change"]["switch_equal_means"] == u.ROOTS
    assert table["change"]["same_flat_material"] == u.ROOTS
    assert table["change"]["mean"]["test"]["mae_same_means"] == 5
    assert table["floor"] == 1


def test_saved_field_components():
    doc = json.loads((out / (u.GRID + ".json")).read_text())
    for k, value in doc["reference"].items():
        assert d.checksum(out / k) == value
    source, old = (f.r.arrays(out / k) for k in u.SOURCES)
    raw = f.r.arrays(out / (u.GRID + ".npz"))
    assert len(doc["history"]) == 12
    for k, value in u.grid_report(raw, old, source).items():
        assert doc[k] == value


def test_saved_uneven_fields():
    doc = json.loads((out / (u.DEST + ".json")).read_text())
    for k, value in doc["reference"].items():
        assert d.checksum(out / k) == value
    methods = np.concatenate([f.r.arrays(out / k)["policies"] for k in doc["reference"]])
    raw = f.r.arrays(out / (u.DEST + ".npz"))
    for k, value in f.report(raw, methods).items():
        assert doc[k] == value
    raw["group"][0, 0, 0, 0, 0] = -1
    with pytest.raises(ValueError, match="layout"):
        f.check(raw, methods)
