"""Only the fit towns can set a probe. No hidden seller input or parameter changes."""

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import dagger_market_readout as r


@pytest.fixture(scope="module")
def subset():
    panel = r.market.load(r.d.DEFAULT_OUT, "fit")
    arrays = {k: v[:5].copy() for k, v in panel.b.items() if k not in ("offset", "edges")}
    return r.d.Panel(arrays, panel.edges[:5], panel.origin, True).check("fit")


@pytest.mark.parametrize("kind", r.d.KINDS)
def test_final_input_changes_without_leaking_labels_or_changing_weights(subset, kind, tmp_path):
    model, digest = r.load(tmp_path, "random", kind, 73)
    prior = {k: x.clone() for k, x in model.state_dict().items()}
    initial = r.features(model, "random", subset)
    altered = dict(subset.b)
    for name in (
        "ask",
        "y",
        "changed",
        "names",
        "step",
        "selected",
        "owner",
        "key",
        "group",
        "hashes",
    ):
        altered.pop(name)
    altered["key"] = np.arange(5)
    masked = r.d.Panel(altered, subset.edges, "", True)
    second = r.features(model, "random", masked)
    for j in range(len(r.TARGETS)):
        x = r.design(initial, j)
        assert x.shape == (5, 6, 128 if kind == "flat" else 160)
        np.testing.assert_equal(x, r.design(second, j))
        np.testing.assert_allclose(x[1], x[3])
        assert np.any(x[:, :, 0:] != 0) and not x[:, 0].any()
    for k, x in model.state_dict().items():
        torch.testing.assert_close(x, prior[k])
    assert digest == r.load(tmp_path, "random", kind, 73)[1]


def test_differences_are_anchored_and_columns_scaled_only_on_fit():
    a = np.arange(36, dtype=np.float64).reshape(2, 6, 3)
    a = r.delta(a)
    y = a[:, :, :2]
    w = r.linear(a, y)["w"]
    b = a.copy()
    b[:, :, 1] *= 100
    np.testing.assert_allclose(a @ w, b @ r.linear(b, y)["w"])
    with pytest.raises(ValueError, match="unanchored"):
        r.linear(a + 1, y)


def test_control_fit_is_limited_to_fit_towns(subset):
    data = r.features(None, "terms", subset)
    assert data[0].shape == (5, 6, 2)
    params = r.fit_probes(subset, data, "ridge", 73)
    assert r.apply(data, params, "ridge").shape == (5, 3, 2, 6)
    dev = r.market.load(r.d.DEFAULT_OUT, "dev")
    with pytest.raises(ValueError, match="split"):
        r.fit_probes(dev, r.features(None, "terms", dev), "ridge", 73)


def test_score_table_detects_extra_lines_and_altered_masks(tmp_path):
    path = tmp_path / "sample.csv"
    rows = [dict(id=3, value=None), dict(id=4, value=2.7)]
    r.fit.tables.write(path, rows)
    r.fit.tables.verify_rows(path, rows)
    with pytest.raises(ValueError):
        r.fit.tables.verify_rows(path, rows[:1])
    with pytest.raises(ValueError, match="different value"):
        r.fit.tables.verify_rows(path, [dict(id=3, value=0), rows[1]])
