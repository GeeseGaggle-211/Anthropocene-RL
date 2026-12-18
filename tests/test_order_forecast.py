"""Competing recipes, common inputs and exact reproduction of graded return comparisons."""

import json

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import order_forecast_report as f

d, p = f.d, f.p


def resource(kind, qty, stock, used=0, made=0, alternative=False):
    v = np.zeros(d.p.DIM)
    v[kind] = 1
    v[3] = int(alternative)
    v[[4, 5, 11, 12]] = np.log1p([qty, stock, used, made])
    return v


def test_optional_materials_and_tools_not_charged_as_required():
    optional = [resource(0, 3, 0, alternative=True), resource(2, 1, 0)]
    _, hint = d.account(optional)
    np.testing.assert_allclose(hint, [1, 1, 1])
    labor = [resource(1, 8, 4, used=3), resource(1, 8, 2)]
    rows = [*optional, *labor, resource(0, 10, 5, used=3, made=2)]
    ledger, projected = d.account(rows)
    np.testing.assert_allclose(projected, [0.4, 0.375, 0.375])
    np.testing.assert_allclose(ledger, d.account(rows[::-1])[0])
    _, depleted = d.account([resource(0, 4, 1, used=6), *labor])
    np.testing.assert_allclose(depleted, [0, 0.375, 0])
    with pytest.raises(ValueError, match="requirement"):
        d.account([resource(0, 0, 0)])
    with pytest.raises(ValueError, match="order size"):
        d.physical([3, 4], [1, 0])


def test_magnitude_ablation_and_pair_exchange():
    x = dict(
        ledger=np.arange(12).reshape(1, 2, 6),
        coverage=np.array([[[1, 0.94, 0.94, 0.2, 1, 0.2], [0.79, 0.9, 0.79, 0.5, 1, 0.5]]]),
        truth=np.full((1, 2, 4), np.nan),
    )
    rough = d.visible(x, "rough")
    sign = d.visible(x, "direction")
    np.testing.assert_array_equal(rough[0, 0, -6:], [0.25, 0, 0.25, 0.25, 0, 0.25])
    np.testing.assert_array_equal(rough[0, 0, -12:-6], [1, 1, 1, -1, 0, -1])
    for view in ("rough", "continuous"):
        np.testing.assert_array_equal(p.features(view, x, None, mute=True), sign)
    assert (d.visible(x, "frozen") == 0).all()
    for view in d.VIEWS:
        np.testing.assert_array_equal(
            d.visible({k: v[:, ::-1] for k, v in x.items()}, view), d.visible(x, view)[:, ::-1]
        )
    with pytest.raises(ValueError):
        p.features("ledger", x, None, mute=True)
    x["coverage"][0, 0, 0] = 1.1
    with pytest.raises(ValueError, match="invalid public"):
        d.visible(x, "rough")


def test_shared_decoding_centered_effect_and_split_lock():
    rng = torch.Generator().manual_seed(79)
    x = torch.randn(21, 2, 8, generator=rng)
    y = torch.randn(21, 2, len(d.COLUMNS), generator=rng)
    m = p.Returns(p.scale(x, y))
    loss = m.loss(x, y)
    loss.sum().backward()
    assert torch.isfinite(loss).all()
    assert all(torch.isfinite(q.grad).all() for q in m.parameters())
    a, b = m.predict(x)
    level, effect = m.predict(x.flip(1))
    torch.testing.assert_close(a.flip(1), level)
    torch.testing.assert_close(b.flip(1), effect)
    torch.testing.assert_close(b.sum(1), torch.zeros_like(b[:, 0]), atol=1e-6, rtol=0)
    for split, seed in (("held", 73), ("fit", 83)):
        with pytest.raises(ValueError, match="fitting stream"):
            p.train(None, dict(split=split), seed)


def test_replay_original_forecasts_retains_pair_identity():
    source = dict(
        policies=np.array(["B", "A"]), delta=np.arange(4).reshape(2, 2), cases=np.arange(2)
    )
    rev = dict(source, policies=source["policies"][::-1], delta=source["delta"][::-1])
    d.replay_check(source, rev)
    with pytest.raises(AssertionError):
        d.replay_check(source, dict(rev, cases=source["cases"][::-1]))
    with pytest.raises(AssertionError):
        d.replay_check(source, dict(rev, delta=rev["delta"] + 0.00001))


def test_noise_below_the_input_tolerance_does_not_break_a_tie():
    raw = np.array([[d.EPS, -0.97 * d.EPS], [1.01 * d.EPS, -0.625]])
    t = f.comparators(raw)
    np.testing.assert_array_equal(t[:, 0], 0)
    np.testing.assert_array_equal(t[0, 1], raw[1])
    np.testing.assert_array_equal(t[1, 1], [1, -1])
    np.testing.assert_array_equal(t[2, 1], [0, -0.75])


def test_saved_order_traces():
    doc = json.loads((d.OUT / "order-forecast.json").read_text())
    old = d.OUT / "order-book.npz"
    assert doc["reference"] == f.book.checksum(old)
    a = f.r.arrays(d.OUT / "order-forecast.npz")
    assert len(doc["history"]) == 30
    assert len(a["policies"]) == 96
    assert len(a["truth"]) == 2052
    detailed = f.report(a, f.r.arrays(old))
    n = detailed["coverage"]["magnitude_nonzero"]
    for name, row in detailed["comparisons"]["rough_to_mute_rough"].items():
        assert row["rounded_zero"] == 0, name
        assert abs(row["rounded_signal"] * n / len(a["truth"]) - row["change"]) < 1e-9
    for name, value in detailed.items():
        assert doc[name] == value
