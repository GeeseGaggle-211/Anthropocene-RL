"""Protect bidder matching, physical labels and separate forecast channels."""

import json

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import field_controls as controls
from anthropocene_rl.three_graph import field_report as f

p, d = f.p, f.d


def test_priorities_and_food_sources_are_distinct():
    step = dict(
        land=11,
        crop=2,
        lake=1,
        marine=2,
        hunt=3,
        forage=4,
        products=5,
        fishing=7,
        missing=1,
        slaughter=9,
        gross=44,
    )
    assert d.measured([step, {}]) == [35, 13, 5, 7, 10, 1, 9]
    with pytest.raises(ValueError, match="harvest"):
        d.measured([dict(step, gross=43)])
    public = np.zeros((1, d.N, 4))
    public[0, :, 0] = 25
    labels = np.array([[d.measured([step])] * d.N] * 2)
    labels[1, 0, 0] += 2
    report = f.public_projection(public, labels, np.zeros(2, dtype=int))
    assert report["Food"]["unchanged"] == 1
    assert report["modeled_sources"]["mae"] == 0
    with pytest.raises(ValueError, match="invalid"):
        f.public_projection(public - 1, labels, np.zeros(2, dtype=int))


def test_public_reply_cannot_mix_offers_or_contain_hidden_fields():
    items = {k: [1.0, 2.0] * 4 for k in d.ITEMS}
    order = dict(tokens=[5], estimate=dict(Camp=1, items=items))
    public = dict(good="Food", view={}, offers=[order] * d.N)
    raw = dict(good="Food", view={}, branches=[dict(tokens=[5])] * d.N)
    assert d.forecasts(public, raw).shape == (d.N, len(d.ITEMS), 8)
    with pytest.raises(ValueError, match="public"):
        d.forecasts(dict(public, field=8), raw)
    with pytest.raises(ValueError, match="query"):
        d.forecasts(public, dict(raw, branches=[dict(tokens=[6])] * d.N))
    with pytest.raises(ValueError, match="schema"):
        d.forecasts(dict(public, offers=[dict(order, realized=1.0)] * d.N), raw)
    items["Food"] = [2.0, 1.0] * 4
    with pytest.raises(ValueError, match="bands"):
        d.forecasts(public, raw)


def test_both_labor_transfers_hold_destinations_and_prices_fixed():
    names = list(d.d.ACTION_NAMES)
    action = np.zeros((1, f.g.PLANS, f.g.BIDS, len(names)))
    for left, right in f.LABOR.values():
        i, j = [d.h.CHOICES.index(k) for k in (left, right)]
        for tag in ("Farmer", "assign/Farmer:1"):
            action[:, j, :, names.index(tag)] = 0.5
        for tag in ("Herder", "assign/Herder:1"):
            action[:, i, :, names.index(tag)] = 0.5
        if left == "herd_away":
            action[:, [i, j], :, names.index("away")] = 0.8
    f.matched_labor(action)
    action[:, d.h.CHOICES.index("herd_away"), 1, names.index("bid")] = 1
    with pytest.raises(ValueError, match="bid"):
        f.matched_labor(action)


def test_equal_width_ablation_and_neighbor_state():
    state = torch.ones(2, 35 + len(d.PUBLIC))
    moving = torch.ones(2, d.N, len(d.d.ACTION_NAMES))
    local = p.ledger(state, moving)
    hidden = torch.ones(2, d.N, 3)
    parts = (local, torch.ones(2, d.N, 2))
    x = {k: p.join(hidden, parts, k) for k in p.MODES}
    assert len({v.shape for v in x.values()}) == 1
    assert torch.equal(x["plain"][:, :, :3], hidden)
    assert x["plain"][:, :, 3:].count_nonzero() == 0
    assert x["summary"][:, :, 3:38].count_nonzero() == 0
    assert x["summary"][:, :, -52:].count_nonzero() == 0
    assert torch.equal(x["summary"][:, :, 38:-52], x["ledger"][:, :, 38:-52])
    assert torch.equal(x["outlook"][:, :, -2:], x["both"][:, :, -2:])
    assert x["ledger"][:, :, -2:].count_nonzero() == 0
    for mode in ("ledger", "summary"):
        v = local if mode == "ledger" else local[:, :, 35:-50]
        act = torch.cat([moving, v], -1).flatten(0, 1)
        base = (torch.ones(2, 10), act, torch.arange(2).repeat_interleave(d.N))
        a, b, _ = controls.neighbors(base, mode)
        assert a.size(-1) == 10 + len(d.PUBLIC) + (35 if mode == "ledger" else 0)
        assert a.size(-1) + b.size(-1) == 10 + act.size(-1)


def test_double_differences_and_gradients_are_finite():
    rng = torch.Generator().manual_seed(73)
    v = torch.randn(d.STRIDE, d.N, len(p.FIELDS), generator=rng)
    a = torch.randn(d.STRIDE, d.N, 3, generator=rng)
    # A state-specific intercept has no relative return.
    offset = torch.randn(d.STRIDE, 1, len(p.FIELDS), generator=rng)
    torch.testing.assert_close(p.shift(p.delta(v + offset)), p.shift(p.delta(v)))
    with pytest.raises(ValueError, match="unpaired"):
        p.shift(v[1:])
    model = p.Readout(p.norms(a, torch.arange(len(a)), v))
    terms = model.losses(a, v)
    assert terms.shape == (3,) and torch.isfinite(terms).all()
    terms.sum().backward()
    assert all(torch.isfinite(x.grad).all() for x in model.parameters())
    level, relative = model.predict(a)
    assert level.shape == v.shape
    torch.testing.assert_close(relative.mean(1), torch.zeros_like(v[:, 0]), atol=1e-6, rtol=0)
    with pytest.raises(ValueError, match="fit stream"):
        p.fit(None, {}, 83)


def test_saved_field_records():
    out = f.r.OUTPUT
    doc = json.loads((out / "field-forecast.json").read_text())
    for name, digest in doc["reference"].items():
        assert d.checksum(out / name) == digest
    raw = f.r.arrays(out / "field-forecast.npz")
    previous = f.r.arrays(out / "crossover.npz")
    masks = f.r.arrays(out / "field-visibility.npz")
    assert len(doc["history"]) == 2 * 3 * 5 * 2
    assert len(raw["policies"]) == 143
    for k, v in f.report(previous, masks, raw).items():
        assert doc[k] == v
