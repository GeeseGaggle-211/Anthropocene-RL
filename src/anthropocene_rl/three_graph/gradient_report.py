"""Information limits and actual errors near the margin between farming and herding."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import gradient_probe as g
from . import herd_food as f
from . import opportunity_report as r
from .landscape_report import checksum

J = f.z.COLUMN
FARM, AWAY = (g.f.cattle.CHOICES.index(k) for k in ("farm", "herd_away"))


def combine(path):
    records = r.arrays(path / "herd.npz")
    other = r.arrays(path / "market.npz")
    for k, x in other.items():
        if k in ("policies", "scores", "bids"):
            records[k] = np.concatenate([records[k], x])
        else:
            np.testing.assert_array_equal(records[k], x)
    return records


def validate(data):
    keys = data["keys"]
    n = len(keys)
    m = len(data["policies"])
    cases = data["group"]
    if (
        len(set(keys)) != n
        or not n
        or not m
        or len(set(data["policies"])) != m
        or data["truth"].shape != (*cases.shape, g.PLANS, g.BIDS, len(J))
        or data["native"].shape != (*cases.shape, len(J))
        or data["food_band"].shape != (n,)
        or (data["food_band"] < 0).any()
        or (data["food_band"] > 4).any()
        or cases.shape[1:] != g.WIDTH
        or set(cases.flat) != set(range(n))
        or data["scores"].shape != (m, n, g.PLANS)
        or data["bids"].shape != (m, n, g.PLANS)
        or (data["bids"] < 0).any()
        or (data["bids"] >= g.BIDS).any()
        or not np.issubdtype(data["bids"].dtype, np.integer)
        or tuple(data["levels"]) != g.LEVELS
        or tuple(data["pasture"]) != g.GRAZING
        or tuple(data["choices"]) != f.cattle.CHOICES
        or tuple(data["fields"]) != f.h.FIELDS
        or not all(np.isfinite(data[k]).all() for k in ("scores", "food_band", "truth", "native"))
    ):
        raise ValueError("invalid crossover archive")
    np.testing.assert_array_equal(data["types"], [g.indices(i) for i in range(len(cases))])


def lower_bound(x, groups):
    """Missed value for the best common answer to each group of public twins."""
    n = len(np.unique(groups))
    if x.shape[: groups.ndim] != groups.shape or set(groups.flat) != set(range(n)):
        raise ValueError("unmatched observations")
    flat = x.reshape(groups.size, *x.shape[groups.ndim :])
    sums = np.zeros((n, *flat.shape[1:]))
    np.add.at(sums, groups.ravel(), flat)
    result = x.max(-1).mean() - sums.max(-1).sum(0).mean() / groups.size
    return max(0.0, float(result))


def stats(names, metrics, *, both=False):
    table = dict(zip(names, np.stack(list(metrics.values()), 1), strict=True))
    summary = dict(mean=f.herd.rows(r.pool_seeds(table), metrics))
    if both:
        summary["individual"] = f.herd.rows(table, metrics)
    return summary


def offer_loss(raw, y):
    groups = raw["group"]
    bids = f.price(raw["truth"].astype(float))
    choice = raw["scores"][:, groups].argmax(-1)
    price = raw["bids"][:, groups]
    cost = f.tr.regret(y, choice)
    loss = f.tr.regret(bids, price)
    ceiling = lower_bound(y, groups)
    bound = lower_bound(bids, groups)
    gap = cost.reshape(len(choice), -1).mean(1)
    settlement = loss.reshape(len(choice), -1).mean(1)
    if np.any(gap < ceiling - 1e-6) or np.any(settlement < bound - 1e-6):
        raise ValueError("inconsistent public information")
    metrics = dict(gap=gap, excess=gap - ceiling, bid=settlement, bid_excess=settlement - bound)
    for name in ("complete", "slaughter", "animals", "consumed", "missing", "receipts"):
        x = raw["truth"][..., J[name]].astype(float).mean(-1)
        metrics[name] = f.tr.take(x, choice).reshape(len(choice), -1).mean(1)
    return dict(
        public_records=len(raw["keys"]),
        states=groups.size,
        openings=len(groups),
        uniform=float((y.max(-1) - y.mean(-1)).mean()),
        uniform_bid=float((bids.max(-1) - bids.mean(-1)).mean()),
        bound=ceiling,
        bid_bound=bound,
        best=float(y.max(-1).mean()),
        native_over=int((raw["native"][..., J["complete"]] > y.max(-1) + 1e-4).sum()),
        native={k: float(np.mean(raw["native"][..., j], dtype=float)) for k, j in J.items()},
        **stats(raw["policies"], metrics, both=True),
    )


def public_rule(bands):
    return np.where(np.round(bands, 6) >= 2, -1.0, 1.0)


def contrasts(names, predicted, band):
    rule = public_rule(band)
    return (
        [*names, "field", "reverse", "farm", "away", "tie"],
        np.concatenate(
            [predicted, np.stack([rule, -rule, -np.ones_like(rule), np.ones_like(rule), rule * 0])]
        ),
    )


def compare(levels, y, z, band, names, groups, *, axis=1):
    """y is measured herding advantage. z has a leading policy index."""
    if band.shape != y.shape or z.shape != (len(names), *y.shape) or groups.shape != y.shape:
        raise ValueError("misaligned crossover")
    names, forecast = contrasts(names, z, band)
    loss = np.maximum(0, y) - 0.5 * (np.sign(forecast) + 1) * y
    paired = np.stack([np.zeros_like(y), y], -1)
    floor = lower_bound(paired, groups)

    def average(x):
        return x.reshape(len(names), -1).mean(1)

    delta = average(loss)
    if (delta < floor - 1e-6).any():
        raise ValueError("response to a hidden difference")
    metrics = dict(gap=delta, excess=delta - floor)
    for key, mask in (("near", abs(y) <= 10), ("far", abs(y) > 50)):
        if mask.any():
            metrics[key] = loss[:, mask].mean(1)
    for j, level in enumerate(levels):
        metrics["loss_" + str(level)] = average(np.take(loss, j, axis + 1))
    a, b = np.moveaxis(y, axis, 0), np.moveaxis(forecast, axis + 1, 1)
    ids = np.moveaxis(groups, axis, 0)
    active = (abs(a[1:]) > 1) & (abs(a[:-1]) > 1)
    reversed_pair = active & (a[1:] * a[:-1] < 0)
    stable = active & ~reversed_pair
    correct = np.sign(a) == np.sign(b)
    actual_flip = np.sign(b[:, 1:]) * np.sign(b[:, :-1]) < 0
    predicted = (abs(b[:, 1:]) > 1) & (abs(b[:, :-1]) > 1)
    if reversed_pair.any():
        both = correct[:, 1:] & correct[:, :-1]
        metrics["both"] = both[:, reversed_pair].mean(1)
        metrics["both_large"] = (both & predicted)[:, reversed_pair].mean(1)
    if stable.any():
        metrics["false_flip"] = actual_flip[:, stable].mean(1)
        metrics["false_large"] = (actual_flip & predicted)[:, stable].mean(1)
    return dict(
        floor=floor,
        pairs=int(active.size),
        active=int(active.sum()),
        stable=int(stable.sum()),
        reversals=int(reversed_pair.sum()),
        starts=int(reversed_pair.swapaxes(0, 1).reshape(len(groups), -1).any(1).sum()),
        hidden=int((reversed_pair & (ids[1:] == ids[:-1])).sum()),
        equal=int((ids[1:] == ids[:-1]).sum()),
        farming_to_herding=int((reversed_pair & (a[1:] > 0)).sum()),
        **stats(names, metrics, both=True),
    )


def report(data, earlier):
    validate(data)
    groups = data["group"]
    band = data["food_band"][groups]
    y = data["truth"][..., J["complete"]].astype(float).mean(-1)
    x = y[..., AWAY] - y[..., FARM]
    forecasts = data["scores"][:, groups].astype(float)
    z = forecasts[..., AWAY] - forecasts[..., FARM]
    names = data["policies"]
    old = earlier["truth"][..., J["complete"]].astype(float).mean(-1)
    original = old[..., AWAY] - old[..., FARM]
    # Only the binary public rules are new in the earlier study. The paired
    # fields had no matching public twins, so their bound was zero.
    simple = compare(
        (4, 540),
        original,
        np.empty((0, *original.shape)),
        data["extreme_band"],
        [],
        np.arange(original.size).reshape(original.shape),
    )
    joint = compare(g.LEVELS, x, z, band, names, groups)
    exposure = compare(g.GRAZING, x, z, band, names, groups, axis=2)
    sites = {}
    for j, level in enumerate(g.LEVELS):
        v = x[:, j]
        sites[str(level)] = dict(
            food_band=np.unique(np.round(band[:, j], 6)).tolist(),
            fields=[float(q.mean()) for q in (v[:, 0], v[:, 1])],
            advantage=float(v.mean()),
            prefer_herd=float((v > 1).mean()),
            prefer_farm=float((v < -1).mean()),
            yields={k: float(y[:, j, ..., u].mean()) for u, k in enumerate(f.cattle.CHOICES)},
        )
    return dict(
        extremes=simple,
        field=joint,
        pasture=exposure,
        physical=sites,
        decisions=offer_loss(data, y),
    )


def run(path, out):
    raw = combine(path)
    if checksum(path / "83.jsonl.gz") != raw["digest"]:
        raise ValueError("different held sample")
    original = out / "herd-food.npz"
    doc = dict(
        reference=checksum(original), sha256=str(raw["digest"]), **report(raw, r.arrays(original))
    )
    with (out / "crossover.npz").open("xb") as g:
        np.savez_compressed(g, **raw)
    r.write(out / "crossover.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
