"""Rescore prior and refitted choices against complete native food receipts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import harvest_probe as h
from . import opportunity_report as r
from . import transfer_data as t
from .landscape_controls import fit_ridge
from .landscape_report import checksum, matches
from .opportunity_baselines import Controls, matrices

COLUMN = {k: i for i, k in enumerate(h.FIELDS)}
PANELS = tuple(h.d.PARTITIONS)
RANKS = ("mixed", "all", "receipts", "consumed", "missing")
OLD = ("local", *h.TRADE)
POSITIONS = (COLUMN["complete"], *(COLUMN[k] for k in h.TRADE))


def design(inputs, cols):
    s, a, o = inputs
    return torch.cat([a, t.interactions(s, a, o, cols)], 1)


def controls(fit, spec, test):
    train = matrices(b for b, _, _ in fit)
    s, _, o = train
    y = torch.cat([z for _, z, _ in fit])
    names = spec["columns"]
    base = Controls(train, y, names)
    predictions = base.predict(test)
    w = fit_ridge(design(train, names), h.p.center(y, o, len(s)), o)
    predictions["exposure_ridge"] = design(matrices(test), names) @ w
    return predictions


@torch.inference_mode()
def forecasts(path, fit, spec, test):
    result = controls(fit, spec, test)
    training = {}
    for arm in h.p.ARMS:
        for variant in h.VARIANTS:
            for seed in h.p.SEEDS:
                model, save = h.load(path, arm, variant, seed)
                if not matches(spec, save["spec"]):
                    raise ValueError("different training inputs")
                training[save["tag"]] = save["history"]
                pairs = [model.predict(b) for b in test]
                for name, values in zip(("shared", "cost"), zip(*pairs, strict=True), strict=True):
                    z = torch.cat(values)
                    key = f"{arm}_{variant}_{name}"
                    result[f"{key}_{seed}"] = z
                    if variant == "sources":
                        total = z.clone()
                        total[:, 0] = z[:, COLUMN["land"] : COLUMN["slaughter"]].sum(1)
                        result[f"{key}_sum_{seed}"] = total
    return {k: a.numpy() for k, a in result.items()}, training


def choices(size, scores, *, old=False):
    """Preserve indices within each menu. Earlier models lacked consumption heads."""
    if not np.isfinite(scores).all() or len(scores) != sum(size):
        raise ValueError("invalid forecasts")
    s = scores.astype(np.float64)
    cuts = np.cumsum(size) - size
    grid = s[cuts[:, None] + np.arange(12)].reshape(len(size), 4, 3, -1)
    f, recv, paid, tools = np.moveaxis(grid, -1, 0)[
        [r.M[k] for k in OLD] if old else list(POSITIONS)
    ]
    bid = (recv + 0.25 * tools)[..., None] - paid[..., None] * np.asarray(r.CHARGES)
    picks = []
    for a in np.split(s, cuts[1:]):
        order = np.argsort(-a[:, 0], kind="stable")
        q = (
            [-1] * 3
            if old
            else [
                a[:, COLUMN["receipts"]].argmax(),
                a[:, COLUMN["consumed"]].argmax(),
                a[:, COLUMN["missing"]].argmin(),
            ]
        )
        picks.append([*order[order >= 12][:3], *order[:3], *q])
    return np.asarray(picks, dtype=np.int16), f.argmax(1), bid.argmax(2)


def compile_evidence(predictions, rows, sizes, path, out):
    y = torch.cat([q.labels for q in rows]).numpy()
    reference = torch.stack([q.native for q in rows]).numpy()
    rankings = {k: choices(sizes, v) for k, v in predictions.items()}
    rankings["oracle"] = choices(sizes, y)
    prior, off = {}, 0
    for panel in PANELS:
        original = r.arrays(path.parent / f"prediction-{panel}.npz")
        published = r.arrays(out / f"{panel}.npz")
        n = original["sizes"]
        index = len(n)
        start, stop = int(sum(sizes[:off])), int(sum(sizes[: off + index]))
        np.testing.assert_array_equal(sizes[off : off + index], n)
        for k in ("truth", "native", "sizes"):
            np.testing.assert_array_equal(original[k], published[k])
        for a, b in (
            (y[start:stop], original["truth"]),
            (reference[off : off + index], original["native"]),
        ):
            np.testing.assert_allclose(
                a[:, [COLUMN[k] for k in OLD]], b[:, [r.M[k] for k in OLD]], rtol=1e-6, atol=1e-5
            )
        for tag, expected in zip(published["policies"], published["picks"], strict=True):
            z = choices(n, original[tag], old=True)
            np.testing.assert_array_equal(z[0][:, :3], expected)
            prior.setdefault(f"prior_{tag}", []).append(z)
        off += index
    if off != len(rows):
        raise ValueError("missing comparison panel")
    for k, zs in prior.items():
        rankings[k] = tuple(np.concatenate(a) for a in zip(*zs, strict=True))
    picks, crews, bids = (np.stack(a) for a in zip(*rankings.values(), strict=True))
    return dict(
        truth=y,
        native=reference,
        fields=np.asarray(h.FIELDS),
        panels=np.repeat(PANELS, [h.d.PARTITIONS[q] for q in PANELS]),
        sizes=np.asarray(sizes),
        policies=np.asarray(list(rankings)),
        picks=picks,
        crew=crews.astype(np.uint8),
        bid=bids.astype(np.uint8),
    )


def means(z):
    return {k: r.summarize(np.asarray(v)) for k, v in z.items()}


def report(raw, panel=None):
    if tuple(raw["fields"]) != h.FIELDS:
        raise ValueError("incorrect outcome columns")
    select = np.ones(len(raw["sizes"]), bool) if panel is None else raw["panels"] == panel
    sizes = raw["sizes"][select]
    y = raw["truth"][np.repeat(select, raw["sizes"])].astype(np.float64)
    native = raw["native"][select].astype(np.float64)
    start = sizes.cumsum() - sizes
    branches = np.split(y, start[1:])
    grid = y[start[:, None] + np.arange(12)].reshape(len(start), 4, 3, -1)
    full = y[:, COLUMN["complete"]]
    menus = np.maximum.reduceat(full, start)
    mixed = [v[12:, 0] for v in branches]
    opt = np.array([v.max() for v in mixed])
    unif = np.array([v.mean() for v in mixed])
    fixed = grid[..., 0]
    prices = (grid[..., COLUMN["received"]] + 0.25 * grid[..., COLUMN["tools"]])[..., None]
    prices = prices - grid[..., COLUMN["paid"], None] * np.asarray(r.CHARGES)
    prior = np.array([v[12:, COLUMN["local"]].argmax() + 12 for v in branches])
    lost = opt - full[start + prior]
    # Treat minute differences as tied. Find the best achievable full production
    # among all original optimizers, independent of catalog order.
    floor = np.array(
        [
            a.max() - a[b >= b.max() - 1e-4].max()
            for a, b in ((v[12:, 0], v[12:, COLUMN["local"]]) for v in branches)
        ]
    )
    local_regret = np.array(
        [
            v[12:, COLUMN["local"]].max() - v[12 + v[12:, 0].argmax(), COLUMN["local"]]
            for v in branches
        ]
    )
    public = dict(
        roots=len(start),
        proposals=len(y),
        by_source={
            k: dict(
                mean=round(float(y[:, j].mean()), 6),
                programs=int((y[:, j] > 1e-5).sum()),
                openings=int((np.maximum.reduceat(y[:, j], start) > 1e-5).sum()),
            )
            for j, k in enumerate(h.FIELDS)
        },
        outcomes=means(
            dict(
                complete_ceiling=menus,
                mixed_ceiling=opt,
                mixed_uniform_gap=opt - unif,
                omitted=full - y[:, COLUMN["local"]],
                mixed_lost=lost,
                mixed_floor=floor,
                reverse_lost=local_regret,
                grid_uniform=fixed.max(1) - fixed.mean(1),
                bid_uniform=prices.max(2) - prices.mean(2),
                bid_zero=prices.max(2) - prices[:, :, 0],
                bid_low=prices.max(2) - prices[:, :, 1],
                bid_high=prices.max(2) - prices[:, :, 2],
                native_exceeds=(native[:, 0] > menus + 1e-4),
            )
        ),
        native=means({k: native[:, i] for k, i in COLUMN.items()}),
        changes={f"over_{q}": int((floor > q).sum()) for q in (0.0001, 1, 10, 50)},
        worst=int(floor.argmax()),
        worst_loss=round(float(floor.max()), 6),
    )
    swaps = {}
    for j, name in enumerate(h.d.FOOD_JOBS[:-1]):
        delta = grid[:, 3] - grid[:, j]
        a, b = delta[..., COLUMN["complete"]], delta[..., COLUMN["local"]]
        swaps[name] = dict(
            means=means({k: delta[..., i] for k, i in COLUMN.items()}),
            strictly_opposite=int(((a * b < 0) & (abs(a) > 1) & (abs(b) > 1)).sum()),
            wins=int((a > 1).sum()),
            defeats=int((a < -1).sum()),
            total=int(a.size),
        )
    records = {}
    for k, picks, crew, bid in zip(
        raw["policies"],
        raw["picks"][:, select],
        raw["crew"][:, select],
        raw["bid"][:, select],
        strict=True,
    ):
        if (picks[:, :3] < 12).any() or (picks[:, :6] < 0).any() or (picks >= sizes[:, None]).any():
            raise ValueError("selection out of bounds")
        prior_model = k.startswith("prior_")
        if (picks[:, 6:] < 0).any() != prior_model or (crew >= 4).any() or (bid >= 3).any():
            raise ValueError("incorrect conditional selections")
        chosen = y[start + picks[:, 0]]
        u = start[:, None] + picks
        food = fixed.max(1) - np.take_along_axis(fixed, crew[:, None], 1).squeeze(1)
        trade = prices.max(2) - np.take_along_axis(prices, bid[:, :, None], 2).squeeze(2)
        z = dict(
            mixed=opt - chosen[:, 0],
            top3=opt - full[u[:, :3]].max(1),
            all=menus - full[u[:, 3]],
            all3=menus - full[u[:, 3:6]].max(1),
            crew=food.mean(1),
            bid=trade.mean((1, 2)),
            bid_mid=trade[:, :, 1].mean(1),
            **{f"chosen_{t}": chosen[:, i] for t, i in COLUMN.items()},
        )
        if not prior_model:
            for i, name in enumerate(RANKS[2:]):
                sign = -1 if name == "missing" else 1
                value = sign * y[:, COLUMN[name]]
                z[f"{name}_gap"] = np.maximum.reduceat(value, start) - value[u[:, 6 + i]]
        records[str(k)] = z
    pooled = {}
    for k, z in records.items():
        if k.endswith("_79"):
            continue
        if k.endswith("_73"):
            alt = records[k[:-2] + "79"]
            z = {q: (a + alt[q]) / 2 for q, a in z.items()}
            k = k[:-3]
        pooled[k] = means(z)
    return dict(
        reference=public,
        shifts_to_gathering=swaps,
        policies=pooled,
        by_init={
            k: means({q: v[q] for q in ("mixed", "all", "crew", "bid", "top3")})
            for k, v in records.items()
            if k.endswith(("_73", "_79"))
        },
    )


def run(path, out):
    fit, spec, _ = h.training(path)
    rows = [row for label in PANELS for row in h.read(path, 83, label)]
    sizes = np.array([len(q.labels) for q in rows])
    predictions, training = forecasts(path, fit, spec, r.blocks(rows, spec))
    raw = compile_evidence(predictions, rows, sizes, path, out)
    results = {q: report(raw, q) for q in PANELS}
    results["all"] = report(raw)
    results["training"] = training
    results["sha256"] = {f.name: checksum(f) for f in sorted(path.glob("*.jsonl.gz"))}
    with (out / "harvest.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "harvest.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
