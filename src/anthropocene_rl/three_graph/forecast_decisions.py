"""Decompose a change in sampled outcomes into ranks and masses on the same orders."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import forecast_report as fresh

q = fresh.p
study = q.p
GOALS = q.CONTEXT
PANELS = ("all", "towns", "maps", "Archipelagos")
PAIRS = tuple((a, s) for a in study.ARMS for s in study.SEEDS)
NAMES = tuple(f"{a}_{v}_policy_{s}" for v in study.MODES for a, s in PAIRS)
PAIR_NAMES = tuple(f"{a}_{s}" for a, s in PAIRS)
KEY = "forecast-decisions"
SOURCES = ("preview", "forecast-fresh")


def softmax(scores):
    x = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def assign(weights, ranks):
    """Give the largest mass to the highest score. Ties split the block's total."""
    if weights.shape != ranks.shape or not weights.shape[-1]:
        raise ValueError("incompatible menus")
    shape = ranks.shape
    a = ranks.reshape(-1, shape[-1])
    order = np.argsort(a, axis=1)
    ranked = np.take_along_axis(a, order, axis=1)
    mass = np.sort(weights.reshape(a.shape), axis=1)
    boundary = np.ones(a.shape, bool)
    boundary[:, 1:] = ranked[:, 1:] != ranked[:, :-1]
    start = np.flatnonzero(boundary)
    count = np.diff(np.append(start, a.size))
    means = np.add.reduceat(mass.ravel(), start) / count
    result = np.empty(a.shape, dtype=float)
    np.put_along_axis(result, order, np.repeat(means, count).reshape(a.shape), axis=1)
    return result.reshape(shape)


def compare(y, direct, full):
    """All arrays end in the order dimension. Evaluate outcomes after assigning mass."""
    if (
        direct.shape != full.shape
        or y.shape[-1] != direct.shape[-1]
        or not direct.shape[-1]
        or any(not np.isfinite(k).all() for k in (direct, full, y))
    ):
        raise ValueError("incompatible outcomes or logits")
    p, r = softmax(direct), softmax(full)
    z = (r - p) * y
    rank = ((assign(p, full) - p + r - assign(r, direct)) * y).sum(-1) / 2
    change = z.sum(-1)
    top0, top1 = (x == x.max(-1, keepdims=True) for x in (direct, full))
    return dict(
        gain=change,
        rank=rank,
        mass=change - rank,
        moved=abs(r - p).sum(-1) / 2,
        top_changed=(top0 != top1).any(-1),
        no_overlap=~(top0 & top1).any(-1),
        # Use one random order of the plans to break ties in both choices.
        switched=1 - (top0 & top1).sum(-1) / (top0 | top1).sum(-1),
        improved=change > 1e-7,
        worsened=change < -1e-7,
    )


def evaluate(y, logits):
    y = y.T.astype(float)
    z = logits.transpose(0, 2, 1).astype(float)
    if (
        y.shape != z.shape[1:]
        or not z.shape[-1]
        or not np.isfinite(z).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid forecast choices")
    top = z == z.max(-1, keepdims=True)
    p = softmax(z)
    best = y.max(-1, keepdims=True)
    loss = best - y
    return dict(
        greedy=(top * loss).sum(-1) / top.sum(-1),
        sampled=(p * loss).sum(-1),
        best_mass=(p * (y == best)).sum(-1),
        random_mass=(y == best).mean(-1),
        active=(y.min(-1) < best[:, 0]),
        entropy=-(p * np.log(np.maximum(p, np.finfo(float).tiny))).sum(-1),
    )


def analyze(actual, scores, sizes, groups, population):
    if (
        (sizes <= 0).any()
        or sizes.sum() != len(actual)
        or scores.shape != (len(NAMES), len(actual), len(GOALS))
        or population.shape != sizes.shape
        or np.any(population <= 0)
    ):
        raise ValueError("unmatched policy scores")
    reference = [NAMES.index(f"{a}_muted_policy_{s}") for a, s in PAIRS]
    current = [NAMES.index(f"{a}_linked_policy_{s}") for a, s in PAIRS]
    stats = []
    cursor = 0
    for width in sizes:
        sl = slice(cursor, cursor + width)
        y, z = actual[sl], scores[:, sl]
        v = z.transpose(0, 2, 1).astype(float)
        stats.append(
            dict(
                **evaluate(y, z),
                **compare(y.T.astype(float), v[reference], v[current]),
                best=y.max(0),
                uniform=(y.max(0) - y).mean(0),
            )
        )
        cursor += width
    arrays = {k: np.stack([row[k] for row in stats]) for k in stats[0]}
    np.testing.assert_allclose(
        arrays["gain"],
        arrays["sampled"][:, reference] - arrays["sampled"][:, current],
        rtol=1e-9,
        atol=1e-11,
    )

    def panel(mask, w):
        result = {
            k: np.average(y[mask], axis=0, weights=w[mask]).round(10).tolist()
            for k, y in arrays.items()
        }
        # If all programs have the same outcome, best_mass is necessarily one.
        result["informative"] = arrays["active"][mask].sum(0).tolist()
        for k in ("best_mass", "random_mass"):
            value = arrays[k]
            cols = []
            for j, active in enumerate(arrays["active"].T):
                take = active & mask
                col = np.full(value.shape[1:-1], None, dtype=object)
                if take.any():
                    col = np.average(value[take, ..., j], axis=0, weights=w[take]).round(10)
                cols.append(col)
            result[k + "_active"] = np.stack(cols, axis=-1).tolist()
        return result

    results = {k: panel(groups[k], np.ones(len(sizes))) for k in PANELS}
    results["weighted"] = panel(groups["all"], population)
    return results


def report(menu, held):
    q.check(menu)
    fresh.validate(held)
    for a, b in (
        ("names", "names"),
        ("panel", "panel"),
        ("time", "t"),
        ("owner", "owner"),
        ("population", "population"),
    ):
        np.testing.assert_array_equal(menu[a], held[b])
    np.testing.assert_array_equal(menu["native"][:, q.FOCUS], held["native"])
    names = menu["names"].tolist()
    columns = [names.index(k) for k in NAMES]
    if menu["physical"][columns].any() or held["physical"][columns].any():
        raise ValueError("physical predictions are not policy logits")
    groups = q.regimes(menu)
    people = menu["population"]
    results = {
        "edits": analyze(
            menu["truth"][:, q.FOCUS], menu["score"][columns], menu["sizes"], groups, people
        )
    }
    widths = held["limits"][:, -1]
    pos = np.arange(widths.sum()) - np.repeat(widths.cumsum() - widths, widths)
    for tag, sub in zip(fresh.c.LEVELS, held["limits"].T, strict=True):
        take = pos < np.repeat(sub, widths)
        results[tag] = analyze(
            held["truth"][take], held["score"][columns][:, take], sub, groups, people
        )
    return dict(
        modes=list(NAMES),
        pairs=list(PAIR_NAMES),
        goals=list(GOALS),
        counts={k: int(groups[k].sum()) for k in PANELS},
        menus=results,
    )


def run(out):
    files = [out / (name + ".npz") for name in SOURCES]
    doc = report(*(q.r.arrays(path) for path in files))
    q.r.write(out / (KEY + ".json"), dict(**doc, sha256={f.name: fresh.checksum(f) for f in files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=q.r.OUTPUT)
    run(parser.parse_args().out)
