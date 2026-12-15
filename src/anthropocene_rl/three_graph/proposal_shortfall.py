"""Separate missing support from forgone choices before averaging against native outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import forecast_report as fresh
from . import redraw_report as draw
from .landscape_report import checksum

r = draw.r
COLUMNS = (
    "native",
    "first_deficit",
    "deficit",
    "floor",
    "unreachable_miss",
    "reachable_miss",
    "surplus",
    "achieved",
)
RUNS = draw.q.SEEDS


def paired(y, z, native):
    """For each question, clip individual outcomes before averaging tied winning draws.

    Axes before [candidates, quantities] can include a scorer and an opening.
    Only forecast scores determine which draws receive positive selection weight.
    """
    y, z, native = (np.asarray(a, dtype=float) for a in (y, z, native))
    if (
        y.ndim < 2
        or not y.shape[-2]
        or y.shape[-2:] != z.shape[-2:]
        or native.shape != y.shape[:-2] + y.shape[-1:]
    ):
        raise ValueError("incorrect candidate alignment")
    if not all(np.isfinite(a).all() for a in (y, z, native)):
        raise ValueError("nonfinite measurement")
    win = z == z.max(-2, keepdims=True)

    def expected(value):
        return np.sum(win * value, axis=-2) / win.sum(-2)

    loss = (native[..., None, :] - y).clip(min=0)
    deficit = expected(loss)
    floor = loss.min(-2)
    extra = (deficit - floor).clip(min=0)
    surplus = expected((y - native[..., None, :]).clip(min=0))
    achieved = expected(y)
    elements = np.broadcast_arrays(
        native,
        loss[..., 0, :],
        deficit,
        floor,
        extra * (floor > 0),
        extra * (floor == 0),
        surplus,
        achieved,
    )
    return np.stack(elements, -1)


def validate_effects(rows):
    if not np.isfinite(rows).all() or rows.shape[-1] != len(COLUMNS):
        raise ValueError("incomplete shortfall accounting")
    baseline, first, gap, floor, a, b, surplus, achieved = np.moveaxis(rows, -1, 0)
    if (rows[..., 1:7] < 0).any() or (floor > first).any():
        raise ValueError("impossible shortfall")
    np.testing.assert_allclose(gap, floor + a + b, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(baseline - achieved, gap - surplus, rtol=1e-9, atol=1e-10)


def summarize(raw, records):
    masks = fresh.p.groups.regions(raw["panel"])
    n = len(raw["population"])
    sizes = raw["population"].astype(float)
    if n != 384 or sizes.shape != (n,) or (sizes <= 0).any() or not np.isfinite(sizes).all():
        raise ValueError("missing residents")
    groups = {
        k: masks[k] for k in ("all", "towns", "maps", "Continents", "Pangaea", "Archipelagos")
    }
    groups["ordinary_maps"] = masks["maps"] & (raw["owner"] != 0)
    if groups["ordinary_maps"].sum() != 229 or groups["towns"].sum() != 144:
        raise ValueError("changed comparison population")
    groups["by_resident"] = sizes
    out = {}
    for name, value in records.items():
        validate_effects(value)
        if value.ndim != 3 or value.shape[0] != n:
            raise ValueError("incomplete opening panel")
        out[name] = {
            key: np.average(value, axis=0, weights=weight.astype(float)).round(9).tolist()
            for key, weight in groups.items()
        }
    return out


def four(raw, original):
    draw.validate(raw, original)
    menus = dict(draw.menus(raw))
    truth = raw["outputs"][:, draw.u.TOP]
    native = raw["native"][:, draw.u.TOP]
    scorers = list(raw["scorers"])

    def apply(ix, kind, j, seed):
        scorer = scorers.index(draw.name(kind, seed))
        return paired(truth[ix[j]], raw["forecasts"][scorer, ix[j]], native)

    stats = {}
    for j, seed in enumerate(RUNS):
        for method in draw.q.KINDS:
            rankers = ("trees",) if method in ("previous", "equal") else (method,)
            if method.endswith("_joint"):
                rankers = tuple(method.removesuffix("joint") + s for s in ("absolute", "cost"))
            for ranker in rankers:
                key = f"{method}/{ranker}/{seed}"
                stats[key] = apply(menus[method + "/4"], ranker, j, seed)
        for panel in draw.q.PANELS:
            for ranker in draw.RANKERS:
                trials = []
                for i in range(draw.q.COUNT):
                    ix = menus[f"{panel}_independent{i}"]
                    trials.append(apply(ix, ranker, j, seed))
                stats[f"{panel}/{ranker}/{seed}"] = np.mean(trials, axis=0)
    return dict(fields=list(draw.u.PRIMARY), records=summarize(raw, stats))


def nested(raw):
    fresh.validate(raw)
    native = raw["native"]
    total = raw["limits"][:, -1]
    base = total.cumsum() - total
    stats = {}
    prior_floor = None
    for j, level in enumerate(fresh.c.LEVELS):
        observations = []
        for i, (start, size) in enumerate(zip(base, raw["limits"][:, j], strict=True)):
            idx = slice(start, start + size)
            observations.append(paired(raw["truth"][idx], raw["score"][:, idx], native[i]))
        block = np.stack(observations, axis=1)
        floor = block[0, :, :, COLUMNS.index("floor")]
        if prior_floor is not None and (floor > prior_floor).any():
            raise ValueError("lost support on a wider menu")
        prior_floor = floor
        for method, value in zip(raw["names"], block, strict=True):
            stats[f"{level}/{method}"] = value
    return dict(fields=list(fresh.d.GOALS), records=summarize(raw, stats))


def audit(folder, study):
    if study == "four":
        refs = ["redraw.npz", "union.npz"]
        result = four(*(r.arrays(folder / k) for k in refs))
    elif study == "nested":
        refs = ["forecast-fresh.npz"]
        result = nested(r.arrays(folder / refs[0]))
    else:
        raise ValueError("unknown proposal menu")
    return dict(**result, columns=list(COLUMNS), sha256={k: checksum(folder / k) for k in refs})


def save(folder, study):
    doc = audit(folder, study)
    with (folder / f"shortfall-{study}.json").open("x") as f:
        json.dump(doc, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("four", "nested"))
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    save(args.out, args.study)
