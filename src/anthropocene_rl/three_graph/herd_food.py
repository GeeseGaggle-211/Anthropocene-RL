"""Rescore matched herds using every harvest, with both specialized and frozen market predictors."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from . import harvest_probe as h
from . import harvest_report as z
from . import herd_data as cattle
from . import herd_report as herd
from . import opportunity_report as r
from . import transfer_report as tr
from .landscape_report import checksum

CHANGES = {"fields": -4, "pasture": -3, "milk": -1}
CONTRASTS = (
    ("fields", "herd", "farm"),
    ("fields", "herd_away", "farm"),
    ("fields", "herd", "fish"),
    ("pasture", "herd_away", "herd"),
    ("pasture", "herd_away", "farm"),
    ("milk", "herd", "farm"),
    ("milk", "herd", "fish"),
    ("fields", "herd_away", "gather"),
    ("pasture", "herd_away", "gather"),
)
FOOD = z.COLUMN["complete"]


def decode(before, after):
    if after["source"] != before or len(after["periods"]) != len(before["branches"]) + 1:
        raise ValueError("different decision or resolution")
    y = [before["native"]] + [q["y"] for q in before["branches"]]
    row = h.d.decode(before, labelled=False)
    measures = [
        h.outcomes(dict(y=q, periods=steps)) for q, steps in zip(y, after["periods"], strict=True)
    ]
    return row, np.array(measures, dtype=np.float32)


def visible(rows):
    """Equality on the decoded public decision, including the set of actual offers."""
    panels = np.arange(len(rows)).reshape(herd.SHAPE[1:])
    result = {}
    for key, axis in CHANGES.items():
        low, high = np.moveaxis(panels, axis, 0)
        result[key] = np.array(
            [rows[i] == rows[j] for i, j in zip(low.flat, high.flat, strict=True)]
        ).reshape(low.shape)
    return result


def replay(path, spec):
    source = path.parent / "herds" / "83.jsonl.gz"
    measurements, inputs = [], []
    visibility = {k: [] for k in CHANGES}
    with gzip.open(source, "rt") as f, gzip.open(path / "83.jsonl.gz", "rt") as g:
        for index in range(herd.SHAPE[0]):
            rows = []
            for _ in range(int(np.prod(herd.SHAPE[1:]))):
                item = json.loads(next(f))
                if item["index"] != index:
                    raise ValueError("unexpected root")
                row, values = decode(item, json.loads(next(g)))
                rows.append(row)
                measurements.append(values)
            inputs.extend(r.blocks(rows, spec))
            for k, equal in visible(rows).items():
                visibility[k].append(equal)
            print("matched", index + 1, flush=True)
        if f.read() or g.read():
            raise ValueError("additional comparison")
    values = np.stack(measurements)
    return inputs, dict(
        truth=values[:, 1:].reshape(*herd.PROGRAMS, len(h.FIELDS)),
        native=values[:, 0].reshape(*herd.SHAPE, len(h.FIELDS)),
        fields=np.array(h.FIELDS),
        **{"equal_" + k: np.stack(x) for k, x in visibility.items()},
    )


def check(previous, raw):
    if (
        tuple(raw["fields"]) != h.FIELDS
        or tuple(previous["fields"]) != cattle.FIELDS
        or tuple(previous["plans"]) != cattle.CHOICES
        or tuple(previous["herds"]) != cattle.HERDS
        or tuple(previous["native_fields"]) != tuple(h.p.MEASURES)
    ):
        raise ValueError("different source field order")
    for key, dims, names in (
        ("truth", herd.PROGRAMS, cattle.FIELDS),
        ("native", herd.SHAPE, h.p.MEASURES),
    ):
        actual = raw[key]
        if actual.shape != (*dims, len(h.FIELDS)) or not np.isfinite(actual).all():
            raise ValueError("incomplete receipt table")
        for name in ("local", "animals", "slaughter", "paid", "received", "missing", "stock"):
            old = {"stock": "food", "missing": "shortage"}.get(name, name)
            np.testing.assert_allclose(
                actual[..., z.COLUMN[name]], previous[key][..., names.index(old)], rtol=1e-6
            )
        np.testing.assert_allclose(
            actual[..., FOOD],
            actual[..., z.COLUMN["local"]]
            + sum(actual[..., z.COLUMN[k]] for k in ("lake", "marine", "hunt", "forage")),
            rtol=2e-6,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            actual[..., z.COLUMN["receipts"]],
            actual[..., FOOD]
            + actual[..., z.COLUMN["slaughter"]]
            - actual[..., z.COLUMN["wasted"]],
            rtol=2e-6,
            atol=1e-5,
        )


def program(predictions):
    names, values, bids = [], [], []
    for k, y in predictions.items():
        x = y.reshape(*herd.PROGRAMS, len(h.FIELDS))
        if not np.isfinite(x).all():
            raise ValueError("invalid forecast")
        names.append(k)
        values.append(x[..., FOOD].mean(-1))
        bids.append(price(x.astype(np.float64)).argmax(-1))
    return dict(
        policies=np.array(names), scores=np.stack(values), bids=np.stack(bids).astype(np.uint8)
    )


def price(x):
    return (
        x[..., z.COLUMN["received"]]
        + 0.25 * x[..., z.COLUMN["tools"]]
        - 0.75 * x[..., z.COLUMN["paid"]]
    )


def paired_table(names, values):
    table = dict(zip(names, np.stack(list(values.values()), 1), strict=True))
    return dict(mean=herd.rows(r.pool_seeds(table), values), individual=herd.rows(table, values))


def cross(a, b, axis, equal, names):
    """a is the physical advantage and b estimates it, with a leading policy dimension."""
    y = np.moveaxis(a, axis, 0)
    f = np.moveaxis(b, axis + 1 if axis >= 0 else axis, 1)
    if y.shape[0] != 2 or f.shape != (len(names), *y.shape) or equal.shape != y.shape[1:]:
        raise ValueError("unaligned opportunity contrast")
    active = np.abs(y).min(0) > 1
    flip = active & (y[0] * y[1] < 0)
    stable = active & ~flip
    right = np.sign(f) == np.sign(y)
    # For the two-option loss an exact tie splits the two choices equally.
    missed = np.abs(y) * ((~right).astype(float) - 0.5 * ((f == 0) & (y != 0)))
    both = right.all(1)
    values = dict(
        gap=missed.reshape(len(names), -1).mean(1),
        mae=abs(f - y).reshape(len(names), -1).mean(1),
    )
    if flip.any():
        values["both"] = both[:, flip].mean(1)
        values["on_flip"] = missed.mean(1)[:, flip].mean(1)
    if stable.any():
        values["false_flip"] = (f[:, 0] * f[:, 1] < 0)[:, stable].mean(1)
    return dict(
        pairs=int(active.size),
        active=int(active.sum()),
        changed=int(flip.sum()),
        roots=int(flip.reshape(len(flip), -1).any(1).sum()),
        identical=int(equal.sum()),
        hidden=int((equal & flip).sum()),
        **paired_table(names, values),
    )


def reversals(raw, y, scores, names):
    return {
        f"{key}_{i}_vs_{j}": cross(
            herd.delta(y, i, j),
            herd.delta(scores, i, j),
            CHANGES[key],
            raw["equal_" + key],
            names,
        )
        for key, i, j in CONTRASTS
    }


def decisions(physical, local, bids, zhat, names, split):
    x = physical[:, :, :, split]
    scores = zhat[:, :, :, :, split]
    if scores.shape != (len(names), *x.shape[:-2]) or not np.isfinite(scores).all():
        raise ValueError("misaligned program table")
    y = x[..., FOOD].mean(-1)
    old = local[:, :, :, split]
    rank = np.argsort(-scores, kind="stable", axis=-1)
    chosen = rank[..., 0]
    best = np.take_along_axis(np.broadcast_to(y, scores.shape), rank[..., :3], axis=-1).max(-1)

    def avg(v):
        return v.reshape(len(names), -1).mean(1)

    data = dict(
        menu=avg(tr.regret(y, chosen)),
        local=avg(tr.regret(old, chosen)),
        core=avg(tr.regret(y[..., :7], scores[..., :7].argmax(-1))),
        specialist=avg(tr.regret(y[..., 13:], scores[..., 13:].argmax(-1))),
        top3=avg(y.max(-1) - best),
        bid=avg(tr.regret(price(x), bids[:, :, :, :, split])),
    )
    for k in ("complete", "slaughter", "consumed", "animals", "receipts", "missing"):
        data[k] = avg(tr.take(x[..., z.COLUMN[k]].mean(-1), chosen))
    return paired_table(names, data)


def baseline(raw):
    truth = raw["truth"].astype(float)
    native = raw["native"].astype(float)
    old = truth[..., z.COLUMN["local"]].mean(-1)
    y = truth[..., FOOD].mean(-1)
    best = y.max(-1)
    ceiling = np.where(old >= old.max(-1, keepdims=True) - 1e-4, y, -np.inf).max(-1)
    gap = best - ceiling
    meals = truth[..., z.COLUMN["receipts"]].mean(-1)
    ref = dict(
        roots=len(y),
        states=int(best.size),
        programs=int(np.prod(truth.shape[:-1])),
        ceiling=herd.stats(best),
        outside=int((native[..., FOOD] > best + 1e-4).sum()),
        receipt_ceiling=herd.stats(meals.max(-1)),
        receipts_outside=int((native[..., z.COLUMN["receipts"]] > meals.max(-1) + 1e-4).sum()),
        uniform=herd.stats(best - y.mean(-1)),
        uniform_bid=herd.stats(price(truth).max(-1) - price(truth).mean(-1)),
        missed=herd.stats(gap),
        affected={str(t): int((gap > t).sum()) for t in (0.0001, 1, 10, 50)},
        native={k: herd.stats(native[..., j]) for k, j in z.COLUMN.items()},
        positive={k: int((truth[..., j] > 1e-4).sum()) for k, j in z.COLUMN.items()},
        frequency={k: int((y.argmax(-1) == j).sum()) for j, k in enumerate(cattle.CHOICES)},
    )
    areas = {}
    for i, field in enumerate(("marginal", "productive")):
        for j, supply in enumerate(("thin", "rich")):
            a = y[:, i, j]
            areas[f"{field}_{supply}"] = dict(
                programs={k: herd.stats(a[..., n]) for n, k in enumerate(cattle.CHOICES)},
                distant_over_farm=herd.stats(herd.delta(a, "herd_away", "farm")),
                distant_over_home=herd.stats(herd.delta(a, "herd_away", "herd")),
                home_over_farm=herd.stats(herd.delta(a, "herd", "farm")),
                gather_over_farm=herd.stats(herd.delta(a, "gather", "farm")),
            )
    return dict(offers=ref, geography=areas)


def report(previous, raw):
    check(previous, raw)
    result = baseline(raw)
    x = raw["truth"].astype(float)
    local = previous["truth"][..., cattle.FIELDS.index("local")].astype(float).mean(-1)
    y = x[..., FOOD].mean(-1)
    for k, study in (("herds", previous), ("markets", raw)):
        names = list(study["policies"])
        scores = study["scores"].astype(float)
        if (
            len(set(names)) != len(names)
            or scores.shape != (len(names), *y.shape)
            or study["bids"].shape != scores.shape
            or np.any(study["bids"] >= 3)
            or np.any(study["bids"] < 0)
        ):
            raise ValueError("different policies")
        result[k] = dict(
            sections={
                name: decisions(x, local, study["bids"], scores, names, part)
                for name, part in herd.CATEGORIES.items()
            },
            changes=reversals(raw, y, scores, names),
            original=reversals(raw, local, scores, names),
        )
    return result


@torch.inference_mode()
def run(path, out):
    earlier = json.loads((out / "herds.json").read_text())
    name = "83.jsonl.gz"
    if checksum(path.parent / "herds" / name) != earlier["sha256"][name]:
        raise ValueError("different opener stream")
    old = r.arrays(out / "herds.npz")
    fit_path = path.parent / "harvest"
    fit, spec, _ = h.training(fit_path)
    inputs, raw = replay(path, spec)
    check(old, raw)
    print("physical outcomes checked", flush=True)
    frozen, _ = z.forecasts(fit_path, fit, spec, inputs)
    raw.update(program(frozen))
    doc = report(old, raw)
    doc.update(sha256=checksum(path / name), reference=checksum(out / "herds.npz"))
    with (out / "herd-food.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "herd-food.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
