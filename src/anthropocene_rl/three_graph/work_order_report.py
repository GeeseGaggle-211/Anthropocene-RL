"""Information and selection losses as work changes, including tied and stable best jobs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import work_order_controls as control

q = control.q
d = q.d
r = d.core.r
FIELDS = (
    "industry",
    "sites",
    "first_food",
    "first_people",
    "food",
    "non_slaughter",
    "people",
    "fish",
    "gather",
    "products",
    "land",
    "innovation",
    "trades",
)
TOP = [d.d.FIELDS.index(k) for k in FIELDS]
COMPARISONS = {"cancel": (0, 1), "priority": (0, 2), "substitution": (3, 4)}
EPS = 1e-7


def joint_ties(a, b, ok_a, ok_b):
    """Both correct, both changed, using one uniform random tie order across the two contexts."""
    together = a & b
    n = (a | b).sum(1)
    left = (a & ~b & ok_a).sum(1) * (b & ok_b).sum(1) / b.sum(1)
    right = (b & ~a & ok_b).sum(1) * (a & ok_a).sum(1) / a.sum(1)
    both = (together & ok_a & ok_b).sum(1)
    return (both + left + right) / n, 1 - together.sum(1) / n


def menu(y, z):
    best = y.max(0)
    ties = z == z.max(1, keepdims=True)
    picked = (ties * y).sum(1) / ties.sum(1)
    error = (z - z.mean(1, keepdims=True)) - (y - y.mean(0))
    sensitive = (best - y.min(0)) > EPS
    accurate = best - y <= EPS
    gaps = best - picked
    contrasts = {}
    for tag, (i, j) in COMPARISONS.items():
        shared = (accurate[:, i] & accurate[:, j]).any(0)
        stable = shared & sensitive[i] & sensitive[j]
        switches = ~shared
        price = (best[i] + best[j] - (y[:, i] + y[:, j]).max(0)) * 0.5
        right, flip = joint_ties(ties[:, :, i], ties[:, :, j], accurate[:, i], accurate[:, j])
        a, b = ties[:, :, i], ties[:, :, j]
        same_correct = (a & b & accurate[:, i] & accurate[:, j]).sum(1) / (a | b).sum(1)
        costly = (flip - right + same_correct).clip(0, 1)
        result = (gaps[:, i] + gaps[:, j]) * 0.5
        contrasts[tag] = dict(
            switch=switches,
            stable=stable,
            bound=price,
            loss=result,
            hit=right,
            false=costly,
            flip=flip,
            uniform=price + 0.5 * ((y[:, i] + y[:, j]).max(0) - (y[:, i] + y[:, j]).mean(0)),
        )
    return dict(regret=gaps, mae=np.abs(error).mean(1), contrasts=contrasts)


def validate(data, prior):
    eligible = prior["sizes"] > 0
    for k in ("panel", "time", "owner", "regime", "sizes", "work"):
        np.testing.assert_array_equal(data[k], prior[k][eligible])
    np.testing.assert_array_equal(data["truth"][:, :2], prior["truth"][:, :, TOP])
    np.testing.assert_array_equal(data["roles"], prior["roles"])
    names = list(data["methods"])
    n = len(data["roles"])
    if (
        tuple(data["conditions"]) != d.orders.LISTS
        or tuple(data["fields"]) != FIELDS
        or len(names) != len(set(names))
        or len(names) != 48
        or data["forecast"].shape != (len(names), n, len(d.orders.LISTS), len(FIELDS))
        or data["truth"].shape != data["forecast"].shape[1:]
        or not np.isfinite(data["forecast"]).all()
        or not np.isfinite(data["truth"]).all()
        or (data["absent"] > data["work"]).any()
    ):
        raise ValueError("invalid work-order predictions")
    small = np.repeat(data["work"] < 2, data["sizes"])
    for i, j in ((0, 2), (1, 3), (1, 4)):
        np.testing.assert_array_equal(data["truth"][small, i], data["truth"][small, j])
        np.testing.assert_allclose(
            data["forecast"][:, small, i], data["forecast"][:, small, j], atol=2e-5, rtol=2e-5
        )
    for i, k in enumerate(names):
        if "_state_" in k or k in ("role", "zero"):
            z = data["forecast"][i]
            np.testing.assert_allclose(z, np.broadcast_to(z[:, :1], z.shape), atol=2e-5, rtol=2e-5)


def summary(data, prior):
    validate(data, prior)
    return graded(data, FIELDS)


def graded(data, fields, *, detail=False):
    rows = []
    j = 0
    for n in data["sizes"]:
        rows.append(
            menu(
                data["truth"][j : j + n].astype(float), data["forecast"][:, j : j + n].astype(float)
            )
        )
        j += n
    names = data["methods"]

    def average(x, mask):
        if not mask.any():
            return [None] * len(rankers)
        return list(
            r.pool_seeds(dict(zip(names, x[:, mask].mean(1).round(8), strict=True))).values()
        )

    rankers = list(r.pool_seeds(dict.fromkeys(names, 0.0)))
    panels = {"all": np.ones(len(rows), bool), "maps": data["panel"] != d.mix.u.TOWN}
    for key in ("panel", "regime"):
        for k in np.unique(data[key]):
            panels[str(k)] = data[key] == k
    losses = {}
    for k in ("regret", "mae"):
        z = np.stack([a[k] for a in rows], 1)
        losses[k] = (
            np.stack(list(r.pool_seeds(dict(zip(names, z.mean(1), strict=True))).values()))
            .round(8)
            .tolist()
        )
    # A dimensionless priority rule has a ranking but no prediction in physical units.
    losses["mae"][rankers.index("workload")] = None
    tables = {}
    for tag in COMPARISONS:
        values = [row["contrasts"][tag] for row in rows]
        refs = {
            k: np.stack([a[k] for a in values]) for k in ("switch", "stable", "bound", "uniform")
        }
        measured = {
            k: np.stack([a[k] for a in values], 1) for k in ("hit", "false", "flip", "loss")
        }
        parts = {}
        for group, keep in panels.items():
            scope = fields if detail or group in ("all", "maps", d.mix.u.TOWN) else fields[:3]
            entry = {"n": int(keep.sum()), "two_or_more": int((keep & (data["work"] >= 2)).sum())}
            for i, k in enumerate(scope):
                flips = refs["switch"][:, i] & keep
                stable = refs["stable"][:, i] & keep
                entry[k] = dict(
                    reversals=int(flips.sum()),
                    stable=int(stable.sum()),
                    uniform=round(float(refs["uniform"][keep, i].mean()), 8),
                    unknown=round(float(refs["bound"][keep, i].mean()), 8),
                    loss=average(measured["loss"][:, :, i], keep),
                    hit=average(measured["hit"][:, :, i], flips),
                    false=average(measured["false"][:, :, i], stable),
                    flip=average(measured["flip"][:, :, i], stable),
                )
            parts[group] = entry
        tables[tag] = parts
    return dict(
        rankers=rankers,
        by_condition=losses,
        comparisons=tables,
        tasks=int(data["work"].sum()),
        absent=int(data["absent"].sum()),
        conditions=list(d.orders.LISTS),
        fields=list(fields),
    )


def run(path, out):
    train = r.arrays(path / "fit.npz")
    held = r.arrays(path / "held.npz")
    q.check(train, False)
    q.check(held, True)
    shots = {k: v[:, :, TOP] for k, v in control.controls(train, held).items()}
    shots.update({k: z[:, :, TOP] for k, z in held.items() if k.startswith("prior_")})
    log = {}
    sources = {key: d.core.checksum(path / f"{key}.npz") for key in ("fit", "held")}
    for seed in q.SEEDS:
        model = r.arrays(path / f"scores-{seed}.npz")
        for k, digest in sources.items():
            if str(model[k]) != digest:
                raise ValueError("different training inputs")
        for k, values, trace in zip(
            model["methods"], model["forecast"], model["history"], strict=True
        ):
            shots[k] = values[:, :, TOP]
            log[k] = trace.tolist()
    meta = ("sizes", "owner", "panel", "time", "regime", "work", "roles", "absent", "conditions")
    data = dict(
        **{k: held[k] for k in meta},
        truth=held["truth"][:, :, TOP],
        fields=np.array(FIELDS),
        forecast=np.stack(list(shots.values())),
        methods=np.array(list(shots)),
    )
    origin = out / "crew.npz"
    doc = summary(data, r.arrays(origin))
    doc.update(
        training=log,
        features=sources,
        reference=d.core.checksum(origin),
        fit=len(train["sizes"]),
        inputs={f.name: d.core.checksum(f) for f in sorted(path.glob("crew-*.gz"))},
    )
    with (out / "work-orders.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    r.write(out / "work-orders.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
