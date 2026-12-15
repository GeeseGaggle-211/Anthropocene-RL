"""Separate real opportunity, null changes, policy mistakes and pair consistency."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import textile_report as original
from . import tool_cut_probe as p

x = p.x
r = x.r
TAG = "tool-cuts"
TOL = original.TOL
QUANTITIES = ("fraction", "log_quantity")
METRICS = (
    "mae",
    "rmse",
    "physical",
    "bias",
    "changed",
    "unchanged",
    "band_static",
    "band_moves",
    "tie",
    "choice",
    "wins",
    "losses",
    "self",
    "antisymmetric",
    "proportional",
    "saturation",
    "subtract_self",
    "reverse_average",
    "keep_on_tie",
    "cut_on_tie",
)
RANKING = ("intact", "removed", "quarter")


def names():
    levels, changes = [], []
    for view in p.old.VIEWS:
        for kind in ("intact", "exposed"):
            levels.extend(f"{q}_{view}_{kind}" for q in p.old.SIMPLE)
        for mode in p.ANCHORS:
            changes.extend(f"{q}_{view}_direct_{mode}" for q in p.old.SIMPLE)
    for seed in p.old.q.SEEDS:
        for view in p.old.VIEWS:
            for arm in p.old.q.ARMS:
                for stage in p.VARIANTS:
                    levels.extend(f"{arm}_{view}_{stage}_{head}_{seed}" for head in p.old.HEADS)
                for mode in p.ANCHORS:
                    changes.extend(f"{arm}_{view}_direct_{mode}_{q}_{seed}" for q in p.LOSSES)
    return levels, changes


def audit(raw, prior):
    p.source.validate(raw, True)
    for k in p.source.CHANGES:
        np.testing.assert_array_equal(prior[k], raw[k][:, :2], err_msg=k)
    for k in ("sizes", "panel", "time", "owner", "roles", "regime", "people", "local"):
        np.testing.assert_array_equal(prior[k], raw[k])
    ordered, paired = names()
    n = len(raw["roles"])
    if list(raw["levels_names"]) != ordered or list(raw["changes_names"]) != paired:
        raise ValueError("different comparison")
    if raw["levels"].shape != (len(ordered), n, 3, 2) or raw["changes"].shape != (
        len(paired),
        n,
        5,
    ):
        raise ValueError("incomplete forecasts")
    if len(set(ordered + paired)) != len(ordered + paired) or any(
        not np.isfinite(raw[k]).all() for k in ("levels", "changes", "history")
    ):
        raise ValueError("repeated or invalid forecasts")
    expected = {k for k in ordered + paired if k.endswith(("_73", "_79"))}
    if (
        set(raw["runs"]) != expected
        or len(raw["runs"]) != len(expected)
        or raw["history"].shape != (len(expected), p.old.q.BASE.EPOCHS)
    ):
        raise ValueError("mismatched training traces")
    for key in expected:
        if "_absolute_" in key and "_direct_" not in key:
            i, j = (
                raw["runs"].tolist().index(k) for k in (key, key.replace("_absolute_", "_cost_"))
            )
            np.testing.assert_array_equal(raw["history"][i], raw["history"][j])
    repeats = []
    methods = prior["methods"].tolist()
    for j, tag in enumerate(ordered):
        if "_intact" not in tag:
            continue
        base = tag.replace("_intact", "") if not tag.startswith("mean_") else "mean"
        previous = prior["predictions"][methods.index(base)]
        current = raw["levels"][j, :, :2]
        np.testing.assert_allclose(previous, current, rtol=1e-5, atol=1e-5, err_msg=tag)
        repeats.append(float(np.abs(previous - current).max()))
    return max(repeats)


def predictions(raw):
    names0 = ["midpoint", "optimistic", *raw["levels_names"].tolist()]
    order = raw["request"][:, :, x.TEXTILE]
    chosen = raw["levels"].astype(float)
    baseline = raw["bands"][:, :, x.f.BANDS.index("Cloth"), :2].mean(-1)
    rules = [np.minimum(order, v) for v in (baseline, raw["capacity"][..., -1])]
    scores = np.concatenate(
        [np.stack([np.stack((v / order, np.log1p(v)), -1) for v in rules]), chosen]
    )
    # A dedicated labor score is only identified within its own list.
    valid = np.array(["_cost_" not in v for v in names0])
    a, b = np.moveaxis(scores[valid], -1, 0)
    fractions = (a.clip(0, 1), np.expm1(np.clip(b, 0, np.log1p(order))) / order)
    changes = [np.zeros((1, len(order), len(p.PAIRS)))]
    labels = ["zero"]
    for idx, levels in enumerate(fractions):
        keep = np.arange(0 if idx == 0 else 2, len(levels))
        changes.append(np.stack([levels[keep, :, j] - levels[keep, :, i] for i, j in p.PAIRS], -1))
        for j in keep:
            name = np.asarray(names0)[valid][j]
            labels.append(name if j < 2 else f"{name}_{QUANTITIES[idx]}")
    labels.extend(raw["changes_names"].tolist())
    changes.append(raw["changes"].astype(float))
    if len(labels) != len(set(labels)):
        raise ValueError("ambiguous estimates")
    return names0, scores, labels, np.concatenate(changes)


def column(difference, actual, quantity, band_moved, w, slot):
    if slot not in [0, 1] or difference.shape[1:] != (len(actual), len(p.PAIRS)):
        raise ValueError("incomplete order contrast")
    if np.any(quantity <= 0) or not np.isclose(w.sum(), 1) or np.any(w <= 0):
        raise ValueError("invalid demand or weight")
    clipped = difference.clip(-1, 1)
    y = actual / quantity
    gain = actual > TOL
    loss = actual < -TOL
    active = gain | loss
    z = clipped[..., slot]
    tied = abs(z * quantity) <= TOL
    cut = np.where(tied, 0.5, (z > 0).astype(float))
    regret = np.maximum(y, 0) - cut * y
    err = z - y
    mae = abs(err)

    def rate(group):
        if not group.any():
            return np.full(len(z), -1.0)
        return np.average(
            np.where(tied[:, group], 0.5, np.sign(z[:, group]) == np.sign(y[group])),
            axis=1,
            weights=w[group],
        )

    cells = [
        mae @ w,
        np.sqrt(err**2 @ w),
        mae @ (w * quantity),
        err @ w,
        mae @ (w * active),
        mae @ (w * ~active),
        mae @ (w * ~band_moved),
        mae @ (w * band_moved),
        tied @ w,
        regret @ w,
        rate(gain),
        rate(loss),
        abs(clipped[..., 2]) @ w,
        abs(z + clipped[..., slot + 3]) @ w,
        abs(clipped[..., 0] * (1 if slot == 0 else 1 - p.source.t.QUARTER) - y) @ w,
        (abs(difference[..., slot]) > 1) @ w,
        abs((difference[..., slot] - difference[..., 2]).clip(-1, 1) - y) @ w,
        abs(((difference[..., slot] - difference[..., slot + 3]) * 0.5).clip(-1, 1) - y) @ w,
        (regret + 0.5 * tied * y) @ w,
        (regret - 0.5 * tied * y) @ w,
    ]
    measures = np.stack(cells, axis=1)
    np.testing.assert_allclose(
        measures[:, 4] + measures[:, 5], measures[:, 0], rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(
        measures[:, 6] + measures[:, 7], measures[:, 0], rtol=1e-9, atol=1e-12
    )
    return dict(
        changed=int(active.sum()),
        gain=int(gain.sum()),
        loss=int(loss.sum()),
        active_weight=float(w @ active),
        gain_weight=float(w @ gain),
        loss_weight=float(w @ loss),
        band_static_changed=int((~band_moved & active).sum()),
        tied_gains=(tied & gain).sum(1).tolist(),
        tied_losses=(tied & loss).sum(1).tolist(),
        band_moved=int(band_moved.sum()),
        maximum=float(np.maximum(y, 0) @ w),
        average=float(y @ w),
        values=measures.round(9).tolist(),
    )


def ranking(sizes, outputs, scores, qty):
    first = sizes.cumsum() - sizes
    best = np.maximum.reduceat(outputs, first)
    if not (qty == np.repeat(qty[first], sizes)).all():
        raise ValueError("varying demand")
    top = scores == np.repeat(np.maximum.reduceat(scores, first, axis=1), sizes, axis=1)
    average = np.add.reduceat(top * outputs[None, :, :, None], first, axis=1) / np.add.reduceat(
        top.astype(int), first, axis=1
    )
    missed = (best[None, :, :, None] - average) / qty[first][None, :, None, None]
    return missed.mean(1).round(9).tolist()


def summary(raw, prior):
    error = audit(raw, prior)
    labels, scores, methods, changes = predictions(raw)
    groups = {}
    town = raw["panel"] == x.c.u.TOWN
    for key, ix in dict(
        all=town | ~town, towns=town, maps=~town, Archipelagos=raw["panel"] == "Archipelagos"
    ).items():
        mask = np.repeat(ix, raw["sizes"])
        sizes = raw["sizes"][ix]
        w = np.repeat(1 / sizes, sizes) / len(sizes)
        order = raw["request"][mask, 0, x.TEXTILE]
        y = raw["details"][mask, :, x.TEXTILE, x.OUTPUT]
        b = raw["bands"][mask, :, x.f.BANDS.index("Cloth"), :2]
        z = changes[:, mask]
        groups[key] = dict(
            openings=len(sizes),
            rows=len(order),
            ranking=ranking(sizes, y, scores[:, mask], order),
            **{
                name: column(z, y[:, j] - y[:, 0], order, (b[:, j] != b[:, 0]).any(-1), w, j - 1)
                for j, name in enumerate(RANKING[1:], 1)
            },
        )
    return dict(
        effects=methods,
        metrics=list(METRICS),
        checks=list(p.CHECKS),
        occupations=labels,
        conditions=list(RANKING),
        targets=list(QUANTITIES),
        largest_replay_difference=error,
        panels=groups,
    )


def run(path, out):
    train, held = p.source.read(path)
    checksum = x.d.d.core.checksum
    sources = {n: checksum(path / (n + ".npz")) for n in ("fit", "held")}
    scores = [r.arrays(path / f"predictions-{tag}.npz") for tag in ("controls", *p.old.q.SEEDS)]
    if any(v != str(record[k]) for record in scores for k, v in sources.items()):
        raise ValueError("inconsistent training or inspection sample")
    for name in ("levels", "changes", "levels_names", "changes_names"):
        held[name] = np.concatenate([rec[name] for rec in scores])
    for k in ("runs", "history"):
        held[k] = np.concatenate([rec[k] for rec in scores[1:]])
    src = out / "textile.npz"
    doc = summary(held, r.arrays(src))
    y = train["details"][:, :, x.TEXTILE, x.OUTPUT]
    delta = y[:, 1] - y[:, 0]
    fit = dict(
        openings=len(train["sizes"]),
        staff=len(delta),
        gain=int((delta > TOL).sum()),
        loss=int((delta < -TOL).sum()),
    )
    with (out / (TAG + ".npz")).open("xb") as file:
        np.savez_compressed(file, **held)
    r.write(
        out / (TAG + ".json"),
        dict(
            **doc,
            fit=fit,
            source=checksum(src),
            inputs=sources,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    a = parser.parse_args()
    run(a.path, a.out)
