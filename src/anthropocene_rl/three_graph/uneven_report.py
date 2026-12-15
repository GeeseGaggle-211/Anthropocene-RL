"""Compare harvest selection and switches under redistribution of field resources."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import uneven_fields as u

p, f, g, c, d, r = u.p, u.f, u.g, u.c, u.d, u.r
J = c.J
WIDTH = (*u.SHAPE, g.PLANS, g.BIDS, len(J))
PHYSICAL = (
    "complete",
    "consumed",
    "missing",
    "slaughter",
    "animals",
    "receipts",
    "received",
    "paid",
)


def compact(x):
    unique, ix = np.unique(x, return_inverse=True)
    return unique, ix.reshape(x.shape)


def check(raw, known):
    n = len(raw["keys"])
    m = len(raw["policies"])
    if (
        raw["group"].shape != u.SHAPE
        or len(set(raw["keys"])) != n
        or set(raw["group"].flat) != set(range(n))
        or len(set(raw["policies"])) != m
        or tuple(raw["policies"]) != tuple(known)
        or raw["truth"].shape != WIDTH
        or raw["native"].shape != (*u.SHAPE, len(J))
        or raw["opening"].shape != raw["native"].shape
        or tuple(raw["fields"]) != tuple(J)
        or tuple(raw["choices"]) != tuple(d.h.CHOICES)
        or raw["scores"].shape != (m, n, g.PLANS)
        or raw["bids"].shape != raw["scores"].shape
        or raw["bids"].min() < 0
        or raw["bids"].max() >= g.BIDS
        or not np.issubdtype(raw["bids"].dtype, np.integer)
        or raw["immediate"].shape != raw["scores"].shape
        or raw["compact"].shape != (n, 35 + len(d.PUBLIC))
        or raw["state"].shape[0] != n
        or raw["action"].shape != (n, d.N, len(d.d.ACTION_NAMES))
        or tuple(raw["levels"]) != u.LEVELS
        or tuple(raw["layouts"]) != u.LAYOUT
        or any(not np.isfinite(x).all() for x in raw.values() if x.dtype.kind == "f")
    ):
        raise ValueError("unmatched field layout")
    np.testing.assert_array_equal(raw["public"], raw["group"].ravel())
    counts = np.expm1(raw["compact"][:, :35])
    np.testing.assert_allclose(counts[:, :5].sum(-1), 6, atol=1e-5)
    paired = counts[:, 10:].reshape(n, 5, 5)
    np.testing.assert_allclose(counts[:, :5], paired.sum(1), atol=1e-5)
    np.testing.assert_allclose(counts[:, 5:10], paired.sum(2), atol=1e-5)
    return np.expm1(raw["compact"][:, 36].astype(float))[raw["group"]]


def compare(raw, y, z, bands, a, b):
    which = [a, b]
    part = y[:, which]
    pred = z[:, :, which]
    ids = raw["group"][:, which]
    unique, ix = compact(ids)
    summary = c.compare(
        [u.LAYOUT[a], u.LAYOUT[b]], part, pred, bands[:, which], raw["policies"], ix
    )
    # Exact aliases describe information available to all models. Matching on
    # a partial feature set below describes only the added numerical shortcut.
    x = raw["compact"][ids]
    means = (x[:, 0, ..., 35:37] == x[:, 1, ..., 35:37]).all(-1)
    hist = (x[:, 0, ..., :35] == x[:, 1, ..., :35]).all(-1)
    # The flat state also carries ranges and the common features.
    # Compare the two actual jobs at all three bids, and record separately
    # when the remaining actions in the menu also have identical inputs.
    flat = (x[:, 0, ..., 35:] == x[:, 1, ..., 35:]).all(-1)
    state = raw["state"][ids]
    flat &= (state[:, 0] == state[:, 1]).all(-1)
    positions = raw["action"][ids].reshape(*ids.shape, g.PLANS, g.BIDS, -1)
    same_job = (positions[:, 0] == positions[:, 1]).all(axis=(-2, -1))
    complete = flat & same_job.all(-1)
    flat &= same_job[..., c.FARM] & same_job[..., c.AWAY]
    gain = part[:, 1] - part[:, 0]
    material = abs(gain) > 1
    switched = (part[:, 0] * part[:, 1] < 0) & (abs(part).min(axis=1) > 1)
    target = pred[:, :, 1] - pred[:, :, 0]
    n = len(target)
    errors = abs(target - gain)
    metrics = dict(mae=errors.reshape(n, -1).mean(1))
    if material.any():
        metrics["direction"] = (np.sign(target[:, material]) == np.sign(gain[material])).mean(1)
    if means.any():
        metrics["mae_same_means"] = errors[:, means].mean(1)
    if flat.any():
        metrics["mae_same_flat"] = errors[:, flat].mean(1)
        metrics["response_same_flat"] = abs(target[:, flat]).mean(1)
        metrics["largest_response_same_flat"] = abs(target[:, flat]).max(1)
        metrics["material_response_same_flat"] = (abs(target[:, flat]) > 1).mean(1)
    if (material & means).any():
        eligible = material & means
        metrics["direction_same_means"] = (
            np.sign(target[:, eligible]) == np.sign(gain[eligible])
        ).mean(1)
    summary["change"] = dict(
        unique=len(unique),
        mean_equal=int(means.sum()),
        same_flat=int(flat.sum()),
        same_flat_all_orders=int(complete.sum()),
        same_flat_material=int((flat & material).sum()),
        same_flat_switches=int((flat & switched).sum()),
        same_flat_true_response=float(abs(gain[flat]).mean()) if flat.any() else None,
        switch_equal_means=int((means & switched).sum()),
        active_equal_means=int((means & (abs(part).min(axis=1) > 1)).sum()),
        same_food_counts=int((x[:, 0, ..., 5:10] == x[:, 1, ..., 5:10]).all(-1).sum()),
        same_productivity_counts=int((x[:, 0, ..., :5] == x[:, 1, ..., :5]).all(-1).sum()),
        different_hist_same_means=int((means & ~hist).sum()),
        material_different_hist_same_means=int((material & means & ~hist).sum()),
        hist_equal=int(hist.sum()),
        over_one=int(material.sum()),
        material_starts=int(material.reshape(u.ROOTS, -1).any(1).sum()),
        size=float(abs(gain).mean()),
        **c.stats(raw["policies"], metrics),
    )
    return summary


def slice_menu(raw, layout, food):
    subset = raw["group"][:, layout]
    refs, ix = compact(subset)
    local = dict(
        group=ix,
        truth=raw["truth"][:, layout],
        native=raw["native"][:, layout],
        keys=raw["keys"][refs],
        policies=raw["policies"],
        scores=raw["scores"][:, refs],
        bids=raw["bids"][:, refs],
    )
    return c.offer_loss(local, food[:, layout])


def report(raw, known):
    bands = check(raw, known)
    idx = raw["group"]
    y = raw["truth"][..., J["complete"]].astype(float).mean(-1)
    z = raw["scores"][:, idx].astype(float)
    names = raw["policies"]
    advantage = f.gap_difference(y)
    predicted = f.gap_difference(z)
    labor = {}
    for key, (first, second) in f.LABOR.items():
        a, b = [d.h.CHOICES.index(x) for x in (first, second)]
        labor[key] = c.compare(
            u.LEVELS, y[..., a] - y[..., b], z[..., a] - z[..., b], bands, names, idx, axis=2
        )
    placement = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        placement[u.LAYOUT[a] + "_vs_" + u.LAYOUT[b]] = compare(
            raw, advantage, predicted, bands, a, b
        )
    profiles = {}
    for j, layout in enumerate(u.LAYOUT):
        ids = idx[:, j]
        _, local = compact(ids)
        profiles[layout] = dict(
            field=c.compare(
                u.LEVELS, advantage[:, j], predicted[:, :, j], bands[:, j], names, local
            ),
            decisions=slice_menu(raw, j, y),
        )
    first = raw["realized"][..., 0].reshape(idx.size, g.PLANS, g.BIDS).astype(float).mean(-1)
    return dict(
        field=c.compare(u.LEVELS, advantage, predicted, bands, names, idx, axis=2),
        decisions=c.offer_loss(raw, y),
        by_layout=profiles,
        distribution=placement,
        labor=labor,
        automatic_first={k: float(raw["opening"][..., J[k]].mean(dtype=float)) for k in PHYSICAL},
        first=f.meal(first, names, raw["immediate"][:, idx.ravel()]),
        projections=f.public_projection(raw["projected"], raw["realized"], idx),
    )


def run(path, out):
    home = path.parent / "field"
    train = p.load(home, d.SEEDS)
    inspection = p.load(path, [83])
    predictions, curves = f.forecasts(home, train, inspection, controls=path, components=path)
    summary = r.arrays(p.location(path, 83) / "summary.npz")
    if d.checksum(path / "83.gz") != str(summary["sha"]):
        raise ValueError("changed native evidence")
    match = r.arrays(path / "follow.npz")["native"]
    data = dict(
        **predictions,
        keys=summary["keys"],
        group=summary["groups"].reshape(u.SHAPE),
        truth=summary["truth"].reshape(WIDTH),
        native=summary["native"].reshape(*u.SHAPE, len(J)),
        opening=match.reshape(*u.SHAPE, len(J)),
        fields=np.asarray(list(J)),
        levels=np.array(u.LEVELS),
        layouts=np.array(u.LAYOUT),
        choices=np.array(d.h.CHOICES),
        **{k: v.numpy() for k, v in p.read(inspection, ["compact", "state", "action"]).items()},
    )
    filenames = ("field-forecast.npz", f"{u.GRID}.npz")
    existing = [r.arrays(out / n) for n in filenames]
    # In forecasts() the additional heads are interleaved per encoder.
    # Store the stable order of the two original archives for replay.
    known = np.concatenate([v["policies"] for v in existing])
    if set(known) != set(data["policies"]) or len(known) != len(data["policies"]):
        raise ValueError("missing control")
    order = [data["policies"].tolist().index(k) for k in known]
    for k in u.SCORES:
        data[k] = data[k][order]
    doc = report(data, known)
    if len(curves) != 72:
        raise ValueError("different field predictors")
    with (out / f"{u.DEST}.npz").open("xb") as stream:
        np.savez_compressed(stream, **data)
    r.write(
        out / f"{u.DEST}.json",
        dict(
            reference={k: d.checksum(out / k) for k in filenames},
            fit=train["digest"],
            held=inspection["digest"],
            native_archive=str(summary["sha"]),
            **doc,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
