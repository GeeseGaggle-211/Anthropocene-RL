"""Classical controls for the agricultural projection factorial, grouped by public queries."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import field_probe as p
from . import opportunity_baselines as b

d = p.d
WIDTH = 4096


def tabular(data):
    rows = p.read(data, ["state", "action", "compact", "outlook"])
    rows["ledger"] = p.ledger(rows.pop("compact"), rows["action"])
    return rows


def inputs(rows, indices, mode):
    order = [rows["action"]]
    if mode in ("both", "ledger"):
        order.append(rows["ledger"])
    if mode == "summary":
        order.append(p.summary(rows["ledger"])[:, :, 35:-50])
    if mode in ("both", "outlook"):
        order.append(rows["outlook"])
    state = rows["state"][indices]
    features = torch.cat([x[indices] for x in order], -1).flatten(0, 1)
    owner = torch.arange(len(indices)).repeat_interleave(d.N)
    return state, features, owner


def design(data, names, interactions):
    state, action, owner = data
    for ids in torch.arange(len(owner)).split(WIDTH):
        yield b.design((state, action[ids], owner[ids]), names, interactions)


def ridge(train, test, y, names, interactions):
    # All menus have the same size. Match the per-opening weighting in
    # opportunity_baselines.Controls without a giant double precision matrix.
    total, square, xy = 0, 0, 0
    for x, labels in zip(design(train, names, interactions), y.split(WIDTH), strict=True):
        v = x.double()
        total = total + v.sum(0)
        square = square + v.T @ v
        xy = xy + v.T @ labels.double()
    m = total / len(y)
    gram = square - total[:, None] * m[None, :]
    sd = (gram.diagonal() / (len(y) - 1)).clamp_min(0.05**2).sqrt()
    bias = y.double().mean(0)
    cross = xy - total[:, None] * bias
    penalty = torch.diag(0.1 * d.N * sd.square())
    coeff = torch.linalg.solve(gram + penalty, cross).float()
    return torch.cat(
        [(x - m.float()) @ coeff + bias.float() for x in design(test, names, interactions)]
    )


def forests(train, test, y, names):
    from sklearn.ensemble import ExtraTreesRegressor

    relative = p.delta(y.reshape(-1, d.N, len(p.FIELDS))).flatten(0, 1)
    scale = relative.std(0).clamp_min(0.01)
    model = ExtraTreesRegressor(
        n_estimators=48, min_samples_leaf=8, max_features=0.35, n_jobs=1, random_state=73
    )
    model.fit(b.design(train, names, False).numpy(), (relative / scale).numpy())
    return torch.cat(
        [
            torch.from_numpy(model.predict(v.numpy())).float() * scale
            for v in design(test, names, False)
        ]
    )


def means(train, test, y, names):
    index = b.strata(*train, names)
    qty = len(b.d.GOODS) * 16
    sums = y.new_zeros(qty, y.size(-1)).index_add_(0, index, y)
    n = torch.bincount(index, minlength=qty)[:, None]
    values = torch.where(n > 0, sums / n.clamp_min(1), y.mean(0))
    return values[b.strata(*test, names)]


def neighbors(data, mode):
    # Search in the visible ledger before matching a job. Appending
    # columns after the market indicators preserves their offsets.
    state, action, owner = data
    if mode in ("ledger", "summary", "both"):
        extra = len(d.PUBLIC) + (0 if mode == "summary" else 35)
        start = len(d.d.ACTION_NAMES)
        measurements = action[:: d.N, start : start + extra]
        state = torch.cat([state, measurements], dim=1)
        # Constant within each opening, hence irrelevant in program space.
        action = torch.cat([action[:, :start], action[:, start + extra :]], dim=1)
    return state, action, owner


def predict(fit, held, *, allow_unseen=False):
    names = fit["columns"]
    if names != held["columns"]:
        raise ValueError("different feature names")
    a, b0 = tabular(fit), tabular(held)
    y = fit["y"].flatten(0, 1)
    for mode in p.MODES:
        train = inputs(a, fit["groups"], mode)
        test = inputs(b0, torch.arange(held["size"]), mode)
        if mode == "plain":
            yield "mean", means(train, test, y, names)
        yield (
            "nearest_" + mode,
            b.nearest(
                (*neighbors(train, mode), y, names),
                neighbors(test, mode),
                allow_unseen=allow_unseen,
            ),
        )
        for cross in (False, True):
            yield (
                ("interaction_" if cross else "ridge_") + mode,
                ridge(train, test, y, names, cross),
            )
        yield "trees_" + mode, forests(train, test, y, names)
        del train, test


def run(path, fit, held, *, allow_unseen=False):
    out = {}
    for key, x in predict(fit, held, allow_unseen=allow_unseen):
        if not x.isfinite().all() or x.shape != (held["size"] * d.N, len(p.FIELDS)):
            raise ValueError("invalid baseline")
        out[key] = x.reshape(held["size"], d.N, -1).numpy()
        print(key, flush=True)
    with (path / "controls.npz").open("xb") as f:
        np.savez_compressed(f, **out, fit=fit["digest"], held=held["digest"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, p.load(args.path, d.SEEDS), p.load(args.path, [83]))
