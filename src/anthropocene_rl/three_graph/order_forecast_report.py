"""Separate the direction, magnitude and dependence of public order estimates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import order_forecast_probe as p

d = p.d
book = d.book
r = book.r
COMPARISONS = (
    ("frozen", "ledger"),
    ("ledger", "direction"),
    ("direction", "rough"),
    ("rough", "continuous"),
    ("rough", "mute_rough"),
    ("continuous", "mute_continuous"),
)


@torch.inference_mode()
def predictions(folder, held, digest):
    results = {}
    curves = {}
    for seed in d.SEEDS:
        for arm in d.ARMS:
            key = d.identifier(arm, seed)
            for mode in d.VIEWS:
                tag = p.name(arm, seed, mode)
                model, history = p.read(folder, tag, digest)
                curves[tag] = history
                for mute in (False, True) if mode in ("rough", "continuous") else (False,):
                    label = ("mute_" if mute else "") + mode
                    x = p.features(mode, held, key, mute=mute)
                    z = model.predict(x)
                    for head, v in zip(p.HEADS, z, strict=True):
                        scores = v.numpy()
                        if not np.isfinite(scores).all():
                            raise ValueError("invalid policy readout")
                        results[f"{arm}_{label}_{head}_{seed}"] = scores
            print(arm, seed, flush=True)
    return results, curves


def pack(held, scores):
    # The joint physical estimate is kept as a standalone, unfitted comparator.
    hint = held["coverage"][:, :, [2, 5]].astype(float)
    table = np.stack(list(scores.values())).astype(float)
    delta = table[:, :, 1] - table[:, :, 0]
    return dict(
        policies=np.array(list(scores)),
        delta=delta,
        truth=held["truth"].copy(),
        public=held["coverage"].copy(),
        columns=held["fields"],
        cases=held["owner"],
        literal=hint[:, 1] - hint[:, 0],
    )


def inspect(a, source):
    if tuple(a["columns"]) != d.COLUMNS or len(set(a["policies"])) != len(a["policies"]):
        raise ValueError("forecast schema")
    n = len(source["cases"])
    if (
        a["public"].shape != (n, 2, d.FEATURES)
        or a["delta"].shape != (len(a["policies"]), n, len(d.COLUMNS))
        or a["truth"].shape != (n, 2, len(d.COLUMNS))
        or any(not np.isfinite(a[key]).all() for key in ("delta", "truth", "public"))
        or np.min(a["public"]) < 0
        or np.max(a["public"]) > 1
    ):
        raise ValueError("invalid coverage")
    np.testing.assert_array_equal(a["cases"], source["cases"])
    np.testing.assert_array_equal(a["truth"][:, :, :2], source["truth"])
    z = a["public"][:, :, [2, 5]].astype(float)
    np.testing.assert_array_equal(z[:, 1] - z[:, 0], a["literal"])
    for k in (0, 3):
        np.testing.assert_allclose(
            a["public"][:, :, k + 2], a["public"][:, :, k : k + 2].min(-1), rtol=0, atol=1e-7
        )


def paired_changes(a):
    y = a["truth"].astype(float)
    diff = y[:, 1] - y[:, 0]
    costs, _ = book.pair_integral(diff[:, :2], a["delta"][:, :, :2])
    by_name = {name: j for j, name in enumerate(a["policies"])}
    owners = a["cases"]
    groups = np.unique(owners)
    raw = a["public"][:, 1] - a["public"][:, 0]
    rounded = (np.floor(4 * abs(raw) + 0.5) > 0).any(1)
    out = {}
    for i, j in COMPARISONS:
        comparisons = {}
        for seed in d.SEEDS:
            for arm in d.ARMS:
                for kind in p.HEADS:
                    left, right = [by_name[f"{arm}_{k}_{kind}_{seed}"] for k in (i, j)]
                    delta = costs[right] - costs[left]
                    start = np.array([delta[owners == o].mean() for o in groups])
                    a0, a1 = a["delta"][[left, right], :, :2]
                    comparisons[f"{arm}_{kind}_{seed}"] = dict(
                        change=round(float(delta.mean()), 9),
                        rounded_signal=round(float(delta[rounded].mean()), 9),
                        rounded_zero=round(float(delta[~rounded].mean()), 9),
                        by_opening=round(float(start.mean()), 9),
                        improved=int((start < -1e-6).sum()),
                        worse=int((start > 1e-6).sum()),
                        equal_value_choice_changed=int(
                            (np.sign(a0.sum(-1)) != np.sign(a1.sum(-1))).sum()
                        ),
                        forecast_changed=int((abs(a1 - a0).max(-1) > 1e-6).sum()),
                        by_start=start.round(8).tolist(),
                    )
        out[f"{i}_to_{j}"] = comparisons
    return out


def coverage(a):
    gap = a["public"][:, 1] - a["public"][:, 0]
    x = np.where(abs(gap) > d.EPS, gap, 0.0)
    rough = np.floor(4 * abs(x) + 0.5) / 4
    actual = a["truth"][:, 1, :2] - a["truth"][:, 0, :2]
    proxy = a["literal"]
    active = abs(actual).max(-1) > book.LARGE
    detected = abs(proxy).max(-1) > book.LARGE
    return dict(
        different_sign=int((x != 0).any(1).sum()),
        magnitude_nonzero=int((rough > 0).any(1).sum()),
        continuous_residual=int((abs(rough - abs(x)).max(1) > 1e-6).sum()),
        nonbinary=int(((rough > 0) & (rough < 1)).any(1).sum()),
        active=int(active.sum()),
        detected=int((active & detected).sum()),
        quiet=int((~active).sum()),
        false_alarm=int((~active & detected).sum()),
    )


def comparators(literal):
    """Match the numerical tolerance in visible() before determining signs or weights."""
    s = np.where(abs(literal) > d.EPS, literal, 0.0)
    return np.stack([s, np.sign(s), np.sign(s) * np.floor(4 * abs(s) + 0.5) / 4])


def report(a, source):
    inspect(a, source)
    y = a["truth"].astype(float)
    truth = y[:, 1] - y[:, 0]
    names = list(a["policies"])
    side = {}
    for i, k in enumerate(d.COLUMNS):
        side[k] = np.abs(a["delta"][:, :, i] - truth[:, i]).mean(-1)
    extra = ["literal_capacity", "literal_direction", "literal_quarters"]
    terms = comparators(a["literal"])
    joint = dict(
        source,
        policies=np.concatenate([a["policies"], extra, source["policies"]]),
        delta=np.concatenate([a["delta"][:, :, :2], terms, source["delta"]]),
    )
    if len(set(joint["policies"])) != len(joint["policies"]):
        raise ValueError("conflicting policy names")
    return dict(
        **book.report(joint),
        coverage=coverage(a),
        comparisons=paired_changes(a),
        response_mae=book.table(names, side),
        zero_mae=dict(zip(d.COLUMNS, np.abs(truth).mean(0).round(8).tolist(), strict=True)),
    )


def run(folder, out):
    fit = p.arrays(folder, "fit")
    held = p.arrays(folder, "held")
    if set(fit["keys"]) & set(held["keys"]):
        raise ValueError("overlapping order data")
    inputs = {k: book.checksum(folder / (k + ".npz")) for k in ("fit", "held")}
    models, history = predictions(folder, held, inputs["fit"])
    for k, v in p.controls(fit, held):
        models["public_" + k] = v
        print(k, flush=True)
    a = pack(held, models)
    path = out / "order-book.npz"
    summary = report(a, r.arrays(path))
    with (out / "order-forecast.npz").open("xb") as f:
        np.savez_compressed(f, **a)
    r.write(
        out / "order-forecast.json",
        dict(inputs=inputs, reference=book.checksum(path), history=history, **summary),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=d.OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.folder, args.out)
