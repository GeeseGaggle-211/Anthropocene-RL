"""Forecast changing priorities with fixed-width public production and shortage bands."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import job_outlook as q

p, d = q.p, q.d
MODES = ("base", "capacity", "direction", "magnitude", "bands", "residual")
# At inference only, use the same weights with less detailed information.
MASK = {"magnitude": "direction", "bands": "magnitude", "residual": "magnitude"}


def estimate(raw):
    """One pair, both orders, both jobs. Band width is not an uncertainty interval."""
    rows = np.asarray(raw, dtype=np.float64)
    if (
        rows.shape[1:] != (2, 2, len(q.TERMS))
        or len(rows) == 0
        or not np.isfinite(rows).all()
        or rows.min() < 0
        or (rows[:, 0, :, :2] != rows[:, 1, :, :2]).any()
    ):
        raise ValueError("changed jobs, nonfinite or missing bands")
    quantity, total, lo, hi, gap, top = np.moveaxis(rows, -1, 0)
    if (quantity <= 0).any() or (total < quantity).any():
        raise ValueError("nonpositive work or incomplete account")
    for lower, upper in ((lo, hi), (gap, top)):
        public = ((lower == 0) | (np.frexp(lower)[0] == 0.5)) & (upper == 2 * lower)
        valid = public | ((lower == 0) & (upper == 1 / 1024))
        if not valid.all():
            raise ValueError("non-public band")
    midpoint = np.minimum((lo + hi) * 0.5 / total, 1)
    low, high = np.maximum(lo, total - top), np.minimum(hi, total - gap)
    # Positive buckets include their lower limit only. When the two
    # upper limits just sum to the request no production can satisfy both.
    empty = (high < low) | (
        (high == low) & ((hi + top == total) | ((lo == 0) & (hi > 0)) | ((gap == 0) & (top > 0)))
    )
    implied = np.where(empty, midpoint, np.clip((low + high) * 0.5 / total, 0, 1))
    # Include both ambiguous accounts and the evidence that a gap may
    # have come from ordinary demand for coverage rather than this job.
    details = np.stack(
        [lo / total, hi / total, gap / total, top / total, total > quantity, empty, implied], -1
    )
    return dict(midpoint=midpoint, gap=implied, detail=details)


def features(mode, sample, key=None):
    if mode not in MODES:
        raise ValueError("unknown public input")
    info = estimate(sample["public"])
    guess = info["gap"]
    delta = guess - guess[:, ::-1]
    if mode == "capacity":
        old = sample["coverage"][:, :, [2, 5]].astype(float)
        delta = old - old[:, ::-1]
    delta = np.where(abs(delta) > d.EPS, delta, 0.0)
    direction = np.sign(delta) if mode != "base" else np.zeros_like(delta)
    magnitude = (
        abs(delta) if mode not in ("base", "direction", "capacity") else np.zeros_like(delta)
    )
    bands = info["detail"].reshape(len(guess), 2, -1)
    if mode not in ("bands", "residual"):
        bands = np.zeros_like(bands)
    out = np.concatenate([sample["ledger"], direction, magnitude, bands], -1)
    if key is None:
        return out
    return torch.tensor(np.concatenate([sample[key], out], -1), dtype=torch.float32)


def prior(mode, sample):
    bias = np.zeros((*sample["public"].shape[:2], len(d.COLUMNS)))
    if mode == "residual":
        bias[:, :, :2] = estimate(sample["public"])["gap"]
    return bias


def add(absolute, cost, bias):
    # The opportunity readout was trained against the centered residual.
    return absolute + bias, cost + bias - bias.mean(axis=1, keepdims=True)


def fit_check(data, seed):
    if str(data["split"]) != "fit" or seed not in d.SEEDS:
        raise ValueError("not a fitting stream")


def digest(path, part):
    from hashlib import sha256

    keys = [path.parent / "order-forecast" / (part + ".npz")]
    keys.extend(
        path / f"{seed}-{shape}.npz"
        for seed, shape in (d.p.ld.FIT if part == "fit" else d.p.ld.HELD)
    )
    return sha256("".join(map(d.book.checksum, keys)).encode()).hexdigest()


def train(path, fit, seed, *, epochs=p.EPOCHS):
    fit_check(fit, seed)
    fingerprint = digest(path, "fit")
    start = time.monotonic()
    order = []
    rng = torch.Generator().manual_seed(73)
    for _ in range(epochs):
        order.append(torch.randperm(len(fit["owner"]), generator=rng).split(p.BATCH))
    for mode in MODES:
        y = torch.tensor(fit["truth"] - prior(mode, fit), dtype=torch.float32)
        for arm in d.ARMS:
            tag = p.name(arm, seed, mode)
            x = features(mode, fit, d.identifier(arm, seed))
            net, curve, norms = p.fit_model(x, y, seed, order)
            with (path / (tag + ".pt")).open("xb") as f:
                torch.save(
                    dict(
                        weights=net.state_dict(),
                        tag=tag,
                        labels=d.COLUMNS,
                        norms=norms,
                        fit=fingerprint,
                        history=curve,
                    ),
                    f,
                )
            print(tag, round(time.monotonic() - start, 1), curve[-1], flush=True)


@torch.inference_mode()
def predict(path, held):
    output, curves = {}, {}
    fingerprint = digest(path, "fit")
    if str(held["split"]) != "held":
        raise ValueError("expected inspection archive")
    for mode in MODES:
        bias = prior(mode, held)
        for seed in d.SEEDS:
            for arm in d.ARMS:
                tag = p.name(arm, seed, mode)
                net, curves[tag] = p.read(path, tag, fingerprint)
                for reduced in (False, True) if mode in MASK else (False,):
                    name = mode + ("_less" if reduced else "")
                    x = features(MASK[mode] if reduced else mode, held, d.identifier(arm, seed))
                    a, b = net.predict(x)
                    # The additive physical forecast stays present, even when
                    # the correction no longer reads the original bands.
                    for head, value in zip(p.HEADS, add(a.numpy(), b.numpy(), bias), strict=True):
                        output[f"job_{arm}_{name}_{head}_{seed}"] = value
    return output, curves


def controls(fit, held):
    fit_check(fit, d.SEEDS[0])
    for mode in MODES:
        y = (fit["truth"] - prior(mode, fit)).reshape(-1, len(d.COLUMNS)).astype(float)
        mu, z = [features(mode, x).reshape(len(x["owner"]) * 2, -1) for x in (fit, held)]
        for tag, pred in p.fit_controls(mu, z, y):
            yield "job_" + tag + "_" + mode, pred + prior(mode, held)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=d.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(args.path, q.inputs(args.path, "fit"), args.seed)
