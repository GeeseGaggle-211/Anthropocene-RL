"""Rescore repeated bid, harvest and household outcomes at common public decisions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import market_audit_report as audit
from . import opportunity_report as r
from . import supplier_probe as m
from .landscape_report import checksum
from .supplier_data import STEPS, J, physical, read

ERRORS = ("value", "harvest", "paid", "received")
BASE = ("closed", "low", "high", "repeat", "successful")
BIDS = 3
JOBS = 8


def grid(raw):
    return raw["grid"][..., :24, :].reshape(*raw["action"].shape, JOBS, BIDS, len(J))


def mean(x):
    return round(float(np.mean(x, dtype=np.float64)), 7)


def validate(raw):
    action = raw["action"]
    n = len(action)
    shape = (n, 2, STEPS)
    if (
        action.shape != shape
        or action.min() < 0
        or action.max() >= 24
        or raw["grid"].shape != (*shape, 25, len(J))
        or raw["trace"].shape != (*shape, STEPS, 4)
        or not np.isfinite(raw["grid"]).all()
    ):
        raise ValueError("invalid sequence")
    if not np.isin(raw["change"], [2, 5]).all() or not np.array_equal(action[:, 0], action[:, 1]):
        raise ValueError("unexpected intervention")
    np.testing.assert_array_equal(raw["trace"][:, :, 0], 0)
    np.testing.assert_array_equal(raw["trace"][:, :, 1:, :-1], raw["trace"][:, :, :-1, 1:])
    seen = raw["trace"][:, :, 1:, -1]
    np.testing.assert_array_equal(seen[..., 0], 1)
    execution = np.take_along_axis(raw["grid"], action[..., None, None], axis=3).squeeze(3)
    np.testing.assert_allclose(
        seen[..., 2:] * 10, execution[:, :, :-1, [J["received"], J["paid"]]], atol=1e-7, rtol=0
    )
    price = np.take_along_axis(raw["bids"], (action % 3)[..., None], axis=3).squeeze(3)
    np.testing.assert_allclose(seen[..., 1] * 4, price[:, :, :-1], atol=1e-7, rtol=0)
    if (action[raw["pause"], :, 2:4] % 3).any():
        raise ValueError("missing pause")
    methods = list(raw["methods"])
    if len(set(methods)) != len(methods) or list(raw["errors"]) != list(ERRORS):
        raise ValueError("policy registry mismatch")
    for k, size, width in (("work", 8, 1), ("price", 3, JOBS)):
        x = raw[k]
        if (
            x.shape != (len(methods), *shape, width)
            or x.dtype.kind != "i"
            or x.min() < 0
            or x.max() >= size
        ):
            raise ValueError("bad choice")
    for j, t in enumerate(raw["change"]):
        np.testing.assert_array_equal(raw["grid"][j, 0, :t], raw["grid"][j, 1, :t])
        for k in ("work", "price"):
            np.testing.assert_array_equal(raw[k][:, j, 0, : t + 1], raw[k][:, j, 1, : t + 1])
    if raw["mae"].shape != (len(methods), *shape, len(ERRORS)) or not np.isfinite(raw["mae"]).all():
        raise ValueError("missing prediction error")


def compress(raw, outputs):
    q = grid(raw)
    dims = q.shape[:-1]
    names, prices, jobs, errors = [], [], [], []
    for name, values in outputs.items():
        estimates = values.reshape(q.shape).astype(float)
        if not np.isfinite(estimates).all():
            raise ValueError("invalid forecasts")
        names.append(name)
        prices.append(estimates[..., J["value"]].argmax(-1))
        jobs.append(estimates[..., J["harvest"]].mean(-1).argmax(-1, keepdims=True))
        # Within a job for prices. Within a bid for harvest.
        selected = []
        for field in ERRORS:
            delta = estimates[..., J[field]] - q[..., J[field]]
            axis = -2 if field == "harvest" else -1
            selected.append(np.abs(delta - delta.mean(axis, keepdims=True)).mean((-2, -1)))
        errors.append(np.stack(selected, -1))
    raw.update(
        methods=np.array(names),
        price=np.array(prices, dtype=np.int8),
        work=np.array(jobs, dtype=np.int8),
        mae=np.stack(errors),
        errors=np.array(ERRORS),
    )
    if raw["price"].shape[1:] != dims[:-1]:
        raise ValueError("incorrect price count")


def scripts(raw):
    history = raw["trace"]
    times = np.arange(STEPS) + 1
    for name in BASE:
        if name in BASE[:3]:
            chosen = np.full(raw["action"].shape, BASE.index(name))
        else:
            match = history[..., 0] > 0
            if name == "successful":
                match &= history[..., 2] > 1e-7
            last = np.max(times * match, -1)
            old = np.take_along_axis(
                history[..., 1] * 4, np.maximum(last - 1, 0)[..., None], axis=-1
            )
            nearest = np.abs(raw["bids"] - old).argmin(-1)
            chosen = np.where(last > 0, nearest, 2)
        yield name, np.broadcast_to(chosen[..., None], (*chosen.shape, JOBS))


def slices(raw):
    t = np.arange(STEPS)
    dt = t - raw["change"][:, None]
    groups = dict(pre=dt < 0, surprise=dt == 0, later=dt > 0, one_step=dt == 1, late=dt >= 2)
    masks = {k: np.broadcast_to(x[:, None, :], raw["action"].shape) for k, x in groups.items()}
    masks["all"] = np.ones_like(raw["action"], dtype=bool)
    side = np.arange(2)[None, :, None]
    masks["steady_after"] = masks["later"] & (side == 0)
    masks["switched_after"] = masks["later"] & (side == 1)
    for direction, cond in (("cheaper", raw["expensive"]), ("dearer", ~raw["expensive"])):
        masks[direction] = masks["switched_after"] & cond[:, None, None]
    for label in np.unique(raw["panel"]):
        masks[str(label)] = masks["later"] & (raw["panel"] == label)[:, None, None]
    for label in np.unique(raw["good"]):
        masks[str(label)] = masks["later"] & (raw["good"] == label)[:, None, None]
    # The fourth index is the first publication after two silent periods.
    # At some roots it precedes the surprise, so report both strata.
    for k, mask in (("paused", raw["pause"]), ("no_pause", ~raw["pause"])):
        masks[k] = masks["all"] & mask[:, None, None] & (t == 4)
        for when, draw in (("early", 2), ("late", 5)):
            masks[k + "_" + when] = masks[k] & (raw["change"] == draw)[:, None, None]
    return {k: v for k, v in masks.items() if v.any()}


def fixed(price, values):
    def observed(k):
        return np.take_along_axis(values[..., J[k]], price[..., None], -1).squeeze(-1)

    v = values[..., J["value"]]
    actual = observed("value")
    return dict(
        loss=v.max(-1) - actual,
        imports=observed("received"),
        wood=observed("paid"),
        delivery=observed("received") > 1e-6,
        open=price > 0,
        better_than_closed=actual - v[..., 0],
        bad_open=actual < v[..., 0] - 1e-6,
    )


def single(raw, masks, values, prices, job=None, error=None):
    v = fixed(prices, values)
    i = np.arange(len(prices))
    a = values[i, :, raw["change"], ..., J["value"]].transpose(0, 2, 1, 3).reshape(-1, 2, 3)
    b = prices[i, :, raw["change"]].transpose(0, 2, 1).reshape(-1, 2)
    chosen = np.take_along_axis(a, b[..., None], -1).squeeze(-1)
    bound = audit.floor(a, chosen)
    switch = prices[:, 0] != prices[:, 1]
    result = dict(
        onset=dict(zip(("loss", "unavoidable", "excess"), map(mean, bound.T), strict=True)),
        responded_after=mean(switch[masks["later"][:, 0]]),
    )
    if job is not None:
        # One program for all prices, then couple that program with its
        # own exchange head. Compare the program at fixed prices as well.
        y = values[..., J["harvest"]]
        w = np.take_along_axis(y, job[..., None], -2).squeeze(-2)
        v["work_loss"] = y.max(-2) - w
        v["work_mean_loss"] = y.mean(-1).max(-1) - w.mean(-1)
        p = np.take_along_axis(prices, job, -1)
        x = np.take_along_axis(values, job[..., None, None], -3).squeeze(-3)
        joint = np.take_along_axis(x, p[..., None], -2).squeeze(-2)
        v["bid_at_work"] = x[..., J["value"]].max(-1) - joint[..., J["value"]]
        for k in ("harvest", "consumed", "missing", "people", "animals"):
            v["joint_" + k] = joint[..., J[k]] - raw["grid"][..., 24, J[k]]
        for j, name in enumerate(ERRORS):
            v["mae_" + name] = error[..., j]
    result["sections"] = {
        name: {k: mean(f[mask]) for k, f in v.items()} for name, mask in masks.items()
    }
    return result


def report(raw):
    validate(raw)
    values = grid(raw)
    masks = slices(raw)
    y = values[..., J["value"]]
    ref = dict(
        roots=len(y),
        publications=int(np.prod(y.shape[:3])),
        native_branches=int(np.prod(raw["grid"].shape[:-1])),
        counts={k: int(mask.sum()) for k, mask in masks.items()},
        informative=int((np.ptp(y, axis=-1) > 1e-6).sum()),
        uniform=mean(y.max(-1) - y.mean(-1)),
        informative_jobs=int((np.ptp(values[..., J["harvest"]], axis=-2) > 1e-6).sum()),
        different_best=mean((y[:, 0].argmax(-1) != y[:, 1].argmax(-1))[masks["later"][:, 0]]),
        dates={str(k): int((raw["change"] == k).sum()) for k in (2, 5)},
    )
    result = {name: single(raw, masks, values, b) for name, b in scripts(raw)}
    for j, name in enumerate(raw["methods"]):
        result[str(name)] = single(
            raw, masks, values, raw["price"][j], raw["work"][j], raw["mae"][j]
        )
    return dict(reference=ref, policies=result)


def run(path, out):
    held = read(path, 83)
    raw = physical(held)
    estimates, details = m.predict(path, held)
    estimates.update(m.controls(m.fit_starts(path), held))
    compress(raw, estimates)
    doc = report(raw)
    doc.update(
        training=details,
        sha256={str(s): checksum(path / f"{s}.jsonl.gz") for s in (*m.p.SEEDS, 83)},
    )
    with (out / "supplier.npz").open("xb") as file:
        np.savez_compressed(file, **raw)
    r.write(out / "supplier.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
