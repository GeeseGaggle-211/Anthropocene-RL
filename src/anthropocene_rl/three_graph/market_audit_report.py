"""Separate the cost of unannounced terms from the choice among known programs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import market_audit as audit
from . import opportunity_report as r
from .landscape_report import checksum

J = {k: i for i, k in enumerate(audit.FIELDS)}
N = audit.live.OPENINGS
PHYSICAL = ("local", "harvest", "receipts", "consumed", "missing", "people", "animals", "value")


def collect(path):
    rows = []
    for k in audit.METHODS:
        raw = r.arrays(path / "prices" / (k + ".npz"))
        if (
            raw["name"] != k
            or tuple(raw["fields"]) != audit.FIELDS
            or tuple(raw["keys"]) != audit.live.KEYS
        ):
            raise ValueError("different public audit")
        rows.append(raw)
    return dict(
        methods=np.array(audit.METHODS),
        fields=np.array(audit.FIELDS),
        keys=np.array(audit.live.KEYS),
        **{k: np.stack([x[k] for x in rows]) for k in ("history", "branches", "audit", "sha256")},
    )


def floor(offers, chosen):
    """Value of advance notice. First axis is the opening, then two paths, then actions."""
    if offers.ndim != 3 or offers.shape[:2] != chosen.shape or offers.shape[1] != 2:
        raise ValueError("not paired")
    informed = offers.max(2).mean(1)
    blind = offers.mean(1).max(1)
    actual = chosen.mean(1)
    if (actual > blind + 1e-8).any():
        raise ValueError("not a common action")
    return np.stack([informed - actual, informed - blind, blind - actual], -1)


def measures(history, worlds):
    audit.validate(worlds, history)
    choices = history[..., audit.live.KEYS.index("choice")].astype(int)
    native = worlds[..., audit.AUTO, :]
    grid = worlds[..., : audit.SLOTS, :].reshape(*choices.shape, 8, 3, len(J))
    enacted = np.take_along_axis(
        worlds, np.where(choices >= 0, choices, audit.AUTO)[..., None, None], 3
    ).squeeze(3)
    actual = {k: enacted[..., j] for k, j in J.items()}
    for k in PHYSICAL:
        j = J[k]
        sign = -1 if k == "missing" else 1
        best = (sign * grid[..., j]).max((-2, -1))
        actual["joint_" + k] = best - sign * enacted[..., j]
        actual["native_" + k] = sign * (enacted[..., j] - native[..., j])
    if (choices < 0).all():
        return actual, {}
    bids = np.take_along_axis(grid, (choices // 3)[..., None, None, None], 3).squeeze(3)
    jobs = np.take_along_axis(grid, (choices % 3)[..., None, None, None], 4).squeeze(4)
    for k in PHYSICAL:
        sign = -1 if k == "missing" else 1
        j = J[k]
        for axis, results in (("work", jobs), ("price", bids)):
            loss = (sign * results[..., j]).max(-1) - sign * enacted[..., j]
            actual[axis + "_" + k] = loss
            if (loss < -1e-8).any():
                raise ValueError("selected action absent from the grid")
    actual["open"] = (choices % 3) > 0
    actual["delivered"] = enacted[..., J["received"]] > 1e-6
    onset = {}
    for field, source, label in (
        ("value", bids, "bid"),
        ("value", grid, "trade"),
        ("harvest", grid, "harvest"),
        ("consumed", grid, "consumption"),
    ):
        j = J[field]
        x = floor(source[2, ..., j].reshape(len(choices[2]), 2, -1), enacted[2, ..., j])
        for col, k in enumerate(("loss", "unavoidable", "excess")):
            onset[label + "_" + k] = x[:, col]
    return actual, onset


def aggregates(x):
    return {name: round(float(v.mean()), 7) for name, v in x.items()}


def summaries(raw, prior):
    if (
        list(raw["methods"]) != list(audit.METHODS)
        or list(raw["keys"]) != list(audit.live.KEYS)
        or tuple(raw["fields"]) != audit.FIELDS
        or raw["branches"].shape[:4] != (len(audit.METHODS), 5, N, 2)
    ):
        raise ValueError("incomplete replay")
    indices = np.arange(N)
    ages = np.arange(audit.live.PERIODS)
    groups = {
        "all": np.ones(N, bool),
        "original_six": indices % 8 == 0,
        "other": indices % 8 != 0,
        "food": indices % 2 == 0,
        "cloth": indices % 2 == 1,
        "expensive": (indices // 2) % 2 == 0,
        "cheap": (indices // 2) % 2 == 1,
    }
    all_stats = {}
    for j, name in enumerate(audit.METHODS):
        history = raw["history"][j]
        if name not in audit.EXTRA:
            audit.compare(prior, name, dict(history=history, sha256=raw["sha256"][j]))
        period, surprise = measures(history, raw["branches"][j])
        all_stats[name] = dict(
            **{k: aggregates({x: v[:, i] for x, v in period.items()}) for k, i in groups.items()},
            onset=aggregates(surprise),
        )
        for branch, path_name in enumerate(("stable", "changed")):
            for age in ages:
                all_stats[name][f"{path_name}_{age + 1}"] = aggregates(
                    {
                        k: v[age, :, branch]
                        for k, v in period.items()
                        if k
                        in (
                            "local",
                            "harvest",
                            "consumed",
                            "missing",
                            "people",
                            "animals",
                            "value",
                            "received",
                            "paid",
                            "work_harvest",
                            "work_local",
                            "price_value",
                            "joint_value",
                            "delivered",
                        )
                    }
                )
        # Endpoint population and herd size differ from averages over periods.
        all_stats[name]["closing"] = aggregates({k: period[k][-1] for k in ("people", "animals")})
    result = {}
    for key in all_stats:
        if key.endswith("_79"):
            continue
        if not key.endswith("_73"):
            result[key] = all_stats[key]
            continue
        other = all_stats[key[:-2] + "79"]
        result[key[:-3]] = {
            group: {k: round(0.5 * (v + other[group][k]), 7) for k, v in row.items()}
            for group, row in all_stats[key].items()
        }
    return dict(
        mean=result,
        individual={
            k: {g: v[g] for g in ("all", "onset", "closing")} for k, v in all_stats.items()
        },
        paths=len(audit.METHODS) * N * 2,
        markets=N,
        periods=len(ages),
    )


def run(path, out):
    raw = collect(path)
    prior = out / "rolling.npz"
    doc = dict(source=checksum(prior), **summaries(raw, r.arrays(prior)))
    with (out / "market-audit.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "market-audit.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
