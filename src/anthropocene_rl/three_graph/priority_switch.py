"""Exact price sensitivity for choosing before or after competing work."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from anthropocene_rl.decision_interface import Observation

from . import displacement_report as m
from . import opportunity_report as r
from . import priority_probe as p
from . import priority_transfer as t
from .landscape_report import checksum


def read(path, previous):
    """Public inputs and an entirely separate, post-execution trace for examples."""
    years, receipts = [], []
    root = 0
    for seed, shape in p.ld.HELD:
        refs = {(q["t"], q["owner"]): q for q in p.ld.read(path, seed, shape)}
        with gzip.open(path / f"dependency-{seed}-{shape}.gz", "rt") as f:
            for q in map(json.loads, f):
                tag = q["t"], q["owner"]
                if (
                    tag != (previous["time"][root], previous["owner"][root])
                    or shape != previous["panel"][root]
                    or q["focus"] != previous["focus"][root]
                ):
                    raise ValueError("mismatched economic decision")
                v = Observation.decode(refs.pop(tag)["view"])
                recipe = p.Recipe(v, q["camp"])
                for opponents, factor, ids in p.check(q):
                    j = len(years)
                    if (
                        root != previous["cases"][j]
                        or list(previous["groups"][j]) != [opponents, str(factor)]
                        or not np.array_equal(
                            previous["action"][j], np.add(sum(previous["size"][:root]), ids)
                        )
                    ):
                        raise ValueError("wrong competing jobs")
                    plan = next(v for v in q["requests"][ids[0]]["plans"] if v["Camp"] == q["camp"])
                    amount = {z["Good"]: z["Quantity"] for z in plan["Work"]}
                    products = [q["focus"], *opponents.split("+")]
                    cost = [recipe.labor(k, amount[k]) for k in products]
                    years.append([*cost, *([0] * (3 - len(cost)))])
                    receipts.append(
                        {
                            k: [z for z in q["funding"][i] if z["Camp"] == q["camp"]]
                            for k, i in zip(p.c.PRIORITY, ids, strict=True)
                        }
                    )
                root += 1
    if root != len(previous["time"]):
        raise ValueError("incomplete deployment")
    return np.asarray(years), receipts


def cutoff(delta):
    """Interior crossing of a linear function over [0,1] or an endpoint."""
    a, b = np.moveaxis(delta, -1, 0)
    return np.divide(a, a - b, out=np.zeros_like(a, dtype=float), where=a != b).clip(0, 1)


def pair_integral(actual, predicted):
    """Integrate missed value and wrong decisions over uniform rival weight.

    Arrays end in [target gain, change in competitor completion]. Split
    at both zero crossings. On each interval the decision is fixed, so
    the midpoint gives the exact integral of its linear regret.
    """
    a, b = np.broadcast_arrays(actual, predicted)
    k = cutoff(a)
    points = np.sort(np.stack([np.zeros_like(k), k, cutoff(b), np.ones_like(k)]), axis=0)
    width = np.diff(points, axis=0)
    w = points[:-1] + width * 0.5

    def net(x):
        return x[..., 0] * (1 - w) + x[..., 1] * w

    real, guess = net(a), net(b)
    wrong = (np.sign(real) != np.sign(guess)).astype(float)
    wrong *= np.where(guess == 0, 0.5, 1)
    wrong *= real != 0
    return (width * wrong * abs(real)).sum(0), (width * wrong).sum(0)


def report(previous, raw, years):
    names, forecast = m.predictions(previous, raw)
    cases = previous["cases"]
    two = np.char.find(previous["groups"][:, 0], "+") >= 0
    if (
        years.shape != (len(cases), 3)
        or not np.isfinite(years).all()
        or np.any(years[:, :2] <= 0)
        or not np.array_equal(years[:, 2] > 0, two)
        or (years[:, 2] < 0).any()
    ):
        raise ValueError("invalid public job estimate")
    truth = previous["truth"].astype(float)[previous["action"], :2]
    x = truth[:, 1] - truth[:, 0]
    hard = (x[:, 0] > 0.05) & (x[:, 1] < -0.05)
    delta = forecast[:, :, 1] - forecast[:, :, 0]
    methods = dict(zip(names, delta, strict=True))
    for k in ("always_back", "always_front", "always_first"):
        del methods[k]
    # Compare the value per fully completed order, then per approximate
    # worker-year when one labor constraint is assumed to bind. No receipts.
    n = 1 + two
    f, g, h = years.T
    methods["front"] = np.ones_like(x)
    methods["back"] = -np.ones_like(x)
    for k, ratio in (
        ("count", 1 / n),
        ("equal", np.ones(len(cases))),
        ("labor_first_rival", f / (n * g)),
        ("labor_group", f / (g + h)),
    ):
        methods[k] = np.column_stack((np.ones(len(ratio)), -ratio))
    z = np.stack(list(methods.values()))
    gap, error = pair_integral(x, z)
    w = cutoff(x)
    y = m.utility(truth, 0.2)
    v = m.utility(truth, 0.8)
    short = y.max(1, keepdims=True) - y
    long = v.max(1, keepdims=True) - v
    changes = np.maximum(short, long).min(-1) > 0.05
    correct = (short[:, 1] <= m.TOL) & (long[:, 0] <= m.TOL)
    groups = {}
    for k, mask in {
        "all": hard,
        "unusual": hard & (abs(w - n / (1 + n)) > 0.1),
        "one": hard & ~two,
        "two": hard & two,
        "capital": hard & np.isin(previous["focus"][cases], p.c.supply.CAPITAL),
        "tools": hard & np.isin(previous["focus"][cases], ["FishingTools", "HerdingTools"]),
    }.items():
        if not mask.any():
            continue
        values = dict(
            gap=gap[:, mask].mean(-1),
            wrong=error[:, mask].mean(-1),
            all_gap=gap.mean(-1),
        )
        scores = dict(zip(methods, np.stack(list(values.values()), 1), strict=True))
        groups[k] = dict(
            count=int(mask.sum()),
            cases=len(np.unique(cases[mask])),
            quartiles=np.quantile(w[mask], [0, 0.25, 0.5, 0.75, 1]).round(6).tolist(),
            equal=int((abs(w[mask] - 0.5) < 1e-6).sum()),
            mean=t.tabulate(scores, values),
            individual=t.tabulate(scores, values, pool=False),
        )
    selected = np.array(
        [k.endswith(("_individual_cost_73", "_individual_cost_79")) for k in methods]
    )
    # Choose after evaluation for illustration. The example is never a model input.
    example = int(np.where(hard, gap[selected].mean(0), -np.inf).argmax())
    return dict(
        groups=groups,
        extreme_switch=int(changes.sum()),
        extreme_naive=int((changes & correct).sum()),
        example=example,
    )


def run(path, out):
    previous = r.arrays(out / "dependency.npz")
    raw = r.arrays(out / "displacement.npz")
    years, receipts = read(path, previous)
    info = report(previous, raw, years)
    i = info["example"]
    info["funding"] = receipts[i]
    info["sources"] = {k: checksum(out / (k + ".npz")) for k in ("dependency", "displacement")}
    with (out / "priority-switch.npz").open("xb") as f:
        np.savez_compressed(f, years=years)
    r.write(out / "priority-switch.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
