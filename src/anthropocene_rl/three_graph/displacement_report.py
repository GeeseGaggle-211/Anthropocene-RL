"""Test the price of lost work under competing exogenous order valuations."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import displacement_probe as dual
from . import opportunity_report as r
from . import priority_probe as p
from . import priority_transfer as t
from .landscape_report import checksum, matches

WEIGHTS = {
    "target": 0.0,
    "quarter": 0.2,
    "half": 1 / 3,
    "equal": 0.5,
    "double": 2 / 3,
    "four": 0.8,
    "rival": 1.0,
}
TOL = 1e-6


def inputs(b):
    focal = t.augmented(b)
    jobs = replace(b, x=b.x[b.proposal], features=b.inputs, row_id=b.job)
    extra = t.augmented(jobs).x[:, b.x.size(1) :]
    pooled = dual.combine(extra, b.proposal, len(b.x), mean=True)
    return replace(focal, x=torch.cat([focal.x, pooled], 1))


def simple(train, spec, test, *, trees=True):
    def target(b, y):
        z = torch.empty_like(y)
        z[b.triplets] = p.center(y, b.triplets)
        return z

    fit = [(inputs(b), target(b, y)) for b, y in train]
    baselines = t.controls.Controls(fit, spec, trees=trees)
    return {
        "individual_" + k: v
        for k, v in baselines.predict([inputs(q) for q in test]).items()
        if k != "mean"
    }


@torch.inference_mode()
def additional(path, prepared, held, *, trees=True):
    fit, spec, _ = prepared
    test = [
        b for b, _ in dual.batches(held, p.d.Registry(spec["names"]), spec["columns"], spec["acts"])
    ]
    forecasts = simple(fit, spec, test, trees=trees)
    logs = {}
    for arm, v in dual.VARIANTS:
        for seed in p.d.TRAINING:
            model, saved = p.net.restore(path, arm, v, seed, "displaced", network=dual.Network)
            if not matches(saved["spec"], spec):
                raise ValueError("different rival inputs")
            logs[saved["tag"]] = saved["history"]
            for treatment in ("individual", "removed"):
                model.copy_target = treatment == "removed"
                pairs = [model.predict(b) for b in test]
                for j, label in enumerate(("absolute", "cost")):
                    key = f"{arm}_{treatment}_{label}_{seed}"
                    forecasts[key] = torch.cat([pair[j] for pair in pairs])
    return forecasts, logs


def capture(previous, held, forecasts):
    packed = t.pack(held, forecasts)
    for k in previous.keys() - {"policies", "forecasts"}:
        np.testing.assert_array_equal(packed[k], previous[k])
    # Apply the stock and supply rules to competitors using only orders.
    extra = np.asarray(
        [np.mean([rules for _, rules in group], 0) for q in held for group in q.rivals]
    ).T
    return dict(
        policies=packed["policies"],
        forecasts=packed["forecasts"][..., :2],
        rivals=extra,
    )


def predictions(previous, raw):
    t.audit(previous)
    jobs = previous["action"]
    if raw["rivals"].shape != previous["rules"].shape:
        raise ValueError("different competitor coverage")
    if raw["forecasts"].shape != (len(raw["policies"]), len(previous["truth"]), 2):
        raise ValueError("different scores")
    rule = np.stack([previous["rules"], raw["rivals"]], -1)
    all_scores = np.concatenate([previous["forecasts"][..., :2], raw["forecasts"], rule])
    labels = [*previous["policies"], *raw["policies"], *t.RULES, "uniform"]
    scored = all_scores[:, jobs]
    extra = [np.zeros_like(scored[0])]
    for j, k in enumerate(p.c.PRIORITY):
        labels.append("always_" + k)
        extra.append(np.broadcast_to(np.eye(3)[j, :, None], scored.shape[1:]))
    if not np.isfinite(scored).all() or len(labels) != len(set(labels)):
        raise ValueError("invalid method")
    return labels, np.concatenate([scored, np.stack(extra)])


def mixture(value):
    highest = value == value.max(-1, keepdims=True)
    return highest / highest.sum(-1, keepdims=True)


def utility(y, weight):
    return y[..., 0] * (1 - weight) + y[..., 1] * weight


def measure(y, z, names, weight):
    u = utility(y, weight)
    predictive = utility(z, weight)
    mix = mixture(predictive)
    opportunity = u.max(-1, keepdims=True) - u
    gap = (opportunity * mix).sum(-1)
    selected = (mix[..., None] * y).sum(-2)
    numbers = dict(
        gap=gap.mean(-1),
        target=selected[..., 0].mean(-1),
        rivals=selected[..., 1].mean(-1),
        within_five=(mix * (opportunity <= 0.05)).sum(-1).mean(-1),
    )
    scores = dict(zip(names, np.stack(list(numbers.values()), 1), strict=True))
    mean = t.tabulate(scores, numbers)
    return dict(
        ceiling=r.summarize(u.max(-1)),
        best_fixed=round(float(opportunity.mean(0).min()), 7),
        mean=mean,
        individual_gap={
            k: round(float(v[0]), 7) for k, v in scores.items() if k.endswith(("_73", "_79"))
        },
    )


def sensitivity(y, z, names, roots):
    differences, hits = [], []
    for w in (0.2, 0.8):
        actual = utility(y, w)
        margin = actual.max(-1, keepdims=True) - actual
        differences.append(margin)
        top = mixture(utility(z, w))
        hits.append((top * (margin <= TOL)).sum(-1))
    # Any fixed placement misses at least five points in one scenario.
    hard = np.maximum(*differences).min(-1) > 0.05
    delta = y[:, 1] - y[:, 0]
    estimate = z[:, :, 1] - z[:, :, 0]
    conflict = (delta[:, 0] > 0.05) & (delta[:, 1] < -0.05)
    errors = np.abs(delta - estimate)
    values = dict(
        target_mae=errors[..., 0].mean(-1),
        rival_mae=errors[..., 1].mean(-1),
    )
    if hard.any():
        values["both"] = (hits[0] * hits[1])[:, hard].mean(-1)
    if conflict.any():
        values["rival_when_displaced"] = errors[:, conflict, 1].mean(-1)
        material = (estimate[..., 0] > 0.05) & (estimate[..., 1] < -0.05)
        values["detect"] = material[:, conflict].mean(-1)
        if (~conflict).any():
            values["false_alarm"] = material[:, ~conflict].mean(-1)
    methods = dict(zip(names, np.stack(list(values.values()), 1), strict=True))
    return dict(
        triplets=len(y),
        openings=len(np.unique(roots)),
        changes=int(hard.sum()),
        distinct=len(np.unique(roots[hard])),
        conflicts=int(conflict.sum()),
        target=r.summarize(delta[:, 0]),
        rival=r.summarize(delta[:, 1]),
        mean=t.tabulate(methods, values),
        individual=t.tabulate(methods, values, pool=False),
    )


def report(previous, raw):
    names, scores = predictions(previous, raw)
    jobs = previous["action"]
    truth = previous["truth"].astype(float)[jobs, :2]
    root = previous["cases"]
    two = np.char.find(previous["groups"][:, 0], "+") >= 0
    goals = previous["focus"][root]
    groups = dict(
        all=np.ones(len(jobs), bool),
        one=~two,
        two=two,
        tools=np.isin(goals, ["HerdingTools", "FishingTools"]),
        capital=np.isin(goals, p.c.supply.CAPITAL),
        archipelagos=previous["panel"][root] == "Archipelagos",
    )
    results = {}
    for k, mask in groups.items():
        if not mask.any():
            continue
        y = truth[mask]
        z = scores[:, mask]
        conditions = {key: measure(y, z, names, w) for key, w in WEIGHTS.items()}
        if k == "all":
            weights = np.where(two, 2 / 3, 0.5)[:, None]
            conditions["per_job"] = measure(y, z, names, weights)
        results[k] = dict(sensitivity=sensitivity(y, z, names, root[mask]), weights=conditions)
    return results


def run(path, out):
    previous = r.arrays(out / "dependency.npz")
    prepared = dual.setup(dual.panel(path, p.ld.FIT))
    held = dual.panel(path, p.ld.HELD)
    scores, logs = additional(path, prepared, held)
    raw = capture(previous, held, scores)
    results = report(previous, raw)
    doc = dict(
        weights=WEIGHTS, results=results, training=logs, source=checksum(out / "dependency.npz")
    )
    with (out / "displacement.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "displacement.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
