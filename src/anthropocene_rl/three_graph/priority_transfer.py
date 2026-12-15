"""Do paired examples and a public input readout improve work-order decisions?"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import landscape_controls as controls
from . import landscape_report as lr
from . import opportunity_report as r
from . import priority_probe as p
from .priority_report import MATERIAL

RULES = ("opening", "projected", "upstream")
RETAIN = ("fill", "rival_fill", "first_food", "food", "trades")
SHIFTS = {"priority": (1, 0), "prerequisite": (2, 1), "both": (2, 0)}
DELTA = ("mae", "large_mae", "sign", "sensitivity", "specificity", "auc", "mean")
CHOICE = ("loss", "rival_fill", "first_food", "food", "trades", "lost_rival", "saved_rival")


def augmented(b):
    """Same ordered rows for linear, nearest and tree comparisons."""
    pairs = b.features
    shape = (len(b.x), pairs.shape[1])
    index = b.row_id[:, None].expand(-1, pairs.shape[1])
    summaries = [
        b.x.new_zeros(shape).scatter_reduce_(0, index, pairs, method, include_self=False)
        for method in ("amin", "mean", "amax")
    ]
    return replace(b, x=torch.cat([b.x, *summaries], 1))


def baselines(fit, spec, test, *, trees=True):
    # The forest and ridge see the same within-triplet targets as the cost head.
    def target(b, y):
        z = torch.empty_like(y)
        z[b.triplets] = p.center(y, b.triplets)
        return z

    out = {}
    for name, fn in (("", lambda b: b), ("linked_", augmented)):
        rows = [(fn(b), target(b, y)) for b, y in fit]
        m = controls.Controls(rows, spec, trees=trees)
        for kind, pred in m.predict([fn(b) for b in test]).items():
            if not name or kind != "mean":
                out[name + kind] = pred
    return out


@torch.inference_mode()
def neural(path, spec, test):
    scores, logs = {}, {}
    for arm, variant in p.VARIANTS:
        for seed in p.d.TRAINING:
            model, checkpoint = p.net.restore(path, arm, variant, seed, "deps", network=p.Network)
            if not lr.matches(checkpoint["spec"], spec):
                raise ValueError("schema drift")
            z = [model.predict(b) for b in test]
            name = f"{arm}_{variant}"
            for k, forecast in zip(("absolute", "cost"), zip(*z, strict=True), strict=True):
                scores[f"{name}_{k}_{seed}"] = torch.cat(forecast)
            logs[f"{name}_{seed}"] = {
                "history": checkpoint["history"],
                "parameters": sum(x.numel() for x in model.parameters()),
            }
    return scores, logs


def pack(test, scores):
    starts = []
    owners = []
    groups = []
    rules = []
    offset = 0
    for j, v in enumerate(test):
        for opponents, factor, ids in v.triplets:
            starts.append([offset + i for i in ids])
            owners.append(j)
            groups.append((opponents, str(factor)))
        rules.extend([q for _, q in v.features])
        offset += len(v.features)
    columns = [p.FIELDS.index(k) for k in RETAIN]
    return dict(
        fields=np.array(RETAIN),
        slots=np.array(p.c.PRIORITY),
        policies=np.array(list(scores)),
        methods=np.array(RULES),
        panel=np.array([v.shape for v in test]),
        size=np.array([len(v.features) for v in test]),
        time=np.array([v.t for v in test]),
        owner=np.array([v.owner for v in test]),
        focus=np.array([v.goal for v in test]),
        cases=np.array(owners),
        groups=np.array(groups),
        action=np.array(starts),
        rules=np.array(rules).T,
        forecasts=torch.stack(list(scores.values()))[:, :, columns].numpy(),
        truth=torch.cat([v.y for v in test])[:, columns].numpy(),
    )


def audit(raw):
    for k, names in (("fields", RETAIN), ("slots", p.c.PRIORITY), ("methods", RULES)):
        if list(raw[k]) != list(names):
            raise ValueError("unknown priority schema")
    n = len(raw["truth"])
    if (
        not np.array_equal(np.sort(raw["action"].ravel()), np.arange(n))
        or raw["truth"].shape != (n, len(RETAIN))
        or raw["forecasts"].shape != (len(raw["policies"]), n, len(RETAIN))
        or raw["rules"].shape != (len(RULES), n)
        or raw["action"].shape != (n // 3, 3)
        or len(raw["groups"]) != n // 3
    ):
        raise ValueError("incomplete priority panel")
    rows = np.repeat(np.arange(len(raw["size"])), raw["size"])
    if len(rows) != n or not (rows[raw["action"]] == raw["cases"][:, None]).all():
        raise ValueError("crossed worlds")
    if any(not np.all(np.isfinite(raw[k])) for k in ("forecasts", "truth", "rules")):
        raise ValueError("nonfinite priorities")


def curve(y, score, ix):
    active = np.abs(y) > MATERIAL
    # A benefit and a cost are distinct. For bypassing prerequisites
    # ask whether it *hurts* to go first.
    pos = ix * y > MATERIAL
    hit = ix * score > MATERIAL
    if pos.any() and not pos.all():
        diff = ix * (score[pos, None] - score[None, ~pos])
        auc = ((diff > 0) + 0.5 * (diff == 0)).mean()
    else:
        auc = np.nan

    def avg(z):
        return z.mean() if len(z) else np.nan

    return [
        np.abs(y - score).mean(),
        avg(np.abs(y[active] - score[active])),
        avg(np.sign(score[active]) == np.sign(y[active])),
        avg(hit[pos]),
        avg(~hit[~pos]),
        auc,
        score.mean(),
    ]


def choice(y, score):
    top = score == score.max(1, keepdims=True)
    mix = top / top.sum(1, keepdims=True)
    out = (y * mix[:, :, None]).sum(1)
    change = y[:, 0, 1, None] - y[:, :, 1]
    return [
        (y[:, :, 0].max(1) - out[:, 0]).mean(),
        *out[:, 1:].mean(0),
        (mix * change.clip(min=0)).sum(1).mean(),
        (mix * (-change).clip(min=0)).sum(1).mean(),
    ]


def rows(y, estimates, name):
    j, k = SHIFTS[name]
    side = -1 if name == "prerequisite" else 1
    delta = y[:, j, 0] - y[:, k, 0]
    results = {
        label: np.array(curve(delta, guess[:, j] - guess[:, k], side))
        for label, guess in estimates.items()
    }
    return dict(
        increase=int((delta > MATERIAL).sum()),
        decrease=int((delta < -MATERIAL).sum()),
        zero=int((np.abs(delta) <= p.p.EPS).sum()),
        observed=r.summarize(delta),
        displaced=r.summarize(y[:, k, 1] - y[:, j, 1]),
        results=results,
    )


def tabulate(x, labels, *, pool=True):
    scores = r.pool_seeds(x) if pool else x
    return {
        name: {
            key: round(float(v), 7) if np.isfinite(v) else None
            for key, v in zip(labels, values, strict=True)
        }
        for name, values in scores.items()
    }


def report(raw):
    audit(raw)
    actions = raw["action"]
    truth = raw["truth"].astype(float)[actions]
    models = dict(zip(raw["policies"], raw["forecasts"][:, :, 0].astype(float), strict=True))
    fixed = dict(zip(RULES, raw["rules"], strict=True))
    h = raw["cases"]
    two = np.char.find(raw["groups"][:, 0], "+") >= 0
    masks = {
        "all": np.ones(len(h), bool),
        "one": ~two,
        "two": two,
        "capital": np.isin(raw["focus"][h], p.c.supply.CAPITAL),
        "equipment": np.isin(raw["focus"][h], sorted(p.c.EQUIPMENT)),
        "herding_and_fishing": np.isin(raw["focus"][h], ["FishingTools", "HerdingTools"]),
        "archipelagos": raw["panel"][h] == "Archipelagos",
    }
    out = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        y = truth[mask]
        acts = actions[mask]
        estimates = {k: z[acts] for k, z in {**fixed, **models}.items()}
        estimates["uniform"] = np.zeros(acts.shape)
        for j, slot in enumerate(p.c.PRIORITY):
            estimates["always_" + slot] = np.broadcast_to(np.eye(3)[j], acts.shape)
        scores = {k: np.array(choice(y, z)) for k, z in estimates.items()}
        obj = dict(
            decisions=len(set(h[mask].tolist())),
            triplets=len(acts),
            best=r.summarize(y[:, :, 0].max(1)),
            selected=tabulate(scores, CHOICE),
        )
        for kind in SHIFTS:
            data = rows(y, estimates, kind)
            results = data.pop("results")
            obj[kind] = dict(**data, mean=tabulate(results, DELTA))
            if name == "all":
                obj[kind]["individual"] = tabulate(results, DELTA, pool=False)
        if name == "all":
            obj["individual"] = tabulate(scores, CHOICE, pool=False)
        out[name] = obj
    return dict(
        inspection=dict(
            decisions=len(raw["size"]),
            programs=len(raw["truth"]),
            targets=Counter(raw["focus"].tolist()),
            by_map=Counter(raw["panel"].tolist()),
        ),
        groups=out,
    )


def evaluate(path, out):
    train = p.panel(path, p.ld.FIT)
    fit, spec, _ = p.setup(train)
    held = p.panel(path, p.ld.HELD)
    test = [
        b for b, _ in p.batches(held, p.d.Registry(spec["names"]), spec["columns"], spec["acts"])
    ]
    controls = baselines(fit, spec, test)
    extra, logs = neural(path, spec, test)
    raw = pack(held, {**controls, **extra})
    summary = report(raw)
    rows = [path / f"dependency-{seed}-{shape}.gz" for seed, shape in p.ld.FIT + p.ld.HELD]
    summary.update(
        training=logs,
        fit=dict(
            decisions=len(train),
            actions=sum(len(v.features) for v in train),
            targets=Counter(v.goal for v in train),
        ),
        sha256={q.name: lr.checksum(q) for q in rows},
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "dependency.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "dependency.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evaluate(args.path, args.out)
