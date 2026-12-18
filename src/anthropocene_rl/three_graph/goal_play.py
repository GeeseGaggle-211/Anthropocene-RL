"""Issue one order per public request, with matched latent streams across requests."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

from . import goal_probe as model

d = model.d
m = d.mix
p = d.p
c = p.c
pc = m.play.pc
ARMS = model.base.ARMS
STARTS = p.d.TRAINING
FORECASTERS = tuple(f"{arm}_{v}" for arm in ARMS for v in model.VARIANTS)
SIMPLE = tuple(pc.SIMPLE)
ASKED = (*[f"{arm}_{v}" for arm in ARMS for v in model.VARIANTS if v != "blind"], *SIMPLE)


def requests(name):
    if name in SIMPLE:
        return d.TASKS
    if name in FORECASTERS:
        return ("blind",) if name.endswith("_blind") else d.QUERIES
    raise ValueError("no direct comparison")


METHODS = {
    f"{name}_{task}_{seed}": (name, task, seed)
    for name in (*FORECASTERS, *SIMPLE)
    for task in requests(name)
    for seed in STARTS
}


@dataclass(frozen=True)
class Profile:
    profile: int


def controls(samples, spec):
    return {
        name: pc.ProposalControls(
            [
                (b, y, None, [Profile(int(label.profiles[k])) for label in targets])
                for b, y, _, targets in samples
            ],
            spec,
        )
        for k, name in enumerate(d.TASKS)
    }


def estimators(path):
    samples, spec, _ = d.setup(path, replay=False)
    forecasts = controls(samples, spec)
    del samples
    policies = {}
    for arm in ARMS:
        for seed in STARTS:
            prior = model.controller(path, arm, seed)
            if not m.matches(prior[1], spec):
                raise ValueError("different vocabulary or fit")
            policies[arm, seed] = (
                prior[0],
                {v: model.restore(path, f"{arm}_{v}_{seed}", prior)[2] for v in model.VARIANTS},
            )
    return spec, forecasts, policies


def draw_profile(view, graph, index, key):
    z = c.logits(view, profile=index)
    sample = c.lc.decode(view, graph, 0, z, key)
    return (
        c.lc.body(view, sample, index),
        dict(profile=index, logp=float(sample.log_prob), draws=len(sample.draws)),
    )


@torch.no_grad()
def orders(group, shape, spec, forecasts, policies):
    if any(set(row) != {"owner", "t", "view"} for row in group):
        raise ValueError("use public queries only")
    b = p.d.compile_batch(
        [pc.observation(row["view"]) for row in group],
        p.d.Registry(spec["names"]),
        spec["columns"],
    )
    g = b.graph
    public = torch.cat([b.state, b.common], 1)
    profiles = {task: net.predict(public) for task, net in forecasts.items()}
    table = [
        dict(
            t=row["t"],
            owner=row["owner"],
            view_hash=pc.signature(row["view"]),
            requests=[],
            traces={},
        )
        for row in group
    ]
    catalogs = [p.ld.Catalog(v) for v in g.views]
    lookups = [{} for _ in group]

    def store(i, tag, order, trace):
        here = table[i]
        if tag in here["traces"] or not math.isfinite(trace["logp"]):
            raise ValueError("duplicate or invalid draw")
        n = len(here["requests"])
        j = c.store(order, lookups[i], here["requests"])
        if j == n:
            catalogs[i].program(order, Counter())
        here["traces"][tag] = dict(index=j, **trace)

    keys = {s: [p.a.key(shape, v["t"], v["owner"], s) for v in group] for s in STARTS}
    for i, view in enumerate(g.views):
        # Classifiers agreeing on a profile at the same start have
        # exactly the same stochastic realization. Settle it once.
        graph = c.lc.pack([view], c.lc.Registry.fit([view]))
        for seed in STARTS:
            cache = {}
            for task, methods in profiles.items():
                for name, predictions in methods.items():
                    j = int(predictions[i])
                    if j not in cache:
                        cache[j] = draw_profile(view, graph, j, keys[seed][i])
                    store(i, f"{name}_{task}_{seed}", *cache[j])

    offset = torch.cat([c.logits(v) for v in g.views])
    for (arm, seed), (actor, adapters) in policies.items():
        x = model.frozen(actor, b, offset, plans=False)
        for variant, adapter in adapters.items():
            name = f"{arm}_{variant}"
            for task in requests(name):
                code = d.goal("residents" if task == "blind" else task).expand(g.size, -1)
                scores = adapter.logits(x, g, code)
                tag = f"{name}_{task}_{seed}"
                for i, view in enumerate(g.views):
                    order, logp, count = p.a.sample(view, g, i, scores, keys[seed][i])
                    store(i, tag, order, dict(logp=float(logp), draws=count))
    if any(set(row["traces"]) != set(METHODS) for row in table):
        raise ValueError("missing matched request")
    return table


def emit(path, shapes):
    models = estimators(path)
    for shape in shapes:
        queries = m.public(path.parent / "common", shape)
        with gzip.open(path / f"drafts-{shape}.gz", "xt", compresslevel=2) as f:
            for start in range(0, len(queries), 8):
                batch = orders(queries[start : start + 8], shape, *models)
                for row in batch:
                    f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                print(
                    shape,
                    start + len(batch),
                    sum(len(row["requests"]) for row in batch),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--shapes", nargs="+", choices=m.INSPECT, default=m.INSPECT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    emit(args.path, args.shapes)
