"""Repeat the public forecast experiment on synchronized native decisions."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from . import preview_report as r

p, d, w = r.p, r.d, r.d.wego
CONTROLS = ("uniform", *w.pc.SIMPLE)
VARIANTS = ("plain", "ledger", "outlook", "preview", "linked", "muted")
RULES = ("sample", "max", "cost")
NEURAL = {
    f"{rule}_{arm}_{variant}-{seed}": (rule, arm, variant, seed)
    for rule in RULES
    for variant in (("linked",) if rule == "cost" else VARIANTS)
    for seed in p.SEEDS
    for arm in p.ARMS
}
POLICIES = (*CONTROLS, *NEURAL)
LIMIT = len(w.lc.PROFILES) + len(d.SLOTS)
FOLDER = "forecast-play"
ANCHORED = "forecast-anchored"


def estimates(orders, query):
    """Scope the cache to a single owner and decision. No private forecasts."""
    seen = {}
    result = []
    for request in orders:
        rows = []
        for plan in request["plans"]:
            key = w.pc.signature(plan)
            if key not in seen:
                forecast = query(plan)
                items = {
                    name: [*row.produced, *row.demand, *row.shortfall, *row.closing]
                    for name, row in forecast.items()
                }
                seen[key] = dict(Camp=plan["Camp"], items=items)
            rows.append(seen[key])
        result.append(rows)
    return result, len(seen)


def gumbel(shape, t, owner, key):
    """Hash a public program, with no row, checkpoint or treatment identifier."""
    salt = f"forecast-play/v1/83/{shape}/{t}/{owner}/{key}".encode()
    bits = int.from_bytes(hashlib.sha256(salt).digest()[:8], "big") >> 12
    return -math.log(-math.log((bits + 0.5) * 2**-52))


def select(z, keys, shape, t, owner, sample):
    z = np.asarray(z, np.float64)
    if (
        z.ndim != 1
        or not np.isfinite(z).all()
        or not 0 < len(z) == len(keys) == len(set(keys)) <= LIMIT
    ):
        raise ValueError("invalid choice set")
    top = z == z.max()
    noise = np.array([gumbel(shape, t, owner, k) for k in keys])
    if sample:
        chosen = int(np.argmax(z - z.max() + noise))
        weights = np.exp(z - z.max())
    else:
        chosen = int(np.argmax(np.where(top, noise, -np.inf)))
        weights = top.astype(float)
    prob = weights / weights.sum()
    return dict(
        index=chosen,
        choices=len(keys),
        tied=int(top.sum()),
        maximum=bool(top[chosen]),
        probability=float(prob[chosen]),
        top_mass=float(prob[top].sum()),
        menu=w.pc.signature(keys),
    )


def menu(view, shape, t, owner, *, anchored=False, proposal_seed=83):
    if t + 1 != view.turn:
        raise ValueError("wrong public decision date")
    if proposal_seed not in (73, 79, 83):
        raise ValueError("unexpected proposal stream")
    initial = w.lc.proposals(
        view, proposal_seed, t, owner, prior=d.q.c.logits if anchored else None
    )
    orders, slots = d.q.choices(view, initial, proposal_seed, shape, t, owner)
    return orders, slots, len(initial)


def sample_order(name, prepared, scores, shape, t, owner):
    orders, slots, original, count = prepared
    keys = [w.pc.signature(m) for m in orders]
    sampling = name == "uniform" or name.startswith("sample_")
    meta = select(scores, keys, shape, t, owner, sampling)
    i = meta["index"]
    source = next((k for k, v in slots.items() if v == i), "template")
    return orders[i], dict(
        **meta, source=source, reference=slots[d.q.REFERENCE], original=original, queries=count
    )


class Frozen:
    """Load frozen encoders and adapters once. Recreate the original simple fits."""

    def __init__(self, path, methods, intervention=None):
        if not set(methods) <= set(POLICIES) or intervention not in (None, ANCHORED):
            raise ValueError("unknown forecast play policy")
        self.anchored = intervention == ANCHORED
        fits = path.parent / "reviewed"
        self.actors, self.spec = d.controllers(fits)
        self.adapters = {}
        source = d.source(fits)
        for name in methods:
            if name in NEURAL:
                _, a, v, s = NEURAL[name]
                key = f"{a}_{v}_{s}"
                if key not in self.adapters:
                    self.adapters[key] = p.restore(fits, key, source)[0]
        if set(methods) & set(w.pc.SIMPLE):
            fit = p.load(fits)
            train = r.covariates(fit, "preview")
            y = torch.tensor(fit["truth"][:, r.FOCUS], dtype=torch.float32)
            self.simple = r.simple.Controls([(train, y)], self.spec)

    @torch.no_grad()
    def score(self, name, examples, slots):
        if name == "uniform":
            return np.zeros(sum(len(x[1]) for x in examples))
        if name in w.pc.SIMPLE:
            raw = d.public(examples, {}, self.spec)
            guesses = self.simple.predict([r.covariates(raw, "preview")])
            return guesses[name][:, 0].numpy()
        rule, arm, mode, seed = NEURAL[name]
        encoder = p.key(arm, seed)
        raw = d.public(examples, {encoder: self.actors[encoder]}, self.spec)
        raw["slots"] = np.array([[q[k] for k in d.SLOTS] for q in slots])
        x = p.representations(raw, encoder, mode)[0]
        model = self.adapters[f"{arm}_{mode}_{seed}"]
        _, cost, logits = model.predict(x)
        return (cost[:, r.FOCUS[0]] if rule == "cost" else logits[:, 0]).numpy()

    @torch.no_grad()
    def decide_with_outlook(self, name, views, shape, t, project, *, proposal_seed=83):
        owners = list(views)
        requests, metadata = {}, {}
        for start in range(0, len(owners), p.BATCH):
            group = owners[start : start + p.BATCH]
            prepared, examples = [], []
            for i in group:
                orders, slots, n = menu(
                    views[i], shape, t, i, anchored=self.anchored, proposal_seed=proposal_seed
                )
                rows, queries = estimates(orders, lambda plan, i=i: project(i, plan))
                examples.append((views[i], orders, rows))
                prepared.append((orders, slots, n, queries))
            z = self.score(name, examples, [q[1] for q in prepared])
            offset = 0
            for i, query in zip(group, prepared, strict=True):
                end = offset + len(query[0])
                requests[i], metadata[i] = sample_order(name, query, z[offset:end], shape, t, i)
                if self.anchored:
                    metadata[i]["profile"] = ANCHORED
                offset = end
            if offset != len(z):
                raise ValueError("orders and predictions disagree")
        return requests, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--shapes", nargs="+", choices=w.ld.SHAPES, default=w.ld.SHAPES)
    parser.add_argument("--ages", nargs="+", type=int, choices=w.AGES, default=w.AGES)
    parser.add_argument("--anchored", action="store_true")
    parser.add_argument("--folder")
    args = parser.parse_args()
    folder = ANCHORED if args.anchored else FOLDER
    if args.folder in (FOLDER, ANCHORED) and args.folder != folder:
        parser.error("cannot mix proposal generators")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    w.run(
        args.path,
        args.probe,
        args.shapes,
        args.ages,
        args.methods,
        w.STEPS,
        args.folder or folder,
        intervention=ANCHORED if args.anchored else None,
        factory=Frozen,
    )
