"""Repeated staffing and service decisions under frozen pretraining forecasts."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import torch

from . import service_probe as p
from . import service_report as r
from . import wego_probe as w

SCRIPTS = {f"hold-{label}": label for label in ("keep-3", "keep-0", "empty", "withdraw-3", "add-3")}
VIEWS = ("plain", "services")
OBJECTIVES = ("first_people", "first_food")
CHANNELS = ("absolute", "cost")
CONTROLS = {
    f"{target}_{view}_{method}": (target, view, method)
    for target in OBJECTIVES
    for view in VIEWS
    for method in w.pc.SIMPLE
    if method != "mean" or view == "plain"
}
MODELS = {
    f"{target}_{view}_{arm}_{head}-{seed}": (target, view, arm, head, seed)
    for target in OBJECTIVES
    for view in VIEWS
    for arm in p.net.base.ARMS
    for head in CHANNELS
    for seed in p.d.TRAINING
}
POLICIES = [*SCRIPTS, *CONTROLS, *MODELS]
MAX_CHOICES = len(w.lc.PROFILES) + len(p.SLOTS)


def menu(view, shape, t, owner, scripts=False):
    seed = hashlib.sha256(f"services/v1/83/{shape}/{t}/{owner}".encode()).digest()
    original = [] if scripts else w.lc.proposals(view, 83, t, owner)
    requests, slots = p.c.menu(view, original, seed, True)
    return requests, slots, len(original)


def inputs(group, queries, spec, registry):
    examples = []
    features = []
    for view, (requests, _, _) in zip(group, queries, strict=True):
        examples.append(w.example(view, requests, spec))
        features.extend(p.public_services(view, requests))
    b = p.d.compile_batch(examples, registry, spec["columns"])
    # The repeated decision treatments have no access to an outlook.
    # Guard against consuming the disabled channel, even accidentally.
    shape = (len(features), len(spec["norms"]["estimates_mean"]))
    return p.Programs(
        **vars(b), services=torch.tensor(features), estimates=torch.full(shape, float("nan"))
    )


def select(query, index, **extra):
    requests, slots, old = query
    return requests[index], dict(
        index=index,
        choices=len(requests),
        original=old,
        source=next((k for k, v in slots.items() if v == index), "template"),
        **extra,
    )


def compare(queries, z, other, target):
    if not torch.isfinite(z).all() or (other is not None and not torch.isfinite(other).all()):
        raise ValueError("nonfinite opportunity predictions")
    sizes = [len(q[0]) for q in queries]
    goals = torch.tensor([p.FIELDS.index(k) for k in OBJECTIVES])
    selected = OBJECTIVES.index(target)
    parts = z[:, goals].split(sizes)
    alternatives = [None] * len(parts) if other is None else other[:, goals].split(sizes)
    for q, forecast, alt in zip(queries, parts, alternatives, strict=True):
        winners = forecast.argmax(0)
        ix = int(winners[selected])
        extra = dict(
            diff_target=int(winners[0] != winners[1]),
            spread=float(forecast[:, selected].max() - forecast[:, selected].min()),
        )
        if alt is not None:
            extra["diff_readout"] = int(alt[:, selected].argmax() != ix)
        yield select(q, ix, **extra)


class Frozen:
    """Rebuild public controls on the original expanded training split, then freeze them."""

    def __init__(self, path: Path, methods, intervention=None):
        if intervention is not None or not set(methods) <= set(POLICIES):
            raise ValueError("unknown service policy")
        self.models = {}
        self.spec = None
        names = set(methods) & set(CONTROLS)
        if names:
            fit, self.spec, _ = p.setup(p.panel(path, p.ld.FIT))
            for view in sorted({CONTROLS[k][1] for k in names}):
                self.models[view] = r.ctrl.Controls(
                    [(r.augmented(b, view), y) for b, y in fit], self.spec
                )
            del fit
        for name in sorted(set(methods) & set(MODELS)):
            _, view, arm, _, seed = MODELS[name]
            key = (view, arm, seed)
            if key in self.models:
                continue
            model, raw = p.net.restore(path, arm, view, seed, "services", network=p.Network)
            if self.spec is None:
                self.spec = raw["spec"]
            elif not w.matches(self.spec, raw["spec"]):
                raise ValueError("checkpoint and fit definitions differ")
            self.models[key] = model
        if self.spec is not None:
            self.registry = p.d.Registry(self.spec["names"])

    @torch.no_grad()
    def forecast(self, name, views, queries):
        b = inputs(views, queries, self.spec, self.registry)
        if name in CONTROLS:
            target, view, method = CONTROLS[name]
            y = self.models[view].predict([r.augmented(b, view)])[method]
            return compare(queries, y, None, target)
        target, view, arm, head, seed = MODELS[name]
        y = self.models[(view, arm, seed)].predict(b)
        idx = CHANNELS.index(head)
        return compare(queries, y[idx], y[1 - idx], target)

    @torch.no_grad()
    def decide(self, name, views, shape, t):
        owners = list(views)
        requests = {}
        trace = {}
        scripts = name in SCRIPTS
        for start in range(0, len(owners), 8):
            ids = owners[start : start + 8]
            qs = [menu(views[i], shape, t, i, scripts) for i in ids]
            if scripts:
                selected = [select(q, q[1][SCRIPTS[name]]) for q in qs]
            else:
                selected = self.forecast(name, [views[i] for i in ids], qs)
            for i, (body, info) in zip(ids, selected, strict=True):
                if scripts:
                    p.ld.Catalog(views[i]).program(body, Counter())
                requests[i] = body
                trace[i] = info
        return requests, trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", choices=p.ld.SHAPES, default=p.ld.SHAPES)
    parser.add_argument("--ages", nargs="+", type=int, choices=w.AGES, default=w.AGES)
    parser.add_argument("--stage", choices=("scripts", "controls", "models", "all"), default="all")
    parser.add_argument("--goal", choices=OBJECTIVES)
    args = parser.parse_args()
    methods = list(
        dict(scripts=SCRIPTS, controls=CONTROLS, models=MODELS, all=POLICIES)[args.stage]
    )
    if args.goal:
        methods = [m for m in methods if m.startswith(args.goal)]
    if not methods:
        parser.error("nothing to run")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    w.run(
        args.path,
        args.probe,
        args.shapes,
        args.ages,
        methods,
        w.STEPS,
        "continuity",
        factory=Frozen,
    )
