"""Native deployments with a single publicly informed Elder for every active owner."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch

from . import gate_play as g
from . import likelihood_probe as fit

m = fit.m
a = m.play
p = m.p
w = a.w
GATES = tuple(k for k, (_, v, _) in g.p.METHODS.items() if v in ("frequency", "linked"))
STAGES = dict(
    pooled=m.LEARNED,
    gate=GATES,
    refit=tuple(fit.METHODS),
    simple=(*m.FIXED, *m.BASE),
)


def method(tag):
    return "economic-" + tag[:-3] + "-" + tag[-2:]


TAGS = {method(k): k for group in STAGES.values() for k in group}


class Frozen(a.Frozen):
    def __init__(self, path, methods, intervention=None):
        if intervention is not None:
            raise ValueError("this deployment preserves the sampled program")
        tags = [TAGS[name] for name in methods]
        if not tags or len(set(tags)) != len(tags):
            raise ValueError("expected distinct controllers")
        root = path.parent
        self.spec = None
        self.models = {}
        self.gates = None

        def register(spec):
            if self.spec is not None and not w.matches(self.spec, spec):
                raise ValueError("changed pooled inputs")
            self.spec = spec

        if set(tags).intersection(m.BASE):
            batch, spec, _ = m.setup(root / "common", "pooled")
            register(spec)
            simple = a.pc.ProposalControls(batch, spec)
            self.models.update(dict.fromkeys(set(tags).intersection(m.BASE), simple))
            del batch
        self.models.update(dict.fromkeys(set(tags).intersection(m.FIXED)))
        gated = [k for k in tags if k in GATES]
        if gated:
            self.gates = g.Calibrated(root / "gate", gated)
            register(self.gates.spec)
        for tag in tags:
            if tag in self.models or tag in GATES:
                continue
            if tag in fit.METHODS:
                model, saved = fit.restore(root / "likelihood", tag)
            elif tag in m.LEARNED:
                model, saved = p.restore(root / "common" / "pooled", tag)
            else:
                raise ValueError("unregistered policy")
            register(saved["spec"])
            self.models[tag] = model
        self.registry = None if self.spec is None else p.d.Registry(self.spec["names"])

    def programs(self, tag, b, keys):
        if tag in GATES:
            stream = {int(tag[-2:]): keys}
            rows = self.gates.generate(b, stream, only=tag)
            for j, (ix, k, body, tr) in enumerate(rows):
                if j != ix or tag != k:
                    raise ValueError("misassigned controller")
                yield body, tr
        else:
            # The likelihood experiment changes fitting, never inference.
            alias = tag
            if tag in fit.METHODS:
                arm, _, seed = fit.METHODS[tag]
                alias = g.p.a.key(arm, seed)
            yield from a.draw(b, alias, self.models[tag], keys)

    @torch.no_grad()
    def decide(self, name, views, shape, t):
        tag = TAGS[name]
        owners = list(views)
        orders, metadata = {}, {}
        for i in range(0, len(owners), 8):
            group = owners[i : i + 8]
            b = self.batch([views[k] for k in group])
            keys = [p.a.key(shape, t, k, int(tag[-2:])) for k in group]
            for k, (order, tr) in zip(group, self.programs(tag, b, keys), strict=True):
                p.ld.Catalog(views[k]).program(order, Counter())
                orders[k] = order
                metadata[k] = tr
        return orders, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", choices=p.ld.SHAPES, default=p.ld.SHAPES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    w.run(
        args.path,
        args.probe,
        args.shapes,
        w.AGES,
        [method(k) for k in STAGES[args.stage]],
        w.STEPS,
        "economic",
        factory=Frozen,
    )
