"""Inject the gate distribution only at its own categorical draw, including on replay."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import torch

from . import gate_probe as p
from .decode import Decoder, Request
from .sampling import Path as Trace

d = p.d
a = d.p.a
m = d.m


class Conditional(Trace):
    def __init__(self, key, replay, replace):
        super().__init__(key, replay)
        self.replace = replace
        self.seen = set()

    def choose(self, slot, support, logits):
        if slot in self.replace:
            if not slot.endswith("/ordinary") or "Economy" not in support:
                raise ValueError("only the decision to run the economy may change")
            revised = self.replace[slot]
            active = tuple(x for x, q in zip(d.MODES, revised, strict=True) if torch.isfinite(q))
            if active != support or torch.isnan(revised).any() or torch.isposinf(revised).any():
                raise ValueError("different settlement support")
            logits = revised[torch.isfinite(revised)]
            self.seen.add(slot)
        return super().choose(slot, support, logits)


def at_gate(replace):
    def decode(v, g, i, scores, key, replay):
        if g.views[i] is not v or scores.shape != (len(g.candidates), a.WIDTH):
            raise ValueError("incompatible gate request")
        lo, hi = g.action_offsets[i : i + 2]
        rows = {g.candidates[k][1]: scores[k] for k in range(lo, hi)}
        # Reuse the very same conditional sampling code. Do not inject an
        # offset at the shared row, where it would also change work gates.
        path = Conditional(key, replay, replace)
        decoder = Decoder(v, rows, path)
        orders, plans = [], []
        for subject, actions in decoder.by_subject.items():
            for item in decoder.orders(subject, actions):
                (plans if "Intent" in item else orders).append(item)
        if path.seen != set(replace):
            raise ValueError("unused mode correction")
        logp, entropy = path.finish(scores)
        return Request(orders, plans, tuple(path.draws), logp, entropy)

    return decode


class Calibrated:
    def __init__(self, path, names):
        self.names = names
        self.actors, self.spec = d.prev.controllers(path)
        self.registry = d.p.d.Registry(self.spec["names"])
        fit = p.load(path)
        self.models = {}
        for name in names:
            _, kind, _ = p.METHODS[name]
            if kind in p.SIMPLE:
                self.models[name] = p.constant(fit, kind)
            else:
                self.models[name] = p.restore(path, name, fit["source"])[0]

    def logits(self, name, raw):
        arm, variant, seed = p.METHODS[name]
        x, prior, mask = p.visible(raw, p.a.key(arm, seed), variant)
        if variant in p.SIMPLE:
            return self.models[name][p.support_index(mask)].masked_fill(~mask, -torch.inf)
        return self.models[name](x, prior, mask)[0]

    @torch.no_grad()
    def generate(self, b, streams, *, only=None):
        actors, names = self.actors, self.names
        if only is not None:
            if only not in self.names:
                raise ValueError("unknown deployed policy")
            arm, _, seed = p.METHODS[only]
            k = p.a.key(arm, seed)
            actors, names = {k: actors[k]}, (only,)
        raw, layout = d.features(b, actors)
        offset = torch.cat([d.c.logits(v) for v in b.graph.views])
        original = {k: model.logits(b, model.observe(b), offset) for k, model in actors.items()}
        for name in names:
            arm, _, seed = p.METHODS[name]
            scores = original[p.a.key(arm, seed)]
            head = [{} for _ in b.graph.views]
            if layout:
                logits = self.logits(name, raw)
                for q, (i, home, _) in zip(logits, layout, strict=True):
                    head[i][home + "/ordinary"] = q
            for i, (v, substitute, key) in enumerate(
                zip(b.graph.views, head, streams[seed], strict=True)
            ):
                body, logp, count = a.sample(
                    v, b.graph, i, scores, key, decoder=at_gate(substitute)
                )
                if not math.isfinite(float(logp)):
                    raise ValueError("invalid conditional likelihood")
                yield i, name, body, dict(draws=count, logp=float(logp), gates=len(substitute))


@torch.no_grad()
def draft(path, shapes, *, supplied=None, destination=None):
    controller = Calibrated(path, p.METHODS)
    for shape in shapes:
        rows = m.public(path.parent / "common", shape) if supplied is None else supplied[shape]
        with gzip.open((destination or path) / f"drafts-{shape}.gz", "xt", compresslevel=2) as out:
            for j in range(0, len(rows), 8):
                group = rows[j : j + 8]
                b = d.p.d.compile_batch(
                    [m.play.pc.observation(r["view"]) for r in group],
                    controller.registry,
                    controller.spec["columns"],
                )
                keys = {s: [a.key(shape, r["t"], r["owner"], s) for r in group] for s in p.a.SEEDS}
                table = [
                    dict(
                        t=r["t"],
                        owner=r["owner"],
                        view_hash=m.play.pc.signature(r["view"]),
                        requests=[],
                        traces={},
                    )
                    for r in group
                ]
                memo = [{} for _ in group]
                for i, name, body, trace in controller.generate(b, keys):
                    entries = table[i]["requests"]
                    n = len(entries)
                    ix = d.c.store(body, memo[i], entries)
                    if ix == n:
                        d.p.ld.Catalog(b.graph.views[i]).program(body, Counter())
                    table[i]["traces"][name] = dict(index=ix, **trace)
                for row in table:
                    if set(row["traces"]) != set(p.METHODS):
                        raise ValueError("missing deployment")
                    print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)
                print(shape, j + len(group), sum(len(t["requests"]) for t in table), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--shapes", nargs="+", choices=m.INSPECT, default=m.INSPECT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    draft(args.path, args.shapes)
