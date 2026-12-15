"""Paired fresh action draws with the same keyed sampling stream as the pooled actors."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from . import crew_probe as q

mix = q.d.mix
p = q.p


def draw(b, actor, streams):
    offset = torch.cat([p.c.logits(v) for v in b.graph.views])
    obs = actor.observe(b)
    original = p.a.Actor.logits(actor, b, obs, offset)
    layout = q.d.locate(b.graph)
    scores = actor.shift_staff(original, layout, actor.effects(b, obs, layout))
    for i, (v, key) in enumerate(zip(b.graph.views, streams, strict=True)):
        body, logp, n = p.a.sample(v, b.graph, i, scores, key)
        # Audit a literal replay of the sampled request including the exact
        # active staffing draws. An unchanged workforce might be from rounding
        # a new draw or an explicit hold.
        replay = p.a.decode(v, b.graph, i, scores, key)
        if (
            not torch.isfinite(logp)
            or replay.plans != body["plans"]
            or replay.orders != body["orders"]
        ):
            raise ValueError("mismatched staffing draw")
        used = {x.slot for x in replay.draws}
        rows = [
            layout.action[j].item()
            for j, (who, home, k) in enumerate(layout.keys)
            if who == i and f"{home}/worker/{k}" in used
        ]
        shift = float((scores[rows, 1] - original[rows, 1]).abs().sum())
        yield body, dict(logp=float(logp), draws=n, workers=len(rows), shift=shift)


def emit(path, shapes):
    methods = {k: q.MODELS[q.MUTED.get(k, k)] for k in q.METHODS}
    mix.paired_actors(path, shapes, methods, q.load, draw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--shapes", nargs="+", choices=mix.INSPECT, default=mix.INSPECT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    emit(args.path, args.shapes)
