"""Interchange only eligible settlement-mode logits between independently trained policies."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from . import gate_play as g
from . import likelihood_probe as l

d = l.d
m = l.m
p = l.p
a = l.a
SPLITS = ("mode", "remaining")
METHODS = {
    f"{arm}_{variant}_{split}_{seed}": (arm, variant, seed)
    for arm, variant, seed in l.METHODS.values()
    for split in SPLITS
}


def restore(path, name):
    arm, variant, seed = METHODS[name]
    old, prior = p.restore(path.parent / "common" / "pooled", f"{arm}_joint_{seed}")
    new, saved = l.restore(path.parent / "likelihood", f"{arm}_{variant}_{seed}")
    if not m.matches(prior["spec"], saved["spec"]):
        raise ValueError("different actor schemas")
    # The first network supplies the single categorical draw, the second every other draw.
    pair = (new, old) if name.endswith(f"_mode_{seed}") else (old, new)
    return pair, prior


def replacement(graph, donor):
    rows = [{} for _ in graph.views]
    groups = list(d.groups(graph))
    if groups:
        for (i, home, slots), values in zip(groups, d.locations(donor, groups), strict=True):
            active = torch.tensor([bool(c) for c in slots], device=values.device)
            rows[i][home + "/ordinary"] = values.masked_fill(~active, -torch.inf)
    return rows


def cross(b, donor, recipient, keys):
    if not torch.isfinite(donor).all() or donor.shape != recipient.shape:
        raise ValueError("incompatible donor")
    for i, (v, key, head) in enumerate(
        zip(b.graph.views, keys, replacement(b.graph, donor), strict=True)
    ):
        decode = g.at_gate(head)
        labels = []
        body, logp, n = a.sample(
            v, b.graph, i, recipient, key, decoder=decode, capture=labels.append
        )
        (target,) = labels
        replay, density, size = a.sample(v, b.graph, i, recipient, key, target, decoder=decode)
        if not torch.isfinite(logp) or replay != body or n != size:
            raise ValueError("changed sampled program")
        torch.testing.assert_close(logp, density, rtol=0, atol=1e-8)
        yield body, dict(logp=float(logp), draws=n, gates=len(head))


def draw(b, pair, streams):
    offset = torch.cat([d.c.logits(v) for v in b.graph.views])
    scores = [actor.logits(b, actor.observe(b), offset) for actor in pair]
    yield from cross(b, *scores, streams)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--shapes", nargs="+", choices=m.INSPECT, default=m.INSPECT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.path.mkdir(exist_ok=True)
    m.paired_actors(args.path, args.shapes, METHODS, restore, sampler=draw)
