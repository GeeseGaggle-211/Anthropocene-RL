"""Joint training with a constant density scale or a separate upper-choice loss."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from . import gate_data as d

m = d.m
p = d.p
a = p.a
VARIANTS = ("constant", "separate")
METHODS = {
    f"{arm}_{version}_{s}": (arm, version, s)
    for arm in a.base.ARMS
    for version in VARIANTS
    for s in p.d.TRAINING
}


def mean_length(samples):
    counts = [len(x.raw) + len(x.extra) for _, _, _, labels in samples for x in labels]
    if not counts:
        raise ValueError("no teachers")
    return sum(counts) / len(counts)


def upper(graph, logits, labels):
    """Recover exactly the probability on the mode, before choosing a destination."""
    groups = list(d.groups(graph))
    total = [logits.new_zeros((), dtype=torch.float64) for _ in labels]
    count = [0] * len(total)
    if groups:
        positions = d.locations(logits, groups)
        for loc, (i, home, rows) in zip(positions, groups, strict=True):
            slot = home + "/ordinary"
            (choice,) = [x for x in labels[i].raw if x.slot == slot]
            support = tuple(k for k, q in zip(d.MODES, rows, strict=True) if q)
            if support != choice.support:
                raise ValueError("teacher has different modes")
            active = loc[[bool(q) for q in rows]]
            total[i] = total[i] - active.double().log_softmax(0)[int(choice.sample[0])]
            count[i] += 1
    for label, n in zip(labels, count, strict=True):
        if n != sum(x.slot.endswith("/ordinary") and "Economy" in x.support for x in label.raw):
            raise ValueError("missing settlement mode score")
    return torch.stack(total)


def imitation(version, density, length, gate, average):
    if not math.isfinite(average) or average < 0:
        raise ValueError("invalid length scale")
    if version == "constant":
        return density / max(1, average)
    if version == "separate":
        return gate + (density - gate) / length.clamp_min(1)
    raise ValueError("unknown likelihood variant")


class Actor(a.Actor):
    def __init__(self, arm, version, spec, average):
        super().__init__(arm, "joint", spec)
        self.reduction = version
        self.average = average

    def losses(self, b, y, offset, labels):
        obs = self.observe(b)
        z = self.logits(b, obs, offset)
        level, marginal = self.objective(b, y, obs)
        values = []
        sizes = []
        for i, (v, t) in enumerate(zip(b.graph.views, labels, strict=True)):
            _, lp, n = a.sample(v, b.graph, i, z, b"", t)
            if n != len(t.raw) + len(t.extra):
                raise ValueError("changed number of teacher draws")
            values.append(-lp)
            sizes.append(n)
        loss = torch.stack(values)
        gate = upper(b.graph, z, labels) if self.reduction == "separate" else None
        bc = imitation(
            self.reduction, loss, torch.tensor(sizes, device=z.device), gate, self.average
        )
        return level, marginal, bc.mean()


def fit(path, seed, prepared, *, repeats=None, arms=a.base.ARMS):
    average = mean_length(prepared[0])
    print("mean teacher length", average, flush=True)
    p.fit(
        path,
        seed,
        prepared,
        variants=VARIANTS,
        repeats=repeats,
        arms=arms,
        factory=lambda arm, version, spec: Actor(arm, version, spec, average),
    )


def restore(path, tag):
    arm, _, _ = METHODS[tag]
    saved = torch.load(path / f"{tag}.pt", weights_only=True)
    if tag != saved["tag"]:
        raise ValueError("different direct actor")
    # Only training differs. Inference uses the unmodified joint policy.
    model = p.actor(arm, "joint", saved["spec"])
    model.load_state_dict(saved["weights"], strict=True)
    return model.eval(), saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("stage", choices=("fit", "draft"))
    parser.add_argument("--seed", type=int, choices=p.d.TRAINING)
    parser.add_argument("--shapes", nargs="+", choices=m.INSPECT, default=m.INSPECT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == "fit" and args.seed:
        fit(args.path, args.seed, m.setup(args.path.parent / "common", "pooled"))
    elif args.stage == "draft":
        m.paired_actors(args.path, args.shapes, METHODS, restore)
    else:
        parser.error("fit requires a seed")
