"""A shared ordered resource encoder evaluated at each competing end product."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from . import priority_probe as p
from .model import total

VARIANTS = [(arm, "individual") for arm in p.net.base.ARMS]


@dataclass
class Orders(p.Question):
    rivals: list


@dataclass
class Programs(p.Programs):
    inputs: torch.Tensor
    job: torch.Tensor
    proposal: torch.Tensor


def bind(ref, raw, shape):
    earlier = p.bind(ref, raw, shape)
    recipe = p.Recipe(earlier.view, raw["camp"])
    rivals = []
    for item in raw["requests"]:
        plan = next(x for x in item["plans"] if x["Camp"] == raw["camp"])
        other = [w["Good"] for w in plan["Work"] if w["Good"] not in (*p.c.SUPPORT, earlier.goal)]
        if not 1 <= len(other) <= 2:
            raise ValueError("missing competing work in request")
        rivals.append([recipe.inputs(k, plan) for k in other])
    return Orders(**vars(earlier), rivals=rivals)


def panel(path, pairs):
    rows = []
    for seed, shape in pairs:
        refs = {(q["t"], q["owner"]): q for q in p.ld.read(path, seed, shape)}
        with gzip.open(path / f"dependency-{seed}-{shape}.gz", "rt") as f:
            for raw in map(json.loads, f):
                rows.append(bind(refs.pop((raw["t"], raw["owner"])), raw, shape))
    return rows


def batches(rows, registry, columns, actions, size=8):
    groups = []
    for j, (b, y) in enumerate(p.batches(rows, registry, columns, actions, size)):
        edges, job, proposal = [], [], []
        offset = 0
        for q in rows[j * size : (j + 1) * size]:
            for rivals in q.rivals:
                for terms, _ in rivals:
                    edges.extend(terms)
                    job.extend([len(proposal)] * len(terms))
                    proposal.append(offset)
                offset += 1
        if offset != len(y) or set(proposal) != set(range(len(y))):
            raise ValueError("missing program or end product")
        sample = Programs(
            **vars(b),
            inputs=torch.tensor(edges),
            job=torch.tensor(job),
            proposal=torch.tensor(proposal),
        )
        groups.append((sample, y))
    return groups


def setup(rows):
    fit, spec, order = p.net.specification(rows, p.FIELDS, p.GROUPS, batcher=batches)
    z = torch.cat([p.center(y, b.triplets).flatten(0, 1) for b, y in fit])
    spec["norms"]["margins_sd"] = z.std(0).clamp_min(0.005)
    return fit, spec, order


def combine(x, owner, n, *, mean=False):
    sizes = torch.bincount(owner, minlength=n)[:, None].to(x.dtype)
    return total(x, owner, n) / (sizes if mean else sizes.sqrt())


class Network(p.Network):
    """Keep all original parameters, sharing the resource projection with every rival."""

    def __init__(self, arm, variant, spec):
        if (arm, variant) not in VARIANTS or spec["fields"][-1] != "rival_fill":
            raise ValueError("unknown end product comparison")
        super().__init__(arm, "ordered", spec)
        self.copy_target = False

    def forward(self, b, observation=None):
        if self.copy_target:
            # Reading the same focal representation for every rival is
            # exactly the original ordered model, also evaluated at inference.
            return super().forward(b, observation)
        state, action = p.net.Network.encode(self, b, observation)
        s = state[b.owner]
        n = len(action)
        target = combine(self.resource(b.features), b.row_id, n)
        competitor = combine(self.resource(b.inputs), b.job, len(b.proposal))
        primary = torch.cat([s, action + target], 1)
        rival = torch.cat([s[b.proposal], action[b.proposal] + competitor], 1)
        a = self.absolute(primary)[:, :-1]
        m = torch.cat([head(primary) for head in self.heads[:-1]], 1)
        # Predict one local fraction per competing activity. Only their mean
        # is supervised and enters the weight-dependent comparison.
        shared = combine(self.absolute(rival)[:, -1:], b.proposal, n, mean=True)
        cost = combine(self.heads[-1](rival), b.proposal, n, mean=True)
        return torch.cat([a, shared], 1), torch.cat([m, cost], 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=p.d.TRAINING, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = setup(panel(args.path, p.ld.FIT))
    print("batches", len(fit[0]), flush=True)
    p.net.train(args.path, args.seed, fit, "displaced", VARIANTS, network=Network)
