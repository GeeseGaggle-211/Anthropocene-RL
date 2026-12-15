"""Learn one ordered public input readout alongside paired outcome forecasts."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from anthropocene_rl.decision_interface import Relation

from . import dependency_collect as c
from . import landscape_data as ld
from . import landscape_probe as net
from . import opportunity_data as d
from . import supply_probe as p
from .model import total

FIELDS = (*p.FIELDS, "rival_fill")
GROUPS = (*p.GROUPS, 1)
VARIANTS = [(a, k) for k in ("pooled", "unordered", "ordered") for a in net.base.ARMS]
ORDERED = 4
DIM = 15


@dataclass
class Question(ld.Decision):
    shape: str
    owner: int
    goal: str
    triplets: list
    features: list


@dataclass
class Programs(d.Proposals):
    triplets: torch.Tensor
    features: torch.Tensor
    row_id: torch.Tensor


class Recipe:
    """Visible account and profession incidence for the focal settlement."""

    def __init__(self, v, camp):
        self.v = v
        self.home = f"settlement:{camp}"
        self.need = defaultdict(dict)
        self.out = defaultdict(set)
        self.eligible = defaultdict(set)
        self.detail = {}
        prefix = self.home + "/craft/"
        for k, e in v.entities.items():
            if k.startswith(prefix):
                self.detail[k[len(prefix) :]] = d.measures(e)
        for e in v.edges:
            if e.source.startswith(prefix):
                good = e.source[len(prefix) :]
                if e.kind == Relation.CONSUMES and "coefficient" in d.measures(e):
                    z = d.measures(e)
                    self.need[good][e.target] = (z["coefficient"], z.get("alternativeGroup", 0))
                if e.kind == Relation.YIELDS:
                    self.out[e.target].add(good)
            if e.kind == Relation.ELIGIBLE and e.target.startswith(prefix):
                role = v.entities[e.source].concept
                self.eligible[e.target[len(prefix) :]].add(role)

    def labor(self, k, q):
        return q / self.detail[k]["baseRate"]

    def inputs(self, goal, plan):
        """Compute rows before settlement. Stock and promises use separate columns."""
        if self.home != f"settlement:{plan['Camp']}":
            raise ValueError("mixed camp")
        amounts = {x["Good"]: x["Quantity"] for x in plan["Work"]}
        pos = list(amounts).index(goal)
        if len(amounts) != len(plan["Work"]):
            raise ValueError("duplicate job")
        demand = amounts[goal]
        years = self.v.scheduled_days / self.v.days_per_year
        people = {x["Role"]: x["Population"] for x in plan["Intent"]["Assignments"]}
        result = []
        planned = []
        # A fixed order check, analogous to the earlier single-material rule.
        # No hidden conversion rates or resolved worker counts.
        stock_only = []
        projected = []

        def add(kind, alternative, qty, stock, request, yield_goods):
            if qty <= 0:
                raise ValueError("nonpositive requirement")
            uses = [0 if k == goal else request(k, q) for k, q in amounts.items()]
            supply = [q if k in yield_goods else 0 for k, q in amounts.items()]
            consumed = sum(uses[:pos])
            made = sum(supply[:pos])
            if kind == 0 and not alternative:
                if sum(uses) > 0:
                    stock_only.append(max(0, 1 - max(0, consumed - stock) / qty))
                projected.append(min(1, max(0, (stock + made - consumed) / qty)))
                if sum(supply) > 0:
                    planned.append(min(1, max(0, (stock + made - consumed) / qty)))
            # No good identity, index, rank, order length or true delivery.
            # The last four coordinates are the only order-sensitive values.
            result.append(
                [
                    float(kind == 0),
                    float(kind == 1),
                    float(kind == 2),
                    float(alternative > 0),
                    math.log1p(qty),
                    math.log1p(stock),
                    math.log1p(sum(uses)),
                    math.log1p(sum(supply)),
                    min(stock / qty, 4),
                    min(sum(uses) / qty, 4),
                    min(sum(supply) / qty, 4),
                    math.log1p(consumed),
                    math.log1p(made),
                    min(consumed / qty, 4),
                    min(made / qty, 4),
                ]
            )

        for key, (coefficient, group) in sorted(self.need[goal].items()):
            balance = d.measures(self.v.entities[key])["balance"]
            add(
                0,
                group,
                demand * coefficient,
                balance,
                lambda k, q, key=key: q * self.need[k].get(key, (0, 0))[0],
                self.out[key],
            )
        for role in sorted(self.eligible[goal]):
            add(
                1,
                0,
                self.labor(goal, demand),
                years * people.get(role, 0),
                lambda k, q, role=role: self.labor(k, q) if role in self.eligible[k] else 0,
                (),
            )
        if self.detail[goal]["equipment"]:
            account = self.home + "/account/HandTools"
            # Exposure in gross worker years. Hand tools are in their own units.
            add(
                2,
                0,
                self.labor(goal, demand),
                d.measures(self.v.entities[account])["balance"],
                lambda k, q: self.labor(k, q) * self.detail[k]["equipment"],
                self.out[account],
            )
        if not result or any(len(q) != DIM for q in result):
            raise ValueError("invalid resource features")
        return result, [
            min(stock_only, default=1),
            min(projected, default=1),
            min(planned, default=1),
        ]


def check(raw):
    """Prove that all three programs differ only by moving the declared goal."""
    seen = set()
    triples = []
    for key, slots in sorted(raw["slots"].items()):
        if slots.keys() != set(c.PRIORITY):
            raise ValueError("incomplete priority triplet")
        opponents, factor = key.split("/")
        rivals = opponents.split("+")
        ids = [slots[k] for k in c.PRIORITY]
        if len(set(ids)) != 3:
            raise ValueError("collapsed triplet")
        triples.append((opponents, float(factor), ids))
        seen.update(ids)
        reference = None
        for j, i in enumerate(ids):
            order = raw["requests"][i]
            plan = next(x for x in order["plans"] if x["Camp"] == raw["camp"])
            work = plan["Work"]
            goal = next(x for x in work if x["Good"] == raw["focus"])
            offset = (len(work) - 1, len(work) - 1 - len(rivals), 0)[j]
            rest = [x for x in work if x is not goal]
            if (
                work[offset] != goal
                or [x["Good"] for x in rest[-len(rivals) :]] != rivals
                or any(x["Good"] not in c.SUPPORT for x in rest[: -len(rivals)])
            ):
                raise ValueError("wrong priority")
            amended = dict(plan, Work=[*rest, goal])
            base = dict(order, plans=[amended if x is plan else x for x in order["plans"]])
            if reference is not None and base != reference:
                raise ValueError("other controls changed")
            reference = base
    if seen != set(range(len(raw["requests"]))):
        raise ValueError("unpaired alternative")
    return triples


def bind(ref, raw, shape):
    if p.signature(ref["view"]) != raw["view_hash"] or raw["native"] != ref["native"]:
        raise ValueError("changed world")
    triples = check(raw)
    t = p.bind(ref, raw, shape)
    formula = Recipe(t.row.view, raw["camp"])
    features = []
    rivals = []
    for q, outcomes in zip(raw["requests"], raw["funding"], strict=True):
        plan = next(x for x in q["plans"] if x["Camp"] == raw["camp"])
        features.append(formula.inputs(t.focus, plan))
        portions = []
        for x in outcomes:
            if x["Camp"] == raw["camp"] and x["Good"] not in (*c.SUPPORT, t.focus):
                portions.append(min(1, max(0, (x["Output"] - x["ExportOutput"]) / x["Requested"])))
        if not 1 <= len(portions) <= 2:
            raise ValueError("missing competing work")
        rivals.append(sum(portions) / len(portions))
    t.row.y = torch.cat([t.row.y, torch.tensor(rivals)[:, None]], 1)
    return Question(
        **vars(t.row), shape=shape, owner=t.owner, goal=t.focus, triplets=triples, features=features
    )


def panel(path, pairs):
    rows = []
    for seed, shape in pairs:
        refs = {(q["t"], q["owner"]): q for q in ld.read(path, seed, shape)}
        with gzip.open(path / f"dependency-{seed}-{shape}.gz", "rt") as f:
            for raw in map(json.loads, f):
                rows.append(bind(refs.pop((raw["t"], raw["owner"])), raw, shape))
    return rows


def batches(rows, registry, columns, actions, size=8):
    standard = ld.batches(rows, registry, columns, actions, size)
    groups = []
    for i, (b, y) in enumerate(standard):
        link, job, triples = [], [], []
        n = 0
        for q in rows[i * size : (i + 1) * size]:
            for _, _, ids in q.triplets:
                triples.append([n + j for j in ids])
            for terms, _ in q.features:
                link.extend(terms)
                job.extend([n] * len(terms))
                n += 1
        if sorted(z for triangle in triples for z in triangle) != list(range(len(y))):
            raise ValueError("overlapping comparisons")
        group = Programs(
            **vars(b),
            triplets=torch.tensor(triples),
            features=torch.tensor(link),
            row_id=torch.tensor(job),
        )
        groups.append((group, y))
    return groups


def center(z, triples):
    current = z[triples]
    return current - current.mean(1, keepdim=True)


def setup(rows):
    fit, spec, order = net.specification(rows, FIELDS, GROUPS, batcher=batches)
    z = torch.cat([center(y, b.triplets).flatten(0, 1) for b, y in fit])
    spec["norms"]["margins_sd"] = z.std(0).clamp_min(0.005)
    return fit, spec, order


class Network(net.Network):
    def __init__(self, arm, variant, spec):
        super().__init__(arm, "joint", spec)
        if (arm, variant) not in VARIANTS:
            raise ValueError("unknown readout")
        self.relation = variant
        if variant != "pooled":
            self.resource = nn.Sequential(nn.Linear(DIM, 48), nn.GELU(), nn.Linear(48, 64))

    def encode(self, b, observation=None):
        state, plan = super().encode(b, observation)
        if self.relation == "pooled":
            return state, plan
        x = b.features
        if self.relation == "unordered":
            x = x.clone()
            x[:, -ORDERED:] = 0
        n = torch.bincount(b.row_id, minlength=len(plan))
        links = total(self.resource(x), b.row_id, len(plan)) / n[:, None].sqrt()
        return state, plan + links

    def objective(self, b, y):
        a, m = self(b)
        w = net.base.loss_weight(b.owner, b.graph.size)
        errors = a - (y - self.absolute_mean) / self.absolute_sd
        margin = m - y / self.margins_sd

        def difference(z):
            return (center(z, b.triplets).square().mean(-1) * w[b.triplets]).sum()

        point = (errors.square().mean(-1) * w).sum()
        return point + difference(errors), difference(margin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=d.TRAINING, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = panel(args.path, ld.FIT)
    print(len(train), Counter(z.goal for z in train), flush=True)
    net.train(args.path, args.seed, setup(train), "deps", VARIANTS, network=Network)
