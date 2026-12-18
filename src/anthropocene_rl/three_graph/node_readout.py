"""Bind proposed work to specific public node groups before village compression."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from anthropocene_rl.decision_interface import EntityKind as K

from . import opportunity_data as d
from . import routing_probe as routing
from . import transfer_data as t
from . import transfer_probe as tr
from .model import total

MASTERY = ("Plough", "Dairying", "Netmaking", "FishWeirs", "Irrigation")
EQUIPMENT = ("FarmTools", "HerdingTools", "FishingTools")
SITES = ("field", "pasture", "water")
POOLS = (MASTERY, EQUIPMENT, SITES)
SLOTS = (
    *MASTERY,
    *EQUIPMENT,
    *SITES,
    "village",
    "animals",
    "canal",
    "ground",
    "weir",
    "Wood",
    "PlantFood",
    "contact",
    "trade",
)
BY_ROLE = {
    "Farmer": ("field", "Plough", "FarmTools", "Irrigation", "canal", "animals"),
    "Herder": ("pasture", "Dairying", "HerdingTools", "animals"),
    "Fisher": ("water", "ground", "weir", "Netmaking", "FishWeirs", "FishingTools"),
    "Gatherer": ("field", "pasture", "water"),
    "exchange": ("Wood", "PlantFood", "contact", "trade"),
}
LOCATIONS = {"graph": ("early", "late"), "combined": ("early", "late"), "flat": ("table",)}
MERGE = ("separate", "pooled")


def node_slot(entity):
    """Use the public record type and semantics. Address, result and scene ID stay out."""
    k = entity.kind
    if k == K.SETTLEMENT and entity.provenance == "owned":
        return "village"
    if k == K.TILE and entity.provenance == "visible":
        f = d.measures(entity)
        if f.get("aquatic"):
            return "water"
        return "field" if f.get("cultivation", 0) > 0 else "pasture"
    if k == K.TECHNOLOGY and entity.concept in MASTERY:
        return entity.concept
    if k == K.ACCOUNT and entity.concept in (*EQUIPMENT, "Wood", "PlantFood"):
        return entity.concept
    if k == K.HERD and entity.provenance == "owned":
        return "animals"
    if k == K.SEGMENT:
        return "canal"
    if k == K.GROUND:
        return "ground"
    if k == K.FACILITY and entity.concept == "Weir" and entity.provenance == "owned":
        return "weir"
    if k == K.CONTACT:
        return "contact"
    if k == K.FLOW and entity.concept == "trade":
        return "trade"
    return None


@dataclass(frozen=True)
class Layout:
    nodes: torch.Tensor
    targets: torch.Tensor
    count: torch.Tensor
    flat: torch.Tensor

    def pool(self, vectors):
        n = self.count.numel()
        z = total(vectors[self.nodes], self.targets, n)
        return z.reshape(*self.count.shape, -1) / self.count.clamp_min(1).unsqueeze(-1)


def locate(b, vocabulary=None):
    graph = b.graph
    nodes, targets = [], []
    for i, (v, addr) in enumerate(zip(graph.views, graph.addresses, strict=True)):
        for key, e in v.entities.items():
            slot = node_slot(e)
            if slot:
                nodes.append(addr[key])
                targets.append(i * len(SLOTS) + SLOTS.index(slot))
    nodes, targets = torch.tensor(nodes), torch.tensor(targets)
    size = (graph.size, len(SLOTS))
    count = torch.bincount(targets, minlength=graph.size * len(SLOTS)).reshape(size).float()
    if not (graph.owner[nodes] == targets // len(SLOTS)).all():
        raise ValueError("crossed public observations")
    # The flat control has no learned node vectors or message passing.
    # Aggregate the same input measurements by field name and unit, ignoring
    # unknowns in the frozen dictionary. Include the same observed presence.
    n = len(graph.registry)
    source = graph.fields
    ids = torch.full_like(graph.kind, -1)
    ids[nodes] = targets
    group = ids[source.row]
    keep = (group >= 0) & (source.name > 0)
    names = source.name[keep]
    if vocabulary is None:
        vocabulary = torch.unique(names, sorted=True)
    reverse = torch.full((n,), -1, dtype=torch.long)
    reverse[vocabulary] = torch.arange(len(vocabulary))
    columns = reverse[names]
    valid = columns >= 0
    out = source.value.new_zeros((*size, len(vocabulary)))
    out.view(-1, len(vocabulary)).index_put_(
        (group[keep][valid], columns[valid]), source.value[keep][valid], accumulate=True
    )
    out = out / count.clamp_min(1).unsqueeze(-1)
    return Layout(nodes, targets, count, out), vocabulary


def attach(batches, spec):
    return [(b, y, locate(b, spec["local_fields"])[0]) for b, y, _ in batches]


def prepare(cubes, aided):
    batches, spec, order = t.setup(cubes, aided)
    spec["local_fields"] = torch.unique(
        torch.cat([locate(b)[1] for b, _, _ in batches]), sorted=True
    )
    batches = attach(batches, spec)
    for name, values in (
        ("local", torch.cat([q.flat for _, _, q in batches])),
        ("requests", torch.cat([b.x for b, _, _ in batches])),
        ("shared", torch.cat([b.common for b, _, _ in batches])),
    ):
        spec[name + "_avg"] = values.mean(0)
        spec[name + "_sd"] = values.std(0, correction=0).clamp_min(0.05)
    return batches, spec, order


def blend(pooled):
    matrix = torch.eye(len(SLOTS))
    if pooled:
        for names in POOLS:
            indices = [SLOTS.index(k) for k in names]
            for i in indices:
                matrix[i, indices] = 1 / len(indices)
    return matrix


class Reader(nn.Module):
    def __init__(self, spec, arm, pooled):
        super().__init__()
        self.register_buffer("blend", blend(pooled))
        for name in ("local", "requests", "shared"):
            for tag in ("avg", "sd"):
                k = f"{name}_{tag}"
                self.register_buffer(k, spec[k])
        self.with_table = arm != "graph"
        self.with_graph = arm != "flat"
        width = 1 + len(spec["local_fields"]) * int(self.with_table) + 32 * int(self.with_graph)
        self.groups, self.controls = [], []
        self.observe, self.propose = nn.ModuleList(), nn.ModuleList()
        for role, names in BY_ROLE.items():
            positions = [SLOTS.index(k) for k in ("village", *names)]
            choices = (
                ("bid", "reserve")
                if role == "exchange"
                else (f"assign/{role}:1", *routing.ASSIGN[role])
            )
            self.groups.append(positions)
            self.controls.append([d.ACTION_NAMES.index(k) for k in choices])
            context = spec["common"] if role == "exchange" else 1
            self.observe.append(
                nn.Sequential(nn.Linear(width * len(positions) + context, 32), nn.GELU())
            )
            self.propose.append(nn.Sequential(nn.Linear(len(choices), 32), nn.GELU()))
        self.output = nn.Linear(32 * len(BY_ROLE), len(t.FIELDS))

    def forward(self, b, loc, nodes):
        arrays = [loc.count.log1p().unsqueeze(2)]
        if self.with_graph:
            arrays.append(loc.pool(nodes))
        if self.with_table:
            arrays.append(((loc.flat - self.local_avg) / self.local_sd).clamp(-8, 8))
        slots = self.blend @ torch.cat(arrays, 2)
        controls = ((b.x - self.requests_avg) / self.requests_sd).clamp(-8, 8)
        common = ((b.common - self.shared_avg) / self.shared_sd).clamp(-8, 8)
        context = common[:, len(d.GOODS) + 1 : len(d.GOODS) + 2]
        outputs = []
        for role, groups, ids, read, act in zip(
            BY_ROLE, self.groups, self.controls, self.observe, self.propose, strict=True
        ):
            cue = common if role == "exchange" else context
            inputs = torch.cat([slots[:, groups].flatten(1), cue], 1)
            outputs.append(read(inputs)[b.owner] * act(controls[:, ids]))
        return self.output(torch.cat(outputs, 1))


class Network(tr.Forecast):
    def __init__(self, arm, variant, spec):
        super().__init__(arm, "paired", spec)
        self.where, how = variant.split("_")
        if self.where not in LOCATIONS[arm] or how not in MERGE:
            raise ValueError("invalid observation layer or pooling")
        self.measured = Reader(spec, arm, how == "pooled")

    def forward(self, b, x):
        context = None
        nodes = None
        if self.graph:
            g = b.graph
            context = self.graph.observe(g)
            if self.where == "early":
                nodes = self.graph.input_norm(
                    self.graph.kind(g.kind)
                    + self.graph.semantic(g.semantic).sum(1)
                    + self.graph.numeric(g.fields, len(g.kind))
                )
            else:
                nodes = context.nodes
        state, plan = self.encode(b, context=context)
        z = torch.cat([state[b.owner], plan], 1)
        cost = torch.cat([head(z) for head in self.cost], 1)
        return self.shared(z), cost + self.measured(b, x, nodes)


def variants(arm):
    return tuple(f"{name}_{how}" for name in LOCATIONS[arm] for how in MERGE)


def load(path, aided, arm, variant, seed):
    key = tr.name(aided, arm, variant, seed)
    raw = torch.load(path / f"{key}.pt", weights_only=True)
    if key != raw["tag"] or raw["spec"]["aided"] != aided:
        raise ValueError("different node study fit")
    model = Network(arm, variant, raw["spec"])
    model.load_state_dict(raw["weights"])
    return model.eval(), raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--view", choices=("public", "band"), required=True)
    parser.add_argument("--seed", type=int, choices=tr.p.SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = prepare(t.read(args.path, tr.p.SEEDS), args.view == "band")
    print("batches", len(fit[0]), "flat fields", len(fit[1]["local_fields"]), flush=True)
    for group in (("flat",), ("graph", "combined")):
        tr.fit(args.path, args.seed, fit, variants=variants(group[0]), network=Network, arms=group)
