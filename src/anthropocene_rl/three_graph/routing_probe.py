"""Matched economic, degree-preserving and fully connected role readouts."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from . import opportunity_data as d
from . import transfer_data as t
from . import transfer_probe as tr

VARIANTS = ("economic", "shuffled", "dense")
ASSIGN = {
    "Farmer": ("expand", "traction"),
    "Herder": (
        "breed",
        "cull",
        "away",
        "pasture_food",
        "pasture_productivity",
        "pasture_biomass",
        "pasture_distance",
        "target",
        "buy",
        "sell",
    ),
    "Fisher": ("harvest", "fish:1", "Economy:5", "Economy:7"),
    "Gatherer": ("idle",),
}
AREAS = {
    "Farmer": (
        "fields/",
        "irrigation/",
        "technology/Plough/",
        "technology/Irrigation/",
        "stock/FarmTools",
        "animal/cattle",
    ),
    "Herder": ("herd/", "animal/", "pasture/", "technology/Dairying/", "stock/HerdingTools"),
    "Fisher": (
        "grounds/",
        "water/",
        "route/",
        "facility/Weir",
        "technology/FishWeirs/",
        "technology/Netmaking/",
        "stock/FishingTools",
    ),
    "Gatherer": ("pasture/", "water/", "fields/"),
}


def membership(key):
    if key in ("village/population", "village/deficit", "calendar/years"):
        return (True,) * len(d.FOOD_JOBS)
    field = key.removeprefix("range/")
    return tuple(field.startswith(AREAS[k]) for k in d.FOOD_JOBS)


def adjacency(columns, variant):
    selected = [k for k in (*columns, "calendar/years") if any(membership(k))]
    mask = torch.tensor([membership(k) for k in selected]).T.contiguous()
    if variant == "dense":
        return selected, torch.ones_like(mask)
    if variant == "economic":
        return selected, mask
    if variant != "shuffled":
        raise ValueError("unknown routing")
    # For each incidence degree, exchange the assigned sets of roles.
    # Sorting by semantic names makes the same graph independent of column order.
    alternate = mask.clone()
    rng = torch.Generator().manual_seed(73)
    for degree in range(1, len(d.FOOD_JOBS)):
        ids = sorted(torch.where(mask.sum(0) == degree)[0].tolist(), key=lambda i: selected[i])
        if ids:
            permutation = torch.randperm(len(ids), generator=rng)
            alternate[:, ids] = mask[:, [ids[j] for j in permutation.tolist()]]
    if not all(torch.equal(mask.sum(j), alternate.sum(j)) for j in (0, 1)):
        raise ValueError("degree changed")
    return selected, alternate


def table(columns):
    names, normal = adjacency(columns, "economic")
    _, other = adjacency(columns, "shuffled")
    return dict(
        variables=names,
        links={
            k: [name for name, used in zip(names, row, strict=True) if used]
            for k, row in zip(d.FOOD_JOBS, normal, strict=True)
        },
        control={
            k: [name for name, used in zip(names, row, strict=True) if used]
            for k, row in zip(d.FOOD_JOBS, other, strict=True)
        },
        active=int(normal.sum()),
        retained=int((normal & other).sum()),
        dense=normal.numel(),
    )


class Binder(nn.Module):
    def __init__(self, spec, variant):
        super().__init__()
        names, links = adjacency(spec["columns"], variant)
        self.columns = spec["columns"]
        self.register_buffer("links", links)
        self.register_buffer("index", torch.tensor([self.columns.index(q) for q in names[:-1]]))
        self.register_buffer("mean", spec["route_mean"])
        self.register_buffer("scale", spec["route_sd"])
        self.register_buffer("request_mean", spec["request_mean"])
        self.register_buffer("request_scale", spec["request_sd"])
        self.read = nn.ModuleList()
        self.write = nn.ModuleList()
        self.indices = []
        self.output = nn.Linear(32 * len(d.FOOD_JOBS), len(t.FIELDS))
        for role in d.FOOD_JOBS:
            indices = [d.ACTION_NAMES.index(k) for k in (f"assign/{role}:1", *ASSIGN[role])]
            self.indices.append(indices)
            self.read.append(nn.Sequential(nn.Linear(len(names), 32), nn.GELU()))
            self.write.append(nn.Sequential(nn.Linear(len(indices), 32), nn.GELU()))

    def inputs(self, b):
        v = (
            torch.cat([b.state, b.common[:, len(d.GOODS) + 1 : len(d.GOODS) + 2]], 1) - self.mean
        ) / self.scale
        v = torch.cat([v[:, self.index], v[:, -1:]], 1).clamp(-8, 8)
        u = ((b.x - self.request_mean) / self.request_scale).clamp(-8, 8)
        return v, u

    def forward(self, b):
        v, u = self.inputs(b)
        response = []
        for row, i, f, g in zip(self.links, self.indices, self.read, self.write, strict=True):
            response.append(f(v * row)[b.owner] * g(u[:, i]))
        return self.output(torch.cat(response, 1))


class Network(tr.Forecast):
    def __init__(self, arm, variant, spec):
        super().__init__(arm, "paired", spec)
        self.measured = Binder(spec, variant)

    def forward(self, b, x):
        h, a = self.encode(b)
        z = torch.cat([h[b.owner], a], 1)
        m = torch.cat([head(z) for head in self.cost], 1)
        return self.shared(z), m + self.measured(b)


def prepared(cubes, aided):
    batches, spec, order = t.setup(cubes, aided)
    states = torch.cat(
        [
            torch.cat([b.state, b.common[:, len(d.GOODS) + 1 : len(d.GOODS) + 2]], 1)
            for b, _, _ in batches
        ]
    )
    acts = torch.cat([b.x for b, _, _ in batches])
    for tag, data in (("route", states), ("request", acts)):
        spec[tag + "_mean"] = data.mean(0)
        spec[tag + "_sd"] = data.std(0).clamp_min(0.01)
    return batches, spec, order


def load(path, aided, arm, variant, seed):
    tag = tr.name(aided, arm, variant, seed)
    payload = torch.load(path / f"{tag}.pt", weights_only=True)
    if payload["tag"] != tag or payload["spec"]["aided"] != aided:
        raise ValueError("different treatment")
    model = Network(arm, variant, payload["spec"])
    links = model.measured.links.clone()
    model.load_state_dict(payload["weights"])
    if not torch.equal(links, model.measured.links):
        raise ValueError("different routing")
    return model.eval(), payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=tr.p.SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cubes = t.read(args.path, tr.p.SEEDS)
    print("loaded", len(cubes), flush=True)
    for aided in (False, True):
        tr.fit(args.path, args.seed, prepared(cubes, aided), variants=VARIANTS, network=Network)
