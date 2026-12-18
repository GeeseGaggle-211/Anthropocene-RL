"""Augmented full-program menus with public service flow and one-turn outlook."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from . import landscape_data as ld
from . import landscape_probe as net
from . import opportunity_data as d
from . import service_collect as c

DEMOGRAPHY = (
    "births",
    "deaths",
    "arrivals",
    "exits",
    "split",
    "exposure",
    "crowding",
    "disease",
    "starvation",
    "additional",
)
FIRST = (
    *tuple("first_" + k for k in DEMOGRAPHY),
    "first_missing",
    "first_civic",
    "first_sanitation",
)
FIELDS = (*ld.FIELDS, *FIRST)
GROUPS = (*net.GROUPS, 5, 5, 3)
PROJECT = (
    "Food",
    "PlantFood",
    "AnimalFood",
    "AquaticFood",
    "Shelter",
    "Clothing",
    "HandTools",
    "Tools",
    "FarmTools",
    "FishingTools",
    "HerdingTools",
    "ToolService",
    "HousingMaterial",
    "CivicMaintenance",
    "SanitationMaintenance",
    "CivicConstruction",
    "SanitationConstruction",
)
FUNCTIONS = (
    "Farmer",
    "Steward",
    "Builder",
    "Fisher",
    "Herder",
    "Gatherer",
    "Weaver",
    "Toolmaker",
    "Craftsperson",
)
VIEWS = ("plain", "services", "outlook", "both")
VARIANTS = [(a, k) for k in VIEWS for a in net.base.ARMS]
SLOTS = ("empty", *(f"{x}-{k}" for x in (*c.STAFF, *c.MORE) for k in range(4)))


@dataclass
class Question(ld.Decision):
    services: list
    estimates: list
    guidance: list
    shape: str
    owner: int
    n: int
    original: int
    slots: dict


@dataclass
class Programs(d.Proposals):
    services: torch.Tensor
    estimates: torch.Tensor


def rates(y, outcome):
    n = y["initial"]
    p = outcome["production"]
    return [outcome[k] / n for k in DEMOGRAPHY] + [
        outcome["missing"] / max(y["firstRequired"], 1e-6),
        p.get("CivicMaintenance", 0) / n,
        p.get("SanitationMaintenance", 0) / n,
    ]


def guidance(plan, v, public):
    """Only the coarse, queryable bands. Do not access the simulation response."""
    if public["Camp"] != plan["Camp"]:
        raise ValueError("wrong camp")
    x = public["items"]
    n = d.measures(v.entities[f"settlement:{plan['Camp']}"])["population"]
    out = []
    for name in PROJECT:
        bounds = x[name]
        if len(bounds) != 8:
            raise ValueError("incomplete projection")
        for lo, hi in zip(bounds[::2], bounds[1::2], strict=True):
            if not 0 <= lo <= hi or not math.isfinite(hi):
                raise ValueError("invalid outlook band")
            out.append(math.log1p(0.5 * (lo + hi) / n))
    return out, 0.5 * sum(x["Food"][:2])


def service_terms(v, plan):
    """Bind explicit labor and orders to the same settlement's earlier service."""
    home = "settlement:" + str(plan["Camp"])
    local = d.measures(v.entities[home])
    civic = d.measures(v.entities[home + "/civic"]) if home + "/civic" in v.entities else {}
    n = local["population"]
    years = v.scheduled_days / v.days_per_year
    assigned = {a["Role"]: a["Population"] for a in plan["Intent"]["Assignments"]}
    ordered = {x["Good"]: x["Quantity"] for x in plan["Work"]}
    terms = [math.log1p(n), math.log1p(years)]
    for key in (
        "complexity",
        "stratification",
        "coverage",
        "sanitationCoverage",
        "sanitationWater",
    ):
        terms.extend([float(key in civic), civic.get(key, 0)])
    for key in (
        "nutrition",
        "clothing",
        "housing",
        "crowding",
        "disease",
        "exposure",
        "starvation",
    ):
        terms.extend([float(key in local), local.get(key, 0)])
    for role in FUNCTIONS:
        tag = home + "/role/" + role
        before = d.measures(v.entities[tag])["assigned"] if tag in v.entities else 0
        q = assigned.get(role, 0)
        terms.extend(
            [before / n, q / n, (q - before) / n, min(3, q / max(1, before)), float(q > 0)]
        )
    for system in ("Civic", "Sanitation"):
        tag = home + "/account/" + system
        stock = d.measures(v.entities[tag])["balance"] if tag in v.entities else 0.0
        amount = ordered.get(system + "Maintenance", 0)
        terms.extend(
            [
                stock / n,
                amount / n,
                min(3, amount / max(1, stock * years)),
                ordered.get(system + "Construction", 0) / n,
                float(amount > 0),
            ]
        )
    return terms


def pool(matrix, dim):
    if any(len(x) != dim for x in matrix):
        raise ValueError("public observation schema drift")
    if not matrix:
        return [0.0] * (dim + 1)
    return [len(matrix), *(sum(z) / len(matrix) for z in zip(*matrix, strict=True))]


def public_services(v, proposals):
    """One anonymous average per active camp. Counts accompany empty sets."""
    width = 2 + 2 * 12 + 5 * len(FUNCTIONS) + 5 * 2
    return [pool([service_terms(v, plan) for plan in q["plans"]], width) for q in proposals]


def features(v, proposals, projected):
    first = public_services(v, proposals)
    second = []
    totals = []
    for q, estimates in zip(proposals, projected, strict=True):
        bands = []
        food = 0
        for plan, rows in zip(q["plans"], estimates, strict=True):
            band, qty = guidance(plan, v, rows)
            bands.append(band)
            food += qty

        second.append(pool(bands, 4 * len(PROJECT)))
        totals.append(food)
    return first, second, totals


def bind(ref, raw, seed, shape, *, summarize=features):
    if (ref["t"], ref["owner"]) != (raw["t"], raw["owner"]):
        raise ValueError("foreign service record")
    qs, slots = c.prepare(ref, seed, shape)
    if raw["hash"] != c.signature(qs) or raw["choices"] != slots:
        raise ValueError("changed service proposals")
    c.verify(ref, raw, qs)
    row = ld.decode(dict(raw, requests=qs, view=ref["view"]))
    data = summarize(row.view, qs, raw["outlook"])
    z = torch.tensor([rates(y, a) for y, a in zip(raw["labels"], raw["observations"], strict=True)])
    row.y = torch.cat([row.y, z], 1)
    row.native = torch.cat([row.native, torch.tensor(rates(raw["native"], raw["benchmark"]))])
    return Question(
        **vars(row),
        services=data[0],
        estimates=data[1],
        guidance=data[2],
        shape=shape,
        owner=ref["owner"],
        n=raw["native"]["initial"],
        original=len(ref["requests"]),
        slots=slots,
    )


def panel(path, pairs, *, summarize=features):
    examples = []
    for seed, shape in pairs:
        with gzip.open(path / f"services-{seed}-{shape}.gz", "rt") as f:
            for ref, raw in zip(ld.read(path, seed, shape), map(json.loads, f), strict=True):
                examples.append(bind(ref, raw, seed, shape, summarize=summarize))
    return examples


def batches(rows, registry, columns, actions, size=8):
    result = []
    for i, (b, y) in enumerate(ld.batches(rows, registry, columns, actions, size)):
        group = rows[i * size : (i + 1) * size]
        inputs = torch.tensor([z for row in group for z in row.services])
        cues = torch.tensor([x for row in group for x in row.estimates])
        if len(inputs) != len(b.x) or len(cues) != len(inputs):
            raise ValueError("missing proposal")
        result.append((Programs(**vars(b), services=inputs, estimates=cues), y))
    return result


def setup(rows):
    fit, spec, order = net.specification(rows, FIELDS, GROUPS, batcher=batches)
    for k in ("services", "estimates"):
        data = torch.cat([getattr(b, k) for b, _ in fit])
        spec["norms"][k + "_mean"] = data.mean(0)
        spec["norms"][k + "_sd"] = data.std(0, correction=int(len(data) > 1)).clamp_min(0.01)
    return fit, spec, order


class Network(net.Network):
    def __init__(self, arm, variant, spec):
        super().__init__(arm, "joint", spec)
        if variant not in VIEWS:
            raise ValueError("unknown view")
        self.view = variant
        if variant != "plain":
            self.readout = nn.Sequential(
                nn.Linear(len(self.services_mean) + len(self.estimates_mean), 64),
                nn.GELU(),
                nn.Linear(64, 64),
            )

    def encode(self, b, observation=None):
        state, z = super().encode(b, observation)
        if self.view != "plain":
            s = (b.services - self.services_mean) / self.services_sd
            f = (b.estimates - self.estimates_mean) / self.estimates_sd
            if self.view == "services":
                f = torch.zeros_like(f)
            if self.view == "outlook":
                s = torch.zeros_like(s)
            z = z + self.readout(torch.cat([s, f], 1).clamp(-8, 8))
        return state, z


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=d.TRAINING, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = panel(args.path, ld.FIT)
    print(len(train), Counter(q.shape for q in train), flush=True)
    net.train(args.path, args.seed, setup(train), "services", VARIANTS, network=Network)
