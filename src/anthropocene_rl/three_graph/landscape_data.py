"""Rebind a concrete joint program to public semantic actions, including mobile parties."""

from __future__ import annotations

import gzip
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import torch

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Observation, Relation

from . import opportunity_data as d
from .decode import POLICIES
from .landscape_collect import AGES, SHAPES

FIELDS = (
    "food",
    "non_slaughter",
    "people",
    "balance",
    "welfare",
    "shortfall",
    "deaths",
    "harvest",
    "land",
    "products",
    "fish",
    "hunt",
    "slaughter",
    "gather",
    "innovation",
    "industry",
    "sites",
    "imports",
    "exports",
    "trades",
    "expedition",
    "daughters",
    "migration",
    "first_food",
    "first_people",
    "first_non_slaughter",
)
FIT = [(s, m) for s in d.TRAINING for m in SHAPES[:2]]
HELD = [(83, m) for m in SHAPES]


def read(path, seed, shape):
    with gzip.open(path / f"{seed}-{shape}.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    counts = Counter(r["t"] for r in rows)
    if set(counts) != set(AGES) or len(set((r["t"], r["owner"]) for r in rows)) != len(rows):
        raise ValueError("incomplete generated panel")
    return rows


def target(y, v):
    rate = next(d.measures(e)["consumption"] for e in v.entities.values() if e.kind == K.SOCIETY)
    n = y["initial"]
    exposure = n * rate * y["years"] * v.days_per_year / v.scheduled_days
    if exposure <= 0:
        raise ValueError("nonpositive demand")
    req = max(1e-8, y["required"])
    return [
        y["food"] / exposure,
        (y["harvest"] - y["slaughter"]) / exposure,
        y["people"] / n,
        y["closingFood"] / exposure,
        y["welfare"] / req,
        y["starvation"] / req,
        y["deaths"] / n,
        *(
            y[k] / exposure
            for k in ("harvest", "land", "products", "fish", "hunt", "slaughter", "gather")
        ),
        y["mastery"],
        y["industry"] / exposure,
        y["sites"] / exposure,
        y["imports"] / exposure,
        y["exports"] / exposure,
        y["deliveries"],
        y["enterprise"] / exposure,
        y["daughters"],
        y["migrants"] / n,
        y["firstFood"] / (n * rate),
        y["firstPeople"] / n,
        (y["firstHarvest"] - y["firstSlaughter"]) / (n * rate),
    ]


def label(v, c):
    if c.family == "activity":
        return c.family + "/" + v.entities[c.target].concept
    if v.entities[c.subject].kind == K.PARTY:
        return "party/" + c.family
    return d.slot(v, c)


class Catalog:
    def __init__(self, v):
        self.v = v
        self.sites = {e.source: e.target for e in v.edges if e.kind == Relation.AT}
        self.known = defaultdict(list)
        for i, c in enumerate(v.candidates):
            self.known[c.subject, c.family].append(i)
        self.population = sum(
            d.measures(e)["linked"]
            for e in v.entities.values()
            if e.kind == K.SETTLEMENT and e.provenance == "owned"
        )

    def program(self, request, counts):
        v = self.v
        yearly = v.scheduled_days / v.days_per_year
        flat = defaultdict(float)
        links = []

        def bind(who, family, x=(), *, concept=None, site=None, route=None, key=None, ordinal=None):
            def matches(c):
                return (
                    (concept is None or concept == v.entities[c.target].concept)
                    and (site is None or f"tile:{site}" == self.sites.get(c.target, c.target))
                    and (route is None or tuple(f"tile:{t}" for t in route) == c.route)
                    and (key is None or key == c.target)
                    and (ordinal is None or c.fields[0].value == ordinal)
                )

            available = [j for j in self.known[who, family] if matches(v.candidates[j])]
            if not available:
                raise ValueError(f"requested {who} {family} outside public support")
            # An expedition names a tile and material, not a choice between
            # duplicate sources there. Pool the eligible public alternatives.
            if len(available) > 1 and family != "expedition":
                raise ValueError(f"ambiguous public action {family}")
            c = v.candidates[available[0]]
            name = label(v, c)
            counts["used/" + name] += 1
            flat[name] += 1
            for i, z in enumerate(x):
                flat[f"{name}/{i}"] += z
            if len(x) > 10:
                raise ValueError("action schema overflow")
            for j in available:
                links.append((j, [*x, *([0.0] * (10 - len(x))), 1 / len(available)]))
            target = v.entities[c.target]
            if target.kind in (K.TILE, K.HERD, K.GROUND, K.SOURCE, K.EXPEDITION):
                for field in target.fields:
                    if field.name in (
                        "food",
                        "productivity",
                        "biomass",
                        "distance",
                        "estimate",
                        "count",
                        "operated",
                        "observed",
                    ):
                        flat[name + "/" + field.name] += math.log1p(max(0.0, field.value))
            if c.route:
                flat[name + "/route"] += len(c.route)

        for order in request["orders"]:
            k = order["Kind"]
            owner = order["Entity"]
            who = f"party:{owner}" if f"party:{owner}" in v.entities else f"settlement:{owner}"
            if k in POLICIES:
                bind(who, k, (order["Target"] / 2,), ordinal=order["Target"])
                continue
            target = None
            if k == "Move":
                target = "tile:" + str(order["Destination"])
            elif k in ("Hunt", "Fish", "Reintegrate"):
                target = (
                    {"Hunt": "herd", "Fish": "tile", "Reintegrate": "settlement"}[k]
                    + ":"
                    + str(order["Target"])
                )
            route = [order["Destination"]] if k != "Move" and "Destination" in order else []
            mode = request["hunts"].get(str(owner), request["hunts"].get(owner))
            if mode:
                counts["hunt/" + mode] += 1
            pop = d.measures(v.entities[who])["population"]
            bind(
                who,
                k,
                (
                    order.get("Population", 0) / self.population,
                    pop / self.population,
                    float(mode == "Opportunistic"),
                ),
                route=route,
                key=target,
            )

        for plan in request["plans"]:
            home = f"settlement:{plan['Camp']}"
            n = d.measures(v.entities[home])["population"]
            intent = plan["Intent"]
            labor = intent["Labor"]
            subs = intent.get("Subsistence", {})
            bind(
                home,
                "Economy",
                (
                    plan["Idle"] / n,
                    intent.get("ManagedBreedingIntensity", 0),
                    int(intent.get("HerdTargetSet", False)),
                    math.log1p(intent.get("HerdTarget", 0)),
                    subs.get("FishHomePercent", 0) / 100,
                    subs.get("PastureHomePercent", 0) / 100,
                    int(subs.get("OveruseFish", False)),
                    int(subs.get("OverusePasture", False)),
                    n / self.population,
                    labor.get("MaterialGatherers", 0) / n,
                ),
            )
            jobs = {x["Role"]: x["Population"] for x in intent["Assignments"]}
            if sum(jobs.values()) != n:
                raise ValueError("partial allocation")
            for role, m in jobs.items():
                bind(home, "assign", (m / n, math.log1p(m)), concept=role)
                if role == "Farmer":
                    amount = labor.get("ExpansionFarmers", 0)
                    bind(home, "activity", ((m - amount) / n,), concept="cultivate")
                    if amount:
                        bind(home, "activity", (amount / n,), concept="expand")
                elif role in ("Gatherer", "Fisher", "Herder", "Steward"):
                    activity = {
                        "Gatherer": "gather",
                        "Fisher": "fish",
                        "Herder": "herd",
                        "Steward": "administer",
                    }[role]
                    bind(home, "activity", (m / n,), concept=activity)
            for row in labor.get("TradeValues", ()):
                bind(
                    home,
                    "value",
                    (math.log1p(row["V"]), math.log1p(row["N"]), math.log1p(row["Floor"])),
                    concept=row["Good"],
                )
            for rank, work in enumerate(plan["Work"]):
                good = work["Good"]
                x = (math.log1p(work["Quantity"]), 1 / (1 + rank))
                if good == "CanalConstruction":
                    bind(home, good, x, route=[work["Source"], *work["Route"]], site=work["Target"])
                elif good == "WeirConstruction":
                    bind(home, good, x, site=work["Target"])
                else:
                    bind(home, "craft", x, concept=good)
            for row in plan["Grounds"]:
                bind(
                    home,
                    "fish",
                    (row["Effort"], row["HarvestFraction"], row["ToolRank"] / 2),
                    site=row["Tile"],
                )
            for rank, row in enumerate(plan["Extraction"]):
                bind(
                    home,
                    "extract",
                    (
                        row["WorkerYears"] / (n * yearly),
                        int(row["Role"] == "Gatherer"),
                        1 / (1 + rank),
                    ),
                    key=f"{home}/source/{row['Tile']}/{row['Source']}",
                    concept=row["Material"],
                )
            livestock = intent.get("Livestock")
            if livestock:
                bind(
                    home,
                    "livestock",
                    (
                        int(livestock["Buy"]),
                        int(livestock["Sell"]),
                        int(livestock["UseTraction"]),
                        math.log1p(livestock["TargetAnimals"]),
                        livestock["MaximumSalePercent"] / 100,
                        math.log1p(livestock["MinimumFoodPerAnimal"]),
                        math.log1p(livestock["MaximumFoodPerAnimal"]),
                    ),
                    concept=livestock["Species"],
                )
            a = intent.get("Pasture", {})
            if a.get("Mode") == "Destination":
                bind(
                    home,
                    "pasture",
                    (
                        a["AwayPercent"] / 100,
                        int(a["AcceptPaidAccess"]),
                        a.get("MaximumFoodPerForage", 0),
                    ),
                    site=a["Destination"],
                )
            e = intent.get("Expedition", {})
            if e.get("Mode") == "Target":
                bind(
                    home,
                    "expedition",
                    (e["MaxCrewPercent"] / 100, int(e["AllowScouting"])),
                    site=e["TargetTile"],
                    concept=e["TargetMaterial"],
                )
        return flat, sorted(links)


@dataclass
class Decision:
    view: Observation
    public: dict
    common: list
    groups: list
    flat: list
    links: list
    y: torch.Tensor
    native: torch.Tensor
    counts: Counter
    t: int


def public_view(v, *, allow_dormant=False):
    public, _, groups, _ = d.state(v, "", [], allow_dormant=allow_dormant)
    counts = Counter("offered/" + label(v, c) for c in v.candidates)
    for c in v.candidates:
        public["access/" + c.family] = public.get("access/" + c.family, 0) + 1
    for e in v.entities.values():
        if e.kind == K.TECHNOLOGY and d.measures(e)["mastered"]:
            counts["mastered/" + e.concept] += 1
    for key, z in public.items():
        if key.startswith("access/"):
            public[key] = math.log1p(z)
    common = [
        math.log1p(v.start_days / v.days_per_year),
        math.log1p(v.scheduled_days / v.days_per_year),
    ]
    return public, common, groups, counts


def decode(row):
    v = Observation.decode(row["view"])
    public, common, groups, counts = public_view(v)
    catalog = Catalog(v)
    flat, links = zip(*(catalog.program(r, counts) for r in row["requests"]), strict=True)
    labels = torch.tensor([target(y, v) for y in row["labels"]])
    native = torch.tensor(target(row["native"], v))
    if not len(flat) == len(labels) or labels.size(1) != len(FIELDS):
        raise ValueError("label mismatch")
    for y in row["labels"]:
        if y["initial"] != catalog.population:
            raise ValueError("population mismatch")
        for k in (
            "land",
            "fish",
            "hunt",
            "gather",
            "products",
            "slaughter",
            "imports",
            "exports",
            "deliveries",
            "sites",
            "enterprise",
            "migrants",
            "daughters",
            "mastery",
        ):
            counts["realized/" + k] += int(y[k] > 1e-7)
        counts["work/ordered"] += int(y["requests"])
        counts["work/delivered"] += int(y["delivered"])
    return Decision(
        v,
        public,
        common,
        groups,
        flat,
        links,
        labels,
        native,
        counts,
        row["t"],
    )


def batches(rows, registry, columns, actions, size=8):
    result = []
    for i in range(0, len(rows), size):
        subset = rows[i : i + size]
        examples = [
            d.Example(
                r.view,
                r.public,
                r.common,
                r.groups,
                [[a.get(k, 0.0) for k in actions] for a in r.flat],
                r.links,
                None,
                None,
                None,
                Counter(),
            )
            for r in subset
        ]
        result.append(
            (d.compile_batch(examples, registry, columns), torch.cat([r.y for r in subset]))
        )
    return result
