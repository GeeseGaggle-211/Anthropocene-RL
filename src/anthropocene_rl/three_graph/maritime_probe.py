"""Trade-enabled coastal skills and competing household producers on simulator #69."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import Candidate, Edge, Entity, Field
from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Relation as R

from . import coastal_probe as cp
from . import landscape_data as ld
from . import landscape_probe as net
from . import opportunity_data as d

ROLES = (*d.FOOD_JOBS, "Weaver", "Potter")
SKILLS = (*cp.SKILLS, "Dairying")
MARKETS = ("Food", "Pots")
FIELDS = (
    "complete",
    "food",
    "available",
    "consumed",
    "deficit",
    "land",
    "passive",
    "fishing",
    "offshore",
    "products",
    "dairy",
    "slaughter",
    "stock",
    "herd",
    "population",
    "pots",
    "timber",
    "received_food",
    "received_pots",
    "paid",
    *SKILLS,
)
GROUPS = (5, 7, 5, 3, 4)
N = 32
PICKS = 10
BIDS = 3


def observation(view, market):
    if market not in MARKETS:
        raise ValueError("unknown market")
    x = cp.observation({**view, "skills": view["skills"][:3]})
    entities = dict(x.entities)
    edges = list(x.edges)

    def add(k, kind, concept, *fields, relation=R.OWNS, source="owned"):
        if k in entities:
            raise ValueError("duplicate public group")
        entities[k] = Entity(kind, concept, source, tuple(Field(*f) for f in fields))
        edges.append(Edge(relation, "home", k, ()))

    add(
        "Dairying",
        K.TECHNOLOGY,
        "Dairying",
        ("mastered", "flag", int(view["skills"][3])),
        relation=R.KNOWS,
    )
    add(
        "herd",
        K.HERD,
        view["Species"],
        ("count", "animals", view["count"]),
        ("nutrition", "ratio", view["Nutrition"]),
    )
    add("FarmTools", K.ACCOUNT, "FarmTools", ("balance", "items", view["farmTools"]))
    add("HerdingTools", K.ACCOUNT, "HerdingTools", ("balance", "items", view["HerdingTools"]))
    for role in ("Farmer", "Herder", "Potter"):
        add(role, K.PROFESSION, role, relation=R.ELIGIBLE)
    for item in ("Wood", market):
        add("price" + item, K.COMMODITY, item, source="rule", relation=R.KNOWS)
    add(
        "supplier",
        K.CONTACT,
        "trade",
        ("distance", "tiles", view["distance"]),
        relation=R.CONNECTED,
        source="remembered",
    )
    # Link the posted bid to the requested good, without a promise of supply.
    for src, dst, kind in [
        ("Farmer", "land", R.DRAWS),
        ("Farmer", "FarmTools", R.USES),
        ("Herder", "herd", R.OPERATES),
        ("Herder", "HerdingTools", R.USES),
        ("Dairying", "herd", R.TARGETS),
        ("Potter", "Pots", R.YIELDS),
        ("Weaver", "FishingTools", R.YIELDS),
        ("supplier", "priceWood", R.CONNECTED),
        ("supplier", "price" + market, R.CONNECTED),
    ]:
        edges.append(Edge(kind, src, dst, ()))
    land = entities["land"]
    entities["land"] = land._replace(
        fields=(*land.fields, Field("biomass", "band", view["biomass"]))
    )
    roles = [Candidate("home", "assign", role, (), ()) for role in ROLES]
    prices = [Candidate("home", "value", "price" + item, (), ()) for item in ("Wood", market)]
    return replace(x, entities=entities, edges=tuple(edges), candidates=tuple(roles + prices))


def bind(v, n, market, request):
    crew = request["Crew"]
    price = request["Bid"]
    floor = request["Reserve"]
    if sum(crew) != n or min(crew) < 0 or any(type(u) is not int for u in crew):
        raise ValueError("unbalanced labor")
    if not (0 <= floor <= 75 and 0 <= price <= 5) or (not price and floor):
        raise ValueError("bad market terms")
    flat = {}
    links = []

    def add(index, name, values):
        for j, value in enumerate(values):
            flat[f"{name}/{j}"] = value
        links.append((index, [*values, *([0.0] * (10 - len(values))), 1.0]))

    for j, (role, count) in enumerate(zip(ROLES, crew, strict=True)):
        if v.candidates[j].target != role:
            raise ValueError("wrong staffing target")
        add(j, "assign/" + role, (count / n, math.log1p(count)))
    add(len(crew), "value/Wood", (float(price > 0), floor / 75))
    add(len(crew) + 1, "value/" + market, (price / 5,))
    return flat, links


def labels(periods, n, market, skills):
    if len(periods) != 3:
        raise ValueError("missing marine interval")
    old = list(skills)
    for i, z in enumerate(periods):
        if (z["received"] > 0) != (z["wood"] > 0) or (i != 1 and z["received"] != 0):
            raise ValueError("trade handoff changed")
        if z["offshore"] > 1e-6 and not old[0]:
            raise ValueError("offshore catch without opening Sailing")
        if any(new and was for new, was in zip(z["learned"], skills, strict=True)):
            raise ValueError("already known technology acquired")
        for j, flag in enumerate(z["learned"]):
            if old[j] and not (flag or skills[j]):
                raise ValueError("lost mastery")
            old[j] |= flag
        total = sum(
            z[name]
            for name in (
                "TerrestrialFood",
                "LakeFood",
                "MarineFood",
                "FishFood",
                "AnimalFood",
                "SlaughterFood",
                "HuntFood",
                "ForageFood",
            )
        )
        if not math.isclose(total, z["FoodProduced"], rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("missing food provenance")
        if z["FoodReceived"] > total + 1e-5 or z["offshore"] > z["FishFood"] + 1e-5:
            raise ValueError("invalid retained catch")

    def per(k):
        return sum(q[k] for q in periods) / n

    final = periods[-1]
    received = periods[1]["received"]
    food = received if market == "Food" else 0.0
    return [
        per("FoodProduced") - per("SlaughterFood"),
        per("FoodReceived"),
        per("FoodReceived") + food / n,
        per("FoodConsumed"),
        sum(max(0.0, q["FoodRequired"] - q["FoodConsumed"]) for q in periods) / n,
        per("TerrestrialFood"),
        per("MarineFood") + per("LakeFood"),
        per("FishFood"),
        per("offshore"),
        per("AnimalFood"),
        per("dairy"),
        per("SlaughterFood"),
        *(final[k] / n for k in ("stock", "animals", "people", "pots", "remaining")),
        food,
        received - food,
        periods[1]["wood"],
        *map(float, final["learned"]),
    ]


def decode(row):
    x = row["view"]
    n = x["Population"]
    market = row["market"]
    v = observation(x, market)
    public, _, groups, _ = d.state(v, market, [])
    public["market/" + market] = 1.0
    public["contact/distance"] = math.log1p(x["distance"])
    common = [0.0, math.log1p(x["years"])]
    flat, links = zip(*(bind(v, n, market, z) for z in row["actions"]), strict=True)
    mask = sum(int(flag) << i for i, flag in enumerate(x["skills"]))
    if mask != row["mask"] or len(flat) != PICKS * BIDS or len(row["outcomes"]) != len(flat):
        raise ValueError("incomplete technology or bid panel")
    for i in range(0, len(flat), BIDS):
        values = row["actions"][i : i + BIDS]
        if not (values[0]["Bid"] == 0 < values[1]["Bid"] < values[2]["Bid"]) or any(
            v["Crew"] != values[0]["Crew"] for v in values
        ):
            raise ValueError("unpaired bids")
        if row["outcomes"][i][1]["received"] != 0:
            raise ValueError("opt out did not hold")
        if any(q[0] != row["outcomes"][i][0] for q in row["outcomes"][i : i + BIDS]):
            raise ValueError("future offer altered opening production")

    def outcome(series):
        return labels(series, n, market, x["skills"])

    y = torch.tensor([outcome(a) for a in row["outcomes"]])
    native = torch.tensor(outcome(row["native"]))
    if not torch.isfinite(y).all() or not torch.isfinite(native).all():
        raise ValueError("nonfinite native outcome")
    return ld.Decision(v, public, common, groups, flat, links, y, native, Counter(), mask)


def records(path, seed):
    order = iter(
        (i, mask) for i in range(N) for mask in range(16) if seed == 83 or mask.bit_count() <= 2
    )
    first = None
    with gzip.open(path / f"{seed}.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            i, mask = row["i"], row["mask"]
            if next(order, None) != (i, mask) or row["market"] != MARKETS[i % 2]:
                raise ValueError("different coastal schedule")
            if mask == 0:
                first = row["actions"]
            if row["actions"] != first or (row["closed"] is not None) != (seed == 83 and i % 4 < 2):
                raise ValueError("unmatched menu or missing comparison")
            yield row
    if next(order, None) is not None:
        raise ValueError("missing coastal comparison")


def setup(path):
    rows = [decode(q) for seed in d.TRAINING for q in records(path, seed)]
    return net.specification(rows, FIELDS, GROUPS, size=16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=d.TRAINING, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = setup(args.path)
    print("training", len(fit[0]), "batches", flush=True)
    net.train(args.path, args.seed, fit, prefix="coastal-market", variants=cp.VARIANTS)
