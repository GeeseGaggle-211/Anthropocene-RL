"""Order-only interventions with prerequisite, rival and unrelated jobs."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import Observation, Relation, apportion, production_plan

from . import landscape_collect as lc
from . import landscape_data as ld
from . import opportunity_data as d
from . import supply_collect as supply
from .proposal_collect import signature

SUPPORT = ("HandTools", "HousingMaterial", "AnimalFabric")
EQUIPMENT = {"HerdingTools", "LightHousing", "FishingTools"}
PRIORITY = ("back", "front", "first")


def catalog(v, rng):
    homes = defaultdict(lambda: defaultdict(list))
    for c in v.candidates:
        if c.family in lc.WORK:
            good = v.entities[c.target].concept if c.family == "craft" else c.family
            homes[c.subject][good].append(c)
    eligible = [
        h
        for h, choices in sorted(homes.items())
        if "HandTools" in choices and len(choices.keys() - set(SUPPORT)) >= 2
    ]
    if not eligible:
        return None
    home = rng.choice(eligible)
    choices = {k: rng.choice(vs) for k, vs in sorted(homes[home].items())}
    return home, choices


def resources(v, home):
    recipes = defaultdict(dict)
    prefix = home + "/craft/"
    for e in v.edges:
        if (
            e.kind == Relation.CONSUMES
            and e.source.startswith(prefix)
            and "coefficient" in d.measures(e)
        ):
            recipes[e.source[len(prefix) :]][e.target.split("/")[-1]] = d.measures(e)["coefficient"]
    return recipes


def crew(v, home, rng):
    roles = {
        v.entities[c.target].concept
        for c in v.candidates
        if c.subject == home and c.family == "assign"
    }
    industry = {
        k: rng.uniform(0.5, 1.5) * q
        for k, q in (
            ("Builder", 3),
            ("Toolmaker", 2),
            ("Carpenter", 1),
            ("Weaver", 1),
            ("Craftsperson", 3),
            ("Potter", 1),
        )
        if k in roles
    }
    share = rng.uniform(0.16, 0.48)
    jobs = {k: share * q / sum(industry.values()) for k, q in industry.items()}
    jobs["Gatherer"] = (1 - share) * (0.42 if "Farmer" in roles else 1)
    if "Farmer" in roles:
        jobs["Farmer"] = (1 - share) * 0.58
    n = int(d.measures(v.entities[home])["population"])
    names = sorted(jobs)
    counts = apportion(n, dict(enumerate(jobs[k] for k in names)))
    return {k: counts[i] for i, k in enumerate(names) if counts[i]}


def frame(v, home, key, rng):
    profile = lc.PROFILES.index("open")
    scores = lc.profile_logits(v, v.candidates, profile)
    for i, c in enumerate(v.candidates):
        if c.subject == home and c.family in ("Move", "Dispatch"):
            scores[i, 0] = -1e6
    g = lc.pack([v], lc.Registry.fit([v]))
    base = lc.body(v, lc.decode(v, g, 0, scores, key), profile)
    jobs = crew(v, home, rng)
    plan = production_plan(v, home, jobs, [])
    (old,) = (p for p in base["plans"] if p["Camp"] == plan["Camp"])
    intent = plan["Intent"]
    for k, x in old["Intent"].items():
        if k not in ("Assignments", "Labor"):
            intent[k] = x
    if "Expedition" in intent:
        intent["Expedition"] = dict(Mode="Off", MaxCrewPercent=0, AllowScouting=False)
    if "Pasture" in intent:
        intent["Pasture"] = dict(Mode="Home")
    labor = intent["Labor"]
    labor["TradeValues"] = old["Intent"]["Labor"].get("TradeValues", [])
    stock = supply.sources(v, home, rng)
    if stock and jobs.get("Gatherer"):
        workers = jobs["Gatherer"] * rng.uniform(0.15, 0.9)
        labor["MaterialGatherers"] = workers
        years = workers * v.scheduled_days / v.days_per_year
        plan["Extraction"] = [dict(x, WorkerYears=years / len(stock)) for x in stock]
    return base, old, plan, jobs


def script(v, key, held):
    rng = random.Random(key)
    options = catalog(v, rng)
    if options is None:
        return None
    home, choices = options
    goods = choices.keys() - set(SUPPORT)
    groups = [
        sorted(goods & set(supply.CAPITAL)),
        sorted(goods & EQUIPMENT),
        sorted(goods - EQUIPMENT - set(supply.CAPITAL)),
    ]
    goal = rng.choice(rng.choice([g for g in groups if g]))
    material = resources(v, home)
    rivals = sorted(goods - {goal})
    rng.shuffle(rivals)
    related = [k for k in rivals if material[k].keys() & material[goal].keys()]
    first = (related or rivals)[0]
    other = next((k for k in rivals if k not in related and k != first), None)
    if other is None:
        other = next((k for k in rivals if k != first), None)
    menus = [(first,)]
    if other:
        menus.append((other,))
        if held:
            menus.append((other, first))
    base, old, plan, jobs = frame(v, home, key, rng)
    worker_years = sum(jobs.values()) * v.scheduled_days / v.days_per_year

    def size(good):
        if good == "CanalConstruction":
            return d.measures(choices[good])["remaining"] * 0.5
        rate = d.measures(v.entities[home + "/craft/" + good])["baseRate"]
        return min(24.0, max(0.08, worker_years * rate * rng.uniform(0.025, 0.09))) * (
            1.5 if held else 1
        )

    amount = {k: size(k) for k in sorted(goods)}
    factors = (0.5, 1.25, 2.25) if held else (0.75, 1.5)
    lookup = {}
    records = []
    requests = []
    for opponents, factor in itertools.product(menus, factors):
        prefix = {"HandTools": max(0.2, amount[goal] * 2) * factor}
        for k in SUPPORT[1:]:
            need = sum(material[q].get(k, 0) * amount[q] for q in (goal, *opponents))
            if k in choices and need:
                prefix[k] = need * factor
        sizes = {**amount, **prefix}
        orders = [
            (*prefix, *opponents, goal),
            (*prefix, goal, *opponents),
            (goal, *prefix, *opponents),
        ]
        for slot, order in zip(PRIORITY, orders, strict=True):
            work = [(choices[k], sizes[k]) for k in order]
            body = dict(plan, Work=production_plan(v, home, jobs, work)["Work"])
            request = dict(base, plans=[body if p is old else p for p in base["plans"]])
            records.append((opponents, factor, slot, request))
    rng.shuffle(records)
    slots = {}
    for opps, factor, slot, request in records:
        sig = signature(request)
        if sig not in lookup:
            lookup[sig] = len(requests)
            requests.append(request)
        name = "+".join(opps) + "/" + str(factor)
        slots.setdefault(name, {})[slot] = lookup[sig]
    return dict(
        requests=requests,
        slots=slots,
        camp=plan["Camp"],
        focus=goal,
        quantity=amount[goal],
        coefficient=material[goal].get("HousingMaterial", 0),
    )


def generate(path, seed, shape):
    for root in ld.read(path, seed, shape):
        v = Observation.decode(root["view"])
        key = hashlib.sha256(
            f"dependency/v1/{seed}/{shape}/{root['t']}/{root['owner']}".encode()
        ).digest()
        case = script(v, key, seed == 83)
        if case:
            actions = ld.Catalog(v)
            for x in case["requests"]:
                actions.program(x, Counter())
        yield root, case


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("seed", choices=(73, 79, 83), type=int)
    parser.add_argument("shape", choices=ld.SHAPES)
    parser.add_argument("--probe", type=Path)
    args = parser.parse_args()
    if (args.seed, args.shape) not in ld.FIT + ld.HELD:
        parser.error("outside generated split")
    torch.set_num_threads(1)
    cases = list(generate(args.path, args.seed, args.shape))
    supply.resolve(args.path, args.probe, args.seed, args.shape, "dependency", cases)
