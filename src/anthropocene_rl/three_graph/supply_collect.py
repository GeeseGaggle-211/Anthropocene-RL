"""Intervene on shared inputs, work priority, capital and tools in generated worlds."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import subprocess
import time
from collections import Counter
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import Observation, Relation, apportion, production_plan

from . import landscape_collect as lc
from . import landscape_data as data
from . import opportunity_data as d
from .proposal_collect import signature

GOODS = (
    "Housing",
    "CivicConstruction",
    "SanitationConstruction",
    "KilnConstruction",
    "CanalConstruction",
    "WeirConstruction",
    "FishingTools",
    "HerdingTools",
)
CAPITAL = GOODS[:-2]
FACTORIAL = tuple(f"cell{j}" for j in range(8))
COMMON = (*FACTORIAL, "reversed", "excess", "low", "high", "food")
EXTRA = ("compete", "ahead", "divide")


def crew(roles, n, share):
    # An explicit proposed workforce for one scripted comparison, never a
    # filter on a different actor's staff. The simulator sees exact counts.
    weights = {
        "Builder": 0.43,
        "Toolmaker": 0.15,
        "Craftsperson": 0.2,
        "Weaver": 0.11,
        "Carpenter": 0.11,
    }
    weights = {role: x for role, x in weights.items() if role in roles}
    denom = sum(weights.values())
    jobs = {k: share * x / denom for k, x in weights.items()}
    jobs["Gatherer"] = 0.23 if "Farmer" in roles else 1 - share
    if "Farmer" in roles:
        jobs["Farmer"] = 1 - share - jobs["Gatherer"]
    names = sorted(jobs)
    counts = apportion(n, dict(enumerate(jobs[k] for k in names)))
    return {k: counts[i] for i, k in enumerate(names) if counts[i] > 0}


def choose(v, home, rng):
    candidates = [c for c in v.candidates if c.subject == home]

    def one_per_family(group):
        out = {}
        for c in group:
            key = v.entities[c.target].concept if c.family == "craft" else c.family
            out.setdefault(key, []).append(c)
        return {k: rng.choice(choices) for k, choices in sorted(out.items())}

    projects = one_per_family(c for c in candidates if c.family in lc.WORK)
    if not set(projects).issuperset({"HandTools", "HousingMaterial"}):
        return None
    options = [k for k in GOODS if k in projects]
    if not options:
        return None
    # One target per eligible decision, independent of outcomes. Prioritize
    # the two location-bound recipes which have very few legal sites.
    sites = [k for k in options if k in ("CanalConstruction", "WeirConstruction")]
    focus = rng.choice(sites or options)
    rivals = [k for k in options if k != focus]
    if not rivals:
        rivals = [k for k in ("Pots", "FarmTools") if k in projects][:1]
    other = rng.choice(rivals) if rivals else None
    return focus, other, projects


def sources(v, home, rng):
    at = {e.source: e.target for e in v.edges if e.kind == Relation.AT}
    options = {}
    for c in v.candidates:
        if c.subject == home and c.family == "extract":
            options.setdefault(v.entities[c.target].concept, []).append(c)
    result = []
    for material, rows in sorted(options.items()):
        c = rng.choice(rows)
        result.append(
            dict(
                Role="Gatherer",
                Material=material,
                Tile=int(at[c.target].split(":")[1]),
                Source=c.target.split("/source/", 1)[1].split("/", 1)[1],
            )
        )
    return result


def script(v, key, held):
    rng = random.Random(key)
    homes = sorted({c.subject for c in v.candidates if c.family == "Economy"})
    targets = []
    for home in homes:
        choice = choose(v, home, rng)
        if choice is not None:
            targets.append((home, *choice))
    if not targets:
        return None
    home, focus, rival, catalog = rng.choice(targets)
    roles = {
        v.entities[c.target].concept
        for c in v.candidates
        if c.subject == home and c.family == "assign"
    }
    n = int(d.measures(v.entities[home])["population"])
    years = v.scheduled_days / v.days_per_year

    def size(k):
        if k == "CanalConstruction":
            return d.measures(catalog[k])["remaining"] * 0.5
        rate = d.measures(v.entities[home + "/craft/" + k])["baseRate"]
        return max(0.1, min(20.0, rate * years * n * rng.uniform(0.035, 0.09))) * (
            1.5 if held else 1
        )

    amount = size(focus)
    other = size(rival) if rival else 0
    inputs = {
        (e.source, e.target): d.measures(e)["coefficient"]
        for e in v.edges
        if e.kind == Relation.CONSUMES and any(f.name == "coefficient" for f in e.fields)
    }
    coeff = inputs.get((home + "/craft/" + focus, home + "/account/HousingMaterial"), 0)
    # An unrelated material request competes in the equipment comparisons.
    material = coeff * amount if coeff > 0 else amount
    stock = sources(v, home, rng)
    share = rng.uniform(0.18, 0.36)
    index = lc.PROFILES.index("open")
    logits = lc.profile_logits(v, v.candidates, index)
    for i, c in enumerate(v.candidates):
        if c.subject == home and c.family in ("Move", "Dispatch"):
            logits[i, 0] = -1e6
    g = lc.pack([v], lc.Registry.fit([v]))
    basis = lc.body(v, lc.decode(v, g, 0, logits, key), index)
    camp = int(home.split(":")[1])
    (previous,) = (x for x in basis["plans"] if x["Camp"] == camp)

    def request(name):
        is_cell = name in FACTORIAL
        mask = FACTORIAL.index(name) if is_cell else (0 if name == "food" else 7)
        fractions = {"low": 0.08, "high": 0.51, "food": 0, "divide": 0.235}
        jobs = crew(roles, n, fractions.get(name, share))
        work = []
        if mask & 1:
            work.append((catalog["HandTools"], max(1, amount * 2)))
        if mask & 2:
            work.append((catalog["HousingMaterial"], material * (10 if name == "excess" else 1)))
        goal = (catalog[focus], amount)
        if name != "food":
            if name == "reversed":
                work.insert(0, goal)
            else:
                work.append(goal)
        if name in EXTRA and rival:
            work.insert(len(work) if name == "ahead" else len(work) - 1, (catalog[rival], other))
        plan = production_plan(v, home, jobs, work)
        intent = plan["Intent"]
        for k, x in previous["Intent"].items():
            if k not in ("Assignments", "Labor"):
                intent[k] = x
        if "Expedition" in intent:
            intent["Expedition"] = {"Mode": "Off", "MaxCrewPercent": 0, "AllowScouting": False}
        if "Pasture" in intent:
            intent["Pasture"] = {"Mode": "Home"}
        labor = intent["Labor"]
        labor["TradeValues"] = previous["Intent"]["Labor"].get("TradeValues", [])
        if mask & 4 and stock and jobs.get("Gatherer"):
            workers = jobs["Gatherer"] * 0.8
            labor["MaterialGatherers"] = workers
            plan["Extraction"] = [dict(x, WorkerYears=workers * years / len(stock)) for x in stock]
        return dict(basis, plans=[plan if p is previous else p for p in basis["plans"]])

    names = list(COMMON) + (list(EXTRA) if held and rival else [])
    rng.shuffle(names)
    requests = []
    positions = {}
    lookup = {}
    for name in names:
        body = request(name)
        sig = signature(body)
        if sig not in positions:
            positions[sig] = len(requests)
            requests.append(body)
        lookup[name] = positions[sig]
    return dict(
        requests=requests,
        slots=lookup,
        camp=camp,
        focus=focus,
        quantity=amount,
        coefficient=coeff,
        rival=rival if held else None,
    )


def generate(path, seed, shape):
    for root in data.read(path, seed, shape):
        v = Observation.decode(root["view"])
        key = hashlib.sha256(
            f"supplies/{seed}/{shape}/{root['t']}/{root['owner']}".encode()
        ).digest()
        case = script(v, key, seed == 83)
        if case:
            catalog = data.Catalog(v)
            for x in case["requests"]:
                catalog.program(x, Counter())
        yield root, case


def collect(path, probe, seed, shape):
    resolve(path, probe, seed, shape, "supplies", list(generate(path, seed, shape)))


def resolve(path, probe, seed, shape, prefix, cases):
    print(seed, shape, len(cases), Counter(c["focus"] for _, c in cases if c), flush=True)
    if probe is None:
        return
    cmd = [
        "dotnet",
        str(probe),
        "--landscape-supplies",
        str(seed),
        shape,
        ",".join(map(str, lc.AGES)),
        "10",
    ]
    file = path / f"{prefix}-{seed}-{shape}.gz"
    start = time.monotonic()
    with (
        gzip.open(file, "xt", compresslevel=2) as output,
        subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc,
    ):
        try:
            for i, (ref, case) in enumerate(cases):
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("missing opening")
                opening = json.loads(line)
                if any(opening[k] != ref[k] for k in ("view", "t", "owner")):
                    raise ValueError("changed world")
                requests = case["requests"] if case else []
                print(json.dumps(requests, allow_nan=False), file=proc.stdin, flush=True)
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"missing response at {i}")
                result = json.loads(line)
                if result["native"] != ref["native"]:
                    raise ValueError("changed reference")
                if not len(result["labels"]) == len(result["funding"]) == len(requests):
                    raise ValueError("mismatched outcome")
                if case:
                    row = dict(
                        t=ref["t"],
                        owner=ref["owner"],
                        view_hash=signature(ref["view"]),
                        **case,
                        **result,
                    )
                    output.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                if (i + 1) % 10 == 0:
                    print(i + 1, round(time.monotonic() - start, 1), flush=True)
            if proc.stdout.readline() or proc.wait() != 0:
                raise RuntimeError("incomplete supply panel")
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("seed", type=int, choices=(73, 79, 83))
    parser.add_argument("shape", choices=lc.SHAPES)
    parser.add_argument("--probe", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if (args.seed, args.shape) not in data.FIT + data.HELD:
        parser.error("not in generated split")
    collect(args.path, args.probe, args.seed, args.shape)
