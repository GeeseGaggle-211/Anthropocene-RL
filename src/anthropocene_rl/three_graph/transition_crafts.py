"""Staffing, raw material gathering and work requests as independent public interventions."""

from __future__ import annotations

import argparse
import copy
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import transition_data as d

c, p, w, r, t = d.c, d.p, d.w, d.records, d.targets
NAMES = (
    "hold",
    "staff",
    "materials",
    "staff-materials",
    "work",
    "staff-work",
    "materials-work",
    "all-three",
)
UNION = (*p.HELD, *NAMES[1:])
GOODS = (
    "HandTools",
    "Cloth",
    "HousingMaterial",
    "Housing",
    "Pots",
    "AnimalFabric",
    "LightHousing",
    "Tools",
    "FarmTools",
    "HerdingTools",
    "FishingTools",
)
STAFF = 1
MATERIALS = 2
WORK = 4


def schedule(inspection):
    return NAMES if inspection else NAMES[:-1]


def add_roles(plan, allowed, target):
    """Integer role floors, retaining existing workers. Use only free gatherers."""
    if not allowed:
        return
    previous = plan["Intent"]["Assignments"]
    counts = {x["Role"]: x["Population"] for x in previous}
    n = sum(counts.values())
    available = p.q.crews.availability(plan).get("Gatherer", 0)
    q, rem = divmod(target, len(allowed))
    for i, role in enumerate(sorted(allowed)):
        take = min(available, max(0, q + int(i < rem) - counts.get(role, 0)))
        if take:
            counts[role] = counts.get(role, 0) + take
            available -= take
            counts["Gatherer"] -= take
    if sum(counts.values()) != n or min(counts.values(), default=0) < 0:
        raise ValueError("labor balance")
    plan["Intent"]["Assignments"] = [
        dict(Role=k, Population=v) for k, v in sorted(counts.items()) if v
    ]


def components(v, plan):
    home = p.home(plan["Camp"])
    candidates = [x for x in v.candidates if x.subject == home]
    at = {edge.source: edge.target for edge in v.edges if edge.kind == p.R.AT}
    recipes = {
        v.entities[x.target].concept: x
        for x in candidates
        if x.family == "craft" and v.entities[x.target].concept in GOODS
    }
    eligible = defaultdict(set)
    for edge in v.edges:
        if edge.kind == p.R.ELIGIBLE:
            eligible[edge.target].add(v.entities[edge.source].concept)
    legal = set(p.q.crews.roles(v, plan["Camp"]))
    artisans = {k for option in recipes.values() for k in eligible[option.target] if k in legal}
    n = sum(q["Population"] for q in plan["Intent"]["Assignments"])
    dose = 16 * n // 100
    staffed = copy.deepcopy(plan)
    add_roles(staffed, artisans, dose)
    left = p.q.crews.availability(staffed).get("Gatherer", 0)
    if plan["Intent"]["Labor"].get("MaterialGatherers", 0) or any(
        x["Role"] == "Gatherer" for x in plan["Extraction"]
    ):
        raise ValueError("reference already uses general extraction")
    sources = defaultdict(set)
    for option in candidates:
        if option.family == "extract" and "Gatherer" in eligible[option.target]:
            sources[v.entities[option.target].concept].add(option.target)
    workers = min(dose, left) if sources else 0
    extra = []
    if workers:
        years = workers * v.scheduled_days / v.days_per_year
        for material, values in sorted(sources.items()):
            for key in sorted(values):
                extra.append(
                    dict(
                        Role="Gatherer",
                        Material=material,
                        Tile=int(at[key].split(":")[1]),
                        Source=key.split("/source/", 1)[1].split("/", 1)[1],
                        WorkerYears=years * (1 - 1e-8) / len(sources) / len(values),
                    )
                )
        if not np.isclose(sum(x["WorkerYears"] for x in extra), years, rtol=2e-8, atol=0):
            raise ValueError("unrepresented material budget")
    work = copy.deepcopy(plan["Work"])
    known = {job["Good"]: job for job in work}
    for name in GOODS:
        if name not in recipes:
            continue
        option = recipes[name]
        size = p.q.funding(v, home, option)
        if name in known:
            known[name]["Quantity"] = max(known[name]["Quantity"], size)
        elif size > 0:
            proposal = p.q.services.production_plan(v, home, {}, [(option, size)])
            if len(proposal["Work"]) != 1 or proposal["Work"][0]["Good"] != name:
                raise ValueError("unknown craft")
            work.extend(proposal["Work"])
    return staffed["Intent"]["Assignments"], workers, extra, work


def programs(v, reference, inspection):
    versions = {name: copy.deepcopy(reference) for name in schedule(inspection)}
    for i, plan in enumerate(reference["plans"]):
        staffing, workers, activity, work = components(v, plan)
        for mask, order in enumerate(versions.values()):
            next_plan = order["plans"][i]
            if mask & STAFF:
                next_plan["Intent"]["Assignments"] = copy.deepcopy(staffing)
            if mask & MATERIALS and workers:
                next_plan["Intent"]["Labor"]["MaterialGatherers"] = workers
                next_plan["Extraction"].extend(copy.deepcopy(activity))
            if mask & WORK:
                next_plan["Work"] = copy.deepcopy(work)
            p.q.crews.availability(next_plan)
    return versions


def menu(view, union):
    if not union:
        return p.menu(view, p.HELD)
    previous = p.menu(view, p.HELD)
    return previous | programs(view, previous["hold"], True)


def jobs(path, inspection):
    records = [
        job for job in c.starts(path, "maps") if (job[1]["seed"] == c.visits.HELD) == inspection
    ]
    if len(records) != (36 if inspection else 48):
        raise ValueError("different maps")
    return records


def collect(client, path, job, inspection):
    key, initial, addr, arm = job
    root, signature = c.load_save(client, initial, addr, arm)
    source = path / "matched" / key
    folder = path / "crafts" / key
    base = c.read(source / "base.json.gz")
    names = schedule(inspection)
    if base["checkpoint"] != signature or set(root.players) != set(map(int, base["public"])):
        raise ValueError("different economic root")
    records = {}
    views = {}
    orders = {}
    for i in root.players:
        raw, view = c.fetch(client, root, i)
        earlier = base["public"][str(i)]
        if raw != earlier["observation"]:
            raise ValueError("different economic inputs")
        views[i] = view
        choices = programs(view, p.base(view)[0], inspection)

        def query(q, who=i):
            return client.project(root, who, q)

        bands, count = c.f.estimates(list(choices.values()), query)
        if (
            w.pc.signature(earlier["orders"]["hold"]) != w.pc.signature(choices["hold"])
            or bands[0] != earlier["outlook"]["hold"]
        ):
            raise ValueError("different continuity reference")
        records[i] = dict(
            orders=choices, outlook=dict(zip(names, bands, strict=True)), queries=count
        )
        orders[i] = choices
    header = dict(key=key, base=base["config"], names=names, actors=records)
    digest = w.pc.signature(header)
    c.dump(folder / "metadata.json.gz", dict(**header, digest=digest))
    snap = client.capture(root)
    failures = []
    try:
        for name in names:
            file = folder / c.file_name(name)
            if not file.exists():
                rollout = c.rollout(
                    client, client.restore(snap), views, orders, key + "/crafts", name, None, False
                )
                c.dump(file, dict(**rollout, config=base["config"], menu=digest))
            row = c.read(file)
            if row["menu"] != digest:
                raise ValueError("changed intervention")
            d.confirm(base, row, w.pc.signature({i: group[name] for i, group in orders.items()}))
            if name == "hold" and row["log"] != c.read(source / c.file_name(name))["log"]:
                raise ValueError("continuity did not replay")
            if row["error"]:
                failures.append((name, row["error"]["at"]))
    finally:
        client.drop(snap)
    return failures


def run(path, probe, inspection, part, parts):
    d.calendar.check_code()
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for job in jobs(path, inspection)[part::parts]:
            begin = time.monotonic()
            failures = collect(client, path, job, inspection)
            print(job[0], failures, round(time.monotonic() - begin, 1), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--probe", type=Path, required=True)
    a.add_argument("--inspection", action="store_true")
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    args = a.parse_args()
    if not 0 <= args.part < args.parts:
        a.error("invalid split")
    run(args.path, args.probe, args.inspection, args.part, args.parts)
