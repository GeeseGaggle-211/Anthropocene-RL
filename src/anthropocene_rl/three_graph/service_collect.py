"""Explicit civic services, workforce and maintenance on original procedural openings."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import Observation, Relation, production_plan

from . import landscape_collect as lc
from . import landscape_data as ld
from . import opportunity_data as d
from .proposal_collect import signature

MAINTENANCE = ("CivicMaintenance", "SanitationMaintenance")
STAFF = ("keep", "withdraw", "add")
MORE = ("half", "some")
PRIMARY = ("HandTools", "Tools", "HousingMaterial", "AnimalFabric", *MAINTENANCE)


def frame(v, key):
    # A proposal generator only. All price and livestock controls pass through
    # the original decoder. The script takes explicit responsibility for work.
    j = lc.PROFILES.index("hold")
    logits = lc.profile_logits(v, v.candidates, j)
    econ = {c.subject for c in v.candidates if c.family == "Economy"}
    for i, c in enumerate(v.candidates):
        if c.family in lc.POLICIES:
            if c.family == "FissionPolicy":
                old = d.measures(v.entities[c.subject])["fissionPolicy"]
            elif c.subject + "/civic" in v.entities:
                civic = d.measures(v.entities[c.subject + "/civic"])
                old = civic["focus" if c.family == "CivicFocus" else "admission"]
            else:
                old = 0
            logits[i, 0] = 0 if c.fields[0].value == old else -1e6
        if c.subject in econ and c.family in ("Dispatch", "Move"):
            logits[i, 0] = -1e6
        if c.family == "Economy":
            for name in ("keep-staff", "idle", "work", "cull", "send", "away", "extract"):
                logits[i, lc.coordinate(name)] = 1e6 if name == "keep-staff" else -1e6
    g = lc.pack([v], lc.Registry.fit([v]))
    return lc.body(v, lc.decode(v, g, 0, logits, key), j)


def update(jobs, change, n):
    out = dict(jobs)
    # Positive change trades farmers for administrators. The menu uses only
    # existing roles and admits zero changes, including all non-farm camps.
    s, f = out.get("Steward", 0), out.get("Farmer", 0)
    delta = {
        "keep": 0,
        "withdraw": -s,
        "half": -(s // 2),
        "add": min(f, round(n * 0.06)),
        "some": min(f, round(n * 0.03)),
    }[change]
    out.update(Steward=s + delta, Farmer=f - delta)
    return {k: q for k, q in out.items() if q > 0}


def programs(v, basis):
    at = {e.source: e.target for e in v.edges if e.kind == Relation.AT}
    eligible = defaultdict(set)
    for e in v.edges:
        if e.kind == Relation.ELIGIBLE:
            eligible[e.target].add(v.entities[e.source].concept)
    for plan in basis["plans"]:
        home = "settlement:" + str(plan["Camp"])
        current = d.measures(v.entities[home])
        n = int(current["population"])
        args = plan["Intent"]
        jobs = {x["Role"]: x["Population"] for x in args["Assignments"]}
        choices = [c for c in v.candidates if c.subject == home]
        roles = {v.entities[c.target].concept for c in choices if c.family == "assign"}
        products = {v.entities[c.target].concept: c for c in choices if c.family == "craft"}
        if sum(jobs.values()) != n:
            raise ValueError("incomplete continuation")
        # Replay ordinary recipes. New canal and weir routes are specific
        # investment choices and cannot be reconstructed from an output count.
        wanted = Counter()
        for e in v.edges:
            if e.source != home or e.kind != Relation.REALIZES:
                continue
            record = v.entities[e.target]
            if record.concept.startswith("production."):
                good = record.concept.split(".", 1)[1]
                if good in products:
                    if not v.previous:
                        raise ValueError("missing prior cadence")
                    wanted[good] += d.measures(record)["output"] * v.scheduled_days / v.previous[1]
        years = v.scheduled_days / v.days_per_year
        for name, rate in (("Civic", 0.018), ("Sanitation", 0.025)):
            if name + "Maintenance" in products:
                stock = d.measures(v.entities[home + "/account/" + name])["balance"]
                k = name + "Maintenance"
                wanted[k] = max(wanted[k], stock * rate * years)
        work = sorted(
            (k for k in wanted if wanted[k] > 1e-8),
            key=lambda k: (PRIMARY.index(k) if k in PRIMARY else len(PRIMARY), k),
        )
        extraction = []
        for role, count in sorted(jobs.items()):
            if role == "Gatherer":
                continue
            sources = [c for c in choices if c.family == "extract" and role in eligible[c.target]]
            if not sources:
                continue
            # Leave a tiny numerical margin at the sum-of-worker-years cap.
            for c in sources:
                extraction.append(
                    dict(
                        Role=role,
                        Material=v.entities[c.target].concept,
                        Tile=int(at[c.target].split(":")[1]),
                        Source=c.target.split("/source/", 1)[1].split("/", 1)[1],
                        WorkerYears=count * years * (1 - 1e-8) / len(sources),
                    )
                )
        grounds = []
        if jobs.get("Fisher", 0):
            offered = [c for c in choices if c.family == "fish"]

            def rank(c):
                x = d.measures(v.entities[c.target])
                return (-x.get("operated", 0), x["distance"], c.target)

            for i, c in enumerate(sorted(offered, key=rank)[:3]):
                grounds.append(
                    dict(
                        Tile=int(at[c.target].split(":")[1]),
                        ToolRank=i,
                        Effort=1 / min(3, len(offered)),
                        HarvestFraction=1,
                    )
                )
        intent = {k: x for k, x in args.items() if k not in ("Labor", "Assignments")}
        if "ManagedBreedingIntensity" in intent:
            intent["ManagedBreedingIntensity"] = current["breeding"]
        labor = {"TradeValues": args["Labor"].get("TradeValues", [])}
        variants = {}
        for mode in (*STAFF, *MORE):
            setup = update(jobs, mode, n) if {"Steward", "Farmer"} <= roles else jobs
            for mask in range(-1, 4):
                if mask < 0 and mode != "keep":
                    continue
                order = [
                    (products[k], wanted[k])
                    for k in work
                    if mask >= 0 and (k not in MAINTENANCE or (1 << MAINTENANCE.index(k)) & mask)
                ]
                q = production_plan(v, home, setup, order)
                q["Intent"].update(intent, Labor=labor)
                q.update(Extraction=extraction, Grounds=grounds)
                variants["empty" if mask < 0 else f"{mode}-{mask}"] = q
        yield variants


def menu(v, original, key, held):
    basis = frame(v, key)
    variants = list(programs(v, basis))
    old = list(original)
    ids = {signature(z): i for i, z in enumerate(old)}
    if len(ids) != len(old):
        raise ValueError("duplicated opening program")
    slots = {}
    for label in [
        "empty",
        *[f"{mode}-{k}" for mode in (*STAFF, *(MORE if held else ())) for k in range(4)],
    ]:
        q = dict(basis, plans=[x[label] for x in variants])
        sig = signature(q)
        if sig not in ids:
            ids[sig] = len(old)
            old.append(q)
        slots[label] = ids[sig]
    return old, slots


def prepare(root, seed, shape):
    v = Observation.decode(root["view"])
    key = hashlib.sha256(
        f"services/v1/{seed}/{shape}/{root['t']}/{root['owner']}".encode()
    ).digest()
    proposed, ids = menu(v, root["requests"], key, seed == 83)
    book = ld.Catalog(v)
    for q in proposed:
        book.program(q, Counter())
    return proposed, ids


def verify(root, result, qs):
    if (
        result["native"] != root["native"]
        or result["labels"][: len(root["labels"])] != root["labels"]
    ):
        raise ValueError("original outcome changed")
    if len(qs) != len(result["observations"]) or len(qs) != len(result["labels"]):
        raise ValueError("missing cause data")
    for p, estimates in zip(qs, result["outlook"], strict=True):
        if [q["Camp"] for q in p["plans"]] != [q["Camp"] for q in estimates]:
            raise ValueError("incorrect projection target")
    for y, demo in zip(
        [result["native"], *result["labels"]],
        [result["benchmark"], *result["observations"]],
        strict=True,
    ):
        n = y["initial"] + demo["births"] - demo["deaths"] + demo["arrivals"] - demo["exits"]
        if n != y["firstPeople"]:
            raise ValueError(f"unreconciled population {n} vs {y['firstPeople']}")


def collect(path, probe, seed, shape):
    base = ld.read(path, seed, shape)
    drafts = [prepare(root, seed, shape) for root in base]
    print(seed, shape, len(base), sum(len(q) for q, _ in drafts), flush=True)
    if probe is None:
        return
    filename = path / f"services-{seed}-{shape}.gz"
    if filename.exists():
        with gzip.open(filename, "rt") as f:
            for row, (qs, slots), root in zip(map(json.loads, f), drafts, base, strict=True):
                if row["choices"] != slots or row["hash"] != signature(qs):
                    raise ValueError("stale service requests")
                verify(root, row, qs)
        return
    cmd = [
        "dotnet",
        str(probe),
        "--landscape-services",
        str(seed),
        shape,
        ",".join(map(str, lc.AGES)),
        "10",
    ]
    cells = path / f"cells-{seed}-{shape}"
    cells.mkdir(exist_ok=True)
    now = time.monotonic()
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for i, ((qs, slots), root) in enumerate(zip(drafts, base, strict=True)):
                start = json.loads(proc.stdout.readline())
                if any(start[k] != root[k] for k in ("view", "owner", "t")):
                    raise ValueError("changed observation")
                cell = cells / f"{i}.gz"
                sig = signature(qs)
                print(json.dumps([] if cell.exists() else qs), file=proc.stdin, flush=True)
                fresh = json.loads(proc.stdout.readline())
                if cell.exists():
                    with gzip.open(cell, "rt") as f:
                        result = json.load(f)
                    if (
                        result["hash"] != sig
                        or result["choices"] != slots
                        or fresh["native"] != result["native"]
                    ):
                        raise ValueError("different intervention")
                else:
                    result = dict(
                        **fresh, choices=slots, hash=sig, owner=root["owner"], t=root["t"]
                    )
                    verify(root, result, qs)
                    with gzip.open(cell, "xt", compresslevel=2) as f:
                        json.dump(result, f, allow_nan=False, separators=(",", ":"))
                if (i + 1) % 10 == 0:
                    print(i + 1, round(time.monotonic() - now, 1), flush=True)
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("native service audit failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    with gzip.open(filename, "xt", compresslevel=2) as output:
        for i in range(len(drafts)):
            with gzip.open(cells / f"{i}.gz", "rt") as f:
                output.write(f.read() + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("seed", type=int, choices=(73, 79, 83))
    parser.add_argument("shape", choices=ld.SHAPES)
    parser.add_argument("--probe", type=Path)
    args = parser.parse_args()
    if (args.seed, args.shape) not in ld.FIT + ld.HELD:
        parser.error("not in generated split")
    torch.set_num_threads(1)
    collect(args.path, args.probe, args.seed, args.shape)
