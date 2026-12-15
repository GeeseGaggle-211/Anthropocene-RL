"""Counterfactual transfers between all offered professions under fixed work and cancellation."""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import subprocess
import time
from collections import Counter
from pathlib import Path

import torch

from . import union_collect as u

c = u.c
p = c.pc
PANEL = (*u.ld.SHAPES, u.TOWN)
FIT = (*u.ld.FIT, *((s, u.TOWN) for s in u.ld.d.TRAINING))
HELD = ((83, u.TOWN), *u.ld.HELD)


def availability(plan):
    """Protect order prerequisites before choosing a donor. This never modifies a policy."""
    intent = plan["Intent"]
    staff = {x["Role"]: x["Population"] for x in intent["Assignments"]}
    labor = intent["Labor"]
    floors = Counter(
        {
            "Farmer": math.ceil(labor.get("ExpansionFarmers", 0)),
            "Fisher": int(bool(plan["Grounds"])),
            "Gatherer": plan["Idle"] + math.ceil(labor.get("MaterialGatherers", 0)),
        }
    )
    for x in plan["Extraction"]:
        role = x["Role"]
        if role != "Gatherer":
            floors[role] = staff[role]
    if any(staff.get(k, 0) < n for k, n in floors.items()):
        raise ValueError("infeasible reservation")
    return {k: v - floors[k] for k, v in staff.items()}


def roles(v, camp):
    home = "settlement:" + str(camp)
    return sorted(
        v.entities[k.target].concept
        for k in v.candidates
        if k.family == "assign" and k.subject == home
    )


def basis(view, programs):
    winner = None
    for i, program in enumerate(programs):
        for j, plan in enumerate(program["plans"]):
            offered = roles(view, plan["Camp"])
            if len(offered) < 2:
                continue
            free = availability(plan)
            n = max(free.values(), default=0)
            if n <= 0:
                continue
            donor = min(k for k, count in free.items() if n == count)
            if donor not in offered:
                raise ValueError("unknown donor")
            # Prefer more requests, then a larger eligible donor group.
            # Semantic role names and the original proposal order resolve ties.
            score = len(plan["Work"]), n, -i, -j
            if winner is None or score > winner[0]:
                winner = (score, i, j, donor, offered)
    return winner


def intervention(program, j, source, target, n, cancel):
    out = copy.deepcopy(program)
    plan = out["plans"][j]
    if cancel:
        plan["Work"] = []
    if source == target:
        return out
    if n < 1 or n > availability(plan)[source]:
        raise ValueError("invalid crew size")
    q = plan["Intent"]
    jobs = {x["Role"]: x["Population"] for x in q["Assignments"]}
    before = sum(jobs.values())
    jobs[source] -= n
    jobs[target] = jobs.get(target, 0) + n
    q["Assignments"] = [dict(Role=k, Population=v) for k, v in sorted(jobs.items()) if v]
    if min(jobs.values()) < 0 or sum(jobs.values()) != before:
        raise ValueError("changed residents")
    availability(plan)
    return out


def propose(view, ref, raw, seed, shape):
    programs = raw["requests"]
    chosen = basis(view, programs)
    if chosen is None:
        # A literal replay keeps the same WEGO position and accounts for
        # the opening even though it contributes no transfer target.
        return dict(requests=[programs[0]], source=0, shift=0, roles=[], index=[])
    (_, free, _, _), i, j, donor, offered = chosen
    active = programs[i]["plans"][j]
    population = sum(k["Population"] for k in active["Intent"]["Assignments"])
    draw = c.stream(seed, shape, ref["t"], ref["owner"], "transfer")
    fraction = (0.05 if draw[0] < 128 else 0.2) if seed == 83 else 0.1
    size = min(max(1, math.floor(population * fraction)), free)
    requests = []
    positions = {}
    index = []
    for cancel in (False, True):
        row = []
        for target in offered:
            proposal = intervention(programs[i], j, donor, target, size, cancel)
            row.append(c.store(proposal, positions, requests))
        index.append(row)
    return dict(
        requests=requests,
        source=i,
        plan=j,
        donor=donor,
        roles=offered,
        index=index,
        shift=size,
        fraction=fraction,
        population=population,
        camp=active["Camp"],
        work=len(active["Work"]),
    )


def original(path, seed, shape):
    towns = shape == u.TOWN
    file = (
        u.filename(path.parent / "common", seed)
        if towns
        else path.parent / "anchor" / (c.stem(seed, shape, False) + ".gz")
    )
    with gzip.open(file, "rt") as f:
        yield from map(json.loads, f)


def verify(menu, raw, result):
    pos = menu["source"]
    original = menu["index"][0][menu["roles"].index(menu["donor"])] if menu["shift"] else 0
    if (
        result["native"] != raw["native"]
        or result["labels"][original] != raw["labels"][pos]
        or result["execution"][original] != raw["execution"][pos]
        or len(result["labels"]) != len(menu["requests"])
        or len(result["execution"]) != len(menu["requests"])
    ):
        raise ValueError("original proposal did not replay")
    if not menu["shift"]:
        return
    if len(menu["index"]) != 2 or any(len(q) != len(menu["roles"]) for q in menu["index"]):
        raise ValueError("wrong job catalog")
    n = len(menu["roles"]) * (2 if menu["work"] else 1)
    if len(menu["requests"]) != n or set(j for q in menu["index"] for j in q) != set(range(n)):
        raise ValueError("wrong duplicate accounting")


def filename(path, seed, shape):
    return path / f"crew-{seed}-{shape}.gz"


def collect(
    path,
    probe,
    seed,
    shape,
    limit=None,
    *,
    proposer=propose,
    validator=verify,
    supplies=False,
    preview=False,
    ages=c.lc.AGES,
):
    if supplies and preview:
        raise ValueError("incompatible receipt extensions")
    towns = shape == u.TOWN
    if not ages or tuple(ages) != c.lc.AGES[: len(ages)] or (towns and ages != c.lc.AGES):
        raise ValueError("use a contiguous opening prefix of the map sample")
    count = u.COUNT[seed] if towns else len(ages) * 10
    if (seed, shape) not in (*FIT, *HELD) or (limit is not None and not 0 < limit <= count):
        raise ValueError("unknown panel")
    if limit and not towns:
        raise ValueError("use complete map panel")
    count = limit or count
    cmd = ["dotnet", str(probe)]
    cmd += (
        ["--union-supplies" if supplies else "--union", str(seed), str(count)]
        if towns
        else [
            "--landscape-supplies" if supplies else "--landscape-audit",
            str(seed),
            shape,
            ",".join(map(str, ages)),
            "10",
        ]
    )
    start = time.monotonic()
    if preview:
        cmd[2] = "--union-preview" if towns else "--landscape-preview"
    cells = path / f"cells-{seed}-{shape}"
    cells.mkdir(parents=True, exist_ok=True)
    files = []
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for i, raw in enumerate(original(path, seed, shape)):
                if i >= count:
                    if not limit and len(ages) == len(c.lc.AGES):
                        raise ValueError("excess orders")
                    break
                v = json.loads(proc.stdout.readline())
                check = {k: raw[k] for k in ("t", "owner", "view_hash")}
                h = p.signature(v["view"])
                if (v["t"], v["owner"], h) != (raw["t"], raw["owner"], raw["view_hash"]):
                    raise ValueError("mismatched openings")
                view = c.Observation.decode(v["view"])
                menu = proposer(view, v, raw, seed, shape)
                catalog = u.ld.Catalog(view)
                for x in menu["requests"]:
                    catalog.program(x, Counter())
                location = cells / f"{i}.gz"
                skip = location.exists()
                sent = menu["requests"] if not skip or towns or preview else []
                print(
                    json.dumps(sent, separators=(",", ":"), allow_nan=False),
                    file=proc.stdin,
                    flush=True,
                )
                if preview:
                    public = json.loads(proc.stdout.readline())
                    if set(public) != {"outlook"}:
                        raise ValueError("unexpected data ahead of settlement")
                result = json.loads(proc.stdout.readline())
                if preview:
                    if "outlook" in result:
                        raise ValueError("projection supplied after settlement")
                    result.update(public)
                    c.separate_food(result)
                if result["native"] != raw["native"]:
                    raise ValueError("changed automatic counterfactual")
                if skip:
                    with gzip.open(location, "rt") as f:
                        prev = json.load(f)
                    if preview and "closed" in prev["slots"] and "provisional" not in prev["slots"]:
                        prev["slots"]["provisional"] = prev["slots"].pop("closed")
                    if any(prev[k] != v for k, v in {**check, **menu}.items()):
                        raise ValueError("different prices or assignments")
                    if (towns or preview) and any(prev[k] != v for k, v in result.items()):
                        raise ValueError("changed outcomes")
                    if supplies and len(prev.get("funding", [])) != len(menu["requests"]):
                        raise ValueError("missing requested production receipts")
                    validator(menu, raw, prev)
                else:
                    validator(menu, raw, result)
                    item = dict(**check, **menu, **result)
                    with gzip.open(location, "xt", compresslevel=2) as f:
                        json.dump(item, f, allow_nan=False, separators=(",", ":"))
                files.append(location)
                if (i + 1) % 10 == 0 or i + 1 == count:
                    print(
                        seed,
                        shape,
                        i + 1,
                        len(sent),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            if len(files) != count or proc.stdout.readline() or proc.wait() != 0:
                raise ValueError("unfinished transfer stream")
        finally:
            if proc.poll() is None:
                proc.terminate()
    with gzip.open(filename(path, seed, shape), "xb", compresslevel=2) as out:
        for location in files:
            with gzip.open(location, "rb") as f:
                out.write(f.read() + b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", choices=PANEL, default=PANEL)
    parser.add_argument("--split", choices=("fit", "held", "all"), default="all")
    parser.add_argument("--supplies", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for s, shape in {"fit": FIT, "held": HELD, "all": (*FIT, *HELD)}[a.split]:
        if shape in a.shapes:
            collect(a.path, a.probe, s, shape, supplies=a.supplies)
