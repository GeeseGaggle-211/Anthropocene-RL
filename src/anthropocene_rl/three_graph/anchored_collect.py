"""Collect direct, likelihood-replayable workforce changes on the procedural map panel."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import subprocess
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import Observation, Relation

from . import landscape_collect as lc
from . import landscape_data as ld
from . import opportunity_data as d
from . import proposal_collect as pc
from . import proposal_probe as a

PROFILES = lc.PROFILES
EARLY = {"HandTools", "Tools", "AnimalFabric", "HousingMaterial"}
UPKEEP = {"CivicMaintenance": ("Civic", 0.018), "SanitationMaintenance": ("Sanitation", 0.025)}


def staff(v):
    """Only the surviving opening assignments and the free residual in this view."""
    counts = {}
    for c in v.candidates:
        if c.family != "assign":
            continue
        role = v.entities[c.target]
        counts.setdefault(c.subject, {})[role.concept] = role.feature("assigned", "people")[0]
    for home, q in counts.items():
        n = v.entities[home].feature("population", "people")[0]
        q["Gatherer"] = n - sum(value for k, value in q.items() if k != "Gatherer")
        if min(q.values()) < 0 or any(x != int(x) for x in q.values()):
            raise ValueError("invalid workforce")
    return counts


def recent(v):
    """Historical output and public maintenance units. No required labor calculation."""
    amounts = Counter()
    if v.previous:
        for e in v.edges:
            if e.kind != Relation.REALIZES:
                continue
            record = v.entities[e.target]
            if record.concept.startswith("production."):
                k = record.concept.split(".", 1)[1]
                amounts[e.source, k] += (
                    d.measures(record)["output"] * v.scheduled_days / v.previous[1]
                )
    for c in v.candidates:
        if c.family != "craft":
            continue
        k = v.entities[c.target].concept
        if k in UPKEEP:
            account, rate = UPKEEP[k]
            entity = v.entities[c.subject + "/account/" + account]
            amount = d.measures(entity)["balance"] * rate * v.scheduled_days / v.days_per_year
            amounts[c.subject, k] = max(amounts[c.subject, k], amount)
    return amounts


def locations(counts, profile=None):
    """The named exploratory prior can add staff to an unoccupied role."""
    amount = dict(counts)
    n = sum(amount.values())
    for k, value in amount.items():
        if k == profile or (
            profile == "extract" and k in {"ClayMiner", "Woodcutter", "Stonecutter"}
        ):
            amount[k] = 2 * value + n * 0.15
    return {k: math.log((q + 0.5) / (amount["Gatherer"] + 0.5)) for k, q in amount.items()}


def logits(v, *, anchored=True, profile=None):
    if profile is not None and not anchored:
        raise ValueError("only the common opening prior has two locations")
    result = lc.profile_logits(v, v.candidates, profile) if profile is not None else a.prior(v)
    tilt = None if profile is None else PROFILES[profile]
    loc = {home: locations(x, tilt) for home, x in staff(v).items()}
    orders = recent(v)
    active = {home for (home, _), q in orders.items() if q > 0}
    for i, c in enumerate(v.candidates):
        role = v.entities[c.target].concept
        line = result[i]
        if c.family == "assign":
            line[1] = loc[c.subject][role] if anchored else 0.0
            line[2] = -0.9
        if c.family == "Economy":
            if profile is None:
                # Change the propensity to stay without changing the offsets
                # of the conditional actions for a camp that does stay.
                line[3::3] += line[0] - 4
                line[0] = 4
            if c.subject in active:
                line[lc.coordinate("work")] = 2 - line[0]
        if c.family == "craft":
            n = orders[c.subject, role]
            if n > 0:
                # Recenter the softplus location using public output only.
                # The distribution remains nondegenerate even on tiny orders.
                line[1] = n + math.log(-math.expm1(-max(1e-5, n)))
                line[0] += 5 if role in EARLY else 4 if role in UPKEEP else 3
    if not result.isfinite().all():
        raise ValueError("nonfinite proposal")
    return result


def stream(seed, shape, t, owner, profile):
    return hashlib.sha256(f"work-v1/{seed}/{shape}/{t}/{owner}/{profile}".encode()).digest()


def draw(v, g, seed, shape, row, j):
    key = stream(seed, shape, row["t"], row["owner"], j)
    q = lc.decode(v, g, 0, logits(v, profile=j), key)
    program = lc.body(v, q, j)
    extra = tuple(
        a.Draw(
            who + "/incidental",
            ("Abstain", "Opportunistic"),
            (float(program["hunts"][party] == "Opportunistic"),),
            0.0,
        )
        for who, _, party in a.party_order(v, program["orders"])
    )
    return program, a.Target(j, q.draws, extra)


def store(program, ids, requests):
    digest = pc.signature(program)
    if digest not in ids:
        ids[digest] = len(requests)
        requests.append(program)
    return ids[digest]


def propose(ref, seed, shape):
    v = Observation.decode(ref["view"])
    g = lc.pack([v], lc.Registry.fit([v]))
    catalog = ld.Catalog(v)
    requests, keys, index = [], {}, []
    for j in range(len(PROFILES)):
        item, _ = draw(v, g, seed, shape, ref, j)
        catalog.program(item, Counter())
        index.append(store(item, keys, requests))
    return dict(index=index, requests=requests)


def stem(seed, shape, direct):
    return f"{'direct' if direct else 'menu'}-{seed}-{shape}"


FOOD = (
    "crop",
    "terrestrial",
    "lake",
    "marine",
    "fishing",
    "products",
    "forage",
    "hunt",
    "slaughter",
)


def audit_food(y, records):
    if not 1 <= len(records) <= 2 or any(
        set(row) != set(FOOD) or any(not math.isfinite(v) or v < 0 for v in row.values())
        for row in records
    ):
        raise ValueError("invalid harvest ledger")
    amount = {k: sum(x[k] for x in records) for k in FOOD}
    funded = dict(
        land=amount["crop"] + amount["terrestrial"],
        gather=amount["lake"] + amount["marine"] + amount["forage"],
        fish=amount["fishing"],
        products=amount["products"],
        hunt=amount["hunt"],
        slaughter=amount["slaughter"],
        firstSlaughter=records[0]["slaughter"],
        firstHarvest=sum(records[0].values()),
        harvest=sum(amount.values()),
    )
    if any(not math.isclose(y[k], v, abs_tol=1e-6, rel_tol=1e-7) for k, v in funded.items()):
        raise ValueError("harvest ledger does not reconcile")
    if y["food"] > y["harvest"] + 1e-6 or y["firstFood"] > y["firstHarvest"] + 1e-6:
        raise ValueError("negative food loss")
    return amount


def separate_food(result):
    rows = []
    for y in (result["native"], *result["labels"]):
        item = y.pop("sources")
        audit_food(y, item)
        rows.append(item)
    result["sources"] = rows


def settle(path, probe, seed, shape, *, direct=False, limit=10, ages=lc.AGES, food=False):
    live = path.parent / "live"
    original = ld.read(live, seed, shape)
    selected = [ref for t in ages for ref in [x for x in original if x["t"] == t][:limit]]
    tag = stem(seed, shape, direct)
    if direct and seed != 83:
        raise ValueError("unexpected new panel")
    start = time.monotonic()
    cmd = [
        "dotnet",
        str(probe),
        "--landscape-food" if food else "--landscape-audit",
        str(seed),
        shape,
        ",".join(map(str, ages)),
        str(limit),
    ]
    # Keep completed cells separate to allow exact request verification
    # if the harness stops in the middle of a long map replay.
    cells = path / ("cells-" + tag)
    cells.mkdir(exist_ok=True, parents=True)
    with (
        gzip.open(path / f"drafts-{shape}.gz", "rt") if direct else nullcontext() as menus,
        subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc,
    ):
        try:
            for i, ref in enumerate(selected):
                view = json.loads(proc.stdout.readline())
                t, owner = view["t"], view["owner"]
                if (ref["t"], ref["owner"], ref["view"]) != (t, owner, view["view"]):
                    raise ValueError("different procedural decision")
                h = pc.signature(view["view"])
                if direct:
                    menu = json.loads(menus.readline())
                    if menu["view_hash"] != h or (menu["t"], menu["owner"]) != (t, owner):
                        raise ValueError("different public decision")
                else:
                    menu = propose(view, seed, shape)
                requests = menu["requests"]
                location = cells / f"{t}-{owner}.gz"
                skip = location.exists()
                print(
                    json.dumps([] if skip else requests, allow_nan=False),
                    file=proc.stdin,
                    flush=True,
                )
                result = json.loads(proc.stdout.readline())
                if food:
                    separate_food(result)
                if result["native"] != ref["native"]:
                    raise ValueError("changed native outcome")
                if skip:
                    with gzip.open(location) as f:
                        old = json.load(f)
                    if not all(old[k] == v for k, v in menu.items()) or old["view_hash"] != h:
                        raise ValueError("different proposals")
                    if food and (
                        "sources" not in old
                        or old["sources"][0] != result["sources"][0]
                        or len(old["sources"]) != len(requests) + 1
                    ):
                        raise ValueError("missing source receipts")
                else:
                    if not len(requests) == len(result["labels"]) == len(result["execution"]):
                        raise ValueError("incomplete outcomes")
                    record = dict(menu, t=t, owner=owner, view_hash=h, **result)
                    with gzip.open(location, "xt", compresslevel=2) as f:
                        json.dump(record, f, separators=(",", ":"), allow_nan=False)
                if (i + 1) % 10 == 0:
                    print(tag, i + 1, round(time.monotonic() - start, 1), flush=True)
            if direct and menus.readline():
                raise ValueError("excess map deployment rows")
            if proc.stdout.readline() or proc.wait() != 0:
                raise ValueError("incomplete world")
        finally:
            if proc.poll() is None:
                proc.terminate()
    with gzip.open(path / f"{tag}.gz", "xb", compresslevel=2) as out:
        for ref in selected:
            with gzip.open(cells / f"{ref['t']}-{ref['owner']}.gz") as f:
                out.write(f.read() + b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--food", action="store_true")
    parser.add_argument("--shapes", nargs="+", choices=ld.SHAPES, default=ld.SHAPES)
    parser.add_argument("--split", choices=("fit", "held", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panel = {"fit": ld.FIT, "held": ld.HELD, "all": ld.FIT + ld.HELD}[args.split]
    for seed, shape in panel:
        if shape in args.shapes:
            settle(args.path, args.probe, seed, shape, direct=args.direct, food=args.food)
