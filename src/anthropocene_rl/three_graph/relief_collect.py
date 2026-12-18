"""Herd targets and matched workforces at a range of initial reserves."""

from __future__ import annotations

import argparse
import copy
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

from . import food_risk as f
from . import preview_collect as q

c = q.c
FIT = (0.3, 1.0, 4.0)
HELD = f.STOCK
KINDS = ("goat", "antelope", "cattle", "bison", "camel", "horse")
ROLES = ("continue", "Farmer", "Gatherer", "Herder", "Fisher")
TARGETS = ("off", "current", "three_quarters", "half", "zero")
PRICE = ("closed", "strong")
SLOTS = (
    *(k + "/" + t for k in ROLES for t in TARGETS),
    *(k + "/" + t for k in PRICE for t in ("off", "half")),
)


def herd(view):
    counts = Counter()
    for e in view.edges:
        if e.kind != c.Relation.OWNS:
            continue
        entity = view.entities[e.target]
        if entity.kind != q.prices.u.ld.K.HERD:
            continue
        if entity.concept not in KINDS or entity.provenance != "owned":
            raise ValueError("unknown herd")
        counts[entity.concept] += entity.feature("count", "animals")[0]
    if sum(counts.values()) < 1 or any(int(z) != z for z in counts.values()):
        raise ValueError("no visible animals")
    return tuple(int(counts[k]) for k in KINDS)


def menu(view, seed, i):
    h = sum(herd(view))
    cutoffs = (None, h, (3 * h) // 4, h // 2, 0)
    key = hashlib.sha256(f"relief/crew/{seed}/{i}".encode()).digest()
    base = q.services.frame(view, key)
    plans = [x[q.REFERENCE] for x in q.services.programs(view, base)]
    if len(plans) != 1:
        raise ValueError("expected a single settlement")
    ref = dict(base, plans=plans)
    rate = (0.05 if key[0] < 128 else 0.2) if seed == 83 else 0.1
    choices = {}
    for role in ROLES:
        body = ref if role == ROLES[0] else q.labor(view, ref, role, rate)
        for name, target in zip(TARGETS, cutoffs, strict=True):
            program = copy.deepcopy(body)
            intent = program["plans"][0]["Intent"]
            intent.pop("HerdTargetSet", None)
            intent.pop("HerdTarget", None)
            if target is not None:
                intent.update(HerdTargetSet=True, HerdTarget=target)
            choices[role + "/" + name] = program
    stock = q.prices.positions(view)
    for mode in PRICE:
        for target in ("off", "half"):
            choices[mode + "/" + target] = f.changed(choices["continue/" + target], stock, mode)
    catalog = q.prices.u.ld.Catalog(view)
    proposals, lookup = [], {}
    slots = {k: c.store(choices[k], lookup, proposals) for k in SLOTS}
    for x in proposals:
        catalog.program(x, Counter())
    return proposals, slots


def check(row, seed):
    v = c.Observation.decode(row["view"])
    i = row["t"] // 3
    observed = tuple(k for k, n in zip(KINDS, herd(v), strict=True) if n > 0)
    if observed != species(seed, i):
        raise ValueError("opening species differs from assigned species")
    proposals, slots = menu(v, seed, row["t"] // 3)
    if (
        c.pc.signature(proposals) != row["signature"]
        or slots != row["slots"]
        or len(row["outlook"]) != len(proposals)
        or tuple(s["ask"] for s in row["outcomes"]) != f.ASK
    ):
        raise ValueError("submitted alternative changed")
    if len(set(slots.values())) != len(proposals):
        raise ValueError("unreferenced proposal")
    for role in ROLES:
        if len({slots[role + "/" + k] for k in TARGETS}) != len(TARGETS):
            raise ValueError("missing target")
        for target in TARGETS:
            if row["outlook"][slots[role + "/" + target]] != row["outlook"][slots[role + "/off"]]:
                raise ValueError("official outlook now estimates the target")
    for side in row["outcomes"]:
        if len(side["labels"]) != len(proposals):
            raise ValueError("missing resolution")
        for mode in PRICE:
            for target in ("off", "half"):
                a = side["labels"][slots[mode + "/" + target]]
                b = side["labels"][slots["continue/" + target]]
                if any(a[k] != b[k] for k in ("first", "animals", "sources")):
                    raise ValueError("price response before exchange")
    left, right = ([s["native"], *s["labels"]] for s in row["outcomes"])
    for a, b in zip(left, right, strict=True):
        if any(a[k] != b[k] for k in ("first", "animals", "sources")):
            raise ValueError("information from the next supplier")
        for z in (a, b):
            t = z["first"]
            if (
                t["people"] != z["both"]["firstPeople"]
                or t["food"] != z["both"]["firstFood"]
                or t["imports"]
                or t["deliveries"]
                or t["required"] <= 0
                or min(z["paidWood"], z["animals"], z["closing"]) < 0
                or not math.isclose(sum(z["sources"].values()), t["harvest"], abs_tol=1e-6)
                or not math.isclose(t["required"] - t["consumed"], t["starvation"], abs_tol=1e-6)
            ):
                raise ValueError("inconsistent settlement")
    return v, proposals


def species(seed, root):
    if seed == 83:
        return (*((k,) for k in KINDS), ("cattle", "bison"), ("goat", "antelope"))[(root // 3) % 8]
    if seed not in (73, 79):
        raise ValueError("unknown fit stream")
    return (KINDS[(root + root // 6 + (2 if seed == 79 else 0)) % 6],)


def file(path, seed):
    return path / f"response-{seed}.gz"


def collect(path, probe, seed, *, n=f.ROOTS, reference=False):
    if seed not in (*c.d.TRAINING, 83) or not 1 <= n <= f.ROOTS:
        raise ValueError("unknown reserve panel")
    start = time.monotonic()
    command = ["dotnet", str(probe), "--relief", "0", str(n), str(seed)]
    with (
        (
            gzip.open(f.filename(path.parent / "risk", 0, f.ROOTS, True), "rt")
            if reference and seed == 83
            else nullcontext()
        ) as source,
        subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc,
        gzip.open(file(path, seed), "xt", compresslevel=2) as stream,
    ):
        try:
            for t in range(3 * n):
                v = json.loads(proc.stdout.readline())
                if v["t"] != t or v["owner"] != 2 or set(v) != {"owner", "t", "view"}:
                    raise ValueError("different reserve opening")
                view = c.Observation.decode(v["view"])
                proposals, slots = menu(view, seed, t // 3)
                print(
                    json.dumps(proposals, allow_nan=False, separators=(",", ":")),
                    file=proc.stdin,
                    flush=True,
                )
                public = json.loads(proc.stdout.readline())
                if set(public) != {"outlook"}:
                    raise ValueError("receipt in decision inputs")
                outcomes = [json.loads(proc.stdout.readline()) for _ in f.ASK]
                row = dict(
                    **v,
                    **public,
                    slots=slots,
                    signature=c.pc.signature(proposals),
                    outcomes=outcomes,
                )
                check(row, seed)
                if source:
                    prior = json.loads(next(source))
                    if any(v[k] != prior[k] for k in v) or any(
                        a["native"]["both"] != b["native"]
                        for a, b in zip(outcomes, prior["outcomes"], strict=True)
                    ):
                        raise ValueError("different original reserve case")
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
                if (t + 1) % 3 == 0:
                    print(
                        seed, t // 3, len(proposals), round(time.monotonic() - start, 1), flush=True
                    )
            if (
                proc.stdout.readline()
                or proc.wait() != 0
                or (source and n == f.ROOTS and source.readline())
            ):
                raise ValueError("incomplete reserve series")
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[73, 79, 83])
    parser.add_argument("--limit", type=int, default=f.ROOTS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        collect(args.path, args.probe, seed, n=args.limit, reference=True)
