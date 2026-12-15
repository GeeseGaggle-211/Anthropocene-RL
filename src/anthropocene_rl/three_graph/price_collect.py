"""Matched, public-only interpretations of the same latent price request."""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from . import union_collect as u

MODES = ("original", "wider", "marginal", "both")
GOODS = tuple(g for g in u.ld.d.GOODS if g != "AnimalFabric")
CAP = 16.0
LATENT = ("V", "N", "Floor")
COMPONENTS = {
    "Food": {"AnimalFood", "PlantFood", "AquaticFood"},
    "Cloth": {"Cloth", "AnimalFabric"},
}


def positions(view):
    """Sum only public balance edges for the focal first-turn controller."""
    links = defaultdict(set)
    for e in view.edges:
        if e.kind == u.c.Relation.DRAWS:
            links[e.source].add(e.target)
    positions = {}
    for c in view.candidates:
        if c.family != "value":
            continue
        item = view.entities[c.target].concept
        name = "Cloth" if item == "AnimalFabric" else item
        if name not in GOODS:
            raise ValueError("unexpected market")
        part = positions.setdefault(c.subject, {}).setdefault(name, {})
        for key in sorted(links[c.target]):
            account = view.entities[key]
            if (
                account.kind != u.ld.K.ACCOUNT
                or account.provenance != "owned"
                or account.concept in part
            ):
                raise ValueError("invalid public account")
            part[account.concept] = next(z.value for z in account.fields if z.name == "balance")
    result = {}
    for home, by_name in positions.items():
        result[home] = {}
        for name, parts in by_name.items():
            if set(parts) != COMPONENTS.get(name, {name}):
                raise ValueError("incomplete shared schedule")
            result[home][name] = math.fsum(max(0.0, q) for q in parts.values())
    return result


def policies(body):
    for plan in body["plans"]:
        who = "settlement:" + str(plan["Camp"])
        for price in plan["Intent"]["Labor"].get("TradeValues", []):
            yield who, price


def change(body, available, mode):
    if mode not in MODES:
        raise ValueError("unknown interpretation")
    out = copy.deepcopy(body)
    for home, q in policies(out):
        if not q["Exponential"] or q["K"] != 1 or q["N"] <= 0 or q["V"] < 0 or q.get("Offset", 0):
            raise ValueError("unrecognized schedule")
        x = available[home][q["Good"]]
        if mode in ("wider", "both"):
            q["N"] += x
        if mode in ("marginal", "both"):
            q["V"] *= math.exp(min(CAP, x / q["N"]))
    return out


def proposals(view, programs):
    available = positions(view)
    catalog = u.ld.Catalog(view)
    requests, memo, index = [], {}, []
    for program in programs:
        group = []
        for mode in MODES:
            body = change(program, available, mode)
            j = u.c.store(body, memo, requests)
            group.append(j)
        index.append(group)
    for request in requests:
        catalog.program(request, Counter())
    return requests, index


def verify(item, extra, brackets):
    if (
        item["native"] != extra["native"]
        or item["offered"] != extra["offered"]
        or len(extra["labels"]) + 1 != len(extra["outcomes"])
        or len(brackets) != len(item["requests"])
        or {v for options in brackets for v in options} != set(range(len(extra["labels"])))
    ):
        raise ValueError("different price panel")
    for i, g in enumerate(brackets):
        if len(g) != len(MODES):
            raise ValueError("incomplete matched prices")
        prior = item["labels"][i]
        if prior != extra["labels"][g[0]] or item["outcomes"][i + 1] != extra["outcomes"][g[0] + 1]:
            raise ValueError("literal replay mismatch")
        for j in g:
            y = extra["labels"][j]
            if any(prior[k] != y[k] for k in prior if k.startswith("first")):
                raise ValueError("future settlement altered publication")
            receipts = extra["outcomes"][j + 1]
            if receipts.get("2/trades", 0) != y["deliveries"] or receipts.get("1/trades", 0):
                raise ValueError("unexpected settlement date")
            for label in receipts:
                if (
                    label.startswith("2/imports/")
                    and label.split("/")[-1]
                    not in COMPONENTS.get(item["offered"], {item["offered"]}) | {item["offered"]}
                ) or (label.startswith("2/exports/") and label != "2/exports/Wood"):
                    raise ValueError("unexpected leg")


def file(path, seed, direct):
    return path / f"{'fresh' if direct else 'price'}-{seed}.gz"


def source(path, seed, direct):
    return u.filename(path.parent / "common", seed, direct)


def emit(path, probe, seed, direct=False, n=None, *, drafts=None):
    count = n or u.COUNT[seed]
    start = time.monotonic()
    cmd = ["dotnet", str(probe), "--union", str(seed), str(count)]
    with (
        gzip.open(drafts or source(path, seed, direct), "rt") as f,
        subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc,
        gzip.open(file(path, seed, direct), "xt", compresslevel=2) as output,
    ):
        try:
            for t in range(count):
                decision = json.loads(proc.stdout.readline())
                raw = json.loads(next(f))
                if decision != {k: raw[k] for k in ("t", "owner", "view")}:
                    raise ValueError("different public opening")
                programs, index = proposals(
                    u.c.Observation.decode(decision["view"]), raw["requests"]
                )
                print(
                    json.dumps(programs, separators=(",", ":"), allow_nan=False),
                    file=proc.stdin,
                    flush=True,
                )
                settled = json.loads(proc.stdout.readline())
                verify(raw, settled, index)
                data = dict(t=t, index=index, hash=u.c.pc.signature(programs), settled=settled)
                output.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
                if (t + 1) % 10 == 0 or t + 1 == count:
                    print(
                        seed, t + 1, len(programs), round(time.monotonic() - start, 2), flush=True
                    )
            if proc.stdout.readline() or proc.wait() != 0 or (n is None and f.readline()):
                raise ValueError("incomplete price run")
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=u.COUNT, default=list(u.COUNT))
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--local-drafts", action="store_true")
    args = parser.parse_args()
    if args.direct and args.seeds != [83]:
        parser.error("fresh orders use --seeds 83")
    if args.local_drafts and not args.direct:
        parser.error("local proposals require --direct")
    torch.set_num_threads(1)
    for seed in args.seeds:
        emit(
            args.path,
            args.probe,
            seed,
            direct=args.direct,
            drafts=u.filename(args.path, seed, True) if args.local_drafts else None,
        )
