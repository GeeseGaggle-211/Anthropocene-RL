"""Identical full-grammar orders facing different, unannounced food prices."""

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

from . import price_collect as price
from . import union_probe as mix

ROOTS = 48
STOCK = (0.15, 1.25, 6.0)
ASK = (0.35, 2.2)
MODES = ("original", "both", "closed", "provisional", "modest", "strong")
SHAPE = "FoodPressure"
c = price.u.c


def changed(body, available, mode):
    if mode in ("original", "both"):
        return price.change(body, available, mode)
    if mode not in MODES:
        raise ValueError("unknown food intervention")
    result = copy.deepcopy(body)
    for plan in result["plans"]:
        labor = plan["Intent"]["Labor"]
        exposed = {"Food", "Wood"}
        kept = [x for x in labor.pop("TradeValues", []) if x["Good"] not in exposed]
        if mode != "provisional":
            who = "settlement:" + str(plan["Camp"])
            for good, n, v in (
                ("Wood", 38.0, 1.0),
                ("Food", 1600.0, 0.8 if mode == "modest" else 4.0),
            ):
                v0 = 0.0 if mode == "closed" else v * math.exp(available[who][good] / n)
                floor = 100000.0 if mode == "closed" or good == "Food" else 0.0
                kept.append(dict(Good=good, V=v0, N=n, Exponential=True, K=1.0, Floor=floor))
        if kept:
            labor["TradeValues"] = kept
    return result


def expand(view, requests):
    stock = price.positions(view)
    catalog = price.u.ld.Catalog(view)
    rate = next(
        price.u.ld.d.measures(e)["consumption"]
        for e in view.entities.values()
        if e.kind == price.u.ld.K.SOCIETY
    )
    multiple = sum(x["Food"] for x in stock.values()) / (catalog.population * rate)
    menu, index, memo = [], [], {}
    for body in requests:
        ids = []
        for mode in MODES:
            alt = changed(body, stock, mode)
            ids.append(c.store(alt, memo, menu))
        index.append(ids)
    for alt in menu:
        catalog.program(alt, Counter())
    return menu, index, multiple


def verify(outputs, requests, index):
    if len(outputs) != len(ASK) or set(j for g in index for j in g) != set(range(len(requests))):
        raise ValueError("incomplete paired experiment")

    def same(x):
        return {k: v for k, v in x.items() if k.startswith("first") or k == "initial"}

    base = outputs[0]
    ref = [same(y) for y in (base["native"], *base["labels"])]
    for report in outputs:
        price.u.check(dict(report, requests=requests))
        if (
            report["offered"] != "Food"
            or base["panel"] != report["panel"]
            or base["species"] != report["species"]
            or [same(y) for y in (report["native"], *report["labels"])] != ref
        ):
            raise ValueError("hidden valuation affected first decision")
        for group in index:
            if len(group) != len(MODES) or any(ref[j + 1] != ref[group[0] + 1] for j in group):
                raise ValueError("different publication conditions")
            if (
                report["labels"][group[MODES.index("closed")]]["deliveries"]
                and requests[group[0]]["plans"]
            ):
                raise ValueError("barter despite explicit closure")
        for y, r in zip([report["native"], *report["labels"]], report["outcomes"], strict=True):
            if y["exports"] or any(
                (k.startswith("2/exports/") and k != "2/exports/Wood")
                or (k.startswith("2/imports/") and k != "2/imports/Food")
                for k in r
            ):
                raise ValueError("unrelated trade")
            if min(y["consumed"], y["people"], y["starvation"]) < 0:
                raise ValueError("negative physical quantity")


def filename(path, start, n, direct):
    return path / f"{'fresh' if direct else 'orders'}-{start:02d}-{n:02d}.gz"


def command(probe, start, n):
    if start < 0 or n < 1 or start + n > ROOTS:
        raise ValueError("unsupported inspection range")
    return ["dotnet", str(probe), "--food-risk", str(start), str(n)]


def openings(probe):
    with subprocess.Popen(
        [*command(probe, 0, ROOTS), "views"], text=True, stdout=subprocess.PIPE
    ) as proc:
        public = list(map(json.loads, proc.stdout))
        if proc.wait() != 0 or len(public) != len(STOCK) * ROOTS:
            raise ValueError("incomplete food state set")
    for i, v in enumerate(public):
        if v["t"] != i or v["owner"] != 2 or set(v) != {"t", "owner", "view"}:
            raise ValueError("not an ordinary trading town")
        v["t"] = i // len(STOCK)  # couple the random streams of stock siblings
    return public


def draft(path, probe):
    mix.generate_for(path.parent / "common", {SHAPE: openings(probe)}, path)


def read_drafts(path):
    with gzip.open(path / f"drafts-{SHAPE}.gz", "rt") as f:
        result = list(map(json.loads, f))
    if len(result) != len(STOCK) * ROOTS:
        raise ValueError("missing direct actions")
    return result


def publish(v, decision, direct, *, methods=mix.METHODS):
    logical = dict(v, t=v["t"] // len(STOCK))
    if direct:
        if (
            decision["view_hash"] != c.pc.signature(v["view"])
            or decision["t"] != logical["t"]
            or decision["owner"] != v["owner"]
            or set(decision["traces"]) != set(methods)
        ):
            raise ValueError("different direct query")
        return {k: decision[k] for k in ("traces", "requests")}
    return c.propose(logical, 83, SHAPE)


def collect(path, probe, start, n, direct=False, *, methods=mix.METHODS):
    then = time.monotonic()
    draws = read_drafts(path) if direct else None
    with (
        subprocess.Popen(
            command(probe, start, n), text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as proc,
        gzip.open(filename(path, start, n, direct), "xt", compresslevel=2) as out,
    ):
        try:
            for t in range(start * len(STOCK), (start + n) * len(STOCK)):
                v = json.loads(proc.stdout.readline())
                if v["t"] != t or v["owner"] != 2 or set(v) != {"t", "owner", "view"}:
                    raise ValueError("missing risk opening")
                menu = publish(v, draws[t] if direct else None, direct, methods=methods)
                programs, index, multiple = expand(
                    c.Observation.decode(v["view"]), menu["requests"]
                )
                if not math.isclose(multiple, STOCK[t % len(STOCK)], rel_tol=1e-6):
                    raise ValueError(f"opening stock {multiple}")
                print(
                    json.dumps(programs, separators=(",", ":"), allow_nan=False),
                    file=proc.stdin,
                    flush=True,
                )
                outputs = [json.loads(proc.stdout.readline()) for _ in ASK]
                verify(outputs, programs, index)
                record = dict(
                    **v,
                    **menu,
                    expansion=index,
                    signature=c.pc.signature(programs),
                    outcomes=outputs,
                )
                print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=out)
                if (t + 1) % len(STOCK) == 0:
                    print(
                        "root",
                        t // len(STOCK),
                        len(programs),
                        round(time.monotonic() - then, 2),
                        flush=True,
                    )
            if proc.stdout.readline() or proc.wait() != 0:
                raise ValueError("incomplete paired risk stream")
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("stage", choices=("orders", "draft", "fresh"))
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--roots", type=int, default=ROOTS)
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.stage == "draft":
        draft(a.path, a.probe)
    else:
        collect(a.path, a.probe, a.start, a.roots, a.stage == "fresh")
