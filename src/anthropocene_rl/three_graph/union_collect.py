"""Additional public decisions with the same grammar and settlement as the map actors."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from . import anchored_collect as c
from . import landscape_data as ld

TOWN = "Towns"
COUNT = {73: 160, 79: 160, 83: 144}


def filename(path, seed, direct=False):
    return path / (c.stem(seed, TOWN, direct) + ".gz")


def check(raw):
    n = len(raw["requests"])
    if (
        not n
        or len(raw["labels"]) != n
        or len(raw["execution"]) != n
        or len(raw["outcomes"]) != n + 1
    ):
        raise ValueError("invalid town receipt count")
    for y, a in zip((raw["native"], *raw["labels"]), raw["outcomes"], strict=True):
        if a.get("1/trades", 0) or a.get("2/trades", 0) != y["deliveries"]:
            raise ValueError("price settlement at wrong date")
        for k in ("imports", "exports"):
            if a.get("2/" + k + "/Food", 0) != y[k]:
                raise ValueError("missing food trade")
        if not y["people"] >= 0 or y["initial"] <= 0:
            raise ValueError("bad population")
    if "index" in raw and (
        len(raw["index"]) != len(c.PROFILES) or set(raw["index"]) != set(range(n))
    ):
        raise ValueError("wrong set of proposals")


def settle(path, probe, seed, *, direct=False, n=None, zero=False, source=None, food=False):
    if food and zero:
        raise ValueError("food replays use ordinary slots")
    if zero and direct:
        raise ValueError("the zero-slot control receives only the shared exploratory orders")
    if direct and seed != 83:
        raise ValueError("unexpected deployment")
    count = n or COUNT[seed]
    start = time.monotonic()
    tag = c.stem(seed, TOWN, direct)
    owner = 0 if zero else 2
    cmd = ["dotnet", str(probe), "--union-zero" if zero else "--union", str(seed), str(count)]
    if food:
        cmd[2] = "--union-food"
    with (
        gzip.open(path / f"drafts-{TOWN}.gz", "rt") if direct else nullcontext() as menus,
        gzip.open(filename(source or path, seed), "rt") if direct else nullcontext() as original,
        subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc,
        gzip.open(filename(path, seed, direct), "xt", compresslevel=2) as file,
    ):
        try:
            for i in range(count):
                view = json.loads(proc.stdout.readline())
                if set(view) != {"t", "owner", "view"} or (view["t"], view["owner"]) != (i, owner):
                    raise ValueError("different public query")
                key = c.pc.signature(view["view"])
                # The focal village retains the same random stream in both
                # controller slots, before its submitted orders are settled.
                if direct:
                    menu = json.loads(menus.readline())
                    prior = json.loads(original.readline())
                    if (
                        menu["view_hash"] != key
                        or view["view"] != prior["view"]
                        or any(item["t"] != i or item["owner"] != owner for item in (menu, prior))
                    ):
                        raise ValueError("different town")
                else:
                    menu = c.propose(dict(view, owner=0), seed, TOWN)
                print(
                    json.dumps(menu["requests"], allow_nan=False, separators=(",", ":")),
                    file=proc.stdin,
                    flush=True,
                )
                result = json.loads(proc.stdout.readline())
                if food:
                    c.separate_food(result)
                if direct and any(
                    result[k] != prior[k]
                    for k in ("panel", "species", "offered", "native", "nativeExecution")
                ):
                    raise ValueError("different settlement")
                raw = {**view, "view_hash": key, **menu, **result}
                check(raw)
                ld.decode(raw)
                file.write(json.dumps(raw, allow_nan=False, separators=(",", ":")) + "\n")
                if (i + 1) % 10 == 0 or i + 1 == count:
                    print(tag, i + 1, round(time.monotonic() - start, 1), flush=True)
            if direct and (menus.readline() or original.readline()):
                raise ValueError("excess deployment rows")
            if proc.stdout.readline() or proc.wait() != 0:
                raise ValueError("extra decisions or incomplete process")
        finally:
            if proc.poll() is None:
                proc.terminate()


def towns(path, seed, *, direct=False, n=None, zero=False):
    with gzip.open(filename(path, seed, direct), "rt") as f:
        for i in range(n or COUNT[seed]):
            raw = json.loads(next(f))
            if (
                raw["t"] != i
                or raw["owner"] != (0 if zero else 2)
                or c.pc.signature(raw["view"]) != raw["view_hash"]
            ):
                raise ValueError("unordered town decisions")
            check(raw)
            yield ld.decode(raw), raw
        if f.readline():
            raise ValueError("extra town decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=COUNT, default=list(COUNT))
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--food", action="store_true")
    parser.add_argument("--zero", action="store_true")
    parser.add_argument("--town-source", type=Path)
    parser.add_argument("--shapes", nargs="+", choices=(TOWN, *ld.SHAPES), default=[TOWN])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for shape in args.shapes:
        if shape == TOWN:
            for seed in args.seeds:
                settle(
                    args.path,
                    args.probe,
                    seed,
                    direct=args.direct,
                    zero=args.zero,
                    source=args.town_source,
                    food=args.food,
                )
        elif args.direct and args.seeds == [83]:
            c.settle(args.path, args.probe, 83, shape, direct=True, food=args.food)
        else:
            parser.error("map draws require --direct --seeds 83")
