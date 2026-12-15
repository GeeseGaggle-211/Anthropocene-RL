"""Hold orders fixed and audit the reserved player slot's exchange opportunities."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import landscape_data as ld
from . import opportunity_data as d
from . import rolling_market as live
from . import union_collect as u
from . import wego_probe as w

MARKET = (
    "local",
    "received",
    "paid",
    "exchange",
    "slaughter",
    "shortage",
    "people",
    "animals",
    "food",
    "purchase",
    "sold",
)
TOWN = (
    "initial",
    "firstPeople",
    "firstFood",
    "firstHarvest",
    "deliveries",
    "imports",
    "exports",
    "harvest",
    "food",
    "consumed",
    "people",
    "mastery",
    "sites",
)
TALLY = ("trades", "buy", "sell", "traction", "fish", "lake", "marine", "wild", "husbandry")


def map_draws(path, probe, seed, shape):
    samples = [x for x in ld.read(path.parent / "live", seed, shape) if x["owner"] == 0]
    times = ",".join(str(x["t"]) for x in samples)
    if not times:
        return
    cmd = ["dotnet", str(probe), "--participation", "map", str(seed), shape, times]
    with (
        subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc,
        gzip.open(path / f"{seed}-{shape}.gz", "xt") as file,
    ):
        try:
            for q in samples:
                row = json.loads(proc.stdout.readline())
                if row["t"] != q["t"] or row["id"] <= 0:
                    raise ValueError("wrong opening")
                # Bind the unchanged requests against the new public candidate
                # catalog before sending. A missing target is an error.
                table = ld.Catalog(ld.Observation.decode(row["view"]))
                for request in q["requests"]:
                    table.program(request, Counter())
                print(
                    json.dumps(q["requests"], separators=(",", ":"), allow_nan=False),
                    file=proc.stdin,
                    flush=True,
                )
                outcome = json.loads(proc.stdout.readline())
                if outcome["t"] != q["t"] or len(outcome["direct"]) != len(q["labels"]):
                    raise ValueError("truncated remapped panel")
                data = dict(
                    old=[q["native"], *q["labels"]],
                    new=[outcome["native"], *outcome["direct"]],
                    slot=row["id"],
                    same=row["view"] == q["view"],
                    t=q["t"],
                )
                print(json.dumps(data, separators=(",", ":"), allow_nan=False), file=file)
                print(seed, shape, q["t"], data["same"], flush=True)
            if proc.stdout.readline() or proc.wait() != 0:
                raise ValueError("incomplete map audit")
        finally:
            if proc.poll() is None:
                proc.terminate()


def market(y):
    return [y["land"] + y["products"] + y["fish"] if k == "local" else y[k] for k in MARKET]


def markets(path):
    native, direct, groups, count, unchanged = [], [], [], [], []
    for panel, n in d.PARTITIONS.items():
        source = path.parent / f"83-{panel}.jsonl"
        with source.open() as previous, gzip.open(path / f"{panel}.jsonl.gz", "rt") as f:
            total = 0
            for i, (a, b) in enumerate(
                zip(map(json.loads, previous), map(json.loads, f), strict=True)
            ):
                if a["index"] != i or b["i"] != i or a["good"] != b["good"]:
                    raise ValueError("different market state")
                native.append([market(a["native"]), market(b["automatic"])])
                same = 0
                for row, alternate in zip(a["branches"], b["direct"], strict=True):
                    same += row["y"] == alternate
                    direct.append([market(row["y"]), market(alternate)])
                unchanged.append(same)
                count.append(len(b["direct"]))
                groups.append((panel, d.GOODS[a["good"]], b["same"], a["native"] == b["automatic"]))
                total += 1
            if total != n:
                raise ValueError("wrong market size")
    return dict(
        market_native=np.array(native),
        market_direct=np.array(direct),
        market_size=np.array(count),
        market_unchanged=np.array(unchanged),
        **{
            k: np.array(v)
            for k, v in zip(
                ("panel", "offered", "same_view", "same_native"),
                zip(*groups, strict=True),
                strict=True,
            )
        },
    )


def history(path, n=live.OPENINGS):
    raw = np.zeros((live.PERIODS, n, 2, 2, len(MARKET)))
    with gzip.open(path / "rolling.jsonl.gz", "rt") as f:
        for i in range(n):
            for side in (0, 1):
                for t in range(live.PERIODS):
                    row = json.loads(next(f))
                    if (row["i"], row["side"], row["t"]) != (i, side, t):
                        raise ValueError("wrong repeated publication")
                    raw[t, i, side] = [market(row[k]) for k in ("old", "current")]
        if f.readline():
            raise ValueError("extra repeated decisions")
    return raw


def physical(old, new):
    return [[q[k] for k in TOWN] for q in (old, new)]


def maps(path):
    n, size, same, origins = [], [], [], []
    for seed, shape in (*ld.FIT, *ld.HELD):
        with gzip.open(path / f"{seed}-{shape}.gz", "rt") as f:
            for x in map(json.loads, f):
                origins.append((seed, ld.SHAPES.index(shape), x["t"], x["slot"]))
                same.append(x["same"])
                size.append(len(x["old"]))
                n.extend([physical(a, b) for a, b in zip(x["old"], x["new"], strict=True)])
    return dict(
        map_outcomes=np.array(n),
        map_origins=np.array(origins),
        map_counts=np.array(size),
        map_same=np.array(same),
    )


def town_pair(old, new):
    for key in ("t", "index", "view", "panel", "species", "offered", "requests", "view_hash"):
        if old[key] != new[key]:
            raise ValueError("not the same town decision")
    if (old["owner"], new["owner"]) != (0, 2):
        raise ValueError("unexpected controllers")
    labels = [
        physical(a, b)
        for a, b in zip(
            [old["native"], *old["labels"]], [new["native"], *new["labels"]], strict=True
        )
    ]
    records = np.array(
        [
            [[q.get(f"{i}/{k}", 0) for i in (1, 2) for k in TALLY] for q in pair]
            for pair in zip(old["outcomes"], new["outcomes"], strict=True)
        ]
    )
    return labels, records


def towns(path):
    outcomes, stats, meta = [], [], []
    for seed in u.COUNT:
        with (
            gzip.open(u.filename(path.parent / "union", seed), "rt") as original,
            gzip.open(u.filename(path.parent / "common", seed), "rt") as ordinary,
        ):
            for old, new in zip(map(json.loads, original), map(json.loads, ordinary), strict=True):
                x, q = town_pair(old, new)
                outcomes.extend(x)
                stats.extend(q)
                meta.append((seed, old["offered"], len(x)))
    return dict(
        town_outcomes=np.array(outcomes),
        town_aux=np.array(stats),
        **{
            k: np.array(v)
            for k, v in zip(
                ("town_seed", "town_good", "town_counts"), zip(*meta, strict=True), strict=True
            )
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("mode", choices=("maps", "wego"))
    parser.add_argument("--probe", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == "maps":
        for seed, shape in (*ld.FIT, *ld.HELD):
            map_draws(args.path, args.probe, seed, shape)
    else:
        w.run(args.path, args.probe, ld.SHAPES, w.AGES, ["native"], w.STEPS, "auto")
