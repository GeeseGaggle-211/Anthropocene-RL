"""Extend paired asking prices on the exact published orders, through resolution six."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import food_risk as risk
from . import redraw_probe as redraw

HORIZON = 6
STEPS = (2, 4, 6)
MODES = ("original", "closed", "modest", "strong")
DIRECT = tuple(redraw.source(k) for k in redraw.METHODS)
FIELDS = (
    "years",
    "people",
    "closingFood",
    "animals",
    "consumed",
    "starvation",
    "required",
    "food",
    "harvest",
    "slaughter",
    "imports",
    "exports",
    "deliveries",
    "births",
    "deaths",
    "daughters",
)
J = {k: i for i, k in enumerate(FIELDS)}
SNAPSHOT = ("people", "closingFood", "animals")
C = risk.c


def menu(record, direct):
    plans = record["requests"]
    view = C.Observation.decode(record["view"])
    expanded, groups, multiple = risk.expand(view, plans)
    if (
        not math.isclose(multiple, risk.STOCK[record["t"] % len(risk.STOCK)], rel_tol=1e-6)
        or groups != record["expansion"]
        or C.pc.signature(expanded) != record["signature"]
    ):
        raise ValueError("different price query")
    risk.verify(record["outcomes"], expanded, groups)
    if direct:
        if set(record["traces"]) != set(risk.mix.METHODS):
            raise ValueError("missing pricing rule")
        index = [record["traces"][k]["index"] for k in DIRECT]
    else:
        index = record["index"]
        if len(index) != len(C.PROFILES):
            raise ValueError("missing price profile")
    selection = np.array(groups)[index][:, [risk.MODES.index(k) for k in MODES]]
    ids, take = np.unique(selection, return_inverse=True)
    return [expanded[i] for i in ids], ids, take.reshape(selection.shape)


def path(row, earlier):
    if row["earlier"] != earlier:
        raise ValueError("different prefix result")
    series = np.asarray(row["path"], dtype=np.float64)
    n = len(series)
    if (
        series.shape != (n, len(FIELDS))
        or not 1 <= n <= HORIZON
        or not np.isfinite(series).all()
        or (series < -1e-7).any()
        or (series[:, J["years"]] <= 0).any()
        or (n < HORIZON and series[-1, J["people"]] != 0)
    ):
        raise ValueError("invalid economic continuation")
    for name, i in J.items():
        if name == "animals":
            continue
        v = series[min(n, 2) - 1, i] if name in SNAPSHOT else series[:2, i].sum()
        if not math.isclose(v, earlier[name], rel_tol=1e-7, abs_tol=1e-6):
            raise ValueError("two decisions do not reconcile")
    result = np.zeros((HORIZON, len(FIELDS)), dtype=series.dtype)
    result[:n] = series
    return result


def read(record, ids, take, settled):
    results = []
    native = []
    for ask, data, base in zip(risk.ASK, settled, record["outcomes"], strict=True):
        if data["ask"] != ask or len(data["labels"]) != len(ids):
            raise ValueError("wrong asking price or incomplete continuation")
        native.append(path(data["native"], base["native"]))
        offers = [
            path(item, base["labels"][j]) for j, item in zip(ids, data["labels"], strict=True)
        ]
        results.append(np.stack(offers)[take])
    return np.stack(results, axis=2), np.stack(native)


def source(directory, direct):
    return sorted(directory.glob(("fresh" if direct else "orders") + "-??-??.gz"))


def records(directory, direct, start, n):
    bands = len(risk.STOCK)
    offset = start * bands
    end = (start + n) * bands
    for f in source(directory, direct):
        first, count = (int(k) for k in f.stem.split("-")[1:])
        if first >= start + n or first + count <= start:
            continue
        with gzip.open(f, "rt") as src:
            for k in range(first * bands, (first + count) * bands):
                line = src.readline()
                if not start * bands <= k < end:
                    continue
                record = json.loads(line)
                if k != offset or record["t"] != k:
                    raise ValueError("different stock sequence")
                yield record
                offset += 1
            if src.readline():
                raise ValueError("surplus market records")
    if offset != end:
        raise ValueError("missing food-risk decisions")


def name(direct):
    return "fresh" if direct else "orders"


def collect(root, probe, start, n, direct, *, prior=None):
    if start < 0 or n <= 0 or start + n > risk.ROOTS:
        raise ValueError("invalid reserve starts")
    started = time.monotonic()
    output = root / f"{name(direct)}-{start:02d}-{n:02d}.npz"
    if output.exists():
        raise FileExistsError(output)
    cmd = ["dotnet", str(probe), "--reserves", str(start), str(n)]
    orders = []
    totals = []
    tags = []
    source_dir = prior or root.parent / "risk"
    with subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE, stdin=subprocess.PIPE) as proc:
        try:
            for old in records(source_dir, direct, start, n):
                query = json.loads(proc.stdout.readline())
                if set(query) != {"t", "owner", "view"} or any(
                    old[k] != v for k, v in query.items()
                ):
                    raise ValueError("different risk opening")
                proposals, ids, take = menu(old, direct)
                print(
                    json.dumps(proposals, separators=(",", ":"), allow_nan=False),
                    file=proc.stdin,
                    flush=True,
                )
                held = [json.loads(proc.stdout.readline()) for _ in risk.ASK]
                evaluated, native = read(old, ids, take, held)
                orders.append(evaluated)
                totals.append(native)
                tags.append(len(proposals))
                if (old["t"] + 1) % len(risk.STOCK) == 0:
                    print(
                        old["t"] // len(risk.STOCK),
                        sum(tags),
                        round(time.monotonic() - started, 1),
                        flush=True,
                    )
            if proc.stdout.readline() or proc.wait() != 0:
                raise ValueError("unexpected continuation data")
        finally:
            if proc.poll() is None:
                proc.terminate()
    result = dict(
        history=np.stack(orders),
        native=np.stack(totals),
        counts=np.array(tags),
        methods=np.array(DIRECT if direct else C.PROFILES),
        fields=np.array(FIELDS),
        stock=np.array(risk.STOCK),
        asks=np.array(risk.ASK),
        modes=np.array(MODES),
    )
    with output.open("xb") as file:
        np.savez_compressed(file, **result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--roots", type=int, default=risk.ROOTS)
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    collect(args.root, args.probe, args.start, args.roots, args.direct)
