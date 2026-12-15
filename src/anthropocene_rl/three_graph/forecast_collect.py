"""Fix the unseen proposals and public projections, then record outcomes separately."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from collections import Counter
from pathlib import Path

import torch

from . import gate_probe as g
from . import preview_data as d

m = d.mix
q = d.q
c = q.c
SOURCES = {"common": m.METHODS, "gate": tuple(g.METHODS)}
LEVELS = ("pooled", "common", "wide")
KEYS = (*m.FIXED, *("pooled_" + tag for tag in (*m.BASE, *m.LEARNED)))
METHODS = (*KEYS, *(tag for tag in m.METHODS if tag not in KEYS), *g.METHODS)
ENDS = (len(KEYS), len(m.METHODS), len(METHODS))


def raw(path, shape, direct=False):
    name = c.stem(83, shape, True) if direct else "drafts-" + shape
    with gzip.open(path / f"{name}.gz", "rt") as f:
        yield from map(json.loads, f)


def drafts(path, shape, direct=False):
    yield from zip(*(raw(path.parent / k, shape, direct) for k in SOURCES), strict=True)


def requests(view, meta, supplied, shape):
    table = {}
    for row, methods in zip(supplied, SOURCES.values(), strict=True):
        if any(row[k] != z for k, z in meta.items()) or set(row["traces"]) != set(methods):
            raise ValueError("incompatible proposed program")
        ids = {entry["index"] for entry in row["traces"].values()}
        if ids != set(range(len(row["requests"]))):
            raise ValueError("unindexed program")
        for tag in methods:
            table[tag] = row["requests"][row["traces"][tag]["index"]]
    programs, memo = [], {}
    positions = [c.store(table[k], memo, programs) for k in METHODS]
    sizes = [max(positions[:end]) + 1 for end in ENDS]
    # The reference only defines features. No native step or rival enters here.
    scripts, slots = q.choices(view, [], 83, shape, meta["t"], meta["owner"])
    reference = c.store(scripts[slots[q.REFERENCE]], memo, programs)
    catalog = m.p.ld.Catalog(view)
    for order in programs:
        catalog.program(order, Counter())
    index = dict(
        **meta, ref=reference, ids=positions, limits=sizes, signature=c.pc.signature(programs)
    )
    return programs, index


def filename(path, shape):
    return path / ("predictions-" + shape + ".gz")


def receipts(path, shape):
    return path / ("settled-" + shape + ".gz")


def command(probe, shape):
    prefix = ["dotnet", str(probe)]
    if shape == m.u.TOWN:
        return [*prefix, "--union-preview", "83", str(m.u.COUNT[83])]
    return [*prefix, "--landscape-preview", "83", shape, ",".join(map(str, m.p.ld.AGES)), "10"]


def collect(path, probe, shape):
    n = m.u.COUNT[83] if shape == m.u.TOWN else 10 * len(m.p.ld.AGES)
    with (
        subprocess.Popen(
            command(probe, shape), text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as proc,
        gzip.open(filename(path, shape), "xt", compresslevel=2) as f,
        gzip.open(receipts(path, shape), "xt", compresslevel=2) as archive,
    ):
        try:
            count = 0
            for pair in drafts(path, shape):
                public = json.loads(proc.stdout.readline())
                if set(public) != {"t", "owner", "view"}:
                    raise ValueError("non-public response")
                meta = dict(
                    t=public["t"], owner=public["owner"], view_hash=c.pc.signature(public["view"])
                )
                v = c.Observation.decode(public["view"])
                orders, entry = requests(v, meta, pair, shape)
                print(
                    json.dumps(orders, allow_nan=False, separators=(",", ":")),
                    file=proc.stdin,
                    flush=True,
                )
                record = json.loads(proc.stdout.readline())
                if set(record) != {"outlook"}:
                    raise ValueError("outcome exposed at decision")
                d.estimates(orders, record["outlook"], d.Ledger(v))
                print(
                    json.dumps(dict(**entry, **record), allow_nan=False, separators=(",", ":")),
                    file=f,
                )
                settled = json.loads(proc.stdout.readline())
                if "outlook" in settled or len(settled["observations"]) != len(orders):
                    raise ValueError("invalid first-production receipt")
                c.separate_food(settled)
                print(
                    json.dumps(dict(**entry, **settled), allow_nan=False, separators=(",", ":")),
                    file=archive,
                )
                count += 1
                if count % 8 == 0:
                    print(shape, count, entry["limits"], flush=True)
            if n != count or proc.stdout.readline() or proc.wait() != 0:
                raise ValueError("incomplete projection")
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", choices=m.INSPECT, default=m.INSPECT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for shape in args.shapes:
        collect(args.path, args.probe, shape)
