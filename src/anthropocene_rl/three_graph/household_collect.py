"""Fresh endowments and unmodified direct proposals, paired across herd retention targets."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import time
from pathlib import Path

import torch

from . import target_collect as c

f = c.f
ROOTS = 24
N = ROOTS * len(f.STOCK)
SHAPE = "FreshHouseholds"
signature = c.c.pc.signature


def command(probe, mode, start=0, n=ROOTS):
    if start < 0 or n < 1 or start + n > ROOTS or mode not in ("views", "targets", "follow"):
        raise ValueError("fresh inspection only")
    return ["dotnet", str(probe), "--household", str(start), str(n), mode]


def opening(q, t):
    if set(q) != {"t", "owner", "view"} or q["owner"] != 2 or q["t"] != t:
        raise ValueError("different household")


def public(probe):
    with subprocess.Popen(command(probe, "views"), text=True, stdout=subprocess.PIPE) as proc:
        rows = list(map(json.loads, proc.stdout))
        if proc.wait() != 0 or len(rows) != N:
            raise ValueError("missing public opening")
    for t, q in enumerate(rows):
        opening(q, t)
        q["t"] = t // len(f.STOCK)
    return rows


def audit(path, views):
    keys = [signature(x["view"]) for x in views]
    old = {}
    for seed in (73, 79, 83):
        with gzip.open(c.base.file(path.parent / "returns", seed), "rt") as reader:
            old[seed] = {signature(json.loads(line)["view"]) for line in reader}
    if len(set(keys)) != N or any(set(keys) & history for history in old.values()):
        raise ValueError("repeated public starting state")
    return keys


def generate(path, probe, kind):
    rows = public(probe)
    keys = audit(path, rows)
    folder = path / kind
    folder.mkdir(exist_ok=True)
    print(kind, len(keys), signature(keys), flush=True)
    if kind == "risk":
        c.m.generate_for(path.parent / "common", {SHAPE: rows}, folder)
    elif kind == "pressure":
        c.gates.actor.draft(
            path.parent / "gate", [SHAPE], supplied={SHAPE: rows}, destination=folder
        )
    else:
        raise ValueError("unknown direct actor")


def drafts(path, k):
    return path / k / f"drafts-{SHAPE}.gz"


def proposals(path):
    rows = {}
    for k in c.SOURCES:
        with gzip.open(drafts(path, k), "rt") as stream:
            items = list(map(json.loads, stream))
        if len(items) != N:
            raise ValueError("incomplete fresh orders")
        rows[k] = items
    for i in range(N):
        yield {k: items[i] for k, items in rows.items()}


def inspect(raw, supplied, t):
    q = {k: raw[k] for k in ("t", "owner", "view")}
    opening(q, t)
    view, orders, slots = c.check(q, {"outlook": raw["outlook"]}, supplied)
    if raw["slots"] != slots or raw["signature"] != signature(orders):
        raise ValueError("different held action")
    c.verify_pair(orders, raw["outcomes"])
    return view, orders, slots


def read(path):
    for t, submitted in enumerate(proposals(path)):
        with gzip.open(c.file(path, t), "rt") as stream:
            raw = json.load(stream)
        v, orders, slots = inspect(raw, submitted, t)
        yield (v, orders, raw["outlook"]), slots, raw["outcomes"]


def collect(path, probe, start, n):
    when = time.monotonic()
    submitted = list(proposals(path))
    with subprocess.Popen(
        command(probe, "targets", start, n),
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        try:
            for t in range(3 * start, 3 * (start + n)):
                at = c.file(path, t)
                q = json.loads(proc.stdout.readline())
                opening(q, t)
                v = c.c.Observation.decode(q["view"])
                orders, slots = c.menu(v, submitted[t])
                print(
                    json.dumps(orders, separators=(",", ":"), allow_nan=False),
                    file=proc.stdin,
                    flush=True,
                )
                out = json.loads(proc.stdout.readline())
                if set(out) != {"outlook"}:
                    raise ValueError("privileged decision input")
                results = [json.loads(proc.stdout.readline()) for _ in f.ASK]
                raw = dict(**q, **out, slots=slots, signature=signature(orders), outcomes=results)
                inspect(raw, submitted[t], t)
                with gzip.open(at, "xt", compresslevel=2) as stream:
                    json.dump(raw, stream, separators=(",", ":"), allow_nan=False)
                print(t, len(orders), round(time.monotonic() - when, 2), flush=True)
            if proc.stdout.readline() or proc.wait() != 0:
                raise ValueError("incomplete forecast panel")
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("mode", choices=(*c.SOURCES, "targets"))
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=ROOTS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == "targets":
        collect(args.path, args.probe, args.start, args.count)
    else:
        generate(args.path, args.probe, args.mode)
