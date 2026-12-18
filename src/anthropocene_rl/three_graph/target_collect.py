"""Change only herd targets in already submitted programs, including mobile programs as controls."""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import subprocess
import time
from collections import Counter
from itertools import islice
from pathlib import Path

import torch

from . import gate_pressure as gates
from . import relief_collect as base

f = base.f
c = base.c
m = f.mix
SOURCES = {
    "risk": (*m.FIXED, *("pooled_" + k for k in (*m.BASE, *m.LEARNED))),
    "pressure": tuple(k for k in gates.METHODS if "_linked_" in k),
}
ACTORS = tuple(name for group in SOURCES.values() for name in group)
TARGETS = ("original", "off", *(f"{i}/8" for i in range(9)))
COARSE = (0, 1, 2, 6, 8, 10)


def alter(order, count):
    result = copy.deepcopy(order)
    if not result["plans"]:
        return result
    (plan,) = result["plans"]
    x = plan["Intent"]
    x.pop("HerdTargetSet", None)
    x.pop("HerdTarget", None)
    if count is not None:
        if not isinstance(count, int) or count < 0:
            raise ValueError("invalid animal count")
        x.update(HerdTargetSet=True, HerdTarget=count)
    return result


def interventions(order, h):
    return [order, alter(order, None), *(alter(order, h * i // 8) for i in range(9))]


def menu(v, supplied):
    h = sum(base.herd(v))
    drafts, lookup, slots = [], {}, []
    for source, tags in SOURCES.items():
        group = supplied[source]
        for name in tags:
            body = group["requests"][group["traces"][name]["index"]]
            options = interventions(body, h)
            indices = [c.store(x, lookup, drafts) for x in options]
            if body["plans"] and len(set(indices[1:])) != 10:
                raise ValueError("missing feasible target")
            if not body["plans"] and len(set(indices)) != 1:
                raise ValueError("edited a mobile program")
            slots.append(indices)
    catalog = m.p.ld.Catalog(v)
    for order in drafts:
        catalog.program(order, Counter())
    return drafts, slots


def inputs(path, start, count):
    draws = {name: f.read_drafts(path.parent / name) for name in SOURCES}
    for t in range(3 * start, 3 * (start + count)):
        yield t, {k: raw[t] for k, raw in draws.items()}


def previous(path, start, count):
    def read(k):
        source = f.filename(path.parent / k, 0, f.ROOTS, True)
        with gzip.open(source, "rt") as stream:
            yield from islice(map(json.loads, stream), 3 * start, 3 * (start + count))

    for pair in zip(*(read(k) for k in SOURCES), strict=True):
        yield dict(zip(SOURCES, pair, strict=True))


def check(view, public, supplied):
    v = c.Observation.decode(view["view"])
    for key in SOURCES:
        choices = m.METHODS if key == "risk" else gates.METHODS
        f.publish(view, supplied[key], True, methods=choices)
    drafts, slots = menu(v, supplied)
    if (
        set(public) != {"outlook"}
        or len(public["outlook"]) != len(drafts)
        or any(len(a["plans"]) != len(z) for a, z in zip(drafts, public["outlook"], strict=True))
        or any(
            any(public["outlook"][j] != public["outlook"][ix[0]] for j in ix[1:]) for ix in slots
        )
    ):
        raise ValueError("inconsistent or nonpublic projection")
    return v, drafts, slots


def verify_pair(drafts, results):
    if tuple(t["ask"] for t in results) != f.ASK or any(
        len(t["labels"]) != len(drafts) for t in results
    ):
        raise ValueError("missing seller comparison")
    for side in results:
        for r in (side["native"], *side["labels"]):
            t = r["first"]
            if (
                t["imports"]
                or t["deliveries"]
                or min(r["paidWood"], r["animals"], r["closing"]) < 0
                or not math.isclose(sum(r["sources"].values()), t["harvest"], abs_tol=1e-6)
                or not math.isclose(t["required"] - t["consumed"], t["starvation"], abs_tol=1e-6)
            ):
                raise ValueError("invalid first result")
    pair = ([z["native"], *z["labels"]] for z in results)
    for lo, hi in zip(*pair, strict=True):
        if any(lo[k] != hi[k] for k in ("first", "animals", "sources")):
            raise ValueError("first receipt differs across asks")


def verify(view, supplied, slots, drafts, results, prior):
    verify_pair(drafts, results)
    for key, tags in SOURCES.items():
        old = prior[key]
        if any(old[k] != v for k, v in view.items()) or any(
            old[k] != supplied[key][k] for k in ("requests", "traces")
        ):
            raise ValueError("changed submission")
        for raw, baseline in zip(results, old["outcomes"], strict=True):
            if raw["native"]["both"] != baseline["native"]:
                raise ValueError("different native settlement")
            for name in tags:
                orig = old["traces"][name]["index"]
                prior_id = old["expansion"][orig][f.MODES.index("original")]
                replay_id = slots[ACTORS.index(name)][0]
                x = raw["labels"][replay_id]
                if (
                    drafts[replay_id] != old["requests"][orig]
                    or x["both"] != baseline["labels"][prior_id]
                    or not math.isclose(
                        x["paidWood"],
                        baseline["outcomes"][prior_id + 1].get("2/exports/Wood", 0),
                        abs_tol=1e-6,
                    )
                ):
                    raise ValueError("original order did not replay")


def file(path, t):
    return path / f"opening-{t}.gz"


def collect(path, probe, start, count):
    if start < 0 or count < 1 or start + count > f.ROOTS:
        raise ValueError("invalid inspection subset")
    path.mkdir(exist_ok=True, parents=True)
    now = time.monotonic()
    with subprocess.Popen(
        ["dotnet", str(probe), "--relief", str(start), str(count), "83"],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        try:
            total = 0
            for (t, supplied), baseline in zip(
                inputs(path, start, count), previous(path, start, count), strict=True
            ):
                view = json.loads(proc.stdout.readline())
                if view["t"] != t or view["owner"] != 2 or set(view) != {"t", "owner", "view"}:
                    raise ValueError("invalid opening")
                v = c.Observation.decode(view["view"])
                drafts, slots = menu(v, supplied)
                print(
                    json.dumps(drafts, separators=(",", ":"), allow_nan=False),
                    file=proc.stdin,
                    flush=True,
                )
                public = json.loads(proc.stdout.readline())
                _, sent, chosen = check(view, public, supplied)
                if sent != drafts or chosen != slots:
                    raise ValueError("changed proposals")
                results = [json.loads(proc.stdout.readline()) for _ in f.ASK]
                verify(view, supplied, slots, drafts, results, baseline)
                row = dict(
                    **view,
                    **public,
                    slots=slots,
                    signature=c.pc.signature(drafts),
                    outcomes=results,
                )
                with gzip.open(file(path, t), "xt", compresslevel=2) as dest:
                    json.dump(row, dest, separators=(",", ":"), allow_nan=False)
                total += 1
                if not (t + 1) % 3:
                    print(t // 3, len(drafts), round(time.monotonic() - now, 2), flush=True)
            if total != 3 * count or proc.stdout.readline() or proc.wait() != 0:
                raise ValueError("incomplete transfer series")
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=f.ROOTS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    collect(args.path, args.probe, args.start, args.count)
