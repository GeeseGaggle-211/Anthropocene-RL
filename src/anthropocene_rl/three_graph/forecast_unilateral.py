"""Change just one owner's whole program at each frozen joint decision."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
import time
from pathlib import Path

from . import forecast_openings as op
from . import movement_data as md
from . import rival_collect as rivals

w = op.w
pc = op.w.pc
KEY = "forecast-unilateral"


def union(a, b):
    keys = {}
    menu = []
    indices = []
    for cell in (a, b):
        seen = []
        for order in cell["orders"]:
            key = md.unordered(order)
            index = keys.setdefault(key, len(menu))
            if index == len(menu):
                menu.append(order)
            if pc.signature(order) != pc.signature(menu[index]):
                raise ValueError("ambiguous serialization")
            seen.append(index)
        if len(set(seen)) != len(seen):
            raise ValueError("duplicate alternative")
        indices.append(seen)
    return menu, indices


def reference(out):
    roots = [r for r in op.wr.load(out / "wego.json.gz") if r["name"] == "native"]
    return {(r["origin"]["shape"], r["origin"]["t"]): r for r in roots}


def request(a, b, fingerprint):
    if a["owner"] != b["owner"]:
        raise ValueError("changed focal owner")
    menu, indices = union(a, b)
    return dict(owner=a["owner"], menu=menu, rivals=None, fingerprint=fingerprint), indices


def verify(result, trial, native, population):
    if (
        result["owner"] != trial["owner"]
        or result["key"] != pc.signature(trial)
        or len(result["alternatives"]) != len(trial["menu"])
    ):
        raise ValueError("different owner or submitted program")
    first = native["intervals"][0]
    if any(first[k] != v for k, v in result["native"]["first"].items() if k != "localTrades"):
        raise ValueError("native opening did not reproduce")
    for answer in (result["native"], *result["alternatives"]):
        y = answer["y"]
        if (
            y["initial"] != population
            or y["firstPeople"] < 0
            or y["people"] < 0
            or not math.isclose(
                y["firstYears"] * native["origin"]["DaysPerYear"],
                answer["first"]["Duration"],
                rel_tol=1e-12,
            )
            or first["StartDays"] != answer["first"]["StartDays"]
            or first["Duration"] != answer["first"]["Duration"]
        ):
            raise ValueError("unexpected calendar or constituency")


def state(path, left, right, native):
    shape, t = op.indices(left)[0]
    frame = rivals.snapshot(path.parent / "rivals", shape, t)
    if (
        left["origin"] != right["origin"]
        or left["origin"] != native["origin"]
        or left["origin"]["sha"] != frame["sha"]
        or left["build"] != native["build"]
        or list(map(int, frame["views"])) != [e["owner"] for e in left["cells"]]
    ):
        raise ValueError("different frozen world")
    return frame


def address(path, shape, t, who):
    return path / f"{shape}-{t}-{who}.gz"


def run(path, probe, out, shapes, ages):
    path.mkdir(exist_ok=True, parents=True)
    table, _ = op.read(out)
    ref = reference(out)
    for a, b in zip(table[::2], table[1::2], strict=True):
        (shape, t), _ = op.indices(a)
        if shape not in shapes or t not in ages:
            continue
        native = ref[shape, t]
        frame = state(path, a, b, native)
        start = time.monotonic()
        with subprocess.Popen(
            ["dotnet", str(probe), "--rivals", shape, str(t), "settle"],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc:
            try:
                for left, right in zip(a["cells"], b["cells"], strict=True):
                    who = left["owner"]
                    file = address(path, shape, t, who)
                    trial, indices = request(left, right, frame["fingerprint"])
                    public = rivals.Observation.decode(frame["views"][str(who)])
                    population = op.d.measure(public)[2]
                    if file.exists():
                        result = rivals.read(file)
                        if result["indices"] != indices:
                            raise ValueError("changed menu")
                        verify(result, trial, native, population)
                    else:
                        print(json.dumps(trial, allow_nan=False), file=proc.stdin, flush=True)
                        row = proc.stdout.readline()
                        if not row:
                            raise RuntimeError(f"no response for {shape}/{t}/{who}")
                        result = dict(
                            owner=who, key=pc.signature(trial), indices=indices, **json.loads(row)
                        )
                        verify(result, trial, native, population)
                        with gzip.open(file, "xt") as target:
                            json.dump(result, target, separators=(",", ":"), allow_nan=False)
                    print(
                        shape,
                        t,
                        who,
                        len(trial["menu"]),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
                proc.stdin.close()
                if proc.stdout.readline() or proc.wait() != 0:
                    raise RuntimeError("extra or incomplete evaluation")
            finally:
                if proc.poll() is None:
                    proc.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=op.wr.r.OUTPUT)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", choices=w.ld.SHAPES, default=w.ld.SHAPES)
    parser.add_argument("--ages", nargs="+", choices=w.AGES, type=int, default=w.AGES)
    args = parser.parse_args()
    run(args.path, args.probe, args.out, args.shapes, args.ages)
