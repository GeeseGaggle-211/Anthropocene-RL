"""Change only the hidden supply curve at one frozen, publicly identical town."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from . import inventory_probe as p

c = p.c
GOODS = p.GOODS
FIELDS = p.FIELDS
FIRST = ("Toolmaking", "Pottery", "Carpentry", "Construction", "Weaving")
SKILLS = (
    *FIRST,
    "Dairying",
    "Netmaking",
    "FishWeirs",
    "Plough",
    "Irrigation",
    "KilnFiring",
    "Watercraft",
    "AnimalHusbandry",
    "Cultivation",
    "Sailing",
)


def mastery(view):
    active = {}
    for entity in view.entities.values():
        if entity.kind == c.u.ld.K.TECHNOLOGY:
            if entity.concept in active:
                raise ValueError("ambiguous village skill")
            active[entity.concept] = p.net.d.measures(entity)["mastered"]
    if set(active) != set(SKILLS) or not set(active.values()) <= {0, 1}:
        raise ValueError("unexpected skills")
    return [bool(active[k]) for k in SKILLS]


def record(view, result):
    return np.asarray(
        [
            [*p.net.ldata.target(y, view), *p.observed(r, y)]
            for y, r in zip([result["native"], *result["labels"]], result["outcomes"], strict=True)
        ],
        dtype=np.float32,
    )


def first(result):
    return (
        [
            {k: v for k, v in y.items() if k.startswith("first")}
            for y in [result["native"], *result["labels"]]
        ],
        [{k: v for k, v in q.items() if k.startswith("1/")} for q in result["outcomes"]],
        [
            {k: v for k, v in row.items() if not k.startswith("learned2/")}
            for row in (result["nativeExecution"], *result["execution"])
        ],
    )


def verify(original, results, programs):
    if len(results) != len(GOODS) or {item["offered"] for item in results} != set(GOODS):
        raise ValueError("incomplete offers")
    by_good = {x["offered"]: x for x in results}
    if any(original[k] != v for k, v in by_good[original["offered"]].items()):
        raise ValueError("same offer changed result")
    # The trade curve published this turn can first affect bartering
    # after this turn. All immediate demographics and events must agree.
    for item in results:
        good = item["offered"]
        c.u.check(dict(item, requests=programs))
        if (
            item["panel"] != original["panel"]
            or item["species"] != original["species"]
            or first(item) != first(original)
        ):
            raise ValueError("changed publication results")
        for trade in item["outcomes"]:
            for k in trade:
                if k.startswith("2/imports/") and k.split("/")[-1] not in c.COMPONENTS.get(
                    good, set()
                ) | {good}:
                    raise ValueError("delivered outside supply group")
                if k.startswith("2/exports/") and k != "2/exports/Wood":
                    raise ValueError("unexpected payment")
    return by_good


def collect(path, probe, direct=False, n=None):
    from .union_probe import METHODS

    length = c.u.COUNT[83] if n is None else n
    source = path.parent / "units"
    cmd = ["dotnet", str(probe), "--union-offers", "83", str(length)]
    start = time.monotonic()
    rows = []
    path.mkdir(parents=True, exist_ok=True)
    with (
        gzip.open(c.source(source, 83, direct), "rt") as f,
        gzip.open(c.file(source, 83, direct), "rt") as conditions,
        subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process,
    ):
        try:
            for i in range(length):
                opening = json.loads(process.stdout.readline())
                raw = json.loads(next(f))
                old = json.loads(next(conditions))
                if (
                    opening != {k: raw[k] for k in ("t", "owner", "view")}
                    or opening["t"] != i
                    or opening["owner"] != 2
                ):
                    raise ValueError("different town")
                view = c.u.c.Observation.decode(opening["view"])
                expanded, orders = c.proposals(view, raw["requests"])
                if (
                    old["t"] != i
                    or old["index"] != orders
                    or old["hash"] != c.u.c.pc.signature(expanded)
                ):
                    raise ValueError("prices changed")
                c.verify(raw, old["settled"], orders)
                if direct:
                    requests = raw["requests"]
                    index = np.array([[raw["traces"][k]["index"]] for k in METHODS])
                    original = raw
                else:
                    requests = expanded
                    index = np.array(orders)[raw["index"]]
                    original = old["settled"]
                if set(index.ravel()) != set(range(len(requests))):
                    raise ValueError("unaccounted proposals")
                print(
                    json.dumps(requests, allow_nan=False, separators=(",", ":")),
                    file=process.stdin,
                    flush=True,
                )
                results = [json.loads(process.stdout.readline()) for _ in GOODS]
                by_good = verify(original, results, requests)
                all_y = np.stack([record(view, by_good[g]) for g in GOODS])
                rows.append(
                    dict(
                        time=i,
                        panel=raw["panel"],
                        species=raw["species"],
                        offered=raw["offered"],
                        public=raw["view_hash"],
                        programs=c.u.c.pc.signature(requests),
                        mastery=mastery(view),
                        unique=len(requests),
                        native=all_y[:, 0],
                        truth=all_y[:, index + 1],
                    )
                )
                if (i + 1) % 10 == 0 or i + 1 == length:
                    print(i + 1, len(requests), round(time.monotonic() - start, 2), flush=True)
            if (
                process.stdout.readline()
                or process.wait()
                or (n is None and (f.readline() or conditions.readline()))
            ):
                raise ValueError("wrong number of decisions")
        finally:
            if process.poll() is None:
                process.terminate()
    result = {k: np.stack([x[k] for x in rows]) for k in rows[0]}
    result.update(
        goods=np.array(GOODS),
        fields=np.array(FIELDS),
        skills=np.array(SKILLS),
        drafts=np.array(METHODS if direct else c.u.c.PROFILES),
    )
    with (path / ("fresh.npz" if direct else "offers.npz")).open("xb") as f:
        np.savez_compressed(f, **result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    collect(args.path, args.probe, args.direct)
