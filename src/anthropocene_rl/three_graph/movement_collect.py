"""Vary one ordinary settlement or party decision on an unchanged public frame."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import torch

from . import preview_data as d
from .decode import ORDINARY, POLICIES

q = d.q
crew = q.crews
c = crew.c
ld = q.c.ld
AGES = (0, 3, 7)
SHAPES = (*ld.FIT, *ld.HELD)


def address(text):
    return int(text.split(":")[1])


def variants(candidate):
    """The same target grammar as decode.py. Staffing stays inside the economy plan."""
    if candidate.family not in ORDINARY:
        raise ValueError("expected an ordinary decision")
    k = candidate.family
    party = candidate.subject.startswith("party:")
    row = dict(Entity=address(candidate.subject), Kind=k)
    if k == "Move":
        row["Destination"] = address(candidate.target)
    if candidate.route:
        row["Destination"] = address(candidate.route[0])
    if k in ("Hunt", "Fish", "Reintegrate"):
        row["Target"] = address(candidate.target)
    if k == "Dispatch":
        bounds = {f.name: int(f.value) for f in candidate.fields}
        lo, hi = bounds["min"], bounds["max"]
        if not 0 < lo <= hi:
            raise ValueError("invalid dispatch interval")
        for size in sorted({lo, (lo + hi) // 2, hi}):
            yield dict(row, Population=size), None
    elif party and k in ("Move", "NoOp"):
        for mode in ("Abstain", "Opportunistic"):
            yield row, mode
    else:
        yield row, "NamedOnly" if k == "Hunt" else None


def public(view, seed, shape, t, owner):
    # Use the same upkeep and civic program as the settlement experiment.
    # Without a management option the explicit baseline is stationary.
    orders, slots = q.choices(view, [], seed, shape, t, owner)
    reference = orders[slots[q.REFERENCE]]
    policies = [x for x in reference["orders"] if x["Kind"] in POLICIES]
    available = defaultdict(list)
    for action in view.candidates:
        if action.family in ORDINARY:
            available[action.subject].append(action)
    homes = [k for k in available if k.startswith("settlement:")]
    if len(homes) != 1:
        raise ValueError("expected a single home")
    home = homes[0]
    economy = any(c.family == "Economy" for c in available[home])
    if len(reference["plans"]) != int(economy):
        raise ValueError("different economic capability")
    subjects = [home, *sorted(set(available) - {home})]
    options, stationary = {}, {}
    for key in subjects:
        here = []
        for action in available[key]:
            if key == home and economy and action.family == "NoOp":
                continue
            here.extend(variants(action))
        wanted = "Economy" if economy and key == home else "NoOp"
        fixed = [x for x in here if x[0]["Kind"] == wanted and x[1] in (None, "Abstain")]
        if len(fixed) != 1:
            raise ValueError("missing stay order")
        stationary[key] = fixed[0]
        options[key] = here

    def body(change, option):
        output = list(policies)
        plans = []
        hunts = {}
        for subject in subjects:
            item, mode = option if subject == change else stationary[subject]
            if item["Kind"] == "Economy":
                plans = reference["plans"]
            else:
                output.append(item)
            if mode is not None:
                hunts[str(item["Entity"])] = mode
        return dict(orders=output, plans=plans, hunts=hunts)

    requests, ids, groups = [], {}, []
    baseline = c.store(body(None, None), ids, requests)
    for key in subjects:
        rows = []
        for option in options[key]:
            index = c.store(body(key, option), ids, requests)
            rows.append(dict(index=index, kind=option[0]["Kind"], mode=option[1]))
        distinct = {x["index"] for x in rows}
        if baseline not in distinct or len(distinct) != len(rows):
            raise ValueError("ambiguous alternative")
        groups.append(dict(subject=key, rows=rows))
    return dict(requests=requests, groups=groups, slots={"stay": baseline}, economy=economy)


def draft(view, root, raw, seed, shape):
    if root["t"] not in AGES:
        raise ValueError("outside the opening panel")
    result = public(view, seed, shape, root["t"], root["owner"])
    # An exact replay marker is not a new example unless already in a group.
    orders = result["requests"]
    lookup = {c.pc.signature(v): i for i, v in enumerate(orders)}
    result["control"] = c.store(raw["requests"][0], lookup, orders)
    return json.loads(json.dumps(result, allow_nan=False))


def verify(menu, source, result):
    k = menu["control"]
    if (
        result["native"] != source["native"]
        or result["labels"][k] != source["labels"][0]
        or result["execution"][k] != source["execution"][0]
        or len(result["labels"]) != len(menu["requests"])
        or len(result["execution"]) != len(menu["requests"])
    ):
        raise ValueError("the known response changed")
    covered = [r["index"] for g in menu["groups"] for r in g["rows"]]
    start = menu["slots"]["stay"]
    if (
        covered.count(start) != len(menu["groups"])
        or len(covered) - len(set(covered)) != len(menu["groups"]) - 1
        or {*covered, k} != set(range(len(menu["requests"])))
    ):
        raise ValueError("unbound programs")
    for z, group in enumerate(menu["groups"]):
        for option in group["rows"]:
            i = option["index"]
            if z and result["outlook"][i] != result["outlook"][start]:
                raise ValueError("party order leaked into settlement forecast")
            if not menu["economy"] and result["outlook"][i]:
                raise ValueError("unauthorized projection")


def run(path, probe, samples):
    for seed, shape in samples:
        if (seed, shape) not in SHAPES:
            raise ValueError("unknown stream")
        if crew.filename(path, seed, shape).exists():
            continue
        crew.collect(
            path, probe, seed, shape, proposer=draft, validator=verify, preview=True, ages=AGES
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(73, 79, 83), default=(73, 79, 83))
    parser.add_argument("--shapes", nargs="+", choices=ld.SHAPES, default=ld.SHAPES)
    opts = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(opts.path, opts.probe, [k for k in product(opts.seeds, opts.shapes) if k in SHAPES])
