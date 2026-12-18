"""Change the relative size of two jobs, then add competing orders before or after."""

from __future__ import annotations

import argparse
import hashlib
import random
from collections import Counter
from pathlib import Path

import torch

from . import dependency_collect as c
from . import priority_probe as p

CONTEXTS = ("bare", "tail", "lead")
SCALES = ("quantity", "labor")


def owner_plan(order, camp):
    (body,) = [x for x in order["plans"] if x["Camp"] == camp]
    return body


def amend(order, body, work):
    return dict(
        order,
        plans=[dict(q, Work=work) if q is body else q for q in order["plans"]],
    )


def books(ref, case, seed, shape):
    # Reuse the exact public choice of camp and capital routes, before any work.
    key = f"{seed}/{shape}/{ref['t']}/{ref['owner']}".encode()
    rng = random.Random(hashlib.sha256(b"book/v1/" + key).digest())
    v = c.Observation.decode(ref["view"])
    home, choices = c.catalog(v, random.Random(hashlib.sha256(b"dependency/v1/" + key).digest()))
    recipe = p.Recipe(v, case["camp"])
    if recipe.home != home:
        raise ValueError("changed settlement")
    focus, qty = case["focus"], case["quantity"]
    held = seed == 83
    factor = "1.25" if held else "1.5"
    single = [
        name.split("/")[0]
        for name in sorted(case["slots"])
        if "+" not in name and name.split("/")[1] == factor
    ]
    if not 1 <= len(single) <= 2:
        raise ValueError("missing priority comparison")
    conventions = list(SCALES)
    rng.shuffle(conventions)
    panels = []
    records = []
    for rival, scale in zip(single, conventions[: len(single)], strict=True):
        slot = case["slots"][rival + "/" + factor]
        base = case["requests"][slot["back"]]
        plan = owner_plan(base, case["camp"])
        support = plan["Work"][:-2]
        first, goal = plan["Work"][-2:]
        if (first["Good"], goal["Good"]) != (rival, focus):
            raise ValueError("changed end products")
        jobs = {q["Role"]: q["Population"] for q in plan["Intent"]["Assignments"]}
        amount = qty
        if scale == "labor":
            amount = recipe.labor(focus, qty) * recipe.detail[rival]["baseRate"]
        ratio = rng.uniform(0.12, 0.42) if held else rng.uniform(0.45, 0.86)
        if rival == "CanalConstruction":
            amount = min(amount, p.d.measures(choices[rival])["remaining"] * ratio)
        other = sorted(choices.keys() - set(c.SUPPORT) - {focus, rival})
        rng.shuffle(other)
        if not held:
            other = other[:2]
        extra = []
        for k in other:
            units = qty * rng.uniform(0.1, 2.1)
            if k == "CanalConstruction":
                units = p.d.measures(choices[k])["remaining"] * 0.5
            extra.append((choices[k], units))
        additional = c.production_plan(v, home, jobs, extra)["Work"]
        panel = dict(rival=rival, basis=scale, extra=len(extra), order=[])
        panels.append(panel)
        for size in (amount * ratio, amount / ratio):
            job = dict(first, Quantity=size)
            ids = []
            panel["order"].append(ids)
            for which in CONTEXTS if extra else CONTEXTS[:1]:
                before = support + (additional if which == "lead" else [])
                after = additional if which == "tail" else []
                pair = [None, None]
                ids.append(pair)
                for index, middle in enumerate(([job, goal], [goal, job])):
                    order = amend(base, plan, [*before, *middle, *after])
                    records.append((pair, index, order))
    rng.shuffle(records)
    requests = []
    seen = set()
    for pair, index, order in records:
        digest = c.signature(order)
        if digest in seen:
            raise ValueError("collapsed supply comparison")
        seen.add(digest)
        pair[index] = len(requests)
        requests.append(order)
    return dict(case, slots=panels, requests=requests)


def generate(path, seed, shape):
    for ref, case in c.generate(path, seed, shape):
        if case:
            case = books(ref, case, seed, shape)
            catalog = c.ld.Catalog(c.Observation.decode(ref["view"]))
            for order in case["requests"]:
                catalog.program(order, Counter())
        yield ref, case


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("seed", type=int, choices=(73, 79, 83))
    parser.add_argument("shape", choices=c.ld.SHAPES)
    parser.add_argument("--probe", type=Path)
    args = parser.parse_args()
    if (args.seed, args.shape) not in c.ld.FIT + c.ld.HELD:
        parser.error("outside map split")
    torch.set_num_threads(1)
    rows = list(generate(args.path, args.seed, args.shape))
    c.supply.resolve(args.path, args.probe, args.seed, args.shape, "order-book", rows)
