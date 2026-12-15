"""Numerical resource exposures for two named jobs with additional competitors."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from . import displacement_probe as dual
from . import order_book_collect as c
from . import priority_probe as p

MODES = ("full", "prefix")


@dataclass
class Book(dual.Orders):
    comparisons: list


def check(raw):
    """Normalize the two orderings and both sizes back to one identical request."""
    seen = []
    names = set()
    bases = set()
    for family in raw["slots"]:
        rival, extra = family["rival"], family["extra"]
        if (
            rival in names
            or rival == raw["focus"]
            or rival in c.c.SUPPORT
            or family["basis"] in bases
            or family["basis"] not in c.SCALES
            or len(family["order"]) != 2
            or extra < 0
        ):
            raise ValueError("invalid competing order")
        names.add(rival)
        bases.add(family["basis"])
        reference = None
        added = None
        amounts = []
        for sizes in family["order"]:
            if len(sizes) != (3 if extra else 1):
                raise ValueError("missing work lists")
            amount = None
            for position, pair in enumerate(sizes):
                if len(pair) != 2:
                    raise ValueError("not a priority pair")
                for direction, i in enumerate(pair):
                    seen.append(i)
                    order = raw["requests"][i]
                    plan = c.owner_plan(order, raw["camp"])
                    work = plan["Work"]
                    goods = [x["Good"] for x in work]
                    n = sum(k in c.c.SUPPORT for k in goods)
                    offset = n + (extra if position == 2 else 0)
                    if (
                        n == 0
                        or len(set(goods)) != len(work)
                        or len(work) != n + 2 + (extra if position else 0)
                        or set(goods[:n]) - set(c.c.SUPPORT)
                        or goods[offset + direction] != rival
                        or goods[offset + 1 - direction] != raw["focus"]
                    ):
                        raise ValueError("changed priority")
                    additional = work[n:offset] + work[offset + 2 :]
                    if position:
                        if added is not None and added != additional:
                            raise ValueError("different extra jobs")
                        added = additional
                    job = work[offset + direction]
                    if amount is not None and job["Quantity"] != amount:
                        raise ValueError("mismatched size")
                    amount = job["Quantity"]
                    canonical = c.amend(
                        order,
                        plan,
                        [*work[:n], dict(job, Quantity=1), work[offset + 1 - direction]],
                    )
                    if reference is not None and canonical != reference:
                        raise ValueError("other controls changed")
                    reference = canonical
            amounts.append(amount)
        if not 0 < amounts[0] < amounts[1]:
            raise ValueError("unmatched sizes")
    if not seen or sorted(seen) != list(range(len(raw["requests"]))):
        raise ValueError("overlapping or missing orders")


def bind(ref, raw, shape, mode):
    if mode not in MODES:
        raise ValueError("unknown visibility")
    if c.c.signature(ref["view"]) != raw["view_hash"] or raw["native"] != ref["native"]:
        raise ValueError("changed world")
    check(raw)
    t = p.p.bind(ref, raw, shape)
    recipe = p.Recipe(t.row.view, raw["camp"])
    metadata = []
    pairs = []
    projects = {}
    for family in raw["slots"]:
        rival = family["rival"]
        for magnitude, sizes in enumerate(family["order"]):
            for where, pair in enumerate(sizes):
                pairs.append((rival, magnitude, pair))
                for i in pair:
                    projects[i] = rival
                order = raw["requests"][pair[0]]
                plan = c.owner_plan(order, raw["camp"])
                demand = {x["Good"]: x["Quantity"] for x in plan["Work"]}
                f, g = t.focus, rival
                metadata.append(
                    dict(
                        rival=rival,
                        scale=family["basis"],
                        magnitude=magnitude,
                        context=c.CONTEXTS[where],
                        extra=family["extra"],
                        units=(demand[f], demand[g]),
                        labor=(recipe.labor(f, demand[f]), recipe.labor(g, demand[g])),
                        shared=bool(recipe.need[f].keys() & recipe.need[g].keys()),
                        crew=bool(recipe.eligible[f] & recipe.eligible[g]),
                    )
                )
    features, rivals, received = [], [], []
    for i, (order, receipts) in enumerate(zip(raw["requests"], raw["funding"], strict=True)):
        rival = projects[i]
        plan = c.owner_plan(order, raw["camp"])
        goods = [x["Good"] for x in plan["Work"]]
        j = goods.index(rival)
        job = plan["Work"][j]
        if mode == "prefix":
            # Only the numerical summaries discard subsequent demand. The
            # action branch above still encodes the entire production order.
            through = max(j, goods.index(t.focus)) + 1
            plan = dict(plan, Work=plan["Work"][:through])
        features.append(recipe.inputs(t.focus, plan))
        rivals.append([recipe.inputs(rival, plan)])
        (x,) = [q for q in receipts if q["Camp"] == raw["camp"] and q["Good"] == rival]
        if x["Requested"] != job["Quantity"] or x["ExportOutput"] > x["Output"] + 1e-6:
            raise ValueError("different request on receipt")
        received.append(min(1, max(0, (x["Output"] - x["ExportOutput"]) / x["Requested"])))
    t.row.y = torch.cat([t.row.y, torch.tensor(received)[:, None]], 1)
    return Book(
        **vars(t.row),
        shape=shape,
        owner=t.owner,
        goal=t.focus,
        triplets=pairs,
        features=features,
        rivals=rivals,
        comparisons=metadata,
    )


def panel(path, pairs, mode):
    rows = []
    for seed, shape in pairs:
        refs = {(q["t"], q["owner"]): q for q in p.ld.read(path, seed, shape)}
        with gzip.open(path / f"order-book-{seed}-{shape}.gz", "rt") as f:
            for raw in map(json.loads, f):
                rows.append(bind(refs.pop((raw["t"], raw["owner"])), raw, shape, mode))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", choices=p.d.TRAINING, type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for treatment in MODES:
        fit = dual.setup(panel(args.path, p.ld.FIT, treatment))
        print(treatment, len(fit[0]), flush=True)
        p.net.train(
            args.path, args.seed, fit, "book-" + treatment, dual.VARIANTS, network=dual.Network
        )
