"""Swap priorities and requests while preserving workforce, commitments and prices."""

from __future__ import annotations

import argparse
import copy
import gzip
import json
from pathlib import Path

import torch

from . import crew_collect as c

LISTS = ("full", "empty", "reverse", "odd", "even")


def alternatives(items):
    n = len(items) // 2 * 2
    return (items[::-1], items[:n:2], items[1:n:2])


def augment(base):
    if not base["shift"]:
        return base
    menu = copy.deepcopy(base)
    ids = {c.p.signature(a): i for i, a in enumerate(base["requests"])}
    home = base["plan"]
    orders = base["requests"][0]["plans"][home]["Work"]
    for work in alternatives(orders):
        loc = []
        for i in base["index"][0]:
            request = copy.deepcopy(base["requests"][i])
            request["plans"][home]["Work"] = work
            loc.append(c.c.store(request, ids, menu["requests"]))
        menu["index"].append(loc)
    return menu


def propose(view, ref, raw, seed, shape):
    if seed != 83:
        raise ValueError("additional interventions are inspection only")
    return augment(c.propose(view, ref, raw, seed, shape))


def verify(menu, raw, result):
    n = len(menu["requests"])
    if not menu["shift"]:
        return c.verify(menu, raw, result)
    positions = menu["index"]
    if len(positions) != len(LISTS) or set(j for a in positions for j in a) != set(range(n)):
        raise ValueError("different work conditions")
    size = max(j for a in positions[:2] for j in a) + 1
    original = dict(menu, index=positions[:2], requests=menu["requests"][:size])
    first = dict(result, labels=result["labels"][:size], execution=result["execution"][:size])
    c.verify(original, raw, first)
    if n != len(result["labels"]) or n != len(result["execution"]):
        raise ValueError("missing interventions")
    if augment(original) != menu:
        raise ValueError("different work orders")


def compare(previous, extended):
    n = len(previous["requests"])
    if any(previous[k] != extended[k] for k in ("view_hash", "owner", "t", "native", "shift")):
        raise ValueError("changed work opening")
    if previous["index"] != extended["index"][:2]:
        raise ValueError("different proposal indices")
    for k in ("requests", "labels", "execution"):
        if previous[k] != extended[k][:n]:
            raise ValueError("work replays disagree")
    if "outcomes" in previous:
        if previous["outcomes"] != extended["outcomes"][: n + 1]:
            raise ValueError("trade changed")
        c.u.check({k: v for k, v in extended.items() if k != "index"})


def records(path, shape):
    with (
        gzip.open(c.filename(path, 83, shape), "rt") as f,
        gzip.open(c.filename(path.parent / "crew", 83, shape), "rt") as g,
    ):
        for prior, extended in zip(map(json.loads, g), map(json.loads, f), strict=True):
            compare(prior, extended)
            yield extended


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--shapes", choices=c.PANEL, nargs="+", default=c.PANEL)
    parser.add_argument("--supplies", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for shape in args.shapes:
        c.collect(
            args.path,
            args.probe,
            83,
            shape,
            proposer=propose,
            validator=verify,
            supplies=args.supplies,
        )
        if c.filename(args.path.parent / "crew", 83, shape).exists():
            print("replayed", shape, sum(1 for _ in records(args.path, shape)), flush=True)
