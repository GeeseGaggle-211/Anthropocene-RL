"""Freeze labor and change the order or size of the two housing jobs on inspection maps."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np

from . import transition_services as services

c, f, d, w, p, t = services.c, services.f, services.d, services.w, services.p, services.t
data = services.study
r = data.r
SOURCE = "all-three"
NAMES = (SOURCE, "priority", "limit", "both")
MATERIAL, BUILD = "HousingMaterial", "Housing"
GOODS = services.GOODS
PAIR = (MATERIAL, BUILD)
COMPARISONS = {
    "priority": (1, 0),
    "limit": (2, 0),
    "limitAfterPriority": (3, 1),
    "priorityAfterLimit": (3, 2),
    "both": (3, 0),
}


def alternatives(order, preview):
    """Both edits are functions of the same proposed order and its own public projection."""
    menu = {k: copy.deepcopy(order) for k in NAMES}
    if not order["plans"] and not preview:
        return menu
    (plan,) = order["plans"]
    (home,) = preview
    if not set(PAIR).issubset(job["Good"] for job in plan["Work"]):
        return menu
    band = home["items"].get(MATERIAL)
    limit = 0 if band is None else (band[0] + band[1]) / 4
    if not (0 <= limit < np.inf):
        raise ValueError("invalid material projection")
    for name, candidate in menu.items():
        jobs = candidate["plans"][0]["Work"]
        if name in ("priority", "both"):
            jobs.sort(key=lambda x: {MATERIAL: 0, BUILD: 1}.get(x["Good"], 2))
        if name in ("limit", "both") and limit > 0:
            item = next(x for x in jobs if x["Good"] == MATERIAL)
            item["Quantity"] = min(item["Quantity"], limit)
    return menu


def opening(client, root, base, source):
    views, menus, public = {}, {}, {}
    for owner in root.players:
        raw, view = c.fetch(client, root, owner)
        if raw != base["public"][str(owner)]["observation"]:
            raise ValueError("different public opening")
        previous = source["actors"][str(owner)]
        original = data.crafts.programs(view, p.base(view)[0], True)[SOURCE]
        if w.pc.signature(original) != w.pc.signature(previous["orders"][SOURCE]):
            raise ValueError("different public order")

        def query(x, owner=owner):
            return client.project(root, owner, x)

        (band,), _ = c.f.estimates([original], query)
        if band != previous["outlook"][SOURCE]:
            raise ValueError("different original projection")
        choices = alternatives(original, band)
        outlooks, count = c.f.estimates(list(choices.values()), query)
        if outlooks[0] != band:
            raise ValueError("unstable public projection")
        views[owner] = view
        menus[owner] = choices
        public[owner] = dict(
            orders=choices, outlook=dict(zip(NAMES, outlooks, strict=True)), queries=1 + count
        )
    return views, menus, public


def branch(client, root, views, orders, key, label):
    parents = c.book.founders(views)
    state = c.book.state(views, parents)
    first, log, error = {}, [], None
    for j in range(max(c.HORIZONS)):
        if not root.players:
            break
        if j:
            orders = {owner: p.continue_policy(v) for owner, v in views.items()}
        try:
            row, root, views, state, parents = c.step(
                client, root, orders, f"{key}/crafts/{label}/False/{j}", state, parents
            )
        except c.DecisionError as exc:
            error = dict(at=j + 1, message=str(exc), requests=w.pc.signature(orders))
            break
        log.append(row)
        if j == 0:
            after = set(c.book.founders(views))
            lost = {v for k, v in parents.items() if k not in after}
            for owner, residents, amounts, _ in services.observed(views, parents):
                if residents != state[owner]["people"]:
                    raise ValueError("unequal linked residents")
                if owner not in lost and t.present(state[owner]):
                    first[owner] = [float(amounts[services.IX[k]]) for k in GOODS]
    return dict(error=error, log=log, first=first)


def collect(client, path, job):
    key, initial, addr, arm = job
    root, checkpoint = c.load_save(client, initial, addr, arm)
    base = c.read(path / "matched" / key / "base.json.gz")
    folder = path / "crafts" / key
    source = c.read(folder / "metadata.json.gz")
    claimed = source.pop("digest")
    old = c.read(folder / c.file_name(SOURCE))
    if not (
        w.pc.signature(source) == claimed == old["menu"]
        and source["base"] == base["config"] == old["config"]
        and checkpoint == base["checkpoint"]
    ):
        raise ValueError("different start or source")
    views, menus, public = opening(client, root, base, source)
    snap = client.capture(root)
    branches = {}
    try:
        for name in NAMES:
            proposals = {k: v[name] for k, v in menus.items()}
            item = branch(client, client.restore(snap), views, proposals, key, name)
            if name == SOURCE and (
                old["error"] != item["error"]
                or w.pc.signature(old["log"]) != w.pc.signature(item["log"])
            ):
                raise ValueError("original full program did not replay")
            branches[name] = dict(**item, config=base["config"])
    finally:
        client.drop(snap)
    dest = path / "housing" / (key + ".json.gz")
    dest.parent.mkdir(exist_ok=True, parents=True)
    c.dump(dest, dict(source=claimed, actors=public, branches=branches))
    return [k for k, x in branches.items() if x["error"]]


def run(path, probe, part, parts, only):
    d.calendar.check_code()
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for job in data.crafts.jobs(path, True)[part::parts]:
            if only and job[0] != only:
                continue
            if (path / "housing" / (job[0] + ".json.gz")).exists():
                continue
            start = time.monotonic()
            failures = collect(client, path, job)
            print(job[0], failures, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--probe", required=True, type=Path)
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    a.add_argument("--only")
    args = a.parse_args()
    if not 0 <= args.part < args.parts:
        a.error("invalid partition")
    run(args.path, args.probe, args.part, args.parts, args.only)
