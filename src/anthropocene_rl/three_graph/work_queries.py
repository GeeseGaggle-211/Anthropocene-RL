"""Measure the pre-decision outlook for reallocations and train-only priority practice."""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import delivery_data as d
from . import job_outlook as old

q, c, orders = d.q, d.c, d.d.orders
PRACTICE = ("full", "empty", "shuffled", "half")


def practice(base, seed, shape, t, owner):
    """No random consumption by the simulator or the policy, including on ties."""
    if (seed, shape) not in c.FIT:
        raise ValueError("practice is for fitting only")
    if not base["shift"]:
        return base
    result = copy.deepcopy(base)
    keys = {c.p.signature(a): i for i, a in enumerate(base["requests"])}
    home = base["plan"]
    jobs = base["requests"][0]["plans"][home]["Work"]
    if len(jobs) != base["work"] or len(base["index"]) != 2:
        raise ValueError("unmatched original work list")
    shuffled = sorted(
        jobs, key=lambda a: c.c.stream(seed, shape, t, owner, "practice/" + a["Good"])
    )
    for selected in (shuffled, shuffled[: len(shuffled) // 2]):
        loc = []
        for index in base["index"][0]:
            proposal = copy.deepcopy(base["requests"][index])
            proposal["plans"][home]["Work"] = selected
            loc.append(c.c.store(proposal, keys, result["requests"]))
        result["index"].append(loc)
    return result


def propose(view, ref, raw, seed, shape):
    base = c.propose(view, ref, raw, seed, shape)
    return practice(base, seed, shape, raw["t"], raw["owner"])


def verify(menu, raw, result):
    if not menu["shift"]:
        return c.verify(menu, raw, result)
    n = len(menu["requests"])
    positions = menu["index"]
    if (
        len(positions) != len(PRACTICE)
        or set(j for p in positions for j in p) != set(range(n))
        or any(len(result[k]) != n for k in ("labels", "execution", "funding"))
    ):
        raise ValueError("missing practice receipts")
    stop = max(j for p in positions[:2] for j in p) + 1
    base = dict(menu, index=positions[:2], requests=menu["requests"][:stop])
    first = dict(result, labels=result["labels"][:stop], execution=result["execution"][:stop])
    c.verify(base, raw, first)


def public_rows(menu, outlook):
    if not menu["shift"] or len(menu["requests"]) != len(outlook):
        raise ValueError("missing work projection")
    vals = np.zeros((len(outlook), len(d.GOODS), len(old.TERMS)))
    spot = menu["plan"]
    for i, (r, estimates) in enumerate(zip(menu["requests"], outlook, strict=True)):
        if [v["Camp"] for v in r["plans"]] != [v["Camp"] for v in estimates] or estimates[spot][
            "Camp"
        ] != menu["camp"]:
            raise ValueError("wrong forecast owner")
        account = estimates[spot]
        if set(account) != {"Camp", "items"}:
            raise ValueError("non-public fields")
        work = r["plans"][spot]["Work"]
        jobs = {x["Good"]: x["Quantity"] for x in work}
        if len(jobs) != len(work) or any(v <= 0 for v in jobs.values()):
            raise ValueError("duplicate or empty job")
        for name in jobs:
            vals[i, d.GOODS.index(name)] = old.account(jobs, account["items"], name)
    if (
        not np.isfinite(vals).all()
        or (vals < 0).any()
        or (vals[..., 0] > vals[..., 1]).any()
        or (vals[..., 2] > vals[..., 3]).any()
        or (vals[..., 4] > vals[..., 5]).any()
    ):
        raise ValueError("invalid public bands")
    return vals[np.asarray(menu["index"]).T]


def filename(path, seed, shape):
    return path / f"outlook-{seed}-{shape}.npz"


def prepare(path, probe, seed, shape):
    if (seed, shape) not in (*c.FIT, *c.HELD):
        raise ValueError("unknown sample")
    held = seed == 83
    town = shape == c.u.TOWN
    root = path.parent / ("work" if held else "crew")
    source = c.filename(root, seed, shape)
    count = c.u.COUNT[seed] if town else len(c.c.lc.AGES) * 10
    args = (
        ["--union-outlook", str(seed), str(count)]
        if town
        else ["--landscape-outlook", str(seed), shape, ",".join(map(str, c.c.lc.AGES)), "10"]
    )
    groups, roles, values, requests = [], [], [], []
    started = time.monotonic()
    with (
        gzip.open(source, "rt") as records,
        subprocess.Popen(
            ["dotnet", str(probe), *args], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as proc,
    ):
        try:
            for i, (line, raw) in enumerate(
                zip(records, c.original(path, seed, shape), strict=True)
            ):
                cell = json.loads(line)
                v = json.loads(proc.stdout.readline())
                if (
                    set(v) != {"t", "owner", "view"}
                    or any(v[k] != raw[k] or v[k] != cell[k] for k in ("t", "owner"))
                    or c.p.signature(v["view"]) != cell["view_hash"]
                    or cell["view_hash"] != raw["view_hash"]
                ):
                    raise ValueError("different public opening")
                view = c.c.Observation.decode(v["view"])
                base = c.propose(view, v, raw, seed, shape)
                menu = (
                    orders.augment(base)
                    if held
                    else practice(base, seed, shape, v["t"], v["owner"])
                )
                earlier = menu if held else base
                if any(cell[k] != val for k, val in earlier.items()):
                    raise ValueError("changed orders")
                forecasts = old.query(proc, menu["requests"])
                requests.append(c.p.signature(menu))
                if menu["shift"]:
                    groups.append((v["t"], v["owner"], len(menu["roles"])))
                    roles.extend(menu["roles"])
                    values.append(public_rows(menu, forecasts))
                if (i + 1) % 20 == 0 or i + 1 == count:
                    print(
                        seed,
                        shape,
                        i + 1,
                        len(groups),
                        round(time.monotonic() - started, 1),
                        flush=True,
                    )
            if len(requests) != count or proc.stdout.readline() or proc.wait() != 0:
                raise ValueError("incomplete forecast sequence")
        finally:
            if proc.poll() is None:
                proc.terminate()
    with filename(path, seed, shape).open("xb") as f:
        np.savez_compressed(
            f,
            roles=np.array(roles),
            public=np.concatenate(values),
            groups=np.array(groups),
            programs=np.asarray(requests),
            source=np.array(d.d.core.checksum(source)),
            fields=np.array(old.TERMS),
            goods=np.array(d.GOODS),
        )


def resolve(path, probe, seed, shape):
    if (seed, shape) not in c.FIT or not filename(path, seed, shape).exists():
        raise ValueError("need training forecasts first")
    signatures = d.r.arrays(filename(path, seed, shape))["programs"].tolist()

    def matching(view, ref, raw, s, sh):
        menu = propose(view, ref, raw, s, sh)
        if c.p.signature(menu) != signatures.pop(0):
            raise ValueError("changed projected order")
        return menu

    c.collect(path, probe, seed, shape, proposer=matching, validator=verify, supplies=True)
    if signatures:
        raise ValueError("missing material comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("mode", choices=("forecast", "settle"))
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", choices=c.PANEL, default=c.PANEL)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=(*q.SEEDS, 83), default=(*q.SEEDS, 83)
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for s, sh in (*c.FIT, *c.HELD):
        if s in args.seeds and sh in args.shapes and (s != 83 or args.mode == "forecast"):
            (prepare if args.mode == "forecast" else resolve)(args.path, args.probe, s, sh)
