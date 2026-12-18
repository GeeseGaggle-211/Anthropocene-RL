"""Generate matched, simultaneous policy interventions and native successor ledgers."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from anthropocene_rl.decision_interface import DecisionError, Observation

from . import transition_ledger as book
from . import transition_policies as p
from . import transition_visits as visits

w = visits.w
f = visits.f
VERSION = "policies-v1"
HORIZONS = (1, 2, 3, 6)


def dump(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with (
        tmp.open("wb") as out,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", compresslevel=2, mtime=0) as stream,
    ):
        stream.write(json.dumps(item, separators=(",", ":"), allow_nan=False).encode())
    tmp.replace(path)


def read(path):
    with gzip.open(path, "rb") as stream:
        return json.load(stream)


def scenarios(seed, shape, panel):
    return [
        (name, swap)
        for name in (p.HELD if seed == visits.HELD else p.FIT)
        for swap in (
            (False, True)
            if seed == visits.HELD and shape == "Towns" and panel == "all"
            else (False,)
        )
    ]


def starts(path, panel="all"):
    if panel in ("all", "maps"):
        for seed, shape in visits.locations():
            for start in visits.seeds(path, seed, shape):
                for arm in visits.HISTORIES:
                    key = f"{seed}-{shape}-{start['index']}-{arm}"
                    yield key, start, visits.address(path, start, arm), arm
    if panel in ("all", "towns"):
        for seed in (*visits.FIT, visits.HELD):
            for town in visits.seeds(path, seed, "Towns"):
                yield f"{seed}-Towns-{town['index']}", town, None, None


def load_save(client, initial, addr, arm):
    item = initial
    if addr is not None:
        item = json.loads(addr.read_text())
        visits.check(item, initial, visits.controller(initial, arm))
    return visits.load(client, item), item["checkpoint"].split(":")[2]


def fetch(client, root, player):
    raw = client._request({"op": "observe", "frame": root.frame, "player": player})["observation"]
    v = Observation.decode(raw)
    if (v.turn, v.start_days, v.scheduled_days, v.days_per_year) != (
        root.turn,
        root.days,
        root.turn_days,
        root.days_per_year,
    ):
        raise ValueError("stale observation")
    return raw, v


def opening(client, root, focal, branches):
    records, views, orders, labels = {}, {}, {}, {}
    for i in root.players:
        raw, v = fetch(client, root, i)
        views[i] = v
        if focal is not None and i != focal:
            peer = p.continue_policy(v, peer=True)
            orders[i] = {b: peer for b in branches}
            continue
        local = p.menu(v, branches)
        labels[i] = p.assignment(v, branches)
        proposals = [local[b] for b in branches]

        def query(plan, owner=i):
            return client.project(root, owner, plan)

        outlook, queries = f.estimates(proposals, query)
        records[i] = dict(
            observation=raw,
            orders=local,
            outlook=dict(zip(branches, outlook, strict=True)),
            queries=queries,
        )
        orders[i] = {b: local[labels[i][b]] for b in branches}
    if focal is not None and (focal not in views or len(views) != 2):
        raise ValueError("unmatched town pair")
    return records, views, orders, labels


def step(client, root, requests, nonce, previous, lineage):
    if requests is None:
        transition = client.step(root, nonce, native=root.players)
        audit = {}
    else:
        transition = w.dispatch(client, root, nonce, requests)
        audit = w.audit(requests, transition)
    after = transition.after
    record = client.history(after, root.turn)
    if not (
        transition.duration > 0
        and root.days + transition.duration == after.days
        and after.turn == root.turn + 1
        and record["StartDays"] == root.days
        and record["Duration"] == transition.duration
        and root.days_per_year == after.days_per_year
    ):
        raise ValueError("bad physical time")
    views = {i: client.observe(after, i) for i in after.players}
    totals, parents = book.close(previous, views, lineage, record)
    row = dict(
        turn=root.turn,
        start=root.days,
        duration=transition.duration,
        active=list(root.players),
        after=list(after.players),
        requests=w.pc.signature(requests),
        state=totals,
        audit=audit,
        trade=record["TradeActivity"],
        children=[
            [x["ParentCamp"], x["DaughterCamp"], x["DaughterPlayer"]] for x in record["Fissions"]
        ],
    )
    return row, after, views, totals, parents


def rollout(client, root, views, orders, key, arm, focal, swap):
    log = []
    error = None
    parents = book.founders(views)
    totals = book.state(views, parents)
    for index in range(max(HORIZONS)):
        if not root.players:
            break
        if index == 0:
            requests = {i: o[arm] for i, o in orders.items()}
        else:
            requests = {
                i: p.continue_policy(
                    v, peer=focal is not None and parents[book.camp_id(v)] != focal, switched=swap
                )
                for i, v in views.items()
            }
        try:
            row, root, views, totals, parents = step(
                client, root, requests, f"{key}/{arm}/{swap}/{index}", totals, parents
            )
        except DecisionError as exc:
            error = dict(at=index + 1, message=str(exc), requests=w.pc.signature(requests))
            break
        log.append(row)
    return dict(arm=arm, swap=swap, log=log, error=error)


def file_name(arm, swap=False):
    return arm.replace("/", "-") + ("-switch" if swap else "") + ".json.gz"


def collect(client, path, job):
    key, initial, addr, arm = job
    directory = path / "matched" / key
    scenarios_here = scenarios(initial["seed"], "Towns" if not addr else initial["name"], "all")
    branches = list(dict.fromkeys(b for b, s in scenarios_here))
    root, signature = load_save(client, initial, addr, arm)
    t0 = time.monotonic()
    focal = initial["focal"]
    records, views, orders, labels = opening(client, root, focal, branches)
    frozen = client.capture(root)
    base = dict(
        key=key,
        version=VERSION,
        checkpoint=signature,
        turn=root.turn,
        start=root.days,
        year=root.days_per_year,
        scheduled=root.turn_days,
        focal=focal,
        world=initial["name"],
        founders=book.founders(views),
        state=book.state(views, book.founders(views)),
        labels=labels,
    )
    config = w.pc.signature(dict(base=base, public=records, orders=orders))
    store = directory / "base.json.gz"
    if store.exists() and read(store)["config"] != config:
        raise ValueError("changed experiment")
    dump(store, dict(**base, config=config, public=records))
    print(
        "start", key, len(views), len(scenarios_here), round(time.monotonic() - t0, 1), flush=True
    )
    for b, swap in scenarios_here:
        target = directory / file_name(b, swap)
        if not target.exists():
            branch = client.restore(frozen)
            if (branch.turn, branch.players, branch.days) != (root.turn, root.players, root.days):
                raise ValueError("changed branch")
            result = rollout(client, branch, views, orders, key, b, focal, swap)
            dump(target, dict(**result, config=config))
        result = read(target)
        if (result["config"], result["arm"], result["swap"]) != (config, b, swap):
            raise ValueError("stale rollout")
        if swap:
            reference = read(directory / file_name(b))
            if reference["log"][:1] != result["log"][:1]:
                raise ValueError("unannounced supplier change affected first step")
        print(
            key,
            b,
            int(swap),
            len(result["log"]),
            result["error"],
            round(time.monotonic() - t0, 1),
            flush=True,
        )
    client.drop(frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--panel", choices=("all", "towns", "maps"), default="all")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    selection = [
        job for job in starts(args.path, args.panel) if not args.only or job[0] in args.only
    ]
    if args.only and set(x[0] for x in selection) != set(args.only):
        parser.error("unknown opening")
    with w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as client:
        for job in selection[args.part :: args.parts]:
            collect(client, args.path, job)
