"""Unannounced seller terms and interpolated bids. Held village pairs only."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np

from . import transition_cattle as market

d, c, f, t, w = market.d, market.c, market.f, market.t, market.w
ASKS = (140, 165, 190)
BIDS = (45, 139, 140, 141, 164, 165, 166, 189, 190, 191, 205)
FLOOR_BIDS = (141, 149, 150, 151, 164)
ORIGINAL = {45: "low", 205: "buy"}
IX = t.INDEX["animalsTraded"]


def terms(template, kind, price):
    if kind not in ("Maximum", "Minimum"):
        raise ValueError("wrong quote")
    order = copy.deepcopy(template)
    order["plans"][0]["Intent"]["Livestock"][kind + "FoodPerAnimal"] = price
    return order


def settle(client, snapshot, key, actors, requests, owner, bid, ask):
    previous = c.book.founders(actors)
    ledger = c.book.state(actors, previous)
    nonce = f"{key}/quotes/{bid}/{ask}"
    root = client.restore(snapshot)
    history = []
    for k in range(2):
        try:
            row, root, views, ledger, previous = c.step(
                client, root, requests, f"{nonce}/{k}", ledger, previous
            )
        except c.DecisionError as exc:
            return dict(log=history, failure=dict(at=k + 1, message=str(exc)))
        history.append(row)
        if not k:
            requests = {
                i: c.p.continue_policy(v, peer=previous[c.book.camp_id(v)] != owner)
                for i, v in views.items()
            }
    return dict(log=history, failure=None)


def collect(path, client, entry, bids=BIDS, asks=ASKS):
    key, initial, *_ = entry
    root, signature = c.load_save(client, initial, None, None)
    owner = initial["focal"]
    if initial["seed"] != c.visits.HELD or len(root.players) != 2 or owner not in root.players:
        raise ValueError("only the held two-town fixture")
    who = next(i for i in root.players if i != owner)
    public, view = c.fetch(client, root, owner)
    other = client.observe(root, who)
    plans = market.policy(view, "buy")
    seller = market.policy(other, "peer")
    options = [terms(plans, "Maximum", bid) for bid in bids]
    offered = [terms(seller, "Minimum", ask) for ask in asks]
    preview, _ = c.f.estimates(options, lambda req: client.project(root, owner, req))
    snap = client.capture(root)
    try:
        traces = [
            [
                settle(
                    client,
                    snap,
                    key,
                    {owner: view, who: other},
                    {owner: a, who: b},
                    owner,
                    bid,
                    ask,
                )
                for ask, b in zip(asks, offered, strict=True)
            ]
            for bid, a in zip(bids, options, strict=True)
        ]
    finally:
        client.drop(snap)
    return dict(
        key=key,
        checkpoint=signature,
        owner=owner,
        peer=who,
        observation=public,
        attempts=options,
        quotes=offered,
        preview=preview,
        results=traces,
    )


def audit(info, baseline, x, index, bids=BIDS, asks=ASKS):
    key = info["key"]
    if (str(x["key"][index]), int(x["owner"][index]), baseline["base"]["checkpoint"]) != (
        key,
        info["owner"],
        info["checkpoint"],
    ):
        raise ValueError("unpaired fixture")
    who, owner = info["peer"], info["owner"]
    actor = c.Observation.decode(info["observation"])
    high = market.policy(actor, "buy")
    original = baseline["peer"][str(who)]
    encode = f.r.Public(actor)
    facts, links = encode.encode(info["attempts"], info["preview"])
    np.testing.assert_equal(x["state"][index], facts[0, :, : f.r.STATIC])
    start, stop = x["offset"][index : index + 2]
    np.testing.assert_equal(x["edges"][start:stop], links)
    inputs = facts[:, :, f.r.STATIC :]
    y = np.full((len(bids), len(asks)), np.nan)
    failures = []
    for a, (bid, row) in enumerate(zip(bids, info["results"], strict=True)):
        proposal = info["attempts"][a]
        if w.pc.signature(proposal) != w.pc.signature(terms(high, "Maximum", bid)):
            raise ValueError("different buyer")
        if bid in ORIGINAL:
            np.testing.assert_equal(
                x["request"][index, market.OPTIONS.index(ORIGINAL[bid])], inputs[a]
            )
        for b, (ask, trace) in enumerate(zip(asks, row, strict=True)):
            order = info["quotes"][b]
            if order != terms(original, "Minimum", ask):
                raise ValueError("different seller")
            steps = trace["log"]
            if (
                ask == 165
                and bid in ORIGINAL
                and steps != baseline["trials"][ORIGINAL[bid]]["log"][:2]
            ):
                raise ValueError("changed endpoint")
            if steps and steps[0]["requests"] != w.pc.signature({owner: proposal, who: order}):
                raise ValueError("changed joint order")
            if trace["failure"] is not None:
                failures.append(dict(key=key, bid=bid, ask=ask, **trace["failure"]))
                continue
            if len(steps) != 2:
                raise ValueError("expected two steps")
            year = baseline["base"]["year"]
            actual = t.future(steps, owner, year, False)[0]
            peer = t.future(steps, who, year, False)[0]
            if actual[0, IX] != 0 or actual[1, IX] != peer[1, IX]:
                raise ValueError("delivery did not reconcile")
            y[a, b] = actual[1, IX]
    return inputs, y, failures


def folder(path, key, floor=False):
    return path / ("bid-floor" if floor else "bids") / (key + ".json.gz")


def grid(floor):
    return (FLOOR_BIDS, (140,)) if floor else (BIDS, ASKS)


def materialize(path, out, floor=False):
    bids, asks = grid(floor)
    x, checksum = market.load(out, True)
    cases = []
    for i, key in enumerate(x["key"]):
        baseline = c.read(path / "cattle" / (key + ".json.gz"))
        info = c.read(folder(path, key, floor))
        cases.append(audit(info, baseline, x, i, bids, asks))
        if floor:
            prev = c.read(folder(path, key))
            for bid in (141, 164):
                if (
                    info["results"][bids.index(bid)][0]
                    != prev["results"][BIDS.index(bid)][ASKS.index(140)]
                ):
                    raise ValueError("floor control did not reproduce original native trace")
    rows, labels, errors = zip(*cases, strict=True)
    stem = "bid-floor" if floor else "bid-inspection"
    target = out / (stem + ".npz")
    np.savez_compressed(
        target, request=np.stack(rows), y=np.stack(labels), key=x["key"], bids=bids, asks=asks
    )
    c.dump(
        out / (stem + ".json.gz"),
        dict(sha256=d.digest(target), source=checksum, failures=[q for e in errors for q in e]),
    )
    print(len(labels), np.isfinite(labels).sum(), "observations")


def run(path, probe, part, parts, floor=False):
    jobs = [job for job in c.starts(path, "towns") if job[1]["seed"] == c.visits.HELD]
    if len(jobs) != 36:
        raise ValueError("expected all inspection towns")
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for entry in jobs[part::parts]:
            file = folder(path, entry[0], floor)
            if not file.exists():
                start = time.monotonic()
                c.dump(file, collect(path, client, entry, *grid(floor)))
                print(entry[0], round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--probe", type=Path, required=True)
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    a.add_argument("--materialize", action="store_true")
    a.add_argument(
        "--floor", action="store_true", help="recheck the game price floor after the held bid grid"
    )
    args = a.parse_args()
    if not 0 <= args.part < args.parts:
        a.error("invalid split")
    d.calendar.check_code()
    if args.materialize:
        materialize(args.path, args.out, args.floor)
    else:
        run(args.path, args.probe, args.part, args.parts, args.floor)
