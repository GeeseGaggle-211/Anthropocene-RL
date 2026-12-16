"""Continue matched early map forks to fixed physical checkpoints, retaining overlap."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

from . import transition_collect as c

p = c.p
w = c.w
book = c.book
YEARS = (100, 300, 600)
CAP = 160
CODE = {
    "transition_collect": "8a9a9440f3898565d0607fc41b98e948d772bdfe49f8088cb1979f950305a3b4",
    "transition_ledger": "a5abae5421fdf1362df5064124ada8f6ddf1324ee05eb48e653c01d86b69a6de",
    "transition_policies": "b1bcf4723ebbfb9d862b66867ac6142a513c68b7aa607b41d145d0386163b546",
    "transition_visits": "a124f7c5bf2660db6676a3bc2e712237a39d53eec29dd28e36ff2db24b80114f",
}


def check_code():
    for name, digest in CODE.items():
        data = Path(__file__).with_name(name + ".py").read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("rebuild data before changing frozen collector " + name)


def crossing(log, year, threshold):
    if not log:
        return None
    target = log[0]["start"] + year * threshold
    return next((j + 1 for j, v in enumerate(log) if v["start"] + v["duration"] >= target), None)


def committed(base, slot):
    orders = {}
    for i, info in base["public"].items():
        order = info["orders"][base["labels"][i][slot]]
        orders[int(i)] = dict(order, hunts={int(k): v for k, v in order["hunts"].items()})
    return orders


def extend(client, root, views, base, slot):
    log = []
    error = None
    parents = book.founders(views)
    totals = book.state(views, parents)
    key = base["key"]
    start = root.days
    for j in range(CAP):
        if not root.players or root.days - start >= max(YEARS) * root.days_per_year:
            break
        orders = (
            committed(base, slot) if j == 0 else {i: p.continue_policy(v) for i, v in views.items()}
        )
        try:
            row, root, views, totals, parents = c.step(
                client, root, orders, f"{key}/{slot}/False/{j}", totals, parents
            )
        except c.DecisionError as exc:
            error = dict(at=j + 1, message=str(exc), requests=w.pc.signature(orders))
            break
        log.append(row)
    return dict(config=base["config"], code=CODE, arm=slot, swap=False, log=log, error=error)


def overlap(long, short):
    n = max(c.HORIZONS)
    if (
        long["config"] != short["config"]
        or long["arm"] != short["arm"]
        or long["code"] != CODE
        or long["log"][:n] != short["log"]
    ):
        raise ValueError("calendar extension changed historical responses")
    if len(long["log"]) < n and long["error"] != short["error"]:
        raise ValueError("inconsistent rejection")


def collect(client, path, job, arms=None):
    key, initial, addr, history = job
    worker = path / "matched" / key
    base = c.read(worker / "base.json.gz")
    if initial["index"] != 6 or base["turn"] != 10 or not addr:
        raise ValueError("calendar cohort")
    root, signature = c.load_save(client, initial, addr, history)
    if signature != base["checkpoint"]:
        raise ValueError("history differs")
    frozen = client.capture(root)
    views = {i: client.observe(root, i) for i in root.players}
    for slot in p.HELD if initial["seed"] == c.visits.HELD else p.FIT:
        if arms and slot not in arms:
            continue
        t0 = time.monotonic()
        short = c.read(worker / c.file_name(slot))
        dest = path / "calendar" / key / c.file_name(slot)
        if not dest.exists():
            result = extend(client, client.restore(frozen), views, base, slot)
            c.dump(dest, result)
        long = c.read(dest)
        overlap(long, short)
        print(
            key,
            slot,
            len(long["log"]),
            [crossing(long["log"], base["year"], y) for y in YEARS],
            long["error"],
            round(time.monotonic() - t0, 1),
            flush=True,
        )
    client.drop(frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--arms", nargs="+", choices=tuple(dict.fromkeys((*p.FIT, *p.HELD))))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    check_code()
    jobs = [
        j
        for j in c.starts(args.path, "maps")
        if j[1]["index"] == 6 and (not args.only or j[0] in args.only)
    ]
    if not jobs:
        parser.error("no early history")
    with w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as client:
        for job in jobs[args.part :: args.parts]:
            collect(client, args.path, job, args.arms)
