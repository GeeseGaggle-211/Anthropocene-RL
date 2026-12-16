"""Check every production decision against actual public flows and chosen forecasts."""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import transition_craft_play as game

live, f, d, p, c, w = game.live, game.f, game.study.d, game.p, game.c, game.w


def commitments(orders):
    if orders is None:
        return None  # Native does not expose the same intended labor ledger.
    counter = Counter()
    for order in orders.values():
        for plan in order["plans"]:
            intent = plan["Intent"]
            for role in intent["Assignments"]:
                counter["workers/" + role["Role"]] += role["Population"]
            counter["reserved"] += intent["Labor"].get("MaterialGatherers", 0)
            counter["idle"] += plan["Idle"]
            for x in plan["Extraction"]:
                counter["extract/" + x["Material"]] += x["WorkerYears"]
                if x["Role"] == "Gatherer":
                    counter["ordinary"] += x["WorkerYears"]
            for x in plan["Work"]:
                counter["order/" + x["Good"]] += x["Quantity"]
    return counter


def flows(actors):
    """Each camp has a single owner. Do not extrapolate to departed camps."""
    records = Counter()
    for view in actors.values():
        for x in view.entities.values():
            if x.kind != p.K.FLOW:
                continue
            concept = x.concept
            kind, _, name = concept.partition(".")
            if kind not in ("production", "extraction"):
                continue
            if not name or x.provenance != "receipt":
                raise ValueError("expected a public flow")
            amounts = p.values(x)
            field = "output" if kind == "production" else "amount"
            for key in ("labor", field):
                v = amounts[key]
                if not (math.isfinite(v) and v >= 0):
                    raise ValueError("invalid amount")
                records[key + "/" + concept] += v
            records[kind] += 1
            records[kind + "Years"] += amounts["labor"]
    return records


def capture(orders, choice, row, actors):
    if list(actors) != row["after"] or (orders is not None and list(orders) != row["active"]):
        raise ValueError("turn roster changed")
    totals = Counter()
    for ledger in row["state"].values():
        totals.update(ledger)
    if totals["outgoing"] != totals["migrants"]:
        raise ValueError("incomplete migration ledger")
    return dict(
        choice=choice,
        hash=w.pc.signature(row),
        ordered=commitments(orders),
        actual=flows(actors),
        left=len(set(row["active"]) - set(row["after"])),
        completeFood=all(f.t.present(x) for x in row["state"].values()),
        moved=totals["migrants"],
        foodProduced=totals["produced"],
    )


def verify(row, record, width):
    if row["hash"] != record["hash"]:
        raise ValueError("turn ledger differs")
    decision = row["choice"]
    if not width:
        if decision or record["slots"] is not None:
            raise ValueError("unexpected scored decision")
        return
    scores = np.array(decision["scores"])
    n = len(record["active"])
    if scores.shape != (n, width) or not np.isfinite(scores).all():
        raise ValueError("missing scores")
    if scores.argmax(1).tolist() != decision["slots"] or decision["slots"] != record["slots"]:
        raise ValueError("did not take the first maximum")
    if record["firstScores"] is not None:
        np.testing.assert_equal(scores, record["firstScores"])
    if not 0 <= decision["same"] <= n or not n <= decision["forecasts"] <= n * width:
        raise ValueError("implausible projection counts")


def check(item, audit):
    if w.pc.signature(item) != audit["ledger"]:
        raise ValueError("production record has changed")
    group = item["group"]
    if group == "script" or item["policy"] in live.RULES:
        width = 0
    else:
        width = len(p.HELD if group in ("trained16", "primary") else game.crafts.UNION)
    for field, row in zip(item["log"], audit["steps"], strict=True):
        verify(row, field, width)


def location(path, item):
    return path / "work-flows" / item["key"] / item["group"] / c.file_name(item["policy"])


def collect(path, out, probe, groups, part, parts, require_prior):
    f.setup()
    d.calendar.check_code()
    fit = (
        game.study.Panel(out).sha if any(game.source(g) == game.study.MIX for g in groups) else None
    )
    jobs = live.jobs(path)
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for group in groups:
            current = None
            work = [(policy, job) for policy in game.policies(group) for job in jobs]
            for policy, job in work[part::parts]:
                key = job[0]
                target = game.locations(path, key, group, policy)
                dest = location(path, dict(group=group, key=key, policy=policy))
                if dest.exists():
                    check(c.read(target), c.read(dest))
                    continue
                if require_prior and not target.exists():
                    raise ValueError("first trajectory required")
                if current != policy:
                    voters = game.models(path, out, policy, group, fit)
                    current = policy
                start = time.monotonic()
                steps = []

                def append(*args, rows=steps):
                    rows.append(capture(*args))

                item = game.play(client, path, job, group, policy, voters, observe=append)
                audit = dict(ledger=w.pc.signature(item), steps=steps)
                check(item, audit)
                if not target.exists():
                    c.dump(target, item)
                check(c.read(target), audit)
                c.dump(dest, audit)
                print(
                    key,
                    group,
                    policy,
                    len(steps),
                    item["error"],
                    round(time.monotonic() - start, 2),
                    flush=True,
                )


def archive(path, out):
    base = out / "crafts-ledgers.json.gz"
    prior = c.read(out / "crafts-play.json.gz")
    if d.digest(base) != prior["ledgers"]:
        raise ValueError("unexpected prior ledger")
    logs = c.read(base)
    if len(logs) != 9 * sum(len(game.policies(g)) for g in game.GROUPS):
        raise ValueError("missing trajectories")
    audit = []
    for item in logs:
        data = c.read(location(path, item))
        check(item, data)
        audit.append(data)
    c.dump(out / "crafts-flows.json.gz", dict(ledgers=prior["ledgers"], records=audit))
    print(len(audit), "trajectories and", sum(len(x["steps"]) for x in audit), "decisions checked")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--probe", type=Path)
    a.add_argument("--archive", action="store_true")
    a.add_argument("--require-prior", action="store_true")
    a.add_argument("--groups", choices=game.GROUPS, nargs="+", default=game.GROUPS)
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    args = a.parse_args()
    if args.archive:
        archive(args.path, args.out)
    elif not args.probe or not 0 <= args.part < args.parts:
        a.error("expected host and valid partition")
    else:
        collect(
            args.path, args.out, args.probe, args.groups, args.part, args.parts, args.require_prior
        )
