"""Privileged audit of refused native comparisons. Run only after collecting the requests."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import transition_roll as roll

c, d, live, w = roll.c, roll.d, roll.live, roll.w


def jobs(path, only):
    for name in only or roll.POLICIES:
        for job in live.jobs(path):
            file = roll.location(path, job[0], name)
            with np.load(file, allow_pickle=False) as archive:
                info = json.loads(str(archive["info"]))
            if (info["key"], info["policy"]) != (job[0], name):
                raise ValueError("misfiled transition")
            if any(row.get("nativeFailure") for row in info["log"]):
                yield job, info, file


def replay(client, job, info, file):
    key, start, addr, history = job
    root, signature = c.load_save(client, start, addr, history)
    if signature != info["checkpoint"]:
        raise ValueError("different start")
    with np.load(file, allow_pickle=False) as bundle:
        step, owner, name, requested = (bundle[k] for k in ("step", "owner", "order", "hashes"))
    last = max(row["step"] for row in info["log"] if row.get("nativeFailure"))
    for row in info["log"][:last]:
        k = row["step"]
        views = {i: client.observe(root, i) for i in root.players}
        source = c.book.founders(views)
        before = c.book.state(views, source)
        if row["start"] != root.days:
            raise ValueError("different comparison boundary")
        ix = np.flatnonzero(step == k)
        if list(owner[ix]) != list(root.players):
            raise ValueError("unmatched roster")
        plans = {}
        for j in ix:
            i = int(owner[j])
            v = views[i]
            tag = str(name[j])
            plans[i] = (
                roll.p.continue_policy(v) if tag == "rotation" else roll.p.menu(v, [tag])[tag]
            )
            if roll.SIGN(plans[i]) != requested[j, 1]:
                raise ValueError("unexpected public order")
        if roll.SIGN(plans) != row["joint"][2]:
            raise ValueError("wrong choice")
        if row.get("nativeFailure"):
            checkpoint = client.capture(root)
            try:
                c.step(client, root, None, nonce(info, k, "native"), before, source)
            except c.DecisionError as exc:
                if str(exc) != row["nativeFailure"]:
                    raise ValueError("different failure") from exc
            else:
                raise ValueError("refusal did not reproduce")
            root = client.restore(checkpoint)
            client.drop(checkpoint)
        actual, root, *_ = c.step(client, root, plans, nonce(info, k, "selected"), before, source)
        if roll.SIGN(roll.canonical(actual)) != row["ids"][2]:
            raise ValueError("replayed selected branch differs")
    print(key, info["policy"], last, flush=True)


def nonce(info, k, kind):
    return f"{info['key']}/{info['policy']}/{k}/verify/{kind}"


def diagnose(row):
    reasons = Counter()
    for x in row["Destinations"]:
        if not x["Husbandry"]:
            reasons["noHusbandry"] += 1
        elif x["Home"] == x["Destination"]:
            reasons["home"] += 1
        elif not x["Seen"]:
            reasons["unseen"] += 1
        elif not 0 < x["Steps"] <= x["Range"]:
            reasons["unreachable"] += 1
    return dict(
        standing=len(row["Destinations"]),
        invalid=dict(reasons),
        error=row["Error"],
        message=row["Message"],
    )


def audit(path, out, trace):
    rows = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    by_id = {x["Nonce"]: x for x in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate diagnostic step")
    results = []
    for _, info, _ in jobs(path, None):
        failed = [row["step"] for row in info["log"] if row.get("nativeFailure")]
        for k in range(1, max(failed) + 1):
            legal = by_id.pop(nonce(info, k, "selected"))
            if legal["Error"] is not None or legal["Message"] is not None:
                raise ValueError("different manual outcome")
            if k in failed:
                rejected = by_id.pop(nonce(info, k, "native"))
                if (
                    rejected["Turn"] != legal["Turn"]
                    or not rejected["Error"]
                    or rejected["Destinations"] != legal["Destinations"]
                ):
                    raise ValueError("different native opening")
                results.append(
                    dict(policy=info["policy"], key=info["key"], step=k, **diagnose(rejected))
                )
    if by_id:
        raise ValueError("unmatched diagnostic step")
    record = d.c.read(out / "repeated-scores.json.gz")
    expected = {
        (r["key"], r["policy"], s["step"])
        for r in record["replay"]
        for s in r["log"]
        if s.get("nativeFailure")
    }
    if expected != {(r["key"], r["policy"], r["step"]) for r in results}:
        raise ValueError("rejection count changed")
    d.c.dump(
        out / "repeated-errors.json.gz",
        dict(rows=len(rows), source=d.digest(trace), observations=results),
    )
    print(len(rows), "verified steps,", len(results), "refusals")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=live.f.DEFAULT_OUT)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--trace", type=Path)
    g.add_argument("--log", type=Path)
    a.add_argument("--only", nargs="+", choices=roll.POLICIES)
    args = a.parse_args()
    if args.trace:
        with w.DecisionClient(["dotnet", str(args.trace)], privileged=True) as client:
            for spec in jobs(args.path, args.only):
                replay(client, *spec)
    else:
        audit(args.path, args.out, args.log)
