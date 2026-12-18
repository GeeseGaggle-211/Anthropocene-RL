"""Offline diagnosis of native handoff refusals after the trajectories have been fixed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import transition_failures as audit
from . import transition_handoff as trial

c = trial.c
FILE = "calendar-handoff.json.gz"


def replay(path, out, trace):
    archive = c.read(out / FILE)
    with c.w.DecisionClient(["dotnet", str(trace)], privileged=True) as client:
        for job in trial.a.jobs(path):
            failed = [r for r in archive if r["key"] == job[0] and r["error"]]
            if not failed:
                continue
            base, cases = trial.profiles(path, out, job)
            root, checkpoint = c.load_save(client, *job[1:])
            save = client.capture(root)
            for actual in failed:
                if actual["checkpoint"] != checkpoint:
                    raise ValueError("different starting save")
                case = cases[actual["steps"][0]["requests"]]
                verified = trial.simulate(client, client.restore(save), base, case)
                if audit.roll.canonical(verified) != actual:
                    raise ValueError("rejected comparison changed")
                print(job[0], next(iter(case["aliases"])), len(verified["steps"]), flush=True)
            client.drop(save)


def destinations(row):
    return {(x["Player"], x["Camp"], x["Destination"]): x for x in row["Destinations"]}


def follow(history, failure):
    """Describe only changes in previously assigned sites. Never sent to a controller."""

    def invalid(point):
        return audit.diagnose(dict(Destinations=[point], Error=None, Message=None))["invalid"]

    earlier = [destinations(q) for q in history[1:]]
    current = destinations(failure)
    transitions = []
    for key, site in current.items():
        reason = invalid(site)
        if not reason:
            continue
        prior = earlier[-1].get(key) if earlier else None
        transitions.append(
            dict(
                reason=next(iter(reason)),
                sameSinceFirst=bool(earlier) and all(key in r for r in earlier),
                validThroughPrior=bool(earlier)
                and all(key in r and not invalid(r[key]) for r in earlier),
                homeChanged=prior is not None and prior["Home"] != site["Home"],
            )
        )
    return transitions


def parse(archive, rows):
    records = {q["Nonce"]: q for q in rows}
    if len(records) != len(rows):
        raise ValueError("reused trace key")
    failures = []
    for episode in archive:
        if not episode["error"]:
            continue
        steps = episode["steps"]
        prefix = episode["key"] + "/handoff/" + steps[0]["identity"] + "/"
        history = []
        for j, item in enumerate(steps):
            row = records.pop(prefix + str(j))
            history.append(row)
            if row["Turn"] != item["turn"] or row["Error"]:
                raise ValueError("unreproduced accepted order")
        failure = records.pop(prefix + str(len(steps)))
        if not failure["Error"] or failure["Turn"] != steps[-1]["turn"] + 1:
            raise ValueError("unmatched failure")
        failures.append(
            dict(
                key=episode["key"],
                requests=steps[0]["requests"],
                aliases=episode["aliases"],
                turn=failure["Turn"],
                at=episode["error"]["at"],
                transitions=follow(history, failure),
                **audit.diagnose(failure),
            )
        )
    if records:
        raise ValueError("unrelated trace rows")
    return failures


def report(out, log):
    archive = c.read(out / FILE)
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    failed = parse(archive, rows)
    c.dump(
        out / "calendar-handoff-errors.json.gz",
        dict(
            source=trial.d.digest(out / FILE),
            trace=trial.d.digest(log),
            rows=len(rows),
            observations=failed,
        ),
    )
    print(len(failed), "failed branches,", len(rows), "steps verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=trial.h.f.DEFAULT_OUT)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--trace", type=Path)
    choice.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.trace:
        replay(args.path, args.out, args.trace)
    else:
        report(args.out, args.log)
