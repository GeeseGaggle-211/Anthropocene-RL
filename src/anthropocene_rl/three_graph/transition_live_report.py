"""Reconcile repeated controllers with their opening predictions and matched native plays."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import transition_live as live

c = live.c
f = live.f
p = live.p
d = live.d


def totals(states):
    result = Counter()
    for row in states.values():
        result.update(row)
    return result


def reconcile(record, names, opening_forecasts=None):
    log = record["log"]
    failure = record["error"]
    if len(log) > live.H or (failure and failure["at"] != len(log) + 1):
        raise ValueError("invalid deployment length")
    people = totals(record["initial"])["people"]
    first = people
    settlements = []
    counts = Counter()
    choices = Counter()
    visible = Counter()
    actual = Counter()
    years = 0
    gap = 0.0
    for j, row in enumerate(log):
        if j:
            prev = log[j - 1]
            if (
                prev["after"] != row["active"]
                or prev["start"] + prev["duration"] != row["start"]
                or prev["turn"] + 1 != row["turn"]
            ):
                raise ValueError("inconsistent deployment clock")
        values = totals(row["state"])
        if (
            people + values["births"] - values["deaths"] != values["people"]
            or values["migrants"] != values["outgoing"]
        ):
            raise ValueError("population change")
        people = values["people"]
        years += row["duration"] / record["year"]
        exposure = values["yearsLived"]
        actual.update({k: values[k] for k in c.book.EXACT})
        if all(f.t.present(state) for state in row["state"].values()):
            visible.update({k: values[k] for k in c.book.FLOW})
        else:
            counts["incompleteFlowSteps"] += 1
        counts.update(row["audit"])
        counts["owners"] += len(row["active"])
        settlements.append(
            dict(
                people=people,
                years=years,
                camps=len(row["after"]),
                food=values["food"],
                welfare=values["welfareYears"] / exposure if exposure else None,
            )
        )
        if row["choice"]:
            slots = row["choice"]["slots"]
            scores = np.array(row["choice"]["scores"])
            if len(slots) != len(row["active"]) or slots != scores.argmax(1).tolist():
                raise ValueError("choices do not match scores")
            choices.update(names[ix] for ix in slots)
            counts["unchanged"] += row["choice"]["same"]
            counts["forecasts"] += row["choice"]["forecasts"]
            if j == 0:
                if opening_forecasts is None:
                    raise ValueError("no paired frozen predictions")
                expected = np.stack([opening_forecasts[i] for i in row["active"]])
                gap = float(np.max(np.abs(expected - scores)))
                np.testing.assert_allclose(scores, expected, rtol=1e-4, atol=2e-5)
                counts["firstDifferentSlot"] = int((expected.argmax(1) != slots).sum())
    if not counts["incompleteFlowSteps"] and not math.isclose(
        visible["exposure"], actual["yearsLived"], rel_tol=1e-7
    ):
        raise ValueError("person-years")
    return dict(
        key=record["key"],
        policy=record["policy"],
        weights=record["weights"],
        initial=first,
        final=people,
        calendar=years,
        complete=len(log) == live.H,
        failure=failure,
        intervals=settlements,
        actual=actual,
        visible=visible,
        welfare=actual["welfareYears"] / actual["yearsLived"] if actual["yearsLived"] else None,
        counts=counts,
        choices=choices,
        maxFirstDifference=gap,
    )


def compare(records, reference):
    paired = [
        (r, reference[k]) for k, r in records.items() if r["complete"] and reference[k]["complete"]
    ]
    if not paired:
        return dict(n=0)
    ratios = np.array([x["final"] / y["final"] for x, y in paired])
    gap = np.array([x["welfare"] - y["welfare"] for x, y in paired])
    return dict(
        n=len(paired),
        wins=int(sum(ratios > 1)),
        ties=int(sum(ratios == 1)),
        geometric=float(np.prod(ratios) ** (1 / len(paired))),
        median=float(np.median(ratios)),
        ratioOfTotals=sum(r["final"] for r, _ in paired) / sum(r["final"] for _, r in paired),
        welfareDifference=float(gap.mean()),
        welfareWins=int(sum(gap > 0)),
        yearsDifference=sum(a["calendar"] - b["calendar"] for a, b in paired) / len(paired),
        worst=float(ratios.min()),
        best=float(ratios.max()),
    )


def predictions(policy, members, scores, expected):
    if policy in live.RULES:
        return None, []
    condition, name = policy.split("-", 1)
    kinds = ("graph", "transformer") if name == live.predict.MEAN else (name,)
    tasks = [
        run
        for run in live.predict.runs(False)
        if run.curriculum == condition and run.kind in kinds and run.variant == "full"
    ]
    means = np.mean([scores[run.name][:, :, 0] for run in tasks], axis=0)
    return {
        key: {owner: means[j] for owner, j in scatter.items()} for key, scatter in members.items()
    }, [expected[run.name]["sha256"] for run in tasks]


def report(path, out):
    dataset = f.Panel(out, False, True)
    masks = dataset.data
    jobs = live.jobs(path)
    members = {
        k: {int(masks["owner"][j]): j for j in np.flatnonzero(masks["key"] == k)} for k, *_ in jobs
    }
    previous = c.read(out / "decision-scores.json.gz")
    file = out / "decision-people.npz"
    if d.digest(file) != previous["population"] or previous["inputs"][1] != dataset.sha:
        raise ValueError("unknown predictions")
    ledgers = {}
    compare_to = {}
    all_runs = {}
    hashes = {}
    with np.load(file, allow_pickle=False) as scores:
        for policy in live.policies():
            pair, weights = predictions(policy, members, scores, previous["metadata"])
            ledgers[policy] = {}
            for job in jobs:
                key = job[0]
                item = c.read(live.folder(path, policy, job))
                if policy != item["policy"] or weights != item["weights"] or key != item["key"]:
                    raise ValueError("incorrect live model")
                start = c.w.pc.signature([item["checkpoint"], item["initial"]])
                if hashes.setdefault(key, start) != start:
                    raise ValueError("unequal starting worlds")
                result = reconcile(item, p.HELD, pair[key] if pair is not None else None)
                ledgers[policy][key] = result
                all_runs[key + "/" + policy] = item
    for policy, records in ledgers.items():
        compare_to[policy] = {
            k: compare(records, ledgers[k]) for k in ("native", "hold", "steady/2", "rotation")
        }
        if policy.startswith("varied-"):
            compare_to[policy]["narrow"] = compare(
                records, ledgers[policy.replace("varied-", "narrow-")]
            )
    target = out / "live-ledgers.json.gz"
    c.dump(target, all_runs)
    summary = dict(sha256=d.digest(target), pairs=compare_to, worlds=ledgers)
    (out / "live.json").write_text(
        json.dumps(summary, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print(
        len(all_runs),
        "live trajectories",
        sum(not run["complete"] for table in ledgers.values() for run in table.values()),
        "incomplete",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    args = parser.parse_args()
    report(args.path, args.out)
