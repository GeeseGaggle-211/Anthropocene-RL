"""Root-paired outcomes for repeated direct-control policy deployments."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import landscape_data as data
from . import opportunity_report as r
from . import wego_probe as w

ORIGINS = [(shape, age) for shape in data.SHAPES for age in w.AGES]
MAX_CHOICES = len(w.lc.PROFILES)


def load(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(row) for row in f]


def check(row, *, methods=w.METHODS, menus=w.MENU, max_choices=MAX_CHOICES):
    x = row["origin"]
    begin = x["initial"]
    name = row["name"]
    finish = row["closing"]
    if name not in methods or row["steps"] != w.STEPS:
        raise ValueError("unknown controller or horizon")
    for h in (x["sha"], row["terminal"]):
        if len(bytes.fromhex(h)) != 32:
            raise ValueError("bad checkpoint hash")
    days = begin["Days"]
    current = begin["Turn"]
    owners = None
    if x["t"] + 1 != current:
        raise ValueError("origin turn")
    people = begin["people"]
    for step, record in zip(row["log"], row["intervals"], strict=True):
        if current != step["t"] or step["days"] != days or record["StartDays"] != days:
            raise ValueError("stale step")
        if record["Duration"] <= 0 or record["Duration"] != step["duration"]:
            raise ValueError("incorrect cadence")
        if owners is not None and owners != step["owners"]:
            raise ValueError("incorrect next owner set")
        if len(set(step["owners"])) != len(step["owners"]):
            raise ValueError("duplicate owner")
        if name != "native":
            if (
                set(map(int, step["metadata"])) != set(step["owners"])
                or len(bytes.fromhex(step["requests"])) != 32
            ):
                raise ValueError("incomplete decisions")
            for sample in step["metadata"].values():
                if name in menus:
                    if not 0 <= sample["index"] < sample["choices"] <= max_choices:
                        raise ValueError("invalid menu selection")
                elif sample["draws"] < 0 or not math.isfinite(sample["logp"]):
                    raise ValueError("invalid conditional sample")
            if any(x < 0 for x in step["audit"].values()):
                raise ValueError("negative work")
        people += record["births"] - record["deaths"]
        days += record["Duration"]
        owners = step["after"]
        current += 1
    if current != finish["Turn"] or finish["Days"] != days:
        raise ValueError("different horizon")
    if people != finish["people"]:
        raise ValueError(f"unaccounted population change of {finish['people'] - people}")
    if len(row["log"]) > w.STEPS:
        raise ValueError("excess horizon")
    if row["failure"] is None:
        if len(row["log"]) != w.STEPS and finish["people"] != 0:
            raise ValueError("incomplete horizon")
        if bool(finish["people"]) != bool(owners):
            raise ValueError("inconsistent survivors")


def totals(row):
    x = row["origin"]
    start = x["initial"]
    end = row["closing"]
    days = x["DaysPerYear"]
    steps = row["log"]
    n = start["people"]
    founders = set(steps[0]["owners"])
    final = set(steps[-1]["after"])
    s = Counter()
    labor = Counter()
    items = Counter()
    for q, z in zip(steps, row["intervals"], strict=True):
        s.update({k: v for k, v in z.items() if k != "construction"})
        labor.update(q.get("audit", {}))
        items.update(z["construction"])
    need = s["required"]
    years = s["Duration"] / days
    # Divide by exposure for a surviving-person rate. Use the opening
    # population separately to retain the cost of losing inhabitants.
    exposure = s["exposure"]
    if min(need, years, exposure) <= 0:
        raise ValueError("nonpositive exposure")
    people = end["people"]
    metrics = dict(
        people=people,
        pop_ratio=people / n,
        years=years,
        people_time=exposure / (n * years),
        person_years=exposure,
        first_pop_ratio=(n + row["intervals"][0]["births"] - row["intervals"][0]["deaths"]) / n,
        first_received=row["intervals"][0]["received"] / row["intervals"][0]["required"],
        coverage=1 - s["missing"] / need,
        consumed=s["consumed"] / need,
        received=s["received"] / need,
        produced=s["production"] / need,
        non_slaughter=(s["production"] - s["slaughter"]) / need,
        received_per_founder_year=s["received"] / (n * years),
        stock=end["stock"] / n,
        welfare=s["qol"] / exposure,
        survival=len(final & founders) / len(founders),
        living=end["camps"],
        new_owners=len(final - founders),
        extinct=float(people == 0),
        away=end["parties"] / max(people, 1),
        herd_size=end["herds"],
        people_away=end["parties"],
        starting_tech=sum(start["skills"].values()),
        closing_tech=sum(end["skills"].values()),
        tech_per_town=sum(end["skills"].values()) / max(1, end["camps"]),
        trades_per_k=1000 * s["trades"] / exposure,
        deaths_per_k=1000 * s["deaths"] / exposure,
        births_per_k=1000 * s["births"] / exposure,
        **{
            k: s[k] / need
            for k in ("fish", "hunt", "herd", "land", "forage", "marine", "slaughter", "dairy")
        },
        **{
            k: s[k]
            for k in (
                "births",
                "deaths",
                "migrations",
                "daughters",
                "trades",
                "animals",
                "pasture",
                "traction",
                "expeditions",
                "work",
                "capital",
            )
        },
    )
    if row["name"] != "native":
        attempts = sum(v for k, v in labor.items() if k.startswith("work/"))
        filled = sum(v for k, v in labor.items() if k.startswith("filled/"))
        active = sum(len(q["owners"]) for q in steps)
        metrics.update(
            plans=labor["plans"],
            plans_per_owner=labor["plans"] / active,
            ordered=attempts,
            filled=filled,
            moves_per_owner=labor["order/Move"] / active,
            dispatch_per_owner=labor["order/Dispatch"] / active,
            return_per_owner=labor["order/Reintegrate"] / active,
        )
    return metrics


def controller(name):
    if name.endswith(("-73", "-79")):
        return name.rsplit("-", 1)[0]
    return name


def summary(records, origins=ORIGINS, methods=w.METHODS, *, menus=w.MENU, max_choices=MAX_CHOICES):
    groups = defaultdict(dict)
    versions = set()
    failures = []
    activity = Counter()
    valid = []
    for row in records:
        check(row, methods=methods, menus=menus, max_choices=max_choices)
        x = row["origin"]
        origin = x["shape"], x["t"]
        name = row["name"]
        if origin not in origins or name not in methods or name in groups[origin]:
            raise ValueError("unexpected or duplicate deployment")
        groups[origin][name] = row
        versions.add(row["build"])
        if row["failure"] is not None:
            failure = row["failure"]
            failures.append(
                dict(
                    shape=x["shape"],
                    age=x["t"],
                    method=name,
                    steps=len(row["log"]),
                    reason=failure["reason"],
                )
            )
        for step in row["log"]:
            active = len(step["owners"])
            activity["turns"] += 1
            activity["decisions"] += active
            if name != "native":
                activity["manual_decisions"] += active
                activity["plans"] += step["audit"].get("plans", 0)
                activity["entrants"] += len(set(step["after"]) - set(step["owners"]))
                if name in menus:
                    activity["scored_programs"] += sum(
                        q["choices"] for q in step["metadata"].values()
                    )
    if len(versions) != 1:
        raise ValueError("mixed simulator builds")
    for origin in origins:
        g = groups[origin]
        if set(g) != set(methods):
            raise ValueError("incomplete comparison")
        native = g["native"]
        if any(z["origin"] != native["origin"] for z in g.values()):
            raise ValueError("mismatched save")
        if any(z["failure"] for z in g.values()):
            continue
        if any(z["log"][0]["owners"] != native["log"][0]["owners"] for z in g.values()):
            raise ValueError("mismatched owners")
        valid.append(origin)
    if not valid:
        raise ValueError("no complete matched origin")
    single = {m: [] for m in methods}
    donors = defaultdict(list)
    for m in methods:
        donors[controller(m)].append(m)
        for x in valid:
            actual = totals(groups[x][m])
            native = totals(groups[x]["native"])
            actual.update(
                relative_population=actual["people"] / max(1, native["people"]),
                coverage_change=actual["coverage"] - native["coverage"],
                relative_exposure=actual["people_time"] / native["people_time"],
                years_change=actual["years"] - native["years"],
                better_population=float(actual["people"] > native["people"]),
            )
            single[m].append(actual)

    def mean(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    populations = {
        k: [mean([single[m][i] for m in methods0]) for i in range(len(valid))]
        for k, methods0 in donors.items()
    }

    def average(group, mask):
        return (
            {
                m: {k: round(q, 7) for k, q in mean([rows[i] for i in mask]).items()}
                for m, rows in group.items()
            }
            if mask
            else {}
        )

    all_roots = list(range(len(valid)))
    paired = {}
    for mode, other in (("direct", "detached"), ("menu", "shared")):
        for arm in w.a.base.ARMS:
            a = f"{mode}-{arm}_joint"
            b = f"{mode}-{arm}_{other}"
            if a not in donors or b not in donors:
                continue
            delta = np.array(
                [
                    x["relative_population"] - y["relative_population"]
                    for x, y in zip(populations[a], populations[b], strict=True)
                ]
            )
            paired[a + " minus " + b] = dict(
                mean=round(float(delta.mean()), 7),
                wins=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
                values=delta.round(7).tolist(),
            )
    return dict(
        deployments=len(records),
        activity=dict(activity),
        complete=valid,
        failures=failures,
        individual=average(single, all_roots),
        mean=average(populations, all_roots),
        age={
            str(t): average(populations, [i for i, x in enumerate(valid) if x[1] == t])
            for t in w.AGES
        },
        shape={
            m: average(populations, [i for i, x in enumerate(valid) if x[0] == m])
            for m in data.SHAPES
        },
        paired=paired,
    )


def run(path, out):
    records = []
    for shape, age in ORIGINS:
        for name in w.METHODS:
            file = path / "runs" / f"{shape}-{age}-{name}.json"
            row = json.loads(file.read_text())
            if (row["origin"]["shape"], row["origin"]["t"], row["name"]) != (shape, age, name):
                raise ValueError("record stored under wrong key")
            records.append(row)
    metrics = summary(records)
    datafile = out / "wego.json.gz"
    with datafile.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as g:
        for row in records:
            g.write(
                (
                    json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
                ).encode()
            )
    if load(datafile) != records:
        raise ValueError("archive mismatch")
    metrics["sha256"] = hashlib.sha256(datafile.read_bytes()).hexdigest()
    r.write(out / "wego.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
