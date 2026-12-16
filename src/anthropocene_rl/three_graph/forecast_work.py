"""Compare already archived public work forecasts to matching submitted work and receipts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from . import early_report as early

op, wr, f = early.op, early.wr, early.f
KEY = "forecast-work-receipts"
GOODS = ("Housing", "HousingMaterial", "HandTools")
SOURCES = (*op.TREATMENTS, early.KEY)


def offers(cell):
    """Only camp-local possibilities. Do not union forecasts across settlements."""
    menus = []
    available, positive = set(), set()
    for order, predictions in zip(cell["orders"], cell["forecasts"], strict=True):
        entries = {}
        for plan, prediction in zip(order["plans"], predictions, strict=True):
            camp = plan["Camp"]
            if camp != prediction["Camp"]:
                raise ValueError("forecast for a different settlement")
            jobs = [q["Good"] for q in plan["Work"]]
            crew = any(
                q["Role"] in ("Builder", "Craftsperson") and q["Population"] > 0
                for q in plan["Intent"]["Assignments"]
            )
            for good in jobs:
                if good not in GOODS:
                    continue
                key = camp, good
                if key in entries:
                    raise ValueError("duplicate job")
                high = prediction["items"][good][1]
                entries[key] = (high > 0, crew, "HousingMaterial" in jobs)
                available.add(key)
                if high > 0:
                    positive.add(key)
        menus.append(entries)
    return menus, available, positive


def capabilities(root):
    table, total = {}, Counter()
    for cell in root["cells"]:
        menus, available, positive = offers(cell)
        owner = cell["owner"]
        if owner in table:
            raise ValueError("duplicate owner")
        table[owner] = cell["orders"], menus, positive
        for g in GOODS:
            total[g + "/camps"] += sum(k == g for _, k in available)
            total[g + "/possible"] += sum(k == g for _, k in positive)
    return table, total


def overlap(n, forecast, realized):
    if not (0 <= forecast <= n and 0 <= realized <= n):
        raise ValueError("invalid receipt or forecast count")
    return max(0, forecast + realized - n), min(forecast, realized)


def counts(row, table):
    event = row["log"][0]
    if row["failure"] or set(table) != set(event["owners"]):
        raise ValueError("unmatched opening")
    stats, selected = Counter(), {}
    for owner, (orders, menus, positive) in table.items():
        j = event["metadata"][str(owner)]["index"]
        if not 0 <= j < len(orders):
            raise ValueError("invalid public selection")
        selected[owner] = orders[j]
        for key, (expected, hired, intermediate) in menus[j].items():
            g = key[1]
            stats[g + "/requests"] += 1
            stats[g + "/predicted"] += int(expected)
            stats[g + "/other"] += int(not expected and key in positive)
            if g == "Housing":
                stats["staffed"] += int(hired)
                stats["materials"] += int(intermediate)
                stats["both"] += int(hired and intermediate)
    if op.w.pc.signature(selected) != event["requests"]:
        raise ValueError("selection differs from submission")
    for g in GOODS:
        n = stats[g + "/requests"]
        if event["audit"].get("work/" + g, 0) != n:
            raise ValueError("different requested work")
        actual = event["audit"].get("filled/" + g, 0)
        low, high = overlap(n, stats[g + "/predicted"], actual)
        stats[g + "/actual"] = actual
        stats[g + "/minimum"] = low
        stats[g + "/maximum"] = high
    for step in row["log"]:
        for k, value in step["audit"].items():
            if k.startswith(("work/", "filled/")):
                prefix, good = k.split("/")
                stats[prefix] += value
                if good in GOODS:
                    stats[k] += value
    return stats


def analyze(roots, source, rows):
    first = source == early.KEY
    origins = early.e.ORIGINS if first else wr.ORIGINS
    methods = early.MANUAL if first else f.POLICIES
    generator = f.ANCHORED if first else source
    starts = {k: roots[k, generator] for k in origins}
    access = {k: capabilities(v) for k, v in starts.items()}
    possible, results = defaultdict(Counter), defaultdict(Counter)
    for (_, age), (_, total) in access.items():
        possible[str(age)].update(total)
    seen = set()
    for row in rows:
        key, name = early.play.production.origin(row), row["name"]
        if (key, name) in seen or name not in methods or key not in starts:
            raise ValueError("unexpected result")
        seen.add((key, name))
        if any(starts[key][k] != row[k] for k in ("origin", "build")):
            raise ValueError("different simulator state")
        wr.check(row, methods=methods, menus=methods, max_choices=f.LIMIT)
        early.play.metadata(row, generator, methods=methods)
        if first and name == "uniform":
            continue  # This path already contributes to the general panel.
        stats = counts(row, access[key][0])
        stats["trajectories"] = 1
        for group in ("all", str(key[1]), wr.controller(name)):
            results[group].update(stats)
    if len(seen) != len(origins) * len(methods):
        raise ValueError("incomplete work comparison")
    return dict(opportunities=dict(possible), outcomes=dict(results))


def replay(out):
    table, _ = op.read(out)
    roots = {op.indices(item): item for item in table}
    files = [op.KEY + ".json.gz", op.KEY + ".npz", *(src + ".json.gz" for src in SOURCES)]
    result = {src: analyze(roots, src, wr.load(out / (src + ".json.gz"))) for src in SOURCES}
    return dict(panels=result, source={name: f.r.checksum(out / name) for name in files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=wr.r.OUTPUT)
    args = parser.parse_args()
    wr.r.write(args.out / (KEY + ".json"), replay(args.out))
