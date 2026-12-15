"""How often do forecasts change the first submitted request on the same public frame?"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import forecast_access as access
from . import forecast_play_report as play
from .decode import POLICIES

op = access.op
f = op.f
w = op.w
KEY = "forecast-switches"


def description(order, staff):
    # These are counts requested, conditional on submitting an actual plan.
    # No assumptions about what a move or lack of a plan does to residents.
    booked, changed = 0, 0
    moves = []
    allocations = {}
    for plan in order["plans"]:
        before = staff["settlement:" + str(plan["Camp"])]
        after = Counter()
        for job in plan["Intent"]["Assignments"]:
            after[job["Role"]] += job["Population"]
        if sum(before.values()) != sum(after.values()) or min(after.values(), default=0) < 0:
            raise ValueError("unbalanced public staffing")
        booked += sum(after.values())
        changed += sum((after - Counter(before)).values())
        allocations[plan["Camp"]] = dict(+after)
    for action in order["orders"]:
        if action["Kind"] not in POLICIES:
            moves.append(action)
    return dict(
        program=w.pc.signature(order),
        plans=w.pc.signature(order["plans"]),
        staffing=w.pc.signature(allocations),
        ordinary=w.pc.signature([moves, order["hunts"]]),
        booked=int(booked),
        changed=int(changed),
    )


def contrast(a, b):
    return dict(
        program=int(a["program"] != b["program"]),
        plans=int(a["plans"] != b["plans"]),
        staffing=int(a["staffing"] != b["staffing"]),
        ordinary=int(a["ordinary"] != b["ordinary"]),
    )


def selected(table, scores):
    result = {}
    cursor = 0
    for root in table:
        (shape, t), source = op.indices(root)
        for cell in root["cells"]:
            keys = [description(z, cell["staff"]) for z in cell["orders"]]
            ids = [z["program"] for z in keys]
            end = cursor + len(keys)
            picks = {}
            for j, method in enumerate(f.POLICIES):
                sample = method == "uniform" or method.startswith("sample_")
                slot = f.select(scores[cursor:end, j], ids, shape, t, cell["owner"], sample)[
                    "index"
                ]
                picks[method] = keys[slot]
            key = (shape, t, cell["owner"])
            info = result.setdefault(key, dict(queries=bool(cell["queries"])))
            if source in info or info["queries"] != bool(cell["queries"]):
                raise ValueError("different owner or access")
            info[source] = (picks, set(ids), keys[: cell["original"]])
            cursor = end
    if cursor != len(scores):
        raise ValueError("unbound decisions")
    return result


def switches(frames, matched):
    original, anchored = op.TREATMENTS
    stats = Counter(owners=len(frames))
    counts = {key: {} for key in (*op.TREATMENTS, "generator")}
    for frame in frames:
        same = frame[original][1] == frame[anchored][1]
        stats.update(same_menu=int(same), retained=len(frame[original][1] & frame[anchored][1]))
        for source in op.TREATMENTS:
            picks, orders, initial = frame[source]
            stats[source + "_orders"] += len(orders)
            for x in initial:
                for k in ("booked", "changed"):
                    stats[source + "_template_" + k] += x[k]
            for method, x in picks.items():
                group = op.wr.controller(method)
                z = counts[source].setdefault(group, Counter())
                z.update(actions=1, booked=x["booked"], changed=x["changed"])
                c = counts["generator"].setdefault(group, Counter())
                if source == original:
                    c.update(**contrast(frame[anchored][0][method], x), actions=1)
            for a, b in matched:
                name = a + " minus " + b
                z = counts[source].setdefault(name, Counter())
                for seed in f.p.SEEDS:
                    z.update(**contrast(picks[f"{a}-{seed}"], picks[f"{b}-{seed}"]), actions=1)
    return dict(
        menus=dict(stats), **{k: {q: dict(x) for q, x in v.items()} for k, v in counts.items()}
    )


def summary(table, scores):
    frames = selected(table, scores)
    matches = list(play.contrasts())
    return {
        k: switches([v for (_, t, _), v in frames.items() if ok(t, v)], matches)
        for k, ok in {
            "all": lambda t, v: True,
            "enabled": lambda t, v: v["queries"],
            "unserved": lambda t, v: not v["queries"],
            **{str(h): lambda t, v, h=h: t == h for _, h in op.wr.ORIGINS},
        }.items()
    }


def replay(out):
    table, scores = op.read(out)
    facts = json.loads((out / (access.KEY + ".json")).read_text())
    measured = access.summary(table, facts["evidence"])
    if measured != facts["access"] or any(
        f.r.checksum(out / k) != x for k, x in facts["source"].items()
    ):
        raise ValueError("inconsistent forecast access")
    keys = [op.KEY + ".json.gz", op.KEY + ".npz", access.KEY + ".json"]
    return dict(source={k: f.r.checksum(out / k) for k in keys}, panels=summary(table, scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=op.wr.r.OUTPUT)
    args = parser.parse_args()
    op.wr.r.write(args.out / (KEY + ".json"), replay(args.out))
