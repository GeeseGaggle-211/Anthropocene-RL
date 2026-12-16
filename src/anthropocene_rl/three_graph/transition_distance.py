"""Audit horizon-specific choices against the actual, jointly settled WEGO profiles."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from . import transition_horizon as probe

f, d, c, w, live = probe.f, probe.d, probe.c, probe.w, probe.live
IX = f.t.INDEX["people"]


def estimate(spec, physical, policy, people):
    curriculum, name = policy.split("-", 1)
    methods = ("graph", "transformer") if name == live.predict.MEAN else (name,)
    runs = [
        x.name
        for x in live.predict.runs(physical)
        if x.curriculum == curriculum and x.variant == "full" and x.kind in methods
    ]
    weights = [spec["metadata"][name]["sha256"] for name in runs]
    return np.mean([people[name] for name in runs], axis=0), weights


def verify_log(item, label, physical):
    repeated = label == "repeated"
    if physical and repeated:
        raise ValueError("no repeated calendar selector")
    data = item[label]
    rows, error = data["steps"], data["error"]
    day = item["start"]
    owners = item["active"]
    people = sum(item["people"].values())
    goal = live.H if repeated else item["distance"]
    for index, s in enumerate(rows):
        if (
            s["start"] != day
            or s["duration"] <= 0
            or owners != s["active"]
            or set(s["people"]) != set(item["people"])
        ):
            raise ValueError("broken trajectory")
        if index and s["turn"] != rows[index - 1]["turn"] + 1:
            raise ValueError("turn jump")
        if probe.elapsed(item["start"], day, item["year"], index, goal, physical):
            raise ValueError("ran past the first crossing")
        choose = repeated or index == 0
        if choose != ("slots" in s) or (choose and len(s["slots"]) != len(owners)):
            raise ValueError("different continuation schedule")
        if choose and any(k < 0 or k >= len(live.p.HELD) for k in s["slots"]):
            raise ValueError("unknown proposal")
        people += s["flows"]["births"] - s["flows"]["deaths"]
        if people != sum(s["people"].values()):
            raise ValueError("population imbalance")
        day += s["duration"]
        owners = s["after"]
    if error and error["at"] != len(rows) + 1:
        raise ValueError("bad refusal timing")
    if rows:
        if rows[0]["requests"] != item["submissions"] or rows[0]["scoreDigest"] != w.pc.signature(
            item["scores"]
        ):
            raise ValueError("unexpected first request")
        if rows[0]["slots"] != np.argmax(item["scores"], axis=1).tolist():
            raise ValueError("wrong first slot")
    elif error and error["requests"] != item["submissions"]:
        raise ValueError("mismatched failed order")
    complete = probe.elapsed(item["start"], day, item["year"], len(rows), goal, physical)
    if error and complete:
        raise ValueError("refusal after end")
    years = (day - item["start"]) / item["year"]
    lived = sum(z["flows"]["yearsLived"] for z in rows)
    welfare = sum(z["flows"]["welfareYears"] for z in rows) / lived if lived else None
    return dict(
        turns=len(rows),
        complete=complete,
        error=error,
        elapsed=years,
        welfare=welfare,
        overshoot=years - goal if physical and complete else None,
        population=[sum(q["people"].values()) for q in rows],
    )


def inspect(panel, spec, models, live_results, item, reference):
    physical = panel.physical
    b = panel.data
    key = item["key"]
    policy = item["policy"]
    h = item["horizonIndex"]
    expected, weights = models
    if (
        weights != item["weights"]
        or spec["horizons"][h] != item["distance"]
        or f.study(physical) != item["time"]
    ):
        raise ValueError("wrong weights, distance or clock")
    if (
        item["checkpoint"] != reference["checkpoint"]
        or item["start"] != reference["log"][0]["start"]
        or item["year"] != reference["year"]
    ):
        raise ValueError("unmatched history")
    order = item["active"]
    if order != reference["log"][0]["active"]:
        raise ValueError("different initial actors")
    lookup = {int(b["owner"][j]): j for j in np.flatnonzero(b["key"] == key)}
    if set(lookup) != set(order):
        raise ValueError("wrong villages")
    i = np.array([lookup[who] for who in order])
    opening = b["opening"][i, IX]
    np.testing.assert_equal(opening, [item["people"][str(who)] for who in order])
    scores = np.asarray(item["scores"])
    np.testing.assert_allclose(scores, expected[i, :, h], rtol=1e-4, atol=2e-5)
    slot = scores.argmax(1)
    np.testing.assert_equal(slot, expected[i, :, h].argmax(1))
    chosen = scores[np.arange(len(slot)), slot]
    scale = panel.units[i, h, IX]
    native = np.maximum(
        0,
        np.sinh(np.clip(chosen * spec["scale"][h][IX] + np.arcsinh(opening / scale), -30, 30))
        * scale,
    )
    projected = b["y"][i, slot, h, IX]
    hold = b["y"][i, 0, h, IX]
    note = dict(
        key=key,
        policy=policy,
        distance=item["distance"],
        owners=len(i),
        initial=float(opening.sum()),
        gap=float(np.max(abs(scores - expected[i, :, h]))),
        prediction=float(native.sum()),
        manualReference=float(hold.sum()) if np.isfinite(hold).all() else None,
        localProfileSum=float(projected.sum()) if np.isfinite(projected).all() else None,
        continuation=verify_log(item, "continuation", physical),
    )
    if not physical:
        if item["continuation"]["steps"][:1] != item["repeated"]["steps"][:1]:
            raise ValueError("different first order")
        note["repeated"] = verify_log(item, "repeated", False)
        for tag in ("native", "hold", policy):
            prev = live_results[tag][key]
            note["one" if tag == policy else tag] = dict(
                final=prev["final"],
                welfare=prev["welfare"],
                complete=prev["complete"],
                elapsed=prev["calendar"],
            )
    for label in ("continuation",) if physical else ("continuation", "repeated"):
        rows = item[label]["steps"]
        if physical:
            at = rows[-1] if note[label]["complete"] else None
        else:
            horizon = item["distance"]
            at = rows[horizon - 1] if len(rows) >= horizon else None
        if at is not None:
            y = np.array([at["people"][str(who)] for who in order])
            note[label].update(
                through=float(y.sum()),
                mae=float(np.abs(native - y).mean()),
                bias=float((native - y).mean()),
            )
    return note


def comparisons(records):
    def ratios(pairs):
        if any(y <= 0 for _, y in pairs):
            raise ValueError("undefined reference denominator")
        if not pairs:
            return dict(n=0)
        values = [x / y for x, y in pairs]
        return dict(
            n=len(pairs),
            wins=sum(q > 1 for q in values),
            ties=values.count(1),
            geometric=statistics.geometric_mean(values) if min(values) > 0 else 0.0,
            pooled=sum(x for x, y in pairs) / sum(y for x, y in pairs),
            ratios=values,
        )

    def stats(label):
        selected = [q for q in records if "through" in q[label]]
        owners = sum(q["owners"] for q in selected)
        return dict(
            n=len(selected),
            owners=owners,
            **{
                k: sum(q[label][k] * q["owners"] for q in selected) / owners if owners else None
                for k in ("mae", "bias")
            },
        )

    fixed = [q for q in records if "through" in q["continuation"]]
    results = dict(
        n=len(records),
        fixed=stats("continuation"),
        vsHold=ratios(
            [
                (q["continuation"]["through"], q["manualReference"])
                for q in fixed
                if q["manualReference"] is not None
            ]
        ),
        profileGaps=[
            q["localProfileSum"] - q["continuation"]["through"]
            for q in fixed
            if q["localProfileSum"] is not None
        ],
    )
    if "repeated" in records[0]:
        results["replanned"] = stats("repeated")
        results["vsContinuation"] = ratios(
            [
                (q["repeated"]["through"], q["continuation"]["through"])
                for q in fixed
                if "through" in q["repeated"]
            ]
        )
        for k in ("native", "hold", "one"):
            rows = [q for q in records if q["repeated"]["complete"] and q[k]["complete"]]
            results[k] = ratios([(q["repeated"]["population"][-1], q[k]["final"]) for q in rows])
            if rows:
                results[k]["welfareDifference"] = statistics.mean(
                    q["repeated"]["welfare"] - q[k]["welfare"] for q in rows
                )
                results[k]["elapsedDifference"] = max(
                    abs(q["repeated"]["elapsed"] - q[k]["elapsed"]) for q in rows
                )
    return results


def archive(path, out, physical):
    tag = f.study(physical)
    panel = f.Panel(out, physical, True)
    spec = c.read(out / (tag + "-scores.json.gz"))
    file = out / (tag + "-people.npz")
    live_report = json.loads((out / "live.json").read_text())
    original = out / "live-ledgers.json.gz"
    if (
        spec["population"] != d.digest(file)
        or spec["inputs"][1] != panel.sha
        or d.digest(original) != live_report["sha256"]
    ):
        raise ValueError("unmatched forecasts and native worlds")
    prior = c.read(original)
    result = {}
    cases = []
    trials = []
    current = None
    with np.load(file, allow_pickle=False) as scores:
        for policy, job, h in probe.tasks(path, physical):
            if current != policy:
                models = estimate(spec, physical, policy, scores)
                current = policy
            item = c.read(probe.file(path, physical, policy, job, h))
            if (item["key"], item["policy"], item["horizonIndex"]) != (job[0], policy, h):
                raise ValueError("wrong intervention")
            cases.append(
                inspect(panel, spec, models, live_report["worlds"], item, prior[job[0] + "/native"])
            )
            trials.append(item)
    for name in probe.POLICIES:
        result[name] = {}
        for h in probe.indices(physical):
            value = panel.horizons[h]
            groups = [q for q in cases if q["policy"] == name and q["distance"] == value]
            result[name][value] = comparisons(groups)
    artifact = out / (tag + "-paths.json.gz")
    c.dump(artifact, trials)
    c.dump(
        out / (tag + "-distance.json.gz"),
        dict(
            inspection=panel.sha,
            live=live_report["sha256"],
            forecasts=spec["population"],
            paths=d.digest(artifact),
            cases=cases,
            results=result,
        ),
    )
    print(
        len(cases), "matched openings", max(q["gap"] for q in cases), "maximum opening difference"
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--calendar", action="store_true")
    args = a.parse_args()
    archive(args.path, args.out, args.calendar)
