"""Run one common opening program across villages, or take the native opening or path."""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from . import transition_horizon as h

c, p, d, live = h.c, h.p, h.d, h.live
cal = d.calendar
NATIVE = ("native-first", "native")
NEW = (*NATIVE, *p.STYLES)
ALL = (*p.HELD, *NATIVE)
signature = c.w.pc.signature


def first(base, program):
    if program in NATIVE:
        return None
    if program not in p.HELD:
        raise ValueError("unknown policy")
    labels = {k: {program: program} for k in base["public"]}
    return cal.committed(dict(base, labels=labels), program)


def run(client, root, views, base, program):
    orders = first(base, program)
    parents = c.book.founders(views)
    state = c.book.state(views, parents)
    error = None
    log = []
    for j in range(cal.CAP):
        if not root.players or root.days - base["start"] >= max(cal.YEARS) * base["year"]:
            break
        if j and program != "native":
            orders = {i: p.continue_policy(v) for i, v in views.items()}
        try:
            row, root, views, state, parents = c.step(
                client, root, orders, f"{base['key']}/calendar-anchor/{program}/{j}", state, parents
            )
        except c.DecisionError as exc:
            error = dict(at=j + 1, message=str(exc), requests=signature(orders))
            break
        log.append(row)
    return dict(config=base["config"], arm=program, swap=False, log=log, error=error)


def file(path, key, program):
    return path / ("anchors" if program in NEW else "calendar") / key / c.file_name(program)


def checked(path, base, program):
    key = base["key"]
    row = c.read(file(path, key, program))
    if row["arm"] != program or row["swap"] or (program not in NEW and row["code"] != cal.CODE):
        raise ValueError("unexpected program")
    d.confirm(base, row, signature(first(base, program)))
    if program in NATIVE:
        prior = c.read(path / "live" / key / c.file_name("native"))
        if prior["checkpoint"] != base["checkpoint"]:
            raise ValueError("changed native save")
        n = live.H if program == "native" else 1
        expected = [{k: v for k, v in q.items() if k != "choice"} for q in prior["log"][:n]]
        if len(expected) != n or expected != row["log"][:n]:
            raise ValueError("native replay differs")
    return row


def jobs(path):
    return [job for job in live.jobs(path) if job[1]["index"] == 6]


def collect(path, probe, part, parts):
    cal.check_code()
    with c.w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for job in jobs(path):
            key, initial, addr, history = job
            base = c.read(path / "matched" / key / "base.json.gz")
            root, checkpoint = c.load_save(client, initial, addr, history)
            if checkpoint != base["checkpoint"] or key != base["key"]:
                raise ValueError("unmatched calendar anchor")
            views = {i: client.observe(root, i) for i in root.players}
            options = {i: p.menu(v, p.HELD) for i, v in views.items()}
            for program in p.HELD:
                if signature(first(base, program)) != signature(
                    {i: b[program] for i, b in options.items()}
                ):
                    raise ValueError("not a fixed local program")
            save = client.capture(root)
            for program in NEW[part::parts]:
                dest = file(path, key, program)
                start = time.monotonic()
                if not dest.exists():
                    c.dump(dest, run(client, client.restore(save), views, base, program))
                row = checked(path, base, program)
                print(
                    key,
                    program,
                    len(row["log"]),
                    row["error"],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            client.drop(save)


def summarize(rows, start, year, threshold):
    j = cal.crossing(rows, year, threshold)
    if j is None:
        return None
    last = rows[j - 1]
    elapsed = (last["start"] + last["duration"] - start) / year
    total = sum(q["flows"]["yearsLived"] for q in rows[:j])
    welfare = sum(q["flows"]["welfareYears"] for q in rows[:j]) / total if total else None
    return dict(people=sum(last["people"].values()), welfare=welfare, elapsed=elapsed, turns=j)


def stats(source, reference):
    pairs = [
        (s, r) for s, r in zip(source, reference, strict=True) if s is not None and r is not None
    ]
    if not pairs:
        return dict(n=0)
    ratio = [s["people"] / r["people"] for s, r in pairs]
    delta = [
        s["welfare"] - r["welfare"]
        for s, r in pairs
        if s["welfare"] is not None and r["welfare"] is not None
    ]
    return dict(
        n=len(pairs),
        wins=sum(q > 1 for q in ratio),
        ties=ratio.count(1.0),
        ratios=ratio,
        geometric=statistics.geometric_mean(ratio) if min(ratio) > 0 else 0.0,
        welfareN=len(delta),
        welfareDifference=statistics.mean(delta) if delta else None,
        deltaYears=[s["elapsed"] - r["elapsed"] for s, r in pairs],
    )


def average(rows):
    # Each fixed program has equal weight within one world, including aliases.
    if len(rows) != len(p.HELD) or any(q is None for q in rows):
        return None
    return {
        k: statistics.mean(q[k] for q in rows) if all(q[k] is not None for q in rows) else None
        for k in ("people", "elapsed", "welfare")
    }


def report(path, out):
    distance = out / "calendar-distance.json.gz"
    labels = c.read(distance)
    archive = []
    keys = []
    points = {}
    for key, *_ in jobs(path):
        keys.append(key)
        base = c.read(path / "matched" / key / "base.json.gz")
        for program in ALL:
            row = checked(path, base, program)
            steps = [h.compact(s, {}) for s in row["log"]]
            archive.append(
                dict(
                    key=key,
                    checkpoint=base["checkpoint"],
                    program=program,
                    start=base["start"],
                    year=base["year"],
                    steps=steps,
                    initial={i: v.get("people", 0) for i, v in base["state"].items()},
                    error=row["error"],
                )
            )
            for threshold in cal.YEARS:
                points[key, program, threshold] = summarize(
                    steps, base["start"], base["year"], threshold
                )
        for threshold in cal.YEARS:
            points[key, "uniform", threshold] = average([points[key, a, threshold] for a in p.HELD])
    for case in labels["cases"]:
        key, policy, threshold = case["key"], case["policy"], case["distance"]
        item = case["continuation"]
        if points[key, "hold", threshold]["people"] != case["manualReference"]:
            raise ValueError("continuity differs")
        points[key, policy, threshold] = (
            dict(
                people=item["through"],
                welfare=item["welfare"],
                elapsed=item["elapsed"],
                turns=item["turns"],
            )
            if item["complete"]
            else None
        )
    controls = (*ALL, "uniform")
    result = {}
    for policy in (*controls, *labels["results"]):
        result[policy] = {}
        for threshold in cal.YEARS:
            rows = [points[key, policy, threshold] for key in keys]
            result[policy][threshold] = dict(
                worlds=rows,
                versus={
                    ref: stats(rows, [points[key, ref, threshold] for key in keys])
                    for ref in controls
                },
            )
    c.dump(
        out / "calendar-anchors.json.gz",
        dict(distance=d.digest(distance), keys=keys, trajectories=archive, results=result),
    )
    print(len(keys), len(result), len(archive), sum(len(q["steps"]) for q in archive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--out", type=Path, default=h.f.DEFAULT_OUT)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("bad shard")
    if args.probe:
        collect(args.path, args.probe, args.part, args.parts)
    else:
        report(args.path, args.out)
