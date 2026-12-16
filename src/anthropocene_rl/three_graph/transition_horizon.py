"""Read longer-term population scores in closed loop and under their specified continuation."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import transition_live as live

f, d, c, p, w = live.f, live.d, live.c, live.p, live.w
HORIZONS = {False: c.HORIZONS, True: d.calendar.YEARS}
POLICIES = tuple(a + "-" + b for a, b in live.LEARNED)


def indices(physical):
    return range(0 if physical else 1, len(HORIZONS[physical]))


def tasks(path, physical):
    jobs = [job for job in live.jobs(path) if not physical or job[1]["index"] == 6]
    if len(jobs) != (3 if physical else 9):
        raise ValueError("expected native-history worlds")
    return [(policy, job, h) for policy in POLICIES for job in jobs for h in indices(physical)]


def file(path, physical, policy, job, h):
    distance = HORIZONS[physical][h]
    return path / "distance" / f.study(physical) / job[0] / f"{policy}-{distance}.json.gz"


def elapsed(start, end, year, turns, horizon, physical):
    return end - start >= year * horizon if physical else turns >= horizon


def totals(states):
    x = Counter()
    for row in states.values():
        x.update(row)
    return x


def compact(row, choices):
    total = totals(row["state"])
    item = dict(
        identity=w.pc.signature(row),
        requests=row["requests"],
        active=row["active"],
        after=row["after"],
        turn=row["turn"],
        start=row["start"],
        duration=row["duration"],
        people={i: v.get("people", 0) for i, v in row["state"].items()},
        flows={
            k: total[k]
            for k in ("births", "deaths", "yearsLived", "welfareYears", "splits", "trades")
        },
    )
    if choices:
        values = np.asarray(choices["scores"])
        if (
            values.shape != (len(row["active"]), len(p.HELD))
            or choices["slots"] != values.argmax(1).tolist()
        ):
            raise ValueError("selected program is not the first maximum")
        item.update(
            slots=choices["slots"],
            unchanged=choices["same"],
            scoreDigest=w.pc.signature(choices["scores"]),
        )
    return item


def drive(client, root, views, initial, models, h, physical, repeat, first, nonce):
    steps = []
    error = None
    parents = c.book.founders(views)
    state = initial
    start = root.days
    horizon = live.H if repeat else HORIZONS[physical][h]
    for j in range(d.calendar.CAP if physical else horizon):
        if not root.players:
            break
        if not j:
            orders, choices = first
        elif repeat:
            orders, choices = live.propose(client, root, views, models, horizon_index=h)
        else:
            orders, choices = {i: p.continue_policy(v) for i, v in views.items()}, {}
        try:
            row, root, views, state, parents = c.step(
                client, root, orders, f"{nonce}/{j}", state, parents
            )
        except c.DecisionError as exc:
            error = dict(
                at=j + 1,
                message=str(exc),
                requests=w.pc.signature(orders),
                active=list(root.players),
                slots=choices.get("slots"),
            )
            break
        steps.append(compact(row, choices))
        if elapsed(start, root.days, root.days_per_year, len(steps), horizon, physical):
            break
    return dict(steps=steps, error=error)


def trial(client, job, physical, policy, models, h):
    key, initial, addr, history = job
    root, signature = c.load_save(client, initial, addr, history)
    views = {i: client.observe(root, i) for i in root.players}
    before = c.book.state(views, c.book.founders(views))
    first = live.propose(client, root, views, models, horizon_index=h)
    distance = HORIZONS[physical][h]
    nonce = f"{key}/{policy}/{f.study(physical)}/{distance}"
    save = client.capture(root)
    try:
        result = dict(
            key=key,
            checkpoint=signature,
            time=f.study(physical),
            policy=policy,
            distance=distance,
            horizonIndex=h,
            year=root.days_per_year,
            start=root.days,
            active=list(root.players),
            people={i: v.get("people", 0) for i, v in before.items()},
            weights=[model.meta["sha256"] for model in models],
            scores=first[1]["scores"],
            submissions=w.pc.signature(first[0]),
            continuation=drive(
                client,
                client.restore(save),
                views,
                before,
                models,
                h,
                physical,
                False,
                first,
                nonce + "/continuation",
            ),
        )
        if not physical:
            result["repeated"] = drive(
                client,
                client.restore(save),
                views,
                before,
                models,
                h,
                physical,
                True,
                first,
                nonce + "/live",
            )
            a, b = result["continuation"], result["repeated"]
            if a["steps"][:1] != b["steps"][:1] or (not a["steps"] and a["error"] != b["error"]):
                raise ValueError("different first settlements")
    finally:
        client.drop(save)
    return result


def collect(path, out, probe, physical, part, parts):
    spec = tasks(path, physical)
    current = None
    f.setup()
    d.calendar.check_code()
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for policy, job, h in spec[part::parts]:
            if policy != current:
                models = live.load_models(path, out, policy, forecast=f.study(physical))
                current = policy
            location = file(path, physical, policy, job, h)
            if location.exists():
                continue
            begin = time.monotonic()
            row = trial(client, job, physical, policy, models, h)
            c.dump(location, row)
            print(
                job[0],
                policy,
                row["distance"],
                len(row["continuation"]["steps"]),
                row["continuation"]["error"],
                row.get("repeated", {}).get("error"),
                round(time.monotonic() - begin, 1),
                flush=True,
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--probe", type=Path, required=True)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--calendar", action="store_true")
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    args = a.parse_args()
    if not 0 <= args.part < args.parts:
        a.error("invalid shard")
    collect(args.path, args.out, args.probe, args.calendar, args.part, args.parts)
