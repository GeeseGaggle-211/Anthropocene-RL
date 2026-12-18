"""Play original and extended programs. Use new public records only after settlement."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import transition_craft_fit as study
from . import transition_live as live

f, crafts, p, c, w = study.f, study.crafts, live.p, live.c, live.w
HEALTH = (
    "nutrition",
    "clothing",
    "housing",
    "water",
    "welfare",
    "exposure",
    "mortality",
    "fertility",
    "starvation",
    "disease",
    "crowding",
)
GROUPS = ("primary", "script", "expanded", "trained", "trained16")


def policies(group):
    if group == "primary":
        return live.policies()
    if group == "script":
        return list(crafts.NAMES[1:])
    return [a + "-" + b for a, b in live.LEARNED if group == "expanded" or a == "varied"]


def source(group):
    return study.MIX if group in ("trained", "trained16") else study.PREVIOUS


def proposals(view, menu):
    if menu not in (p.HELD, crafts.UNION):
        raise ValueError("wrong proposal set")
    return crafts.menu(view, menu == crafts.UNION)


def locations(path, key, group, policy):
    return path / "craft-play" / key / group / c.file_name(policy)


def readouts(views):
    """Count all residents and weight each field only over camps reporting it."""
    weights = Counter()
    totals = Counter()
    residents = 0
    for v in views.values():
        home = p.home(c.book.camp_id(v))
        row = p.values(v.entities[home])
        n = row["linked"]
        residents += n
        for k in HEALTH:
            if k in row:
                weights[k] += n
                totals[k] += n * row[k]
    return dict(residents=residents, weights=weights, totals=totals)


def previous_orders(views, policy, row):
    if list(views) != row["active"]:
        raise ValueError("roster changed")
    if policy == "native":
        return None
    result = {}
    for j, (owner, v) in enumerate(views.items()):
        if policy == "rotation":
            result[owner] = p.continue_policy(v)
        else:
            name = p.HELD[row["choice"]["slots"][j]] if row["choice"] else policy
            result[owner] = p.menu(v, [name])[name]
    if w.pc.signature(result) != row["requests"]:
        raise ValueError("old choices no longer reproduce the orders")
    return result


def models(path, out, policy, group, fit):
    if group in ("primary", "script"):
        return []
    if group == "expanded":
        return live.load_models(path, out, policy)
    _, method = policy.split("-", 1)
    names = ("graph", "transformer") if method == live.predict.MEAN else (method,)
    voters = [
        study.predict.Frozen(path / "fits" / study.MIX, run, fit)
        for run in study.shared.runs()
        if run.kind in names
    ]
    if len(voters) != (1 if method == "ridge" else len(names) * 2) or any(
        not np.array_equal(x.scale, voters[0].scale) for x in voters
    ):
        raise ValueError("unpaired models")
    return voters


def play(client, path, job, group, policy, voters, *, observe=None):
    key, initial, addr, arm = job
    root, stamp = c.load_save(client, initial, addr, arm)
    actors = {i: client.observe(root, i) for i in root.players}
    parents = c.book.founders(actors)
    state = c.book.state(actors, parents)
    old = c.read(live.folder(path, policy, job)) if group == "primary" else None
    if old and (old["checkpoint"] != stamp or not len(old["log"]) == live.H):
        raise ValueError("primary comparison not complete")
    first = readouts(actors)
    log = []
    error = None
    start = root.days
    year = root.days_per_year
    for j in range(live.H):
        if not root.players:
            break
        choice = {}
        if old:
            prior = old["log"][j]
            orders = previous_orders(actors, policy, prior)
            choice = prior["choice"]
        elif group == "script":
            orders = {i: crafts.programs(v, p.base(v)[0], True)[policy] for i, v in actors.items()}
        else:
            menu = p.HELD if group == "trained16" else crafts.UNION
            orders, choice = live.propose(client, root, actors, voters, menu=menu, build=proposals)
        try:
            row, root, actors, state, parents = c.step(
                client, root, orders, f"{key}/{group}/{policy}/run/{j}", state, parents
            )
        except c.DecisionError as exc:
            if old:
                raise
            error = dict(at=j + 1, message=str(exc), requests=w.pc.signature(orders), choice=choice)
            break
        digest = w.pc.signature(row)
        if old and w.pc.signature({k: v for k, v in prior.items() if k != "choice"}) != digest:
            raise ValueError("old ledger no longer matches")
        if group == "script" and not j:
            source = c.read(path / "crafts" / key / c.file_name(policy))
            if not source["log"] or w.pc.signature(source["log"][0]) != digest:
                raise ValueError("craft program mismatch")
        health = readouts(actors)
        total = Counter()
        for ledger in state.values():
            total.update(ledger)
        if total["people"] != health["residents"]:
            raise ValueError("public population mismatch")
        if observe is not None:
            observe(orders, choice, row, actors)
        log.append(
            dict(
                observed=health,
                hash=digest,
                requests=row["requests"],
                active=row["active"],
                after=row["after"],
                start=row["start"],
                duration=row["duration"],
                audit=row["audit"],
                summary={
                    k: total[k]
                    for k in (
                        "people",
                        "births",
                        "deaths",
                        "trades",
                        "splits",
                        "yearsLived",
                        "welfareYears",
                        "food",
                        "Cloth",
                        "Pots",
                        "Housing",
                        "HousingMaterial",
                        "Tools",
                        "HandTools",
                        "mastered",
                        "Wood",
                        "Clay",
                        "Stone",
                    )
                },
                slots=choice.get("slots"),
                firstScores=choice.get("scores") if not j and voters else None,
            )
        )
    return dict(
        key=key,
        group=group,
        policy=policy,
        checkpoint=stamp,
        opening=first,
        start=start,
        year=year,
        log=log,
        error=error,
        weights=[model.meta["sha256"] for model in voters],
    )


def run(path, out, probe, groups, part, parts):
    f.setup()
    study.d.calendar.check_code()
    fit = study.Panel(out).sha if any(source(g) == study.MIX for g in groups) else None
    population = live.jobs(path)
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for group in groups:
            work = [(policy, job) for policy in policies(group) for job in population]
            current = None
            for policy, job in work[part::parts]:
                target = locations(path, job[0], group, policy)
                if target.exists():
                    continue
                if policy != current:
                    voters = models(path, out, policy, group, fit)
                    current = policy
                begin = time.monotonic()
                result = play(client, path, job, group, policy, voters)
                c.dump(target, result)
                print(
                    job[0],
                    group,
                    policy,
                    len(result["log"]),
                    result["error"],
                    round(time.monotonic() - begin, 1),
                    flush=True,
                )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--probe", type=Path, required=True)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--groups", choices=GROUPS, nargs="+", default=GROUPS)
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    args = a.parse_args()
    if not 0 <= args.part < args.parts:
        a.error("invalid shard")
    run(args.path, args.out, args.probe, args.groups, args.part, args.parts)
