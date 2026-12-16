"""Six synchronized manual choices using frozen population forecasts or control policies."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from . import transition_predict as predict

f = predict.f
d = f.data
c = d.c
p = c.p
w = c.w
H = 6
ALGORITHMS = (*f.m.ARCHES, predict.MEAN, "ridge", "trees")
RULES = ("native", "hold", "steady/2", "rotation")
LEARNED = tuple((condition, name) for condition in d.TREATMENTS for name in ALGORITHMS)


def policies():
    return [*RULES, *[a + "-" + b for a, b in LEARNED]]


def folder(path, policy, job):
    return path / "live" / job[0] / c.file_name(policy)


def load_models(path, out, policy, forecast="decision"):
    if policy in RULES:
        return []
    condition, name = policy.split("-", 1)
    kinds = ("graph", "transformer") if name == predict.MEAN else (name,)
    digest = c.read(out / (forecast + "-fit.json.gz"))["sha256"]
    directory = path / "fits" / forecast
    selected = [
        predict.Frozen(directory, r, digest)
        for r in predict.runs(forecast == "calendar")
        if r.curriculum == condition and r.kind in kinds and r.variant == "full"
    ]
    if len(selected) != (1 if name == "ridge" else len(kinds) * 2) or any(
        not np.array_equal(net.scale, selected[0].scale) for net in selected
    ):
        raise ValueError("unpaired policy")
    return selected


def propose(client, root, views, models, *, horizon_index=0, menu=p.HELD, build=p.menu):
    candidates = {}
    features = []
    topology = []
    submitted = 0
    for i in root.players:
        view = views[i]
        options = build(view, menu)
        if tuple(options) != tuple(menu):
            raise ValueError("proposal order differs from score columns")
        candidates[i] = [options[b] for b in menu]

        def query(plan, owner=i):
            return client.project(root, owner, plan)

        forecasts, queries = c.f.estimates(candidates[i], query)
        submitted += queries
        x, links = f.r.Public(view).encode(candidates[i], forecasts)
        features.append(x)
        topology.append(f.m.local_edges(links))
    rows = np.stack(features)
    state = rows[:, 0, :, : f.r.STATIC]
    request = rows[:, :, :, f.r.STATIC :]
    selection = []
    for j in range(0, len(rows), 8):
        take = slice(j, j + 8)
        x = f.m.assemble(state[take], request[take])
        scores = [
            model.score(x, topology[take])[:, :, horizon_index, f.t.INDEX["people"]]
            for model in models
        ]
        average = np.mean(scores, axis=0)
        selection.extend(average)
    ranking = np.stack(selection)
    if not np.isfinite(ranking).all():
        raise FloatingPointError("invalid live forecast")
    slots = ranking.argmax(1)
    requests = {i: candidates[i][slots[j]] for j, i in enumerate(root.players)}
    same = sum(
        w.pc.signature(requests[i]) == w.pc.signature(candidates[i][0]) for i in root.players
    )
    return requests, dict(
        slots=slots.tolist(), forecasts=submitted, same=same, scores=ranking.tolist()
    )


def control(client, root, views, policy, models):
    if policy == "native":
        return None, {}
    if policy == "rotation":
        return {i: p.continue_policy(v) for i, v in views.items()}, {}
    if policy in RULES:
        return {i: p.menu(v, [policy])[policy] for i, v in views.items()}, {}
    return propose(client, root, views, models)


def play(client, root, policy, models, key, signature):
    views = {i: client.observe(root, i) for i in root.players}
    parents = c.book.founders(views)
    initial = state = c.book.state(views, parents)
    log = []
    error = None
    year = root.days_per_year
    for j in range(H):
        if not root.players:
            break
        orders, choices = control(client, root, views, policy, models)
        try:
            row, root, views, state, parents = c.step(
                client, root, orders, f"{key}/{policy}/live/{j}", state, parents
            )
        except c.DecisionError as exc:
            error = dict(
                at=j + 1, message=str(exc), requests=w.pc.signature(orders), choice=choices
            )
            break
        log.append(dict(**row, choice=choices))
    return dict(
        key=key,
        checkpoint=signature,
        policy=policy,
        initial=initial,
        year=year,
        log=log,
        error=error,
        weights=[net.meta["sha256"] for net in models],
    )


def jobs(path):
    return [j for j in c.starts(path, "maps") if j[1]["seed"] == c.visits.HELD and j[3] == "native"]


def verify_native(record, source):
    real = record["log"]
    old = source["log"][3:]
    if len(old) != 3 or len(real) < 3:
        raise ValueError("no native overlap")
    for row, historical in zip(real[:3], old, strict=True):
        for a, b in (
            ("active", "owners"),
            ("after", "after"),
            ("start", "days"),
            ("turn", "t"),
            ("duration", "duration"),
        ):
            if row[a] != historical[b]:
                raise ValueError("changed native chronology")
    if sum(x.get("people", 0) for x in real[2]["state"].values()) != source["closing"]["people"]:
        raise ValueError("native population differs")


def run(path, probe, out, selected, part, parts):
    d.calendar.check_code()
    legacy = {}
    with gzip.open(out.parent / "wego.json.gz", "rb") as file:
        for line in file:
            row = json.loads(line)
            if row["name"] == "native":
                legacy[row["origin"]["shape"], row["origin"]["t"]] = row
    cohort = jobs(path)
    if len(cohort) != 9:
        raise ValueError("live cohort")
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for policy in selected[part::parts]:
            models = load_models(path, out, policy)
            for job in cohort:
                t0 = time.monotonic()
                key, initial, addr, history = job
                where = folder(path, policy, job)
                root, signature = c.load_save(client, initial, addr, history)
                if not where.exists():
                    result = play(client, root, policy, models, key, signature)
                    c.dump(where, result)
                record = c.read(where)
                if (
                    record["checkpoint"] != signature
                    or record["policy"] != policy
                    or record["weights"] != [net.meta["sha256"] for net in models]
                ):
                    raise ValueError("stale live controller")
                if policy == "native":
                    verify_native(record, legacy[initial["name"], initial["index"]])
                print(
                    key,
                    policy,
                    len(record["log"]),
                    str(record["error"])[:150],
                    round(time.monotonic() - t0, 1),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--only", nargs="+", choices=policies())
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    f.setup()
    run(args.path, args.probe, args.out, args.only or policies(), args.part, args.parts)
