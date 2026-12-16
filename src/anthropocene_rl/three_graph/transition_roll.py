"""Reopen each decision reached by a manual control or a frozen learned selector."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import transition_live as live

c, f, d, p, w = live.c, live.f, live.d, live.p, live.w
SCRIPTS = (*p.STYLES, *live.RULES[1:])
SELECTORS = tuple(name for name in live.policies() if name not in live.RULES)
POLICIES = SCRIPTS + SELECTORS
SIGN = w.pc.signature


def canonical(x):
    return json.loads(json.dumps(x, allow_nan=False))


def requests(client, root, views, policy, index, previous):
    reference, chosen, features = {}, {}, {}
    picks = None
    if previous:
        if previous["active"] != list(root.players):
            raise ValueError("roster out of order")
        if previous["choice"]:
            picks = previous["choice"]["slots"]
    for j, i in enumerate(root.players):
        view = views[i]
        name = policy if picks is None else p.HELD[picks[j]]
        ref = p.menu(view, ["hold"])["hold"]
        request = p.continue_policy(view) if name == "rotation" else p.menu(view, [name])[name]
        reference[i] = ref
        chosen[i] = request

        def project(plan, owner=i):
            return client.project(root, owner, plan)

        orders = [ref, request]
        preview, _ = c.f.estimates(orders, project)
        x, edges = f.r.Public(view).encode(orders, preview)
        live_scores = [np.nan, np.nan]
        if picks is not None:
            scores = previous["choice"]["scores"][j]
            live_scores = [scores[0], scores[picks[j]]]
        features[i] = dict(
            state=x[0, :, : f.r.STATIC],
            request=x[:, :, f.r.STATIC :],
            edge=edges,
            years=root.turn_days / root.days_per_year,
            owner=i,
            step=index + 1,
            order=name,
            hashes=list(map(SIGN, orders)),
            live=live_scores,
        )
    if previous and previous["requests"] != SIGN(chosen):
        raise ValueError("changed live order")
    return reference, chosen, features


def targets(row, owner, year):
    if row is None:
        return np.full(f.t.D, np.nan)
    return f.t.future([row], owner, year, False)[0][0]


def episode(client, path, job, policy):
    key, initial, addr, history = job
    root, signature = c.load_save(client, initial, addr, history)
    source = None if policy in p.STYLES else c.read(live.folder(path, policy, job))
    if source and (signature, policy, key) != (
        source["checkpoint"],
        source["policy"],
        source["key"],
    ):
        raise ValueError("different history")
    native = c.read(live.folder(path, "native", job))["log"][0]
    views = {i: client.observe(root, i) for i in root.players}
    lineage = c.book.founders(views)
    prior = c.book.state(views, lineage)
    if source and canonical(prior) != source["initial"]:
        raise ValueError("different opening state")
    rows, ledgers = [], []
    failure = source["error"] if source else None
    for k in range(len(source["log"]) if source else live.H):
        if not root.players:
            break
        recorded = source["log"][k] if source else None
        hold, choice, inputs = requests(client, root, views, policy, k, recorded)
        current = c.book.founders(views)
        initial_state = c.book.state(views, current)
        frozen = client.capture(root)
        y = []
        native_error = None
        for name, action in (("hold", hold), ("native", None), ("selected", choice)):
            try:
                result = c.step(
                    client,
                    client.restore(frozen),
                    action,
                    f"{key}/{policy}/{k}/check/{name}",
                    initial_state,
                    current,
                )
            except c.DecisionError as exc:
                if name == "native" and k:
                    native_error = str(exc)
                    y.append(None)
                    continue
                if name != "selected" or source:
                    raise
                failure = dict(at=k + 1, message=str(exc), requests=SIGN(action))
                break
            y.append(canonical(result[0]))
        client.drop(frozen)
        if len(y) != 3:
            break
        ref, comparison, actual = y
        if not k and comparison != {j: v for j, v in native.items() if j != "choice"}:
            raise ValueError("failed to reproduce native")
        if choice == hold and actual != ref:
            raise ValueError("identical orders diverged")
        row, root, views, _, _ = result
        # The archived live replay attributes every daughter to the original founder.
        # The fresh one-step training target instead starts with each current owner.
        record = client.history(root, row["turn"])
        prior, lineage = c.book.close(prior, views, lineage, record)
        if recorded and canonical(dict(row, state=prior)) != {
            j: v for j, v in recorded.items() if j != "choice"
        }:
            raise ValueError("replay diverged from actual play")
        ledgers.append(
            dict(
                step=k + 1,
                start=row["start"],
                ids=[SIGN(item) if item is not None else None for item in y],
                durations=[item["duration"] if item is not None else None for item in y],
                joint=[item["requests"] if item is not None else None for item in y],
                nativeFailure=native_error,
            )
        )
        for owner, public in inputs.items():
            rows.append(
                dict(
                    **public,
                    opening=f.t.previous(initial_state[owner]),
                    y=np.stack(
                        [
                            targets(item, owner, root.days_per_year)
                            for item in (ref, actual, comparison)
                        ]
                    ),
                )
            )
    if source and len(ledgers) != len(source["log"]):
        raise ValueError("lost a live interval")
    note = dict(
        key=key,
        policy=policy,
        checkpoint=signature,
        daysPerYear=root.days_per_year,
        log=ledgers,
        failure=failure,
        source=SIGN(source) if source else None,
    )
    return rows, note


def location(path, key, policy):
    return path / "repeated" / key / (policy.replace("/", "-") + ".npz")


def write(filename, rows, note):
    filename.parent.mkdir(exist_ok=True, parents=True)
    columns = {k: np.stack([r[k] for r in rows]) for k in rows[0] if k != "edge"} if rows else {}
    lengths = [len(r["edge"]) for r in rows]
    tmp = filename.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            **columns,
            info=json.dumps(note, allow_nan=False),
            edges=np.concatenate([r["edge"] for r in rows]) if rows else np.zeros((0, 3)),
            offset=np.cumsum([0, *lengths]),
        )
    tmp.replace(filename)


def collect(path, probe, policies, part, parts):
    d.calendar.check_code()
    jobs = [(j, a) for a in policies for j in live.jobs(path)]
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for job, name in jobs[part::parts]:
            start = time.monotonic()
            dest = location(path, job[0], name)
            if not dest.exists():
                write(dest, *episode(client, path, job, name))
            with np.load(dest, allow_pickle=False) as arch:
                note = json.loads(str(arch["info"]))
                n = len(arch["offset"]) - 1
            if note["key"] != job[0] or note["policy"] != name:
                raise ValueError("unexpected episode")
            print(
                job[0],
                name,
                n,
                len(note["log"]),
                note["failure"],
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--probe", type=Path, required=True)
    a.add_argument("--only", nargs="+", choices=POLICIES)
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    args = a.parse_args()
    if not 0 <= args.part < args.parts:
        a.error("invalid shard")
    collect(args.path, args.probe, args.only or POLICIES, args.part, args.parts)
