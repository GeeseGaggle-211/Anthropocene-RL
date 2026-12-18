"""Hindsight-only feasibility diagnostics on frozen inspection histories. Never actor input."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

from . import transition_isolate as select

live = select.live
d = live.d
c = d.c
p = c.p
w = c.w
SLOTS = p.HELD


def unilateral(client, root, order, owner, prior, lineage, nonce):
    explicit = {owner: order}
    transition = client.step(
        root,
        nonce,
        orders={owner: order["orders"]},
        plans={owner: order["plans"]} if order["plans"] else {},
        hunts=order["hunts"],
        native=tuple(i for i in root.players if i != owner),
    )
    audit = w.audit(explicit, transition)
    after = transition.after
    record = client.history(after, root.turn)
    views = {i: client.observe(after, i) for i in after.players}
    if after.days != root.days + transition.duration or record["Duration"] != transition.duration:
        raise ValueError("cadence")
    totals, _ = c.book.close(prior, views, lineage, record)
    return dict(
        request=w.pc.signature(order), state=totals[owner], audit=audit, people=population(totals)
    )


def population(states):
    return sum(x.get("people", 0) for x in states.values())


def short(row):
    state = Counter()
    for x in row["state"].values():
        state.update(x)
    return dict(
        digest=w.pc.signature(row),
        request=row["requests"],
        trade=row["trade"],
        duration=row["duration"],
        people=population(row["state"]),
        covered=all(d.targets.present(x) for x in row["state"].values()),
        summary=state,
        audit=row["audit"],
    )


def sample(native, outcomes):
    # The diagnostic never submits a concatenated population total. Submit the actual requests.
    if any(i not in row["state"] for row in outcomes for i in native):
        raise ValueError("lost trial owner")
    return {
        i: max(
            range(len(outcomes)),
            key=lambda j, owner=i: outcomes[j]["state"][owner].get("people", 0),
        )
        for i in native
    }


def native_peers(client, snap, base, menu, lineage, before, key, reference):
    rows = []
    for owner in select.select(base):
        trials = {}
        for action in SLOTS:
            order = menu[owner][action]
            digest = w.pc.signature(order)
            if digest not in trials:
                result = unilateral(
                    client,
                    client.restore(snap),
                    order,
                    owner,
                    before,
                    lineage,
                    f"{key}/{owner}/{action}/mixed",
                )
                trials[digest] = result
        slots = [w.pc.signature(menu[owner][k]) for k in SLOTS]
        rows.append(
            dict(owner=owner, native=reference["state"][owner], profiles=[trials[k] for k in slots])
        )
    return rows


def hindsight(client, path, job):
    key, initial, addr, history = job
    dest = path / "hindsight" / key
    root, signature = c.load_save(client, initial, addr, history)
    base = c.read(path / "matched" / key / "base.json.gz")
    if base["checkpoint"] != signature:
        raise ValueError("wrong history")
    native = c.read(live.folder(path, "native", job))["log"][0]
    for index in range(live.H):
        start = time.monotonic()
        views = {i: client.observe(root, i) for i in root.players}
        lineage = c.book.founders(views)
        before = c.book.state(views, lineage)
        snap = client.capture(root)
        menu = {i: p.menu(v, SLOTS) for i, v in views.items()}
        rotation = {i: p.assignment(v, SLOTS) for i, v in views.items()}
        profiles = [{i: menu[i][rotation[i][b]] for i in views} for b in SLOTS]
        file = dest / f"{index}.json.gz"
        if not file.exists():

            def simulate(proposals, label, snapshot=snap, step=index, pop=before, owners=lineage):
                return c.step(
                    client,
                    client.restore(snapshot),
                    proposals,
                    f"{key}/hindsight/{step}/{label}",
                    pop,
                    owners,
                )[0]

            comparison = simulate(None, "native")
            if not index:
                if short(comparison)["digest"] != w.pc.signature(
                    {k: v for k, v in native.items() if k != "choice"}
                ):
                    raise ValueError("native trajectory mismatch")
                mixed = dest / "native-peers.json.gz"
                if not mixed.exists():
                    c.dump(
                        mixed,
                        native_peers(client, snap, base, menu, lineage, before, key, comparison),
                    )
            outcomes = [simulate(request, j) for j, request in enumerate(profiles)]
            if not index:
                for arm, trial in zip(SLOTS, outcomes, strict=True):
                    prev = c.read(path / "matched" / key / c.file_name(arm))["log"][0]
                    if w.pc.signature(trial) != w.pc.signature(prev):
                        raise ValueError("changed historical trial")
            winners = sample(root.players, outcomes)
            assembled = {i: profiles[j][i] for i, j in winners.items()}
            apparent = sum(outcomes[j]["state"][i]["people"] for i, j in winners.items())
            outcomes.append(simulate(assembled, "assembled"))
            best = max(range(len(outcomes)), key=lambda j: population(outcomes[j]["state"]))
            c.dump(
                file,
                dict(
                    key=key,
                    checkpoint=signature,
                    opening=population(before),
                    t=root.turn,
                    days=root.days,
                    native=short(comparison),
                    arms=[short(x) for x in outcomes],
                    combination=winners,
                    unrealized=apparent,
                    pick=best,
                ),
            )
        stored = c.read(file)
        if (stored["key"], stored["checkpoint"], stored["t"], stored["days"]) != (
            key,
            signature,
            root.turn,
            root.days,
        ):
            raise ValueError("stale optimization trace")
        profiles.append({int(i): profiles[j][int(i)] for i, j in stored["combination"].items()})
        choice = stored["pick"]
        replay, root, *_ = c.step(
            client, client.restore(snap), profiles[choice], f"{key}/replay/{index}", before, lineage
        )
        if short(replay)["digest"] != stored["arms"][choice]["digest"]:
            raise ValueError("winner failed replay")
        client.drop(snap)
        print(key, index, round(time.monotonic() - start, 1), flush=True)


def archive(path, out):
    result = {}
    for job in live.jobs(path):
        directory = path / "hindsight" / job[0]
        comparison = c.read(directory / "native-peers.json.gz")
        rows = [c.read(directory / f"{k}.json.gz") for k in range(live.H)]
        for k, row in enumerate(rows):
            best = max(range(len(row["arms"])), key=lambda i, r=row: r["arms"][i]["people"])
            if best != row["pick"] or len(row["arms"]) != len(SLOTS) + 1:
                raise ValueError("wrong hindsight decision")
            if k + 1 < len(rows) and rows[k + 1]["opening"] != row["arms"][best]["people"]:
                raise ValueError("hindsight population changed")
        result[job[0]] = dict(owners=comparison, steps=rows)
    c.dump(out / "hindsight.json.gz", dict(slots=SLOTS, worlds=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=live.f.DEFAULT_OUT)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    d.calendar.check_code()
    if args.archive:
        archive(args.path, args.out)
    else:
        with w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as cli:
            for selected in live.jobs(args.path)[args.part :: args.parts]:
                hindsight(cli, args.path, selected)
