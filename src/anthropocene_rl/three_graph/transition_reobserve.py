"""Forecast one settlement at each calendar boundary from what the Elder can then see."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import transition_anchors as anchors
from . import transition_roll as replay

c, f, d, p, signature = replay.c, replay.f, replay.d, replay.p, replay.SIGN
cal = d.calendar
canonical = replay.canonical


def due(start, now, duration, year, horizon):
    limit = year * horizon
    return now - start < limit <= now - start + duration


def at_boundary(active, parents):
    # Native history may still report demographic rows for old, empty camps.
    # Reserve an accounting entry for known inactive addresses, never a model input.
    if -1 in active.values() or active.keys() - parents.keys():
        raise ValueError("unexpected current owner or camp")
    return {camp: active.get(camp, -1) for camp in parents}


def inactive(row):
    if row is None:
        return None
    extra = row["state"].get("-1", {})
    if any(v != 0 for k, v in extra.items() if k != "demographics"):
        raise ValueError(f"inactive camps had real activity: {extra}")
    return extra.get("demographics", 0)


def alternatives(client, root, views, parents, j, key, slot, threshold):
    base, actual, inputs = replay.requests(client, root, views, "rotation", j, None)
    current = at_boundary(c.book.founders(views), parents)
    start = c.book.state(views, current)
    failed = None
    snapshot = client.capture(root)
    nonce = f"{key}/{slot}/reobserve/{j}"
    try:
        try:
            control = c.step(
                client, client.restore(snapshot), base, nonce + "/hold", start, current
            )
            control = canonical(control[0])
        except c.DecisionError as exc:
            failed = dict(message=str(exc), requests=signature(base))
            control = None
        observed, after, future, _, _ = c.step(
            client, client.restore(snapshot), actual, nonce + "/actual", start, current
        )
    finally:
        client.drop(snapshot)
    outcome = canonical(observed)
    if base == actual and control != outcome:
        raise ValueError("identical interventions diverged")
    rows = []
    for owner, public in inputs.items():
        values = {k: v for k, v in public.items() if k not in ("order", "live")}
        rows.append(
            dict(
                **values,
                key=key,
                slot=slot,
                threshold=threshold,
                founder=parents[c.book.camp_id(views[owner])],
                opening=f.t.previous(start[owner]),
                y=np.stack(
                    [replay.targets(item, owner, root.days_per_year) for item in (control, outcome)]
                ),
            )
        )
    note = dict(
        inactiveCamps=sum(i == -1 for i in current.values()),
        inactiveRows=[inactive(control), inactive(outcome)],
        step=j + 1,
        threshold=threshold,
        start=root.days,
        scheduled=root.turn_days,
        owners=observed["active"],
        duration=observed["duration"],
        refusal=failed,
        reference=signature(control) if control else None,
        continuation=signature(outcome),
        requests=[signature(base), signature(actual)],
    )
    return after, future, observed, rows, note


def episode(client, path, job, slot):
    key, initial, addr, history = job
    base = c.read(path / "matched" / key / "base.json.gz")
    source = c.read(path / "calendar" / key / c.file_name(slot))
    if (
        source["code"] != cal.CODE
        or source["arm"] != slot
        or source["error"]
        or source["config"] != base["config"]
        or source["swap"]
    ):
        raise ValueError("incorrect original calendar path")
    root, checkpoint = c.load_save(client, initial, addr, history)
    views = {i: client.observe(root, i) for i in root.players}
    parents = c.book.founders(views)
    state = c.book.state(views, parents)
    if checkpoint != base["checkpoint"] or canonical(state) != base["state"]:
        raise ValueError("changed opening")
    rows = []
    log = []
    for j, past in enumerate(source["log"]):
        horizon = cal.YEARS[len(log)]
        if due(base["start"], root.days, root.turn_days, root.days_per_year, horizon):
            root, views, observed, samples, note = alternatives(
                client, root, views, parents, j, key, slot, horizon
            )
            # Attribute births and fissions once to today's owners for the local
            # target and separately to the original founders for replay checks.
            ledger = client.history(root, observed["turn"])
            state, parents = c.book.close(state, views, parents, ledger)
            actual = dict(observed, state=state)
            if cal.crossing(source["log"], base["year"], horizon) != j + 1:
                raise ValueError("scheduled crossing differed")
            rows.extend(samples)
            log.append(note)
        else:
            request = (
                cal.committed(base, slot)
                if j == 0
                else {i: p.continue_policy(v) for i, v in views.items()}
            )
            actual, root, views, state, parents = c.step(
                client, root, request, f"{key}/{slot}/replay/{j}", state, parents
            )
        if canonical(actual) != past:
            raise ValueError(f"trajectory mismatch {key}/{slot}/{j}")
    if len(log) != len(cal.YEARS):
        raise ValueError("missing crossing")
    return rows, dict(
        key=key,
        slot=slot,
        checkpoint=checkpoint,
        year=base["year"],
        start=base["start"],
        source=signature(source),
        steps=len(source["log"]),
        log=log,
    )


def jobs(path):
    return [(job, slot) for slot in p.HELD for job in anchors.jobs(path)]


def filename(path, job, slot):
    return path / "reobserve" / job[0] / (slot.replace("/", "-") + ".npz")


def collect(path, probe, part, parts):
    cal.check_code()
    with c.w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for job, slot in jobs(path)[part::parts]:
            dest = filename(path, job, slot)
            begin = time.monotonic()
            if not dest.exists():
                replay.write(dest, *episode(client, path, job, slot))
            with np.load(dest, allow_pickle=False) as archive:
                note = json.loads(str(archive["info"]))
                if note["key"] != job[0] or note["slot"] != slot:
                    raise ValueError("mislabeled history")
                print(
                    job[0],
                    slot,
                    note["steps"],
                    len(archive["owner"]),
                    sum(row["refusal"] is not None for row in note["log"]),
                    round(time.monotonic() - begin, 1),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    collect(args.path, args.probe, args.part, args.parts)
