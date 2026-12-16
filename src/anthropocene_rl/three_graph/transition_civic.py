"""Set just the public institutional policies, then settle under the common continuation."""

from __future__ import annotations

import argparse
import time
from itertools import product
from pathlib import Path

from . import transition_data as d

cal, c, p = d.calendar, d.c, d.p
signature = c.w.pc.signature
# Endpoints have the same orientation across policies, from lower to higher steering.
POLICY = ("CivicFocus", "ImmigrationPolicy", "FissionPolicy")
TARGETS = ((1, 2), (1, 2), (2, 1))
ISOLATED = tuple(
    "".join(sign if j == i else "0" for j in range(3)) for i in range(3) for sign in "LH"
)
FACTORIAL = tuple("".join(x) for x in product("LH", repeat=3))


def slots(inspection):
    return ("hold", *ISOLATED, *(FACTORIAL if inspection else ()))


def change(order, permitted, slot):
    if slot == "hold":
        return order
    if slot not in (*ISOLATED, *FACTORIAL):
        raise ValueError("unscheduled civic intervention")
    updates = {
        kind: TARGETS[j]["LH".index(code)]
        for j, (code, kind) in enumerate(zip(slot, POLICY, strict=True))
        if code != "0"
    }
    rows = []
    for row in order["orders"]:
        kind = row["Kind"]
        if kind in updates:
            value = updates.pop(kind)
            if (p.home(row["Entity"]), kind, value) not in permitted:
                raise ValueError("unavailable policy")
            row = dict(row, Target=value)
        rows.append(row)
    if updates:
        raise ValueError("missing instruction")
    return dict(order, orders=rows)


def menu(view, order, names):
    policies = [
        (z.subject, z.family, z.fields[0].value) for z in view.candidates if z.family in POLICY
    ]
    prior = [row["Kind"] for row in order["orders"] if row["Kind"] in POLICY]
    if sorted(prior) != sorted(POLICY):
        raise ValueError("expected one instruction per policy")
    return {s: change(order, policies, s) for s in names}


def opening(path, job):
    key, initial, _, history = job
    if history != "native":
        raise ValueError("wrong prefix")
    original = c.read(path / "matched" / key / "base.json.gz")
    if original["key"] != key or original["focal"] is not None or original["version"] != c.VERSION:
        raise ValueError("wrong source")
    names = slots(initial["seed"] == c.visits.HELD)
    hold = cal.committed(original, "hold")
    views = {int(i): c.Observation.decode(r["observation"]) for i, r in original["public"].items()}
    orders = {i: menu(view, hold[i], names) for i, view in views.items()}
    refs = {s: signature({i: row[s] for i, row in orders.items()}) for s in names}
    # Native public food bands are keyed solely by the economic plan. Verify equality
    # against a fresh query in collect before reusing the archived projection.
    base = dict(
        original,
        config=signature([original["config"], refs]),
        labels={str(i): {s: s for s in names} for i in views},
        public={str(i): dict(orders=row) for i, row in orders.items()},
    )
    return original, base, views, orders, refs


def checked(path, base, slot, digest, physical):
    key = base["key"]
    root = path / "civic" / key
    name = c.file_name(slot)
    row = c.read(root / name)
    if (row["arm"], row["swap"]) != (slot, False):
        raise ValueError("wrong policy profile")
    if physical:
        full = c.read(root / "calendar" / name)
        cal.overlap(full, row)
        row = full
    d.confirm(base, row, digest)
    if slot == "hold":
        old = c.read(path / ("calendar" if physical else "matched") / key / name)
        if old["log"] != row["log"] or old["error"] != row["error"]:
            raise ValueError("changed continuity trajectory")
    return row


def collect(path, client, job):
    key, initial, addr, history = job
    original, base, views, orders, refs = opening(path, job)
    root, checkpoint = c.load_save(client, initial, addr, history)
    if checkpoint != original["checkpoint"] or set(views) != set(root.players):
        raise ValueError("stale checkpoint")
    for owner in root.players:
        raw, _ = c.fetch(client, root, owner)
        record = original["public"][str(owner)]
        if signature(raw) != signature(record["observation"]):
            raise ValueError("different public observation")

        def query(plan, who=owner):
            return client.project(root, who, plan)

        outlook, count = c.f.estimates(list(orders[owner].values()), query)
        if count != len(orders[owner]["hold"]["plans"]) or any(
            signature(x) != signature(record["outlook"]["hold"]) for x in outlook
        ):
            raise ValueError("changed economic plan")
    frozen = client.capture(root)
    for slot, digest in refs.items():
        t0 = time.monotonic()
        dest = path / "civic" / key / c.file_name(slot)
        if not dest.exists():
            row = c.rollout(client, client.restore(frozen), views, orders, key, slot, None, False)
            c.dump(dest, dict(row, config=base["config"]))
        row = checked(path, base, slot, digest, False)
        if initial["index"] == 6:
            long = dest.parent / "calendar" / dest.name
            if not long.exists():
                c.dump(long, cal.extend(client, client.restore(frozen), views, base, slot))
            row = checked(path, base, slot, digest, True)
        print(key, slot, len(row["log"]), row["error"], round(time.monotonic() - t0, 1), flush=True)
    client.drop(frozen)


def jobs(path):
    return [job for job in c.starts(path, "maps") if job[-1] == "native"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("bad shard")
    cal.check_code()
    with c.w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as session:
        for job in jobs(args.path)[args.part :: args.parts]:
            collect(args.path, session, job)
