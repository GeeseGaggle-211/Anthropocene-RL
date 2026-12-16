"""Reissue three standing instructions throughout otherwise common calendar continuations."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

from . import transition_civic as g
from .transition_roll import canonical

d, c, p, cal, signature = g.d, g.c, g.p, g.cal, g.signature
book = c.book
VERSION = "renew-1"


def triple(order):
    items = [(r["Kind"], r["Target"]) for r in order["orders"] if r["Kind"] in g.POLICY]
    if sorted(k for k, _ in items) != sorted(g.POLICY):
        raise ValueError("expected one of each civic instruction")
    values = dict(items)
    return tuple(values[k] for k in g.POLICY)


def replace(view, order, fixed):
    """Copy the common order, editing only the three legal categorical targets."""
    desired = dict(zip(g.POLICY, fixed, strict=True))
    legal = {
        (x.subject, x.family, x.fields[0].value) for x in view.candidates if x.family in g.POLICY
    }
    rows = []
    for row in order["orders"]:
        kind = row["Kind"]
        if kind in desired:
            target = desired[kind]
            if (p.home(row["Entity"]), kind, target) not in legal:
                raise ValueError(f"unavailable standing instruction {kind}/{target}")
            row = dict(row, Target=target)
        rows.append(row)
    result = dict(order, orders=rows)
    if triple(result) != fixed:
        raise ValueError("lost standing instruction")
    return result


def renewed(views, parents, instructions, originals):
    orders = {}
    stats = Counter()
    for i, view in views.items():
        home = book.camp_id(view)
        fixed = instructions[parents[home]]
        program = p.continue_policy(view)
        orders[i] = replace(view, program, fixed)
        old = triple(program)
        stats["reissued"] += 1
        stats["different"] += int(old != fixed)
        stats["daughter"] += int(home not in originals)
        for j, kind in enumerate(g.POLICY):
            stats[kind] += int(old[j] != fixed[j])
    return orders, stats


def check_settings(views, parents, instructions, active):
    """Observe public post-settlement fields. Include daughters before their first order."""
    stats = Counter()
    for view in views.values():
        home = book.camp_id(view)
        group = "existing/" if home in active else "new/"
        address = p.home(home)
        record = view.entities.get(address + "/civic")
        civic = {} if record is None else p.values(record)
        visible = (
            civic.get("focus"),
            civic.get("admission"),
            p.values(view.entities[address]).get("fissionPolicy"),
        )
        target = instructions[parents[home]]
        for kind, value, expected in zip(g.POLICY, visible, target, strict=True):
            key = group + kind
            if value is None:
                stats[key + "/missing"] += 1
            else:
                stats[key + "/seen"] += 1
                stats[key + "/different"] += int(value != expected)
    return stats


def sources(path, job):
    key, initial, _, history = job
    if initial["index"] != 6:
        raise ValueError("expected calendar start")
    if history == "native":
        _, base, _, orders, refs = g.opening(path, job)
        profiles = {s: {i: row[s] for i, row in orders.items()} for s in refs}
        folder = path / "civic" / key / "calendar"
    else:
        if initial["seed"] == c.visits.HELD:
            raise ValueError("only the civic inspection profiles were scheduled")
        base = c.read(path / "matched" / key / "base.json.gz")
        profiles = {s: cal.committed(base, s) for s in d.TREATMENTS["varied"]}
        folder = path / "calendar" / key
    if base["turn"] != 10 or base["key"] != key or base["version"] != c.VERSION:
        raise ValueError("wrong prefix")
    return base, profiles, folder


def jobs(path):
    return [
        j
        for j in c.starts(path, "maps")
        if j[1]["index"] == 6 and (j[3] == "native" or j[1]["seed"] != c.visits.HELD)
    ]


def advance(client, root, views, base, slot, first):
    parents = book.founders(views)
    originals = set(parents)
    instructions = {i: triple(q) for i, q in first.items()}
    totals = book.state(views, parents)
    if canonical(totals) != base["state"] or set(first) != set(views):
        raise ValueError("different initial state")
    start = root.days
    log, audit = [], []
    error = None
    for j in range(cal.CAP):
        if not root.players or root.days - start >= max(cal.YEARS) * root.days_per_year:
            break
        orders, counts = (
            (first, Counter()) if not j else renewed(views, parents, instructions, originals)
        )
        current = book.founders(views)
        try:
            row, root, views, totals, parents = c.step(
                client, root, orders, f"{base['key']}/{slot}/renew/{j}", totals, parents
            )
        except c.DecisionError as exc:
            error = dict(at=j + 1, message=str(exc), requests=signature(orders))
            break
        counts.update(check_settings(views, parents, instructions, current))
        log.append(row)
        audit.append(counts)
    return dict(
        version=VERSION,
        config=base["config"],
        arm=slot,
        swap=False,
        log=log,
        error=error,
        renewal=audit,
    )


def checked(path, base, folder, slot, first):
    row = c.read(path / "renewal" / base["key"] / c.file_name(slot))
    old = c.read(folder / c.file_name(slot))
    digest = signature(first)
    for branch in (row, old):
        if branch["arm"] != slot or branch["swap"]:
            raise ValueError("incorrect branch")
        d.confirm(base, branch, digest)
    log = row["log"]
    if (
        row["version"] != VERSION
        or old["code"] != cal.CODE
        or not log
        or old["log"][0] != log[0]
        or len(log) != len(row["renewal"])
    ):
        raise ValueError("changed first settlement or missing renewal receipt")
    for j, (r, audit) in enumerate(zip(log, row["renewal"], strict=True)):
        if audit.get("reissued", 0) != (len(r["active"]) if j else 0):
            raise ValueError("incomplete renewal")
        for kind in g.POLICY:
            if sum(
                audit.get(f"{prefix}/{kind}/{k}", 0)
                for prefix in ("new", "existing")
                for k in ("seen", "missing")
            ) != len(r["after"]):
                raise ValueError("missing setting audit")
    return row


def collect(path, client, job, part, parts):
    key, initial, address, history = job
    base, profiles, folder = sources(path, job)
    root, checkpoint = c.load_save(client, initial, address, history)
    if checkpoint != base["checkpoint"]:
        raise ValueError("stale start")
    views = {i: client.observe(root, i) for i in root.players}
    frozen = client.capture(root)
    try:
        for slot, first in list(profiles.items())[part::parts]:
            dest = path / "renewal" / key / c.file_name(slot)
            t0 = time.monotonic()
            if not dest.exists():
                c.dump(dest, advance(client, client.restore(frozen), views, base, slot, first))
            row = checked(path, base, folder, slot, first)
            print(
                key,
                slot,
                len(row["log"]),
                row["error"],
                round(time.monotonic() - t0, 1),
                flush=True,
            )
    finally:
        client.drop(frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    cal.check_code()
    with c.w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as session:
        for job in jobs(args.path):
            collect(args.path, session, job, args.part, args.parts)
