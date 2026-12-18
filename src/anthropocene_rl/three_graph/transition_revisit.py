"""Return to both sides of a price change and vary only the focal village's program."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import transition_data as d

c = d.c
p = c.p
w = c.w
HISTORIES = ("hold", "fields", "pastoral", "merchant")
DATES = (2, 4)


def jobs(path):
    for entry in c.starts(path, "towns"):
        for changed in (False, True) if entry[1]["seed"] == c.visits.HELD else (False,):
            yield entry, changed


def name(path, key, changed, n):
    return path / "revisit" / key / f"{'change' if changed else 'same'}-{n}.json.gz"


def history(path, entry, changed):
    key, initial, *_ = entry
    folder = path / "matched" / key
    base = c.read(folder / "base.json.gz")
    owner = initial["focal"]
    style = HISTORIES[initial["index"] % len(HISTORIES)]
    slot = next(b for b, local in base["labels"][str(owner)].items() if local == style)
    row = c.read(folder / c.file_name(slot, changed))
    if len(row["log"]) < max(DATES) or row["config"] != base["config"]:
        raise ValueError("missing history")
    return style, row


def menus(client, root, owner, changed, slots):
    records, views, orders, labels = c.opening(client, root, owner, slots)
    peer = {}
    for i, v in views.items():
        if i != owner:
            peer[i] = p.continue_policy(v, peer=True, switched=changed)
            orders[i] = {b: peer[i] for b in slots}
    return records, views, orders, labels, peer


def expansion(client, root, entry, changed, n, previous):
    key, initial, *_ = entry
    focal = initial["focal"]
    slots = p.HELD if initial["seed"] == c.visits.HELD else p.FIT
    records, views, orders, labels, peer = menus(client, root, focal, changed, slots)
    snap = client.capture(root)
    parents = c.book.founders(views)
    base = dict(
        key=key,
        turn=root.turn,
        start=root.days,
        year=root.days_per_year,
        scheduled=root.turn_days,
        focal=focal,
        world=initial["name"],
        founders=parents,
        state=c.book.state(views, parents),
        labels=labels,
        previous=w.pc.signature(previous["log"][:n]),
    )
    config = w.pc.signature(dict(base=base, public=records, orders=orders))
    trials = {}
    for b in slots:
        row = c.rollout(
            client, client.restore(snap), views, orders, key + f"/revisit/{n}", b, focal, changed
        )
        trials[b] = dict(**row, config=config)
    after = client.restore(snap)
    client.drop(snap)
    return dict(base=dict(**base, config=config, public=records), peer=peer, trials=trials), after


def replay(client, path, entry, changed):
    key, initial, *_ = entry
    style, previous = history(path, entry, changed)
    owner = initial["focal"]
    t0 = time.monotonic()
    if all(name(path, key, changed, n).exists() for n in DATES):
        return
    root, signature = c.load_save(client, initial, None, None)
    base = c.read(path / "matched" / key / "base.json.gz")
    if base["checkpoint"] != signature:
        raise ValueError("changed town")
    views = {i: client.observe(root, i) for i in root.players}
    parents = c.book.founders(views)
    state = c.book.state(views, parents)
    for n in range(1, max(DATES) + 1):
        requests = {}
        for i, v in views.items():
            if n == 1 and i == owner:
                requests[i] = p.menu(v, [style])[style]
            else:
                requests[i] = p.continue_policy(v, peer=i != owner, switched=changed and n > 1)
        row, root, views, state, parents = c.step(
            client, root, requests, f"{key}/back/{changed}/{n}", state, parents
        )
        if w.pc.signature(row) != w.pc.signature(previous["log"][n - 1]):
            raise ValueError(f"history replay diverged at {key} {n}")
        if n not in DATES:
            continue
        dest = name(path, key, changed, n)
        if not dest.exists():
            record, root = expansion(client, root, entry, changed, n, previous)
            c.dump(dest, record)
        print(key, n, style, int(changed), round(time.monotonic() - t0, 1), flush=True)


def unpack(path, entry, changed, n):
    key, initial, *_ = entry
    style, previous = history(path, entry, changed)
    owner = str(initial["focal"])
    bundle = c.read(name(path, key, changed, n))
    base = bundle["base"]
    trials = bundle["trials"]
    if (
        base["key"] != key
        or base["previous"] != w.pc.signature(previous["log"][:n])
        or base["turn"] != n + 1
    ):
        raise ValueError("bad opening")
    slots = p.HELD if initial["seed"] == c.visits.HELD else p.FIT
    by_owner, signatures = d.fields(base, slots, {int(k): v for k, v in bundle["peer"].items()})
    record = by_owner[owner]
    traces = {}
    for b in slots:
        row = trials[b]
        if row["swap"] != changed or row["arm"] != b:
            raise ValueError("wrong supplier")
        d.confirm(base, row, signatures[b])
        traces[b] = d.trace(row, base["year"])
    y, years = (
        np.stack(group)
        for group in zip(
            *(
                d.targets.future(trials[b]["log"], owner, base["year"], False)
                for b in record["physical"]
            ),
            strict=True,
        )
    )
    if "cheap" in slots and "dear" in slots:
        pair = [trials[b]["log"] for b in ("cheap", "dear")]
        if all(pair) and d.trade(pair[0][0], owner) != d.trade(pair[1][0], owner):
            raise ValueError("price escape")
    x = record["x"]
    group = dict(
        key=key,
        world=initial["name"],
        owner=int(owner),
        switched=changed,
        opening=d.targets.previous(base["state"][owner]),
        scheduled=base["scheduled"] / base["year"],
        date=base["start"] / base["year"],
        branch=[slots.index(b) for b in record["physical"]],
        hashes=np.array([bytes.fromhex(z) for z in record["hashes"]], dtype="S32"),
        edges=record["edge"],
        state=x[0, :, : d.records.STATIC],
        request=x[:, :, d.records.STATIC :],
        y=y,
        years=years,
    )
    return group, dict(
        key=key,
        style=style,
        switched=changed,
        age=n,
        actor=w.pc.signature(base["public"][owner]),
        config=base["config"],
        branches=traces,
    )


def materialize(path, out, inspection):
    data = []
    summaries = []
    for entry, changed in jobs(path):
        if (entry[1]["seed"] == c.visits.HELD) != inspection:
            continue
        for n in DATES:
            group, summary = unpack(path, entry, changed, n)
            data.append(group)
            summaries.append(summary)
    if len(data) != 144:
        raise ValueError("incomplete paired revisit study")
    store = d.arrays(data, inspection, False)
    store["age"] = np.array([z["age"] for z in summaries])
    stem = "revisit-" + ("inspection" if inspection else "fit")
    file = out / (stem + ".npz")
    np.savez_compressed(file, **store)
    c.dump(out / (stem + ".json.gz"), dict(sha256=d.digest(file), openings=summaries))
    print(stem, len(data), file.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=c.f.r.r.OUTPUT / "transitions")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--inspection", action="store_true")
    args = parser.parse_args()
    d.calendar.check_code()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    if args.materialize:
        materialize(args.path, args.out, args.inspection)
    else:
        with w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as cli:
            for j, swap in list(jobs(args.path))[args.part :: args.parts]:
                replay(cli, args.path, j, swap)
