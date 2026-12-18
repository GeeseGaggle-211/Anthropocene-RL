"""Audit the native pairing, then materialize features and label-only futures separately."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import transition_calendar as calendar
from . import transition_records as records
from . import transition_targets as targets

c = calendar.c
p = c.p
w = c.w
TREATMENTS = {"narrow": ("hold", *p.REPEAT), "varied": ("hold", *p.STYLES)}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_starts(path, out):
    past = {}
    for stem in ("forecast-anchored", "wego"):
        with gzip.open(out / f"{stem}.json.gz", "rb") as file:
            for line in file:
                row = json.loads(line)
                if stem == "wego" and row["name"] != "native":
                    continue
                if stem == "forecast-anchored" and not row["name"].startswith("sample_"):
                    continue
                origin = row["origin"]
                past[origin["shape"], origin["t"], row["name"]] = row["log"]
    result = []
    for key, initial, addr, arm in c.starts(path, "maps"):
        prefix = json.loads(addr.read_text())
        name = c.visits.controller(initial, arm)
        c.visits.check(prefix, initial, name)
        inspected = initial["seed"] == c.visits.HELD
        if inspected:
            old = past[initial["name"], initial["index"], name]
            for j, step in enumerate(prefix["log"]):
                required = ["owners", "after", "t", "duration", "days"]
                if arm != "native":
                    required.extend(("audit", "requests"))
                if any(step[k] != old[j][k] for k in required):
                    raise ValueError(f"changed prefix {key}/{j}")
        result.append(
            dict(
                key=key,
                name=name,
                log=prefix["log"],
                initial=prefix["initial"],
                final=prefix["checkpoint"].split(":")[2],
                checked=inspected,
            )
        )
    return result


def source_order(names, branches):
    inverse = {a: b for b, a in names.items()}
    if (
        len(inverse) != len(branches)
        or set(names) != set(branches)
        or set(inverse) != set(branches)
    ):
        raise ValueError("expected a bijection")
    return [inverse[a] for a in branches]


def fields(base, branches, peer):
    """Bind actual joint requests through each owner's independent rotation."""
    orders = {}
    actor = {}
    for owner, x in base["public"].items():
        names = base["labels"][owner]
        if (
            set(names) != set(branches)
            or set(names.values()) != set(branches)
            or names["hold"] != "hold"
        ):
            raise ValueError("not a permutation")
        view = c.Observation.decode(x["observation"])
        if (
            view.turn != base["turn"]
            or view.start_days != base["start"]
            or view.scheduled_days != base["scheduled"]
            or base["founders"][str(c.book.camp_id(view))] != int(owner)
        ):
            raise ValueError("actor pairing")
        encoded = records.Public(view)
        # This code sees today's observation, requested action and forecast only.
        local = [x["orders"][k] for k in branches]
        forecasts = [x["outlook"][k] for k in branches]
        values, links = encoded.encode(local, forecasts)
        signatures = [w.pc.signature(q) for q in local]
        for j, s in enumerate(signatures):
            i = signatures.index(s)
            if not np.array_equal(values[j], values[i]):
                raise ValueError("two actor inputs for an identical request")
        orders[int(owner)] = {b: x["orders"][names[b]] for b in branches}
        actor[owner] = dict(
            x=values, edge=links, hashes=signatures, physical=source_order(names, branches)
        )
    joint = {b: {i: r[b] for i, r in orders.items()} | peer for b in branches}
    if (
        w.pc.signature(
            dict(
                base={k: v for k, v in base.items() if k not in ("public", "config")},
                public=base["public"],
                orders={**orders, **{i: {b: r for b in branches} for i, r in peer.items()}},
            )
        )
        != base["config"]
    ):
        raise ValueError("changed opening")
    return actor, {b: w.pc.signature(r) for b, r in joint.items()}


def confirm(base, branch, signature):
    log = branch["log"]
    if branch["config"] != base["config"]:
        raise ValueError("unmatched lineage")
    if (log[0] if log else branch["error"])["requests"] != signature:
        raise ValueError("wrong labels or submitted order")
    previous = sorted(int(k) for k in base["state"])
    days = base["start"]
    for i, row in enumerate(log):
        if (
            row["turn"] != base["turn"] + i
            or row["start"] != days
            or row["duration"] <= 0
            or sorted(row["active"]) != previous
            or row["state"].keys() != base["state"].keys()
        ):
            raise ValueError("invalid timing or roster")
        days += row["duration"]
        previous = sorted(row["after"])
    if branch["error"] is not None and branch["error"]["at"] != len(log) + 1:
        raise ValueError("refusal position")


def trade(row, owner):
    state = row["state"][str(owner)]
    return (row["trade"], *(state.get(k, 0.0) for k in ("trades", "foodIn", "foodOut")))


def timing(base, branches, fixed, changed):
    counts = Counter()
    owner = base["focal"]

    def compare(group, a, b):
        for j, (left, right) in enumerate(zip(a, b, strict=False), 1):
            u, v = trade(left, owner), trade(right, owner)
            counts[f"{group}/{j}/n"] += 1
            counts[f"{group}/{j}/changed"] += int(u[1:] != v[1:])
            counts[f"{group}/{j}/any"] += int(u != v)
            counts[f"{group}/{j}/active"] += int(u[1] > 0)
            if j < ({"price": 2, "supplier": 3}[group]) and u != v:
                raise ValueError("trade before publication")

    compare("price", fixed["cheap"]["log"], fixed["dear"]["log"])
    for b in branches:
        a = fixed[b]["log"]
        b2 = changed[b]["log"]
        if a[:1] != b2[:1]:
            raise ValueError("supplier leaked into first step")
        compare("supplier", a, b2)
    return counts


def trace(branch, year):
    log = branch["log"]
    return dict(
        steps=len(log),
        error=branch["error"],
        children=sum(len(s["children"]) for s in log),
        submitted=sum(len(s["active"]) for s in log),
        plans=sum(s["audit"].get("plans", 0) for s in log),
        signatures=[s["requests"] for s in log[:1]],
        missing=sum(not targets.present(state) for s in log for state in s["state"].values()),
        founderSteps=sum(len(s["state"]) for s in log),
        years=sum(s["duration"] for s in log) / year,
        stepsTo=[calendar.crossing(log, year, y) for y in calendar.YEARS],
        logHash=w.pc.signature(log),
    )


def collect(client, path, job, physical):
    key, initial, addr, _history = job
    town = initial["focal"] is not None
    branches = p.HELD if initial["seed"] == c.visits.HELD else p.FIT
    folder = path / "matched" / key
    base = c.read(folder / "base.json.gz")
    if base["version"] != c.VERSION or base["key"] != key or base["focal"] != initial["focal"]:
        raise ValueError("wrong source")
    if town:
        root, signature = c.load_save(client, initial, None, None)
        peer = {
            i: p.continue_policy(client.observe(root, i), peer=True)
            for i in root.players
            if i != base["focal"]
        }
    else:
        peer = {}
        signature = json.loads(addr.read_text())["checkpoint"].split(":")[2]
    if signature != base["checkpoint"]:
        raise ValueError("wrong save")
    actor, signatures = fields(base, branches, peer)
    audit = dict(
        key=key,
        checkpoint=signature,
        config=base["config"],
        regions=base["world"],
        initialYears=base["start"] / base["year"],
        owners=len(actor),
        branches={},
        queries=sum(v["queries"] for v in base["public"].values()),
    )
    groups = []
    fixed = {}
    for switched in (False, True) if town and initial["seed"] == c.visits.HELD else (False,):
        traces = {}
        for b in branches:
            name = c.file_name(b, switched)
            row = c.read(folder / name)
            if (row["arm"], row["swap"]) != (b, switched):
                raise ValueError("wrong action")
            if physical:
                full = c.read(path / "calendar" / key / name)
                calendar.overlap(full, row)
                row = full
            confirm(base, row, signatures[b])
            traces[b] = row
            audit["branches"][name.split(".")[0]] = trace(row, base["year"])
        if switched:
            audit["trade"] = timing(base, branches, fixed, traces)
        else:
            fixed = traces
        for owner, x in actor.items():
            entry = x["x"]
            future = [
                targets.future(traces[b]["log"], owner, base["year"], physical)
                for b in x["physical"]
            ]
            opening = targets.previous(base["state"][owner])
            if not np.array_equal(entry[0, :, : records.STATIC], entry[-1, :, : records.STATIC]):
                raise ValueError("state dependent on proposal")
            y, years = (np.stack(z) for z in zip(*future, strict=True))
            groups.append(
                dict(
                    key=key,
                    world=initial["name"],
                    owner=int(owner),
                    switched=switched,
                    opening=opening,
                    scheduled=base["scheduled"] / base["year"],
                    date=base["start"] / base["year"],
                    branch=[branches.index(b) for b in x["physical"]],
                    hashes=np.array([bytes.fromhex(z) for z in x["hashes"]], dtype="S32"),
                    edges=x["edge"],
                    state=entry[0, :, : records.STATIC],
                    request=entry[:, :, records.STATIC :],
                    y=y,
                    years=years,
                )
            )
    return audit, groups


def arrays(groups, inspection, physical):
    data = {k: np.stack([g[k] for g in groups]) for k in groups[0] if k != "edges"}
    edge = np.vstack([g["edges"] for g in groups])
    offsets = np.cumsum([0] + [len(g["edges"]) for g in groups])
    return dict(
        **data,
        edges=edge,
        offset=offsets,
        physical=np.array(physical),
        inspection=np.array(inspection),
        horizons=np.array(calendar.YEARS if physical else c.HORIZONS),
        names=np.array(p.HELD if inspection else p.FIT),
        targets=np.array(targets.TARGETS),
        nodes=np.array(records.NODES),
    )


def splits(path, inspection, physical):
    for entry in c.starts(path, "maps" if physical else "all"):
        if (entry[1]["seed"] == c.visits.HELD) == inspection and (
            not physical or entry[1]["index"] == 6
        ):
            yield entry


def run(path, probe, out, inspection, physical):
    calendar.check_code()
    stem = ("calendar" if physical else "decision") + ("-inspection" if inspection else "-fit")
    out.mkdir(exist_ok=True, parents=True)
    audit = []
    groups = []
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for j, entry in enumerate(splits(path, inspection, physical)):
            trace, owners = collect(client, path, entry, physical)
            audit.append(trace)
            groups.extend(owners)
            if j % 10 == 0:
                print(stem, j, entry[0], len(groups), flush=True)
    expected = (12 if inspection else 16) if physical else (72 if inspection else 120)
    if len(audit) != expected:
        raise ValueError("incomplete panel")
    data = arrays(groups, inspection, physical)
    file = out / (stem + ".npz")
    np.savez_compressed(file, **data)
    c.dump(out / (stem + ".json.gz"), dict(sha256=digest(file), code=calendar.CODE, openings=audit))
    print(stem, len(audit), len(groups), file.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=c.f.r.r.OUTPUT / "transitions")
    parser.add_argument("--calendar", action="store_true")
    parser.add_argument("--inspection", action="store_true")
    parser.add_argument("--prefixes", action="store_true")
    args = parser.parse_args()
    if args.prefixes:
        c.dump(args.out / "histories.json.gz", verify_starts(args.path, args.out.parent))
    else:
        run(args.path, args.probe, args.out, args.inspection, args.calendar)
