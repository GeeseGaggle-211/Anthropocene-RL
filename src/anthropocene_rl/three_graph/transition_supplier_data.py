"""Build receipt-aware inputs from the public history only. Audit against the earlier markets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_supplier as sup

f, t, d, c, w = sup.f, sup.t, sup.d, sup.c, sup.w
FIXED = slice(len(sup.p.HELD), None)
BASE = slice(None, len(sup.p.HELD))
FOOD = sup.ITEMS.index("Food")


def stem(inspection):
    return "supplier-" + ("inspection" if inspection else "fit")


def maps(path, panel):
    b = panel.data
    indices = np.flatnonzero(~panel.town)
    receipts = []
    last = None
    for j in indices:
        key = b["key"][j]
        if key != last:
            base = c.read(path / "matched" / key / "base.json.gz")
            last = key
        owner = str(b["owner"][j])
        view = c.Observation.decode(base["public"][owner]["observation"])
        record = f.r.Public(view)
        np.testing.assert_equal(np.arcsinh(record.state).astype(np.float32), b["state"][j])
        receipt = sup.exposure(view)
        sup.typed(b["state"][j], receipt)
        receipts.append(receipt)
    return dict(map_index=indices, map_receipts=np.stack(receipts))


def unpack(path, job, config, inspection):
    key, initial, *_ = job
    src = c.read(sup.filename(path, key, config))
    who = initial["focal"]
    price, a, b, back = config
    names = sup.HELD if inspection else sup.FIT
    if (
        src["key"],
        tuple(src["config"]),
        src["owner"],
        tuple(src["orders"]),
        src["turn"],
        src["price"],
    ) != (key, config, who, names, sup.AGE + 1, sup.GRIDS[price][a if back else b]):
        raise ValueError("unpaired supplier history")
    if (initial["seed"] == c.visits.HELD) != inspection:
        raise ValueError("incorrect split")
    v = c.Observation.decode(src["observation"])
    user = f.r.Public(v)
    local = list(src["orders"].values())
    x, edges = user.encode(local, src["previews"])
    receipt = sup.exposure(v)
    sup.typed(x[0, :, : f.r.STATIC], receipt)
    if (v.turn, v.start_days, v.scheduled_days, v.days_per_year) != (
        src["turn"],
        src["start"],
        src["scheduled"],
        src["year"],
    ):
        raise ValueError("changed observation clock")
    hashes = []
    futures = []
    errors = {}
    traces = []
    for k in names:
        trial = src["traces"][k]
        log = trial["log"]
        peer = src["peer"]
        sig = w.pc.signature({who: src["orders"][k], peer: src["other"]})
        if (log[0] if log else trial["error"])["requests"] != sig:
            raise ValueError("unpaired submission")
        start = src["start"]
        previous = sorted([who, peer])
        for n, row in enumerate(log):
            if (row["start"], row["turn"], sorted(row["active"])) != (
                start,
                src["turn"] + n,
                previous,
            ) or row["duration"] <= 0:
                raise ValueError("history timing")
            start += row["duration"]
            previous = sorted(row["after"])
        if trial["error"]:
            if trial["error"]["at"] != 1 + len(log):
                raise ValueError("missing refusal")
            errors[k] = trial["error"]
        elif len(log) != max(c.HORIZONS) and previous:
            raise ValueError("missing settlement")
        hashes.append(w.pc.signature(src["orders"][k]))
        traces.append(w.pc.signature(log[:2]))
        futures.append(t.future(log, who, src["year"], False))
    y, years = (np.stack(group) for group in zip(*futures, strict=True))
    return dict(
        key=key,
        owner=who,
        market=initial["name"],
        config=np.array(config, int),
        hashes=np.asarray([bytes.fromhex(x) for x in hashes], dtype="S32"),
        orderPair=traces,
        initial=t.previous(src["initial"]),
        scheduled=src["scheduled"] / src["year"],
        state=x[0, :, : f.r.STATIC],
        request=x[:, :, f.r.STATIC :],
        edges=edges,
        receipts=receipt,
        y=y,
        years=years,
    ), dict(
        key=key,
        settings=config,
        checkpoint=src["checkpoint"],
        history=src["history"],
        errors=errors,
        source=d.digest(sup.filename(path, key, config)),
    )


def compare(earlier, group, config):
    grid, first, current, reverse = config
    if grid or first or reverse:
        return
    match = (
        (earlier["key"] == group["key"])
        & (earlier["age"] == sup.AGE)
        & (earlier["switched"] == bool(current))
    )
    (j,) = np.flatnonzero(match)
    np.testing.assert_equal(group["state"], earlier["state"][j])
    np.testing.assert_equal(group["receipts"][FOOD, :2], earlier["previousTrade"][j, :2])
    np.testing.assert_equal(group["request"][FIXED], earlier["request"][j])
    np.testing.assert_equal(group["orderPair"][FIXED], earlier["log"][j])
    np.testing.assert_equal(group["y"][FIXED, :2], earlier["y"][j])


def repeated(left, right):
    for key in (
        "key",
        "owner",
        "hashes",
        "state",
        "request",
        "initial",
        "scheduled",
        "edges",
        "receipts",
    ):
        np.testing.assert_equal(left[key], right[key])
    first = left["y"][:, 0, t.INDEX["foodIn"]]
    second = right["y"][:, 0, t.INDEX["foodIn"]]
    present = np.isfinite(first) & np.isfinite(second)
    np.testing.assert_equal(first[present], second[present])


def materialize(path, out, inspection):
    panel = f.Panel(out, False, True) if inspection else f.Panel(out, False, False)
    details = maps(path, panel)
    if inspection:
        with np.load(out / "fixed-quotes.npz", allow_pickle=False) as data:
            earlier = dict(data)
    groups = []
    notes = []
    for job in sup.jobs(path, inspection):
        for config in sup.schedules(inspection):
            item, audit = unpack(path, job, config, inspection)
            if inspection:
                compare(earlier, item, config)
            if config[-1]:
                if notes[-1]["history"] != audit["history"]:
                    raise ValueError("a surprise altered the past")
                repeated(groups[-1], item)
            groups.append(item)
            notes.append(audit)
        if len(groups) % 48 == 0:
            print(len(groups), flush=True)
    b = {k: np.stack([q[k] for q in groups]) for k in groups[0] if k not in ("edges", "orderPair")}
    b["edges"] = np.concatenate([q["edges"] for q in groups])
    b["offset"] = np.cumsum([0, *[len(q["edges"]) for q in groups]])
    name = stem(inspection)
    file = out / (name + ".npz")
    np.savez_compressed(
        file,
        names=sup.HELD if inspection else sup.FIT,
        items=sup.ITEMS,
        targets=t.TARGETS,
        grids=sup.GRIDS,
        **b,
        **details,
    )
    c.dump(out / (name + ".json.gz"), dict(source=panel.sha, sha256=d.digest(file), settings=notes))
    print(name, len(groups), sum(len(y["errors"]) for y in notes), "refusals")


def load(out, panel):
    name = stem(panel.inspection)
    file = out / (name + ".npz")
    meta = c.read(out / (name + ".json.gz"))
    if meta["source"] != panel.sha or meta["sha256"] != d.digest(file):
        raise ValueError("changed supplier data")
    with np.load(file, allow_pickle=False) as archive:
        b = dict(archive)
    np.testing.assert_equal(b["names"], sup.HELD if panel.inspection else sup.FIT)
    np.testing.assert_equal(b["grids"], sup.GRIDS)
    np.testing.assert_equal(b["items"], sup.ITEMS)
    np.testing.assert_equal(b["targets"], t.TARGETS)
    np.testing.assert_equal(b["map_index"], np.flatnonzero(~panel.town))
    keys = np.unique(panel.data["key"][panel.town])
    patterns = list(sup.schedules(panel.inspection))
    for k in keys:
        np.testing.assert_equal(b["config"][b["key"] == k], patterns)
    if len(b["key"]) != len(keys) * len(patterns):
        raise ValueError("foreign town")
    return b, meta["sha256"]


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--inspection", action="store_true")
    args = a.parse_args()
    materialize(args.path, args.out, args.inspection)
