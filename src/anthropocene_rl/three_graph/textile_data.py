"""Bind public previews and prior frozen state to independently resolved industrial inputs."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import textile_forecasts as f

t = f.t
d, c = t.d, t.c
r = d.r
TAGS = tuple(f"{a}_joint_{k}" for a in d.q.ARMS for k in d.q.SEEDS)
TEXTILE = d.GOODS.index(t.GOOD)
HAND = d.GOODS.index(t.TOOLS)
REGULAR = d.GOODS.index("Tools")
OUTPUT = d.VALUES.index("Output")
PUBLIC = ("opening", "request", "rank", "bands", "capacity")
ATTEMPT = ("LaborToolLimit", "MaterialLimit", "FoodLimit", "DependencyLimit", "StorageLimit")
METRICS = (
    "first_food",
    "first_required",
    "first_people",
    "people",
    "trades",
    "work",
    "other_equivalents",
)


def outcome(row, k):
    camp = row["camp"]
    y = row["labels"][k]
    items = row["funding"][k]
    receipt = d.receipt(row["requests"][k], y, row["execution"][k], items, camp)
    work = receipt[:, d.VALUES.index("WorkerIntervals")].sum()
    other = [j for j in range(len(d.GOODS)) if j not in (TEXTILE, HAND)]
    produced = receipt[other, OUTPUT]
    order = receipt[other, 0]
    paid = np.divide(produced, order, out=np.zeros_like(produced), where=order > 0).clip(0, 1).sum()
    n = y["initial"]
    stats = [
        y["firstFood"],
        y["firstRequired"],
        y["firstPeople"] / n,
        y["people"] / n,
        y["deliveries"],
        work,
        paid,
    ]
    textile = [v for v in items if v["Camp"] == camp and v["Good"] == t.GOOD]
    attempts = [a for v in textile for a in v["attempts"]]
    limits = [sum(a[x] for a in attempts) for x in ATTEMPT]
    by_role = [
        [
            sum(
                a["StorageLimit"]
                for item in items
                if item["Camp"] == camp and item["Good"] == good
                for a in item["attempts"]
                if a["Role"] == role
            )
            for role in t.TARGETS
        ]
        for good in (t.TOOLS, t.GOOD)
    ]
    np.testing.assert_allclose(
        np.sum(by_role, axis=-1), receipt[[HAND, TEXTILE], OUTPUT], atol=1e-8
    )
    return receipt, stats, limits, by_role


def seen(row):
    return row["t"], row["owner"], row["view_hash"]


def records(path, seed, shape, held):
    with gzip.open(f.filename(path, seed, shape), "rt") as h:
        original = d.source(path.parent / "delivery", held, seed, shape)
        if held:
            with gzip.open(c.filename(path, seed, shape), "rt") as g:
                yield from zip(original, map(json.loads, h), map(json.loads, g), strict=True)
        else:
            for row, hints in zip(original, map(json.loads, h), strict=True):
                yield row, hints, None


def bind(row, hints, intervention):
    if seen(hints) != seen(row):
        raise ValueError("wrong public observation")
    roles, full = t.planned(row)
    if roles != hints["roles"]:
        raise ValueError("wrong role support")
    if intervention is not None:
        if seen(intervention) != seen(row) or any(
            intervention[k] != v for k, v in t.trial(row).items()
        ):
            raise ValueError("different intervention")
        origin = row["index"][0][row["roles"].index(row["donor"])] if row["shift"] else 0
        if intervention["native"] != row["native"] or any(
            row[k][origin] != intervention[k][0] for k in ("funding", "labels", "execution")
        ):
            raise ValueError("opening staffing parity")
    if not full:
        if hints["orders"] or hints["values"]:
            raise ValueError("unexpected forecast")
        return None
    n = len(full)
    orders = full + (intervention["requests"][1:] if intervention is not None else [])
    if list(map(c.p.signature, orders)) != hints["orders"] or len(hints["values"]) != len(orders):
        raise ValueError("unforecast order")
    outcome_list = [outcome(row, row["index"][0][row["roles"].index(role)]) for role in roles]
    if intervention is not None:
        outcome_list.extend(outcome(intervention, k) for k in range(1, n + 2))
    result = {}
    for k, values in zip(
        ("details", "outcomes", "limits", "by_role"), zip(*outcome_list, strict=True), strict=True
    ):
        arr = np.array(values, dtype=float)
        if intervention is not None:
            result["omitted_" + k] = arr[-1]
            arr = arr[:-1]
        result[k] = np.stack(np.split(arr, len(arr) // n), axis=1)
    for k in PUBLIC:
        arr = np.array([v[k] for v in hints["values"]], dtype=float)
        if intervention is not None:
            arr = arr[:-1]
        result[k] = np.stack(np.split(arr, len(arr) // n), axis=1)
    np.testing.assert_array_equal(result["request"], result["details"][..., 0])
    return result


def make(path, held, *, pairs=None):
    ordered = c.HELD if held else c.FIT
    if pairs is not None and not set(pairs) <= set(ordered):
        raise ValueError("wrong streams")
    tag = "held" if held else "fit"
    base = r.arrays(path.parent / "fulfillment" / (tag + ".npz"))
    first = base["sizes"].cumsum() - base["sizes"]
    keys = {
        (int(seed), shape, int(tm), int(who)): k
        for k, (seed, shape, tm, who) in enumerate(
            zip(base["stream"], base["panel"], base["time"], base["owner"], strict=True)
        )
    }
    if len(keys) != len(first):
        raise ValueError("colliding sample keys")
    samples = []
    chosen = []
    matching = []
    sizes = []
    roots = set()
    selected = []
    seen_rows = 0
    for seed, shape in pairs or ordered:
        for row, hints, intervention in records(path, seed, shape, held):
            seen_rows += 1
            values = bind(row, hints, intervention)
            if row["shift"]:
                k = keys[seed, shape, row["t"], row["owner"]]
                if k in roots:
                    raise ValueError("duplicate opening")
                roots.add(k)
            if values is None:
                continue
            group = hints["roles"]
            refs = [first[k] + row["roles"].index(role) for role in group]
            np.testing.assert_array_equal(base["roles"][refs], group)
            np.testing.assert_array_equal(base["public"][refs, 0, :, 0], values["request"][:, 0])
            np.testing.assert_array_equal(
                base["public"][refs, 0, TEXTILE, 2:4],
                values["bands"][:, 0, f.BANDS.index(t.GOOD), :2],
            )
            samples.append(values)
            matching.extend(refs)
            chosen.append(k)
            sizes.append(len(refs))
            selected.extend(hints["orders"][: len(group) * (2 if held else 1)])
    if pairs is None and len(roots) != len(first):
        raise ValueError("lost workforce roots")
    packed = {
        k: (np.stack if k.startswith("omitted_") else np.concatenate)([row[k] for row in samples])
        for k in samples[0]
    }
    for key in ("time", "panel", "owner", "stream", "regime"):
        packed[key] = base[key][chosen]
    for key in ("roles", "people", "local", *("state_" + arm for arm in TAGS)):
        packed[key] = base[key][matching]
    packed.update(
        sizes=np.array(sizes),
        roots=np.array(len(roots)),
        seen=np.array(seen_rows),
        signatures=np.array(selected),
    )
    validate(packed, held)
    return packed


def validate(data, held):
    sizes = data["sizes"]
    n = sizes.sum()
    first = sizes.cumsum() - sizes
    conditions = 2 if held else 1
    work = data["request"]
    if (
        set(data["stream"]) != ({83} if held else set(d.q.SEEDS))
        or work.shape != (n, conditions, len(d.GOODS))
        or not np.all(work[:, 0, [TEXTILE, HAND]] > 0)
        or not np.all((sizes >= 1) & (sizes <= 4))
        or len(data["signatures"]) != n * conditions
        or not np.all(data["people"][first, 0] == 1)
    ):
        raise ValueError("wrong textile menu")
    if not all(np.isfinite(x).all() for x in data.values() if x.dtype.kind == "f"):
        raise ValueError("nonfinite ledger")
    np.testing.assert_array_equal(work, data["details"][..., 0])
    np.testing.assert_allclose(
        data["by_role"].sum(-1), data["details"][:, :, [HAND, TEXTILE], OUTPUT], atol=1e-8
    )
    if held:
        changed = work[:, 0].copy()
        changed[:, HAND] = 0
        np.testing.assert_array_equal(changed, work[:, 1])
        np.testing.assert_array_equal(data["opening"][:, 0], data["opening"][:, 1])
        remaining = work[first, 0].copy()
        remaining[:, TEXTILE] = 0
        np.testing.assert_array_equal(remaining, data["omitted_details"][..., 0])
    for tag in TAGS:
        v = data["state_" + tag]
        np.testing.assert_array_equal(v, np.repeat(v[first], sizes, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("stage", choices=("fit", "held"))
    a = parser.parse_args()
    data = make(a.path, a.stage == "held")
    print(a.stage, len(data["sizes"]), data["request"].shape, data["roots"], data["seen"])
    with (a.path / (a.stage + ".npz")).open("xb") as h:
        np.savez_compressed(h, **data)
