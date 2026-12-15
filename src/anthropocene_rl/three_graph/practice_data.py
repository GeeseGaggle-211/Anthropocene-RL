"""Matched native learning opportunities, including the first turn of mastery."""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass

import numpy as np
import torch

from . import opportunity_data as d

FIT = 64
HELD = 32
SKILLS = tuple(d.TECHS)
GOODS = ("Food", "Pots", "Cloth", "FarmTools", "HandTools", "Clay", "Stone", "HousingMaterial")
ITEMS = (
    "HandTools",
    "Pots",
    "Cloth",
    "FarmTools",
    "HerdingTools",
    "HousingMaterial",
    "FishingTools",
)
N = 72
PRIVATE = ("index", "mask", "near", "cold")
CORE = (
    "first",
    "first_received",
    "fish",
    "animal",
    "production",
    "receipts",
    "herd",
    "people",
    "received",
    "paid",
    "slaughter",
    "shortage",
)
FIELDS = (*CORE, *ITEMS, *(k + "/" + t for k in ("credit", "opened", "final") for t in SKILLS))
GROUPS = (4, 4, 4, len(ITEMS), len(SKILLS), len(SKILLS), len(SKILLS))
CREDIT = slice(-33, -22)
LEARN = slice(-22, -11)
FINAL = slice(-11, None)


@dataclass
class Decision:
    row: d.Example
    gap: list[float]
    key: tuple
    y: torch.Tensor
    native: torch.Tensor


def gaps(view, rule):
    # Express the remaining threshold in uncompressed, visible practice units.
    records = {e.concept: d.measures(e) for e in view.entities.values() if e.kind == d.K.TECHNOLOGY}
    return [0.0 if records[k]["mastered"] else rule - records[k]["craftPractice"] for k in SKILLS]


def outcomes(example, gap):
    a = example["first"]
    z = example["y"]
    for j, (q, step, final) in enumerate(zip(gap, a["opened"], z["unlocked"], strict=True)):
        earned = a["credit"][j]
        total = z["practice"][j]
        if not (0 <= earned <= total and 0 <= step <= final <= 1):
            raise ValueError("invalid progression")
        if (0 < q <= earned) != step or (0 < q <= total) != final:
            raise ValueError("mastery inconsistent with credited practice")
    return [
        a["production"],
        a["receipts"],
        a["FishFood"],
        a["AnimalFood"],
        example["production"],
        example["receipts"],
        z["animals"],
        z["people"],
        z["received"],
        z["paid"],
        z["slaughter"],
        z["shortage"],
        *(a["work"][d.OUTPUTS.index(k)] for k in ITEMS),
        *(math.log1p(v) for v in a["credit"]),
        *a["opened"],
        *z["unlocked"],
    ]


def decode(x):
    if x["threshold"] != 400:
        raise ValueError("different game rules")
    row = d.decode(dict(x, past=[]), labelled=False)
    gap = gaps(row.view, x["threshold"])
    if sum(int(v == 0) << j for j, v in enumerate(gap)) != x["mask"] or min(gap) < 0:
        raise ValueError("wrong opening mastery")
    actions = x["branches"]
    if len(row.x) != N or d.GOODS[x["good"]] != GOODS[x["index"] % len(GOODS)]:
        raise ValueError("wrong market or budget")
    bid = d.ACTION_NAMES.index("bid")
    for i in range(0, N, 3):
        if not (row.x[i][bid] == 0 < row.x[i + 1][bid] < row.x[i + 2][bid]):
            raise ValueError("different price program")
        if actions[i]["y"]["received"] or actions[i]["y"]["paid"]:
            raise ValueError("trade without publication")
        if any(a["first"] != actions[i]["first"] for a in actions[i + 1 : i + 3]):
            raise ValueError("opening reads future prices")
    # The no-order comparison differs by exactly one bound recipe and count.
    for j, k in enumerate(ITEMS):
        i = 3 * (4 + 2 * j)
        test = [
            field for field in d.ACTION_NAMES if field == "build" or field.startswith(f"craft/{k}:")
        ]
        for a, b in zip(row.x[i : i + 3], row.x[i + 3 : i + 6], strict=True):
            if any(
                va != vb and name not in test
                for name, va, vb in zip(d.ACTION_NAMES, a, b, strict=True)
            ):
                raise ValueError("order comparison changed another control")
            if not a[d.OFFSETS["craft/" + k]] == 0 < b[d.OFFSETS["craft/" + k]]:
                raise ValueError("missing recipe")
    y = torch.tensor([outcomes(a, gap) for a in actions])
    native = torch.tensor(outcomes(x["native"], gap))
    if y.shape != (N, len(FIELDS)) or not (
        torch.isfinite(y).all() and torch.isfinite(native).all()
    ):
        raise ValueError("different physical observations")
    return Decision(row, gap, tuple(x[k] for k in PRIVATE), y, native)


def signature(v):
    # Compare the original wire view, including candidate selection, before
    # compression by any model. Only the declared practice change is exempt.
    for e in v["Entities"]:
        for field in e["Fields"]:
            if field["Name"] == "craftPractice":
                field["Value"] = 0
    return v


def read(path, seeds):
    rows = []
    for seed in seeds:
        held = seed == 83
        with gzip.open(path / f"{seed}.jsonl.gz", "rt") as f:
            for i in range(HELD if held else FIT):
                for stage in range(3 if held else 2):
                    first = None
                    for j in range(4 if held else 2):
                        x = json.loads(next(f))
                        k = decode(x)
                        if x["index"] != i or x["near"] != bool(j % 2):
                            raise ValueError("misordered pair")
                        if x["cold"] != (j >= 2 if held else (i // 2 + seed // 2) % 2 == 0):
                            raise ValueError("different weather schedule")
                        if (0 if x["mask"] == 0 else 1 if x["mask"] == 31 else 2) != stage:
                            raise ValueError("wrong skill mixture")
                        v = signature(x["view"])
                        if first is None:
                            first = v
                        elif (
                            v != first
                            or k.row.x != rows[-1].row.x
                            or k.row.links != rows[-1].row.links
                        ):
                            raise ValueError("unmatched action or public input")
                        if j % 2 and not all(
                            a == b == 0 or a > b > 0
                            for a, b in zip(rows[-1].gap, k.gap, strict=True)
                        ):
                            raise ValueError("non-monotonic experience intervention")
                        rows.append(k)
            if f.read():
                raise ValueError("additional observations")
    return rows


def original(path):
    result = {}
    for seed in [*d.TRAINING, 83]:
        for k, n in d.PARTITIONS.items() if seed == 83 else [("mix", d.N_FIT)]:
            with (path.parent / f"{seed}-{k}.jsonl").open() as f:
                counts = []
                for x in map(json.loads, f):
                    y = np.array([a["y"]["unlocked"] for a in x["branches"]])
                    counts.append([y.max(0), np.ptp(y, axis=0), x["native"]["unlocked"]])
            if len(counts) != n:
                raise ValueError("unexpected prior observations")
            result[f"{seed}-{k}"] = dict(
                zip(("available", "sensitive", "native"), np.sum(counts, 0).tolist(), strict=True)
            )
    return result
