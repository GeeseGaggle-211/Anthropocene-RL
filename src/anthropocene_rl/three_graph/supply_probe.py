"""Targets and fixed supervised comparisons for complete production programmes."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import Field

from . import landscape_data as data
from . import landscape_probe as net
from . import opportunity_data as d
from . import supply_collect as c
from .proposal_collect import signature

FIELDS = (
    "fill",
    "delivered",
    "tools",
    "material",
    "first_food",
    "food",
    "people",
    "shortfall",
    "trades",
    "sites",
)
GROUPS = (4, 4, 2)
VARIANTS = [(arm, v) for v in ("detached", "joint") for arm in net.base.ARMS]
SLOTS = (*c.COMMON, *c.EXTRA)
EPS = 1e-6


@dataclass
class Trial:
    row: data.Decision
    focus: str
    slots: dict
    shape: str
    owner: int
    constraints: Counter
    opening: tuple


def target(row, receipts):
    work = {x["Good"]: x for x in receipts if x["Camp"] == row["camp"]}
    x = work.get(row["focus"])
    if x is None:
        return [0.0] * 4
    q = row["quantity"]
    if abs(x["Requested"] - q) > EPS or x["ExportOutput"] > x["Output"] + EPS:
        raise ValueError("wrong quantity in receipt")
    portion = (x["Output"] - x["ExportOutput"]) / q

    def produced(k):
        return min(1, work[k]["Output"] / work[k]["Requested"]) if k in work else 0.0

    return [
        min(1.0, max(portion, 0.0)),
        float(portion > EPS),
        produced("HandTools"),
        produced("HousingMaterial"),
    ]


def limits(raw):
    count = Counter()
    for events in raw["funding"]:
        for event in events:
            if event["Camp"] != raw["camp"] or event["Good"] != raw["focus"]:
                continue
            count["requests"] += 1
            count["ceiling_zero"] += int(event["Ceiling"] <= EPS)
            count["positive"] += int(event["Output"] > EPS)
            count["exports"] += int(event["ExportOutput"] > EPS)
            count["no_attempt"] += int(not event["attempts"])
            for a in event["attempts"]:
                count["attempts"] += 1
                previous = a["Requested"]
                for k in (
                    "LaborToolLimit",
                    "MaterialLimit",
                    "FoodLimit",
                    "DependencyLimit",
                    "StorageLimit",
                ):
                    if a[k] < previous - EPS:
                        count["reduced/" + k] += 1
                    if a[k] <= EPS < previous:
                        count["blocked/" + k] += 1
                    previous = a[k]
    return count


def encode(ref, raw, shape):
    if signature(ref["view"]) != raw["view_hash"] or raw["native"] != ref["native"]:
        raise ValueError("frozen world changed")
    if not set(c.COMMON) <= raw["slots"].keys() <= set(SLOTS) or set(raw["slots"].values()) != set(
        range(len(raw["labels"]))
    ):
        raise ValueError("incomplete intervention menu")
    return bind(ref, raw, shape, raw["slots"]["food"])


def bind(ref, raw, shape, food_index=None):
    row = data.decode(dict(raw, view=ref["view"]))
    home = "settlement:" + str(raw["camp"])
    name = raw["focus"]
    recipe = home + "/craft/" + name
    # This is an explicit question about one output. Quantities are targets
    # supplied to the Elder before execution. No slot or result is observed.
    entities = dict(row.view.entities)
    activity = entities[recipe]
    fields = (
        *activity.fields,
        Field("objective", "flag", 1.0),
        Field("target", "output." + name, raw["quantity"]),
    )
    entities[recipe] = activity._replace(fields=tuple(sorted(fields)))
    row.view = replace(row.view, entities=entities)
    row.public.update(
        {
            "objective/" + name: 1.0,
            "request": math.log1p(raw["quantity"]),
            "material_per_unit": math.log1p(raw["coefficient"]),
        }
    )
    stock = [
        d.measures(entities[home + "/account/" + k])["balance"]
        for k in ("HousingMaterial", "HandTools", "Tools", "Wood", "Clay", "Stone")
    ]
    y = []
    for i, (p, work, after) in enumerate(zip(raw["requests"], raw["funding"], row.y, strict=True)):
        plan = next(x for x in p["plans"] if x["Camp"] == raw["camp"])
        ordered = [x["Good"] for x in plan["Work"]]
        if ordered != [x["Good"] for x in work if x["Camp"] == raw["camp"]]:
            raise ValueError("changed priority")
        if (name not in ordered) != (i == food_index):
            raise ValueError("missing target")
        y.append([*target(raw, work), *[float(after[data.FIELDS.index(k)]) for k in FIELDS[4:]]])
    row.y = torch.tensor(y)
    row.native = None  # The native branch was never asked to fill this order.
    return Trial(row, name, raw["slots"], shape, raw["owner"], limits(raw), tuple(stock))


def panel(path, pairs):
    entries = []
    for seed, shape in pairs:
        reference = {(r["t"], r["owner"]): r for r in data.read(path, seed, shape)}
        with gzip.open(path / f"supplies-{seed}-{shape}.gz", "rt") as f:
            for text in f:
                raw = json.loads(text)
                entries.append(encode(reference.pop((raw["t"], raw["owner"])), raw, shape))
    return entries


def setup(entries):
    return net.specification([v.row for v in entries], FIELDS, GROUPS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=d.TRAINING, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    trials = panel(args.path, data.FIT)
    print("fitting", Counter(v.focus for v in trials), flush=True)
    net.train(args.path, args.seed, setup(trials), "supplies", VARIANTS)
