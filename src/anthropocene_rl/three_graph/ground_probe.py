"""Do actual owner receipts help with the next staffing and exchange decision?"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Field, Relation

from . import opportunity_data as d
from . import opportunity_probe as p
from . import transfer_data as t

FIT = 256
HELD = 96
VIEWS = ("current", "last", "history", "band", "both")
FEEDBACK = (
    ("Food", "food.aquatic"),
    ("AssignedFisherYears", "worker.year"),
    ("HarvestWorkerYears", "worker.year"),
    ("CoveredHarvestYears", "worker.year"),
    ("CapitalWorkerYears", "worker.year"),
    ("Operator", "flag"),
)


@dataclass
class Entry:
    row: d.Example
    public: tuple
    key: str
    band: int
    # Audit data. Never included in a model input.
    initial: int
    prior: tuple
    paired: tuple


def decode(x):
    row = t.facility(d.decode(x))
    v = row.view
    (key,) = [key for key, e in v.entities.items() if e.kind == K.GROUND]
    (site,) = [e.target for e in v.edges if e.source == key and e.kind == Relation.AT]
    feedback = []
    if len(x["experience"]) != 2 or len(row.x) != 24:
        raise ValueError("missing observation or proposal")
    for receipt in x["experience"]:
        if (
            receipt["Player"] != 0
            or "tile:" + str(receipt["Tile"]) != site
            or not key.startswith(f"settlement:{receipt['Camp']}/")
        ):
            raise ValueError("receipt not bound to the owner's public site")
        values = tuple(float(receipt[name]) for name, _ in FEEDBACK)
        if not all(math.isfinite(q) and q >= 0 for q in values) or values[3] > values[2] + 1e-6:
            raise ValueError("invalid fishing receipt")
        feedback.append(values)
    if not 0 <= x["band"] <= 4:
        raise ValueError("missing public capacity band")
    q = x["opening"]
    prior = (q["land"] + q["products"] + q["fish"], q["fish"], q["slaughter"], q["people"])
    if abs(prior[1] - sum(f[0] for f in feedback)) > 1e-5:
        raise ValueError("wrong catch")
    return Entry(
        row, tuple(feedback), key, x["band"], x["mask"], prior, (x["index"], x["twin"], x["probe"])
    )


def read(path, seeds):
    entries = []
    for seed in seeds:
        n = HELD if seed == 83 else FIT
        m = 2 if seed == 83 else 1
        with (path / f"{seed}.jsonl").open() as f:
            items = [decode(json.loads(line)) for line in f]
        if len(items) != n * m * 2:
            raise ValueError("incomplete grounded panel")
        for j, e in enumerate(items):
            i, twin, crew = e.paired
            if (
                (i * m + twin) * 2 + crew != j
                or not 0 <= i < n
                or not 0 <= twin < m
                or crew not in (0, 1)
                or not 0 <= e.initial <= 15
                or (seed != 83 and e.initial == 15)
            ):
                raise ValueError("unexpected prior sequence")
            if crew and (
                e.initial != items[j - 1].initial or e.public[0][1] <= items[j - 1].public[0][1]
            ):
                raise ValueError("missing previous crew intervention")
            if twin and (e.initial != items[j - 2].initial or e.band <= items[j - 2].band):
                raise ValueError("unmatched lake pair")
        entries.extend(items)
    return entries


def projection(e, view, feedback=None):
    if view not in VIEWS:
        raise ValueError("unrecognized history")
    row = t.aid(e.row, e.band) if view in ("band", "both") else e.row
    if view in ("current", "band"):
        return row
    history = e.public if feedback is None else feedback
    extra = []
    flat = dict(row.public)
    for lag, values in enumerate(reversed(history), 1):
        if lag == 2 and view == "last":
            break
        for (name, unit), value in zip(FEEDBACK, values, strict=True):
            label = f"lag{lag}" + name
            extra.append(Field(label, unit, value))
            flat["receipt/" + label] = math.log1p(value)
    entities = dict(row.view.entities)
    ground = entities[e.key]
    entities[e.key] = ground._replace(fields=tuple(sorted((*ground.fields, *extra))))
    return replace(row, public=flat, view=replace(row.view, entities=entities))


def vocabulary(fit):
    full = [projection(e, "both") for e in fit]
    return d.Registry.fit(row.view for row in full), tuple(
        sorted(set().union(*(row.public for row in full)))
    )


def setup(fit, view, schema):
    batches, order, spec = p.setup([projection(e, view) for e in fit], schema)
    return batches, order, {**spec, "view": view}


def train(path, seed):
    fit = read(path, p.SEEDS)
    schema = vocabulary(fit)
    for view in VIEWS:
        print(view, "fitting", len(fit), flush=True)
        folder = path / view
        folder.mkdir(exist_ok=True)
        p.train(folder, seed, p.ARMS, ("detached", "joint"), prepared=setup(fit, view, schema))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=p.SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(args.path, args.seed)
