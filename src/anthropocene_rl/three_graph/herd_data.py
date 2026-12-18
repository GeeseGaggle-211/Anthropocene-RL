"""Animal, capability, land and grazing counterfactuals from the real resolver."""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import torch

from anthropocene_rl.decision_interface import EntityKind

from . import opportunity_data as d
from . import opportunity_probe as p
from . import transfer_data as t

SINGLE = ("goat", "antelope", "cattle", "bison", "camel", "horse")
HERDS = (*SINGLE, "cattle+bison", "goat+antelope")
RULES = ("milk", "draft", "forage", "water", "carcass", "growth")
CHOICES = (
    "farm",
    "herd",
    "fish",
    "gather",
    "expand",
    "farm_away",
    "herd_away",
    "breed",
    "cull",
    "buy",
    "sell",
    "farm_traction",
    "herd_traction",
    "mixed1",
    "mixed2",
    "mixed3",
)
LOCAL = ("local", "land", "products", "fish", "first", "firstLand", "firstProducts")
TRADE = ("received", "paid", "FarmTools", "payment", "purchase", "sold")
STOCK = ("animals", "food", "shortage", "slaughter", "people", "intensity")
ANIMAL = ("newborn", "losses", "grazing", "traction")
FIELDS = (*LOCAL, *TRADE, *STOCK, *ANIMAL)
GROUPS = tuple(map(len, (LOCAL, TRADE, STOCK, ANIMAL)))
N = len(CHOICES) * 3
TRAIN = 64
HELD = 32


@dataclass
class Case:
    row: d.Example
    y: torch.Tensor
    native: torch.Tensor
    rules: dict
    key: tuple


def metrics(q):
    def vec(a):
        y = a["y"]
        z = dict(
            y,
            local=y["land"] + y["products"] + y["fish"],
            FarmTools=y["outputs"][d.OUTPUTS.index("FarmTools")],
        )
        z.update({k: a[k] for k in ("first", "firstLand", "firstProducts", "newborn", "losses")})
        return [z[k] for k in FIELDS]

    truth = torch.tensor([vec(a) for a in q["branches"]], dtype=torch.float32)
    native = p.outcomes(torch.tensor(d.vector(q["native"])))
    if truth.shape != (N, len(FIELDS)) or not truth.isfinite().all():
        raise ValueError("incomplete animal outcomes")
    return truth, native


def knowledge(view, rules):
    """Sum only owned public counts. All metadata come from the fixed species table."""
    counts = defaultdict(float)
    for e in view.entities.values():
        if e.kind == EntityKind.HERD and e.provenance == "owned":
            counts[e.concept] += d.measures(e)["count"]
    attributes = {k: sum(n * rules[s][k] for s, n in counts.items()) for k in RULES}
    return counts, attributes


def decode(q):
    rules = {item["name"]: {k: float(item[k]) for k in RULES} for item in q["rules"]}
    if set(rules) != set(SINGLE):
        raise ValueError("different creature catalog")
    row = t.facility(d.decode(q, labelled=False))
    counts, stats = knowledge(row.view, rules)
    if set(counts) != set(q["species"].split("+")) or q["dairy"] != bool(
        row.public.get("technology/Dairying/mastered", 0)
    ):
        raise ValueError("wrong public animals or mastery")
    # The broad flat view used the mean size of a herd. With mixed herds,
    # all comparisons use the sum of public counts and per-species totals.
    row.public["herd/count"] = math.log1p(sum(counts.values()))
    for species in SINGLE:
        row.public["animal/" + species] = math.log1p(counts[species])
    for name, val in stats.items():
        row.public["rule/" + name] = math.log1p(val)
    y, native = metrics(q)
    key = (q["index"], q["field"], q["grass"], q["species"], q["dairy"])
    return Case(row, y, native, rules, key)


def check_moves(row):
    x = torch.tensor(row.x).reshape(len(CHOICES), 3, -1)
    indices = [
        j
        for j, k in enumerate(d.ACTION_NAMES)
        if not k.startswith("value/") and k not in ("bid", "reserve")
    ]
    if not (x[:, 1:, indices] == x[:, 0:1, indices]).all():
        raise ValueError("bid changed employment")

    def coord(k):
        return x[:, 0, d.ACTION_NAMES.index(k)]

    if not torch.all(x[:, :, d.ACTION_NAMES.index("bid")].diff(dim=1) > 0):
        raise ValueError("unordered publication")

    def changed(i, j):
        return {k for u, k in enumerate(d.ACTION_NAMES) if x[i, 0, u] != x[j, 0, u]}

    for j, role in enumerate(d.FOOD_JOBS[1:], 1):
        if changed(0, j) != {"Farmer", role, "assign/Farmer:1", "assign/" + role + ":1"}:
            raise ValueError("more than the marginal crew changed")
    for source, target, required in (
        (0, 4, "expand"),
        (0, 5, "away"),
        (1, 6, "away"),
        (1, 7, "breed"),
        (1, 8, "cull"),
        (1, 9, "buy"),
        (1, 10, "sell"),
        (0, 11, "traction"),
        (1, 12, "traction"),
    ):
        allowed = set()
        for k in changed(source, target):
            if (
                k.startswith(("Economy:", "pasture:", "pasture_", "livestock/cattle:"))
                or k == required
            ):
                allowed.add(k)
        if (
            changed(source, target) != allowed
            or not coord(required)[target] > coord(required)[source]
        ):
            raise ValueError(f"unmatched {required} intervention {changed(source, target)}")


def panels(path, seeds):
    rules = None
    for seed in seeds:
        inspect = seed == 83
        width = len(HERDS) * 8 if inspect else 6
        total = HELD if inspect else TRAIN
        with gzip.open(path / f"{seed}.jsonl.gz", "rt") as file:
            for i in range(total):
                sample = []
                for j in range(width):
                    q = json.loads(next(file))
                    c = decode(q)
                    if rules is not None and rules != c.rules:
                        raise ValueError("different species definition")
                    rules = c.rules
                    if inspect and not math.isclose(q["q"], 0.40):
                        raise ValueError("not at knee")
                    if j == 0:
                        check_moves(c.row)
                        ref = torch.tensor(c.row.x)
                        names = [
                            k for k, n in enumerate(d.ACTION_NAMES) if not n.startswith("pasture_")
                        ]
                    elif not torch.equal(ref[:, names], torch.tensor(c.row.x)[:, names]):
                        raise ValueError("program changed between interventions")
                    sample.append(c)
                fields, grass = (
                    ((4, 540), (0, 580)) if inspect else ([sample[0].key[1]], [sample[0].key[2]])
                )
                kinds = HERDS if inspect else HERDS[:3]
                if [z.key for z in sample] != list(
                    product([i], fields, grass, kinds, (False, True))
                ):
                    raise ValueError("missing environment or technology change")
                yield sample
            if file.read():
                raise ValueError("unexpected extra states")


def read(path, seeds):
    return [case for panel in panels(path, seeds) for case in panel]


def batches(cases, spec, *, size=12):
    result = []
    registry = d.Registry(spec["registry"])
    for i in range(0, len(cases), size):
        block = cases[i : i + size]
        if len(block) % 2:
            raise ValueError("must keep skill pairs")
        b = d.compile_batch([x.row for x in block], registry, spec["columns"])
        y = torch.cat([x.y for x in block])
        stats = torch.tensor([[x.row.public["rule/" + k] for k in RULES] for x in block])
        result.append((b, y, stats))
    return result
