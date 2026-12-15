"""Public candidate binding and physical labels for the mixed economy laboratory."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from anthropocene_rl.decision_interface import Candidate, Observation
from anthropocene_rl.decision_interface import EntityKind as K

from .graph import Batch, Registry, pack

GOODS = [
    "Cloth",
    "AnimalFabric",
    "HousingMaterial",
    "Food",
    "LightHousing",
    "Pots",
    "HandTools",
    "FarmTools",
    "Stone",
    "Clay",
    "Wood",
]
TECHS = [
    "Toolmaking",
    "Pottery",
    "Weaving",
    "Carpentry",
    "Construction",
    "Plough",
    "Irrigation",
    "KilnFiring",
    "Dairying",
    "Netmaking",
    "FishWeirs",
]
OUTPUTS = [
    "HandTools",
    "Pots",
    "Cloth",
    "FarmTools",
    "Housing",
    "Tools",
    "AnimalFabric",
    "LightHousing",
    "HerdingTools",
    "HousingMaterial",
    "FishingTools",
    "CanalConstruction",
    "CanalMaintenance",
    "CivicConstruction",
    "CivicMaintenance",
    "SanitationConstruction",
    "SanitationMaintenance",
    "KilnConstruction",
    "KilnPots",
    "WeirConstruction",
]
ROLES = [
    "Gatherer",
    "Fisher",
    "Herder",
    "Farmer",
    "Craftsperson",
    "Toolmaker",
    "Potter",
    "Weaver",
    "Carpenter",
    "Builder",
    "Woodcutter",
    "Stonecutter",
    "ClayMiner",
    "Steward",
]
DIRECT = [
    "land",
    "products",
    "fish",
    "received",
    "paid",
    "slaughter",
    "food",
    "timber",
    "animals",
    "intensity",
    "stratification",
    "shortage",
    "extraction",
    "expedition",
    "grazing",
    "traction",
    "purchase",
    "sold",
    "payment",
    "people",
]
LABELS = [*DIRECT, *OUTPUTS, *TECHS]
FOOD_JOBS = ("Farmer", "Herder", "Fisher", "Gatherer")
PARTITIONS = {"mix": 224, "fusion": 224, "frontier": 224}
TRAINING = (73, 79)
N_FIT = 640

# Action components have named physical scales, with a separate presence bit.
# Catalog entries that are addresses only have no embedded location ID.
SCALES = {
    **{f"assign/{r}": (100,) for r in ROLES},
    **{
        f"craft/{g}": (1 if g in ("WeirConstruction", "CanalConstruction") else 40, 6)
        for g in OUTPUTS
    },
    **{f"value/{g}": (1, 40) if g == "Wood" else (4,) for g in GOODS},
    **{f"extract/{m}": (8, 1) for m in ("Stone", "Clay", "Wood")},
    **{f"expedition/{m}": (25, 1) for m in ("Stone", "Clay", "Wood")},
    **{
        f"livestock/{s}": (1, 1, 1, 50, 40, 200, 200)
        for s in ("goat", "cattle", "bison", "horse", "camel", "antelope")
    },
    "fish": (1, 1),
    "pasture": (80, 1, 1),
    "Economy": (50, 50, 1, 80, 100, 100, 1, 1),
    "CivicFocus": (2,),
    "FissionPolicy": (2,),
    "ImmigrationPolicy": (2,),
}
ACTION_NAMES = [f"{k}:{i}" for k, s in SCALES.items() for i in range(len(s) + 1)]
OFFSETS = {k: ACTION_NAMES.index(k + ":0") for k in SCALES}
CONTEXT = (
    "route",
    "pasture_food",
    "pasture_productivity",
    "pasture_biomass",
    "pasture_visible",
    "pasture_distance",
    "harvest",
    "away",
    "bid",
    "reserve",
    "buy",
    "sell",
    "traction",
    "target",
    "asked",
    "limit",
    "build",
    "idle",
    "expand",
    "breed",
    "cull",
    *FOOD_JOBS,
)
ACTION_NAMES.extend(CONTEXT)
SELECT = (
    "village",
    "fields",
    "water",
    "herd",
    "food",
    "wood",
    "farm",
    "fish",
    "pasture",
    "tools",
    "mastery",
    "institutions",
    "market",
    "fishery",
    "livestock",
    "flows",
)


def slot(v, c):
    if c.family in ("WeirConstruction", "CanalConstruction"):
        return "craft/" + c.family
    if c.family in ("assign", "craft", "value", "livestock", "extract", "expedition"):
        return c.family + "/" + v.entities[c.target].concept
    return c.family


def vector(y):
    if len(y["outputs"]) != len(OUTPUTS) or len(y["unlocked"]) != len(TECHS):
        raise ValueError("native outcome registry changed")
    return [*(y[k] for k in DIRECT), *y["outputs"], *y["unlocked"]]


def measures(e):
    return {f.name: f.value for f in e.fields}


def binding(v: Observation, original):
    """Restore handles after the public decoder has canonicalized wire ordering."""
    addresses = {c: i for i, c in enumerate(v.candidates)}
    result = []
    for c in original:
        fields = tuple(sorted((f["Name"], f["Unit"], float(f["Value"])) for f in c["Fields"]))
        key = Candidate(c["Subject"], c["Family"], c["Target"], tuple(c["Route"]), fields)
        result.append(addresses[key])
    if sorted(result) != list(range(len(v.candidates))):
        raise ValueError("public catalog is not bijective")
    return result


def action(v, tokens, loc, n, good):
    """Bind to the public graph and also build an order-free semantic flat action."""
    x = [0.0] * (len(ACTION_NAMES) - len(CONTEXT))
    ctx = dict.fromkeys(CONTEXT, 0.0)
    edges = []
    population = 0
    for part in tokens:
        address, values = part["address"], part["x"]
        if not 0 <= address < len(loc):
            raise ValueError("out-of-range action address")
        j = loc[address]
        c = v.candidates[j]
        key = slot(v, c)
        scale = SCALES[key]
        i = OFFSETS[key]
        if x[i] or len(values) != len(scale):
            raise ValueError("invalid action slot or dimension")
        normalized = [a / s for a, s in zip(values, scale, strict=True)]
        x[i : i + 1 + len(scale)] = [1.0, *normalized]
        edges.append((j, normalized + [0.0] * (8 - len(scale))))
        if c.family == "assign":
            population += values[0]
            role = v.entities[c.target].concept
            if role in FOOD_JOBS:
                ctx[role] = values[0] / n
        if key == "craft/CanalConstruction":
            ctx["route"] = len(c.route) / 7
        if key.startswith("craft/"):
            ctx["build"] += 1 / 7
        if c.family == "pasture":
            site = v.entities[c.target]
            m = measures(site)
            for name in ("food", "productivity", "biomass"):
                ctx["pasture_" + name] = m.get(name, 0) / 4
            ctx["pasture_visible"] = float(site.provenance == "visible")
            ctx["pasture_distance"] = m.get("distance", 0) / 4
            ctx["away"] = normalized[0]
        if c.family == "livestock":
            for dest, k in zip(
                ("buy", "sell", "traction", "target", "asked", "limit"),
                (0, 1, 2, 3, 5, 6),
                strict=True,
            ):
                ctx[dest] = normalized[k]
        if c.family == "fish":
            ctx["harvest"] = normalized[1]
        if key == "value/Wood":
            ctx["reserve"] = normalized[1]
        if key == "value/" + good:
            ctx["bid"] = normalized[0]
        if c.family == "Economy":
            ctx["idle"], ctx["expand"], ctx["breed"], ctx["cull"] = normalized[:4]
    if population != n or any(
        not x[OFFSETS[t]] for t in ("Economy", "value/Wood", "value/" + good)
    ):
        raise ValueError("missing trade or workforce decision")
    return [*x, *ctx.values()], sorted(edges)


def state(v, good, past, *, allow_dormant=False):
    """Common public scalars and permutation invariant summaries for flat arms."""
    buckets = defaultdict(list)
    groups = []
    n = None

    def add(prefix, fields):
        for k, x in fields.items():
            buckets[f"{prefix}/{k}"].append(x)

    for key, e in v.entities.items():
        f = measures(e)
        group = None
        if e.kind == K.SETTLEMENT and e.provenance == "owned":
            add("village", f)
            group = "village"
            n = f["population"]
        elif e.kind == K.HERD and e.provenance == "owned":
            add("herd", f)
            add("animal", {e.concept: f["count"]})
            group = "herd"
        elif e.kind == K.GROUND:
            group = "fishery"
            add("grounds", f)
        elif e.kind == K.TILE and e.provenance == "visible":
            if f.get("aquatic"):
                group = "water"
                add("route", {e.concept: 1})
            elif f.get("cultivation", 0) > 0:
                group = "fields"
            else:
                group = "pasture"
            add(
                group,
                {
                    k: f[k]
                    for k in (
                        "productivity",
                        "food",
                        "moisture",
                        "biomass",
                        "cultivation",
                        "irrigated",
                    )
                    if k in f
                },
            )
        elif e.kind == K.ACCOUNT:
            add("stock", {e.concept: f["balance"]})
            group = {
                "Wood": "wood",
                "FarmTools": "farm",
                "FishingTools": "fish",
                "HerdingTools": "livestock",
                "Tools": "tools",
                "PlantFood": "food",
            }.get(e.concept)
        elif e.kind == K.TECHNOLOGY:
            group = "mastery"
            add("technology/" + e.concept, f)
        elif e.kind == K.SEGMENT:
            add("irrigation", f)
        elif e.kind == K.INSTITUTION and e.concept == "governance":
            group = "institutions"
            add("governance", f)
        elif e.kind == K.COMMODITY and e.concept == good:
            group = "market"
        elif e.kind == K.FLOW:
            group = "flows"
            if e.concept == "demography":
                add("past", f)
        if group:
            groups.append((key, SELECT.index(group)))
    if n is None or (n == 0 and not allow_dormant):
        raise ValueError("missing village")
    raw = {k: math.fsum(values) / len(values) for k, values in buckets.items()}
    for k, values in buckets.items():
        if k.startswith(("fields/", "pasture/")):
            raw["range/" + k] = max(values) - min(values)
    flat = {k: math.copysign(math.log1p(abs(x)), x) for k, x in raw.items()}
    history = [[1.0, h["offer"] / 4, h["received"] / 10, h["paid"] / 10] for h in past[-2:]]
    common = [float(good == item) for item in GOODS] + [
        v.start_days / v.days_per_year,
        v.scheduled_days / v.days_per_year,
    ]
    common += [0.0] * (8 - 4 * len(history)) + [x for h in history for x in h]
    return flat, common, groups, n


@dataclass
class Example:
    view: Observation
    public: dict[str, float]
    common: list[float]
    groups: list
    x: list
    links: list
    labels: Tensor | None
    native: Tensor | None
    opposite: Tensor | None
    count: Counter


def decode(row, labelled=True):
    wire = row["view"]
    v = Observation.decode(wire)
    loc = binding(v, wire["Candidates"])
    good = GOODS[row["good"]]
    public, common, groups, n = state(v, good, row["past"])
    pairs = [action(v, a["tokens"], loc, n, good) for a in row["branches"]]
    xx, links = zip(*pairs, strict=True)
    labels = native = opp = None
    count = Counter()
    if labelled:
        labels = torch.tensor([vector(a["y"]) for a in row["branches"]], dtype=torch.float32)
        native = torch.tensor(vector(row["native"]), dtype=torch.float32)
        if row["opposite"] is not None:
            opp = torch.tensor([vector(y) for y in row["opposite"]], dtype=torch.float32)
            if opp.shape != labels.shape:
                raise ValueError("unpaired supplier")
        for c in v.candidates:
            count["offered/" + slot(v, c)] += 1
        for pairs in links:
            for j, _ in pairs:
                count["requested/" + slot(v, v.candidates[j])] += 1
        for i, k in enumerate(LABELS):
            count["positive/" + k] += int((labels[:, i] > 1e-6).sum())
        for k in TECHS:
            count["known/" + k] = int(public.get(f"technology/{k}/mastered", 0) > 0)
        count["changed"] = int(row["change"])
    return Example(v, public, common, groups, xx, links, labels, native, opp, count)


def cases(path: Path, seed: int, panel: str, size: int) -> Iterator[Example]:
    seen = 0
    with (path / f"{seed}-{panel}.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["index"] != seen or (r["opposite"] is not None) != (seed == 83 and seen % 4 == 0):
                raise ValueError("broken native panel")
            seen += 1
            item = decode(r)
            if all(item.count["known/" + k] for k in TECHS[-3:]) != (panel == "fusion"):
                raise ValueError("unexpected joint mastery")
            yield item
    if seen != size:
        raise ValueError(f"expected {size} starts, got {seen}")


@dataclass
class Proposals:
    graph: Batch
    state: Tensor
    common: Tensor
    group_nodes: Tensor
    group_targets: Tensor
    owner: Tensor
    x: Tensor
    candidate: Tensor
    action: Tensor
    amounts: Tensor


def compile_batch(rows, reg: Registry, columns):
    g = pack([r.view for r in rows], reg)
    fe = torch.tensor([[r.public.get(k, 0) for k in columns] for r in rows], dtype=torch.float32)
    common = torch.tensor([r.common for r in rows])
    nodes, targets, owner, x, addresses, actions, amounts = [], [], [], [], [], [], []
    for i, r in enumerate(rows):
        for key, idx in r.groups:
            nodes.append(g.addresses[i][key])
            targets.append(i * len(SELECT) + idx)
        for values, links in zip(r.x, r.links, strict=True):
            for j, v in links:
                addresses.append(j + g.action_offsets[i])
                actions.append(len(x))
                amounts.append(v)
            x.append(values)
            owner.append(i)
    return Proposals(
        g,
        fe,
        common,
        torch.tensor(nodes),
        torch.tensor(targets),
        torch.tensor(owner),
        torch.tensor(x),
        torch.tensor(addresses),
        torch.tensor(actions),
        torch.tensor(amounts),
    )
