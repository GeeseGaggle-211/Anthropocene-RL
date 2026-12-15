"""Typed supervised examples for the matched capability and fishing capacity probe."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Field

from . import opportunity_data as d
from . import opportunity_probe as p
from .graph import feature
from .opportunity_baselines import matrices
from .skill_pairs import stream

TRAIN_N = 64
TEST_N = 48
STATES = 16
ACTIONS = 24
FIELDS = (
    "local",
    "land",
    "products",
    "fish",
    "first",
    "received",
    "paid",
    "tools",
    "stock",
    "slaughter",
    "traction",
    "animals",
)
HINT = "grounds/seasonalMaximum"
BAND = Field("seasonalMaximum", "band.biomass.capacity", 0.0)
EDGES = torch.tensor([(i, i + (1 << j)) for j in range(4) for i in range(16) if not i >> j & 1])


@dataclass
class Cube:
    rows: list[d.Example]
    y: torch.Tensor
    native: torch.Tensor
    outlook: torch.Tensor
    band: int


def facility(row):
    # Both flat and graph have the same owned weir observation. Previously
    # this asset was never built at the opening of an irregular fit state.
    row.public["facility/Weir"] = 0.0
    for key, e in row.view.entities.items():
        if e.kind == K.FACILITY and e.concept == "Weir" and e.provenance == "owned":
            row.public["facility/Weir"] = math.log1p(d.measures(e)["balance"])
            row.groups.append((key, d.SELECT.index("fishery")))
    return row


def decode(group):
    rows = []
    first = []
    hints = []
    for source in group:
        row = d.decode(source)
        if len(row.x) != ACTIONS or (rows and row.x != rows[0].x):
            raise ValueError("misaligned technology interventions")
        rows.append(facility(row))
        first.extend([a["first"] for a in source["branches"]])
        hints.extend([a["advice"] for a in source["branches"]])
    band = group[0]["band"]
    if len(rows) != STATES or any(x["band"] != band for x in group) or not 0 <= band <= 4:
        raise ValueError("incomplete or inconsistent treatment cube")
    y = torch.cat([row.labels for row in rows])
    obs = p.outcomes(y)
    labels = torch.cat(
        [obs[:, :4], torch.tensor(first)[:, None], obs[:, 4:7], obs[:, [8, 10, 18, 7]]], 1
    )
    return Cube(
        rows,
        labels,
        p.outcomes(torch.stack([r.native for r in rows]))[:, 0],
        torch.tensor(hints),
        band,
    )


def read(path: Path, seeds):
    all_rows = []
    for seed in seeds:
        held = seed == 83
        expected = TEST_N * 2 if held else TRAIN_N
        with (path / f"{seed}.jsonl").open() as f:
            samples = []
            for i, group in enumerate(stream(map(json.loads, f), STATES)):
                for j, q in enumerate(group):
                    if (q["index"], q["twin"], q["variant"]) != (*divmod(i, 2 if held else 1), j):
                        raise ValueError("noncanonical cube")
                cube = decode(group)
                if held and i % 2:
                    prev = samples[-1]
                    if prev.band >= cube.band or not torch.equal(prev.outlook, cube.outlook):
                        raise ValueError("invalid hidden pair")
                    for a, b in zip(prev.rows, cube.rows, strict=True):
                        if (a.view, a.x, a.links, a.public, a.common) != (
                            b.view,
                            b.x,
                            b.links,
                            b.public,
                            b.common,
                        ):
                            raise ValueError("unmatched public views")
                samples.append(cube)
        if len(samples) != expected:
            raise ValueError(f"expected {expected} panels for {seed}")
        all_rows.extend(samples)
    return all_rows


def aid(row, band):
    # Counterfactual addition of a visible, coarse capacity measure. The
    # observer is not given the current stock, the class of twin or its ID.
    entities = dict(row.view.entities)
    water = [
        k
        for k, e in entities.items()
        if e.kind == K.TILE and e.provenance == "visible" and d.measures(e).get("aquatic")
    ]
    if len(water) != 1:
        raise ValueError("expected exactly one visible lake")
    key = water[0]
    e = entities[key]
    q = BAND._replace(value=float(band))
    entities[key] = e._replace(fields=tuple(sorted((*e.fields, q))))
    return replace(
        row,
        view=replace(row.view, entities=entities),
        public={**row.public, HINT: math.log1p(band)},
    )


def interactions(s, a, o, columns):
    """Explicit role, effort and balance products. All quantities are observed."""

    def val(key):
        if key not in columns:
            return torch.zeros_like(o, dtype=s.dtype)
        z = s[o, columns.index(key)]
        return z.sign() * z.abs().expm1()

    def ctrl(key):
        return a[:, d.ACTION_NAMES.index(key)]

    def has(k):
        return val("technology/" + k + "/mastered")

    def equipped(k):
        return (val("stock/" + k) > 0).float()

    days = s[o, len(columns) + len(d.GOODS) + 1]
    f, h, u, g = [ctrl("assign/" + role + ":1") * days for role in d.FOOD_JOBS]
    f = f - 0.5 * ctrl("expand") * days
    u = u * ctrl("harvest")
    animals = val("herd/count") / 100
    weir = val("facility/Weir")
    nets = has("Netmaking") * equipped("FishingTools")
    plough = has("Plough") * equipped("FarmTools")
    dairy = has("Dairying") * (animals > 0).float()
    terms = []

    # There is no simulator output, future logistics state or rival plan here.
    def append(q, features):
        terms.extend(q * factor for factor in features)

    for x in (u, u.square()):
        for q in (x, x * weir, x * nets, x * weir * nets):
            append(
                q,
                [
                    1.0,
                    days,
                    val("water/food"),
                    val(HINT),
                    val("grounds/operated"),
                    equipped("FishingTools"),
                    val("stock/FishingTools") / 10,
                ],
            )
    for x in (h, h.square(), h.minimum(animals)):
        for q in (x, x * dairy):
            append(
                q,
                [
                    1.0,
                    days,
                    animals,
                    equipped("HerdingTools"),
                    val("herd/nutrition"),
                    val("pasture/food"),
                    ctrl("away"),
                    ctrl("breed"),
                    val("animal/cattle") / 100,
                ],
            )
    for x in (f, f.square()):
        for q in (x, x * plough):
            append(
                q,
                [
                    1.0,
                    days,
                    equipped("FarmTools"),
                    val("stock/FarmTools") / 10,
                    ctrl("traction"),
                    ctrl("traction") * val("animal/cattle") / 100,
                    val("fields/productivity"),
                    val("fields/cultivation"),
                    val("fields/biomass"),
                ],
            )
    append(g, [1.0, days, val("pasture/food"), val("pasture/biomass"), ctrl("idle")])
    return torch.stack(terms, 1)


def build(cubes, aided, registry, columns):
    result = []
    for cube in cubes:
        rows = [aid(x, cube.band) for x in cube.rows] if aided else cube.rows
        b = d.compile_batch(rows, registry, columns)
        x = interactions(torch.cat([b.state, b.common], 1), b.x, b.owner, columns)
        result.append((b, cube.y, x))
    return result


def response(y):
    """Change in relative action values over the 32 edges of a technology cube."""
    z = y.reshape(STATES, ACTIONS, -1)
    centered = z - z.mean(1, keepdim=True)
    return centered[EDGES[:, 1]] - centered[EDGES[:, 0]]


def setup(cubes, aided):
    observed = [r for cube in cubes for r in cube.rows]
    names = d.Registry.fit(r.view for r in observed).names
    registry = d.Registry(tuple(sorted({*names, feature(BAND)})))
    columns = tuple(sorted(set().union({HINT}, *(r.public for r in observed))))
    batches = build(cubes, aided, registry, columns)
    s, _, o = matrices(b for b, _, _ in batches)
    y = torch.cat([y for _, y, _ in batches])
    u = torch.cat([x for _, _, x in batches])
    delta = p.center(y, o, len(s))
    rms = delta.square().mean(0).sqrt().clamp_min(0.01)
    effect = torch.stack([response(y[:, :5]) for _, y, _ in batches]).reshape(-1, 4, 8, ACTIONS, 5)
    scale = effect.square().mean((0, 2, 3)).sqrt().maximum(0.1 * rms[:5]).clamp_min(0.1)
    spec = dict(
        registry=registry.names,
        columns=columns,
        fields=FIELDS,
        labels=tuple(d.LABELS),
        action=tuple(d.ACTION_NAMES),
        common=batches[0][0].common.size(-1),
        state_mean=s[:, : len(columns)].mean(0),
        state_scale=s[:, : len(columns)].std(0).clamp_min(0.15),
        means=y.mean(0),
        scale=y.std(0).clamp_min(0.01),
        costs=rms,
        changes=scale.repeat_interleave(8, 0),
        exposure_mean=u.mean(0),
        exposure_sd=u.std(0).clamp_min(0.01),
        aided=aided,
    )
    gen = torch.Generator().manual_seed(73)
    order = [torch.randperm(len(batches), generator=gen).tolist() for _ in range(p.EPOCHS)]
    return batches, spec, order
