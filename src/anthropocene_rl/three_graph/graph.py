"""Compile already-authorized public views into disconnected sparse E, S and X graphs."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import torch
from torch import Tensor

from anthropocene_rl.decision_interface import (
    Candidate,
    Entity,
    Field,
    Observation,
    Relation,
)
from anthropocene_rl.decision_interface import EntityKind as K


class Domain(IntEnum):
    ECONOMY = 0
    SPACE = 1
    EXCHANGE = 2


def domain(node: Entity) -> Domain:
    if node.kind in {K.TILE, K.SOURCE, K.POOL, K.GROUND, K.CLAIM, K.SURVEY, K.EXPEDITION, K.PARTY}:
        return Domain.SPACE
    if (
        node.kind in {K.CONTACT, K.AGREEMENT, K.OBLIGATION}
        or (node.kind == K.COMMODITY and node.provenance == "rule")
        or (node.kind == K.FLOW and node.concept == "trade")
    ):
        return Domain.EXCHANGE
    return Domain.ECONOMY


def feature(f: Field) -> str:
    return f"field/{f.name}/{f.unit}"


@dataclass(frozen=True)
class Registry:
    """Build once on training views. Freeze alongside the weights. Zero is unknown."""

    names: tuple[str, ...]

    @classmethod
    def fit(cls, views: Iterable[Observation]) -> Registry:
        names = set()
        for view in views:
            for n in view.entities.values():
                names.update((f"concept/{n.concept}", f"source/{n.provenance}"))
            for c in view.candidates:
                names.add(f"action/{c.family}")
            for row in (*view.entities.values(), *view.edges, *view.candidates):
                names.update(feature(f) for f in row.fields)
        return cls(tuple(sorted(names)))

    def __len__(self) -> int:
        return len(self.names) + 1


class Measurements(NamedTuple):
    row: Tensor
    name: Tensor
    value: Tensor


class Links(NamedTuple):
    source: Tensor
    target: Tensor
    relation: Tensor
    group: Tensor
    recipients: Tensor
    attrs: Measurements


@dataclass(frozen=True)
class Batch:
    # Public addresses are sidecars. No handle or row index is embedded.
    registry: Registry
    views: tuple[Observation, ...]
    addresses: tuple[dict[str, int], ...]
    candidates: tuple[tuple[int, Candidate], ...]
    action_offsets: tuple[int, ...]
    kind: Tensor
    semantic: Tensor
    domain: Tensor
    owner: Tensor
    fields: Measurements
    local: tuple[Links, ...]
    bridges: Links
    calendar: Tensor
    action_owner: Tensor
    subjects: Tensor
    targets: Tensor
    family: Tensor
    constraints: Measurements
    route_action: Tensor
    route_tile: Tensor
    route_step: Tensor
    market: Tensor

    @property
    def size(self) -> int:
        return len(self.addresses)


def pack(
    views: Sequence[Observation], registry: Registry, device: str | torch.device = "cpu"
) -> Batch:
    if not views or any(type(v) is not Observation or not v.entities for v in views):
        raise ValueError("one nonempty public Observation per batch member required")
    ids = {k: i + 1 for i, k in enumerate(registry.names)}

    def index(xs):
        return torch.tensor(xs, dtype=torch.long, device=device)

    def real(xs):
        return torch.tensor(xs, dtype=torch.float32, device=device)

    def measurements(rows):
        triples = [
            (i, ids.get(feature(f), 0), math.copysign(math.log1p(abs(f.value)), f.value))
            for i, row in enumerate(rows)
            for f in row.fields
        ]
        return Measurements(
            index([a for a, _, _ in triples]),
            index([b for _, b, _ in triples]),
            real([c for _, _, c in triples]),
        )

    rows = []
    owners = []
    addresses = []
    calendars = []
    offsets = [0]
    candidates = []
    markets = []
    kinds = []
    for b, v in enumerate(views):
        local = {}
        market = False
        # A valuation action binds a market good. Livestock controls also use Commodity.
        traded = {c.target for c in v.candidates if c.family == "value"}
        for key, node in v.entities.items():
            local[key] = len(rows)
            rows.append(node)
            owners.append(b)
            kinds.append(
                Domain.ECONOMY if node.kind == K.COMMODITY and key not in traded else domain(node)
            )
            market |= node.kind == K.CONTACT or (node.kind == K.FLOW and node.concept == "trade")
        markets.append(market)
        addresses.append(local)
        candidates.extend((b, c) for c in v.candidates)
        offsets.append(len(candidates))
        calendars.append(
            [
                math.log1p(v.turn),
                math.log1p(v.start_days / v.days_per_year),
                math.log1p(v.scheduled_days / v.days_per_year),
                math.log1p(v.previous[1] / v.days_per_year) if v.previous else 0.0,
                float(v.previous is None),
            ]
        )
    buckets = [[], [], [], []]
    for b, v in enumerate(views):
        for e in v.edges:
            i, j = addresses[b][e.source], addresses[b][e.target]
            bucket = buckets[kinds[i] if kinds[i] == kinds[j] else 3]
            bucket.append((i, j, int(e.kind), e))
            bucket.append((j, i, int(e.kind) + len(Relation), e))

    def links(bucket):
        groups = {}
        group = [groups.setdefault((j, r), len(groups)) for _, j, r, _ in bucket]
        return Links(
            index([s for s, _, _, _ in bucket]),
            index([t for _, t, _, _ in bucket]),
            index([r for _, _, r, _ in bucket]),
            index(group),
            index([t for t, _ in groups]),
            measurements([e for _, _, _, e in bucket]),
        )

    route = [
        (i, addresses[b][key], step)
        for i, (b, c) in enumerate(candidates)
        for step, key in enumerate(c.route, 1)
    ]
    return Batch(
        registry,
        tuple(views),
        tuple(addresses),
        tuple(candidates),
        tuple(offsets),
        index([n.kind for n in rows]),
        index(
            [
                [ids.get(f"concept/{n.concept}", 0), ids.get(f"source/{n.provenance}", 0)]
                for n in rows
            ]
        ),
        index(kinds),
        index(owners),
        measurements(rows),
        tuple(links(b) for b in buckets[:3]),
        links(buckets[3]),
        real(calendars),
        index([b for b, _ in candidates]),
        index([addresses[b][c.subject] for b, c in candidates]),
        index([addresses[b][c.target] for b, c in candidates]),
        index([ids.get(f"action/{c.family}", 0) for _, c in candidates]),
        measurements([c for _, c in candidates]),
        index([a for a, _, _ in route]),
        index([t for _, t, _ in route]),
        real([s for _, _, s in route]),
        torch.tensor(markets, device=device),
    )
