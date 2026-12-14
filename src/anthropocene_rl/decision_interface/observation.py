"""Read-only public projections. Routing keys are never numeric model features."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType
from typing import Any, NamedTuple


class EntityKind(IntEnum):
    SOCIETY = 1
    SETTLEMENT = 2
    COHORT = 3
    PROFESSION = 4
    ACTIVITY = 5
    TECHNOLOGY = 6
    TILE = 7
    SOURCE = 8
    POOL = 9
    COMMODITY = 10
    ACCOUNT = 11
    RECIPE = 12
    FIELD = 13
    SEGMENT = 14
    FACILITY = 15
    PROJECT = 16
    HERD = 17
    GROUND = 18
    CLAIM = 19
    CONTACT = 20
    INSTITUTION = 21
    PARTY = 22
    SURVEY = 23
    EXPEDITION = 24
    AGREEMENT = 25
    OBLIGATION = 26
    FLOW = 27
    OPPORTUNITY = 28


class Relation(IntEnum):
    OWNS = 1
    RESIDES = 2
    ASSIGNED = 3
    ELIGIBLE = 4
    REQUIRES = 5
    CONSUMES = 6
    YIELDS = 7
    SUBSTITUTES = 8
    AT = 9
    DRAWS = 10
    CONNECTED = 11
    SUPPLIES = 12
    OPERATES = 13
    CLAIMS = 14
    CONTESTS = 15
    KNOWS = 16
    NEIGHBORS = 17
    KIN = 18
    INHERITED = 19
    PARTY = 20
    OWES = 21
    RESERVES = 22
    SETTLES = 23
    USES = 24
    UNLOCKS = 25
    GOVERNS = 26
    REALIZES = 27
    TARGETS = 28


def _check(row: Any, names: str) -> None:
    if not isinstance(row, dict) or row.keys() != set(names.split()):
        raise ValueError(f"expected exactly {names}")


def _list(value: Any) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError("expected array")
    return value


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty string")
    return value


def _int(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer")
    return value


def _number(value: Any) -> float:
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("expected finite number")
    return float(value)


class Field(NamedTuple):
    name: str
    unit: str
    value: float


def _fields(values: Any) -> tuple[Field, ...]:
    fields = {}
    for row in _list(values):
        _check(row, "Name Unit Value")
        field = Field(_text(row["Name"]), _text(row["Unit"]), _number(row["Value"]))
        if field.name in fields:
            raise ValueError("repeated field name")
        fields[field.name] = field
    return tuple(sorted(fields.values()))


class Entity(NamedTuple):
    kind: EntityKind
    concept: str
    provenance: str
    fields: tuple[Field, ...]

    def feature(self, name: str, unit: str) -> tuple[float, bool]:
        """A masked missing value is distinct from a present physical zero."""
        for field in self.fields:
            if field.name == name:
                if field.unit != unit:
                    raise ValueError(f"wrong unit for {name}")
                return field.value, True
        return 0.0, False


class Edge(NamedTuple):
    kind: Relation
    source: str
    target: str
    fields: tuple[Field, ...]


class Candidate(NamedTuple):
    subject: str
    family: str
    target: str
    route: tuple[str, ...]
    fields: tuple[Field, ...]


@dataclass(frozen=True, slots=True)
class Tokens:
    nodes: tuple[Entity, ...]
    # These indices gather endpoint features, never position embeddings.
    relations: tuple[tuple[Relation, int, int, tuple[Field, ...]], ...]
    candidates: tuple[tuple[str, int, int, tuple[int, ...], tuple[Field, ...]], ...]
    routing_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Graph:
    nodes: Mapping[EntityKind, Mapping[str, Entity]]
    edges: Mapping[tuple[EntityKind, Relation, EntityKind], tuple[Edge, ...]]
    candidates: tuple[Candidate, ...]


@dataclass(frozen=True, slots=True)
class Observation:
    turn: int
    start_days: float
    scheduled_days: float
    days_per_year: float
    base_days: float
    previous: tuple[float, float] | None
    entities: Mapping[str, Entity]
    edges: tuple[Edge, ...]
    candidates: tuple[Candidate, ...]

    @classmethod
    def decode(cls, payload: dict[str, Any]) -> Observation:
        _check(
            payload,
            "Major Minor Turn StartDays ScheduledDays DaysPerYear BaseDays "
            "PreviousStartDays PreviousDays HasPrevious Entities Edges Candidates",
        )
        if _int(payload["Major"]) != 1 or _int(payload["Minor"]) not in (0, 1):
            raise ValueError("unsupported public schema")
        start, scheduled, year, base, prior, elapsed = (
            _number(payload[name])
            for name in (
                "StartDays",
                "ScheduledDays",
                "DaysPerYear",
                "BaseDays",
                "PreviousStartDays",
                "PreviousDays",
            )
        )
        if min(scheduled, year, base) <= 0 or start < 0 or type(payload["HasPrevious"]) is not bool:
            raise ValueError("invalid calendar")
        previous = None
        if payload["HasPrevious"]:
            if elapsed <= 0 or prior < 0 or not math.isclose(prior + elapsed, start):
                raise ValueError("invalid previous interval")
            previous = (prior, elapsed)

        nodes = {}
        for row in _list(payload["Entities"]):
            _check(row, "Key Kind Concept Provenance Fields")
            key = _text(row["Key"])
            if key in nodes:
                raise ValueError("repeated entity key")
            nodes[key] = Entity(
                EntityKind(_int(row["Kind"])),
                _text(row["Concept"]),
                _text(row["Provenance"]),
                _fields(row["Fields"]),
            )

        def ref(value: Any) -> str:
            key = _text(value)
            if key not in nodes:
                raise ValueError("dangling entity reference")
            return key

        edges = []
        for row in _list(payload["Edges"]):
            _check(row, "From To Kind Fields")
            edges.append(
                Edge(
                    Relation(_int(row["Kind"])),
                    ref(row["From"]),
                    ref(row["To"]),
                    _fields(row["Fields"]),
                )
            )
        candidates = set()
        for row in _list(payload["Candidates"]):
            _check(row, "Subject Family Target Route Fields")
            route = tuple(ref(key) for key in _list(row["Route"]))
            if any(nodes[key].kind != EntityKind.TILE for key in route):
                raise ValueError("candidate route must reference tiles")
            candidate = Candidate(
                ref(row["Subject"]),
                _text(row["Family"]),
                ref(row["Target"]),
                route,
                _fields(row["Fields"]),
            )
            if candidate in candidates:
                raise ValueError("duplicate candidate")
            candidates.add(candidate)
        return cls(
            _int(payload["Turn"]),
            start,
            scheduled,
            year,
            base,
            previous,
            MappingProxyType(dict(sorted(nodes.items()))),
            tuple(sorted(edges)),
            tuple(sorted(candidates)),
        )

    def tokens(self) -> Tokens:
        index = {key: i for i, key in enumerate(self.entities)}
        return Tokens(
            tuple(self.entities.values()),
            tuple((e.kind, index[e.source], index[e.target], e.fields) for e in self.edges),
            tuple(
                (
                    c.family,
                    index[c.subject],
                    index[c.target],
                    tuple(index[k] for k in c.route),
                    c.fields,
                )
                for c in self.candidates
            ),
            tuple(index),
        )

    def graph(self) -> Graph:
        nodes: dict[EntityKind, dict[str, Entity]] = defaultdict(dict)
        edges: dict[tuple[EntityKind, Relation, EntityKind], list[Edge]] = defaultdict(list)
        for key, node in self.entities.items():
            nodes[node.kind][key] = node
        for e in self.edges:
            edges[self.entities[e.source].kind, e.kind, self.entities[e.target].kind].append(e)
        return Graph(
            MappingProxyType({k: MappingProxyType(group) for k, group in nodes.items()}),
            MappingProxyType({k: tuple(group) for k, group in edges.items()}),
            self.candidates,
        )


class Band(NamedTuple):
    low: float
    high: float

    @classmethod
    def decode(cls, row: Any) -> Band:
        _check(row, "Low High")
        band = cls(_number(row["Low"]), _number(row["High"]))
        if band.low < 0 or band.high < band.low:
            raise ValueError("invalid outlook band")
        return band


class Outlook(NamedTuple):
    """Public estimate conditional on a proposal. Bands are not committed grants."""

    unit: str
    opening: float
    produced: Band
    demand: Band
    shortfall: Band
    closing: Band
    hints: tuple[str, ...]

    @classmethod
    def decode(cls, rows: Any) -> Mapping[str, Outlook]:
        result = {}
        for row in _list(rows):
            _check(row, "Item Unit Opening Produced Demand Shortfall Closing Hints")
            key = _text(row["Item"])
            if key in result:
                raise ValueError("duplicate outlook item")
            result[key] = cls(
                _text(row["Unit"]),
                _number(row["Opening"]),
                Band.decode(row["Produced"]),
                Band.decode(row["Demand"]),
                Band.decode(row["Shortfall"]),
                Band.decode(row["Closing"]),
                tuple(_text(hint) for hint in _list(row["Hints"])),
            )
        return MappingProxyType(result)
