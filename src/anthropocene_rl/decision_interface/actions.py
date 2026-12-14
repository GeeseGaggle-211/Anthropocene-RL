"""Distribution-independent helpers for the public decision adapter."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .observation import Candidate, Observation, _int, _number, _text


def apportion(
    population: int,
    shares: Mapping[int, float],
    *,
    minimum: Mapping[int, int] | None = None,
    maximum: Mapping[int, int] | None = None,
    free: int | None = None,
) -> dict[int, int]:
    """Round a binary64 simplex exactly, with stable semantic role codes as tie-breaks.

    Reserve minima first. Saturated roles leave the pool before the next proportional
    allocation. Only a designated free role may absorb seats with no remaining weight.
    """
    _int(population)
    weights = {_int(k): Fraction(_number(v)) for k, v in shares.items()}
    if any(v < 0 for v in weights.values()) or abs(
        sum(weights.values(), Fraction()) - Fraction(1)
    ) > Fraction(1, 10**9):
        raise ValueError("expected simplex including any residual free share")
    lower, upper = minimum or {}, maximum or {}
    for bounds in (lower, upper):
        for key, count in bounds.items():
            if _int(key) not in weights:
                raise ValueError("unknown role")
            _int(count)
    if free is not None and _int(free) not in weights:
        raise ValueError("unknown free role")

    counts = {k: lower.get(k, 0) for k in sorted(weights)}
    room = {k: upper.get(k, population) - counts[k] for k in counts}
    remaining = population - sum(counts.values())
    if remaining < 0 or min(room.values()) < 0:
        raise ValueError("infeasible bounds")

    active = {k for k in counts if room[k] and weights[k]}
    while remaining and active:
        total = sum(weights[k] for k in active)
        quota = {k: remaining * weights[k] / total for k in active}
        saturated = {k for k in active if quota[k] >= room[k]}
        if saturated:
            for k in saturated:
                remaining -= room[k]
                counts[k] += room[k]
            active -= saturated
            continue
        for k in active:
            seats = math.floor(quota[k])
            remaining -= seats
            counts[k] += seats
        for k in sorted(active, key=lambda k: (-(quota[k] % 1), k))[:remaining]:
            counts[k] += 1
        return counts
    if remaining:
        if free is None or counts[free] + remaining > upper.get(free, population):
            raise ValueError("no capacity for residual population")
        counts[free] += remaining
    return counts


@dataclass(frozen=True, slots=True)
class Draw:
    """One stochastic event. Retain the preimage, support and behavior density."""

    slot: str
    support: tuple[str, ...]
    sample: tuple[float, ...]
    log_prob: float

    def __post_init__(self) -> None:
        _text(self.slot)
        _number(self.log_prob)
        object.__setattr__(self, "sample", tuple(self.sample))
        object.__setattr__(self, "support", tuple(self.support))
        if not self.support or len(set(self.support)) != len(self.support) or not self.sample:
            raise ValueError("invalid support or sample")
        for key in self.support:
            _text(key)
        for value in self.sample:
            _number(value)


@dataclass(frozen=True, slots=True)
class Attempt:
    """A public proposal with only its newly sampled decisions, in sampling order."""

    request: bytes
    draws: tuple[Draw, ...]
    rejection: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request, bytes) or not self.request:
            raise ValueError("retain the exact encoded request")
        object.__setattr__(self, "draws", tuple(self.draws))
        if self.rejection is not None:
            _text(self.rejection)
        if len({draw.slot for draw in self.draws}) != len(self.draws):
            raise ValueError("duplicate sampling event")


def path_log_ratio(attempts: Sequence[Attempt], rescored: Sequence[Mapping[str, float]]) -> float:
    """Joint path log ratio. A deterministic fallback adds no draw."""
    if not attempts or len(attempts) != len(rescored):
        raise ValueError("missing proposal or score")
    differences: list[float] = []
    for i, (attempt, scores) in enumerate(zip(attempts, rescored, strict=True)):
        if i and attempts[i - 1].rejection is None:
            raise ValueError("retry without public rejection")
        if scores.keys() != {draw.slot for draw in attempt.draws}:
            raise ValueError("rescore exactly the draws of this attempt")
        differences.extend(_number(scores[d.slot]) - d.log_prob for d in attempt.draws)
    if attempts[-1].rejection is not None:
        raise ValueError("no accepted proposal or fallback")
    if not differences:
        raise ValueError("no sampled policy path")
    return math.fsum(differences)


def _address(key: str, kind: str) -> int:
    prefix, _, value = key.partition(":")
    if prefix != kind or not value.isascii() or not value.isdecimal():
        raise ValueError("invalid routing key")
    return int(value)


def production_plan(
    observation: Observation,
    subject: str,
    workforce: Mapping[str, int],
    work: Sequence[tuple[Candidate, float]],
    *,
    idle: int = 0,
) -> dict[str, Any]:
    """Bind a workforce and ranked production list. Grounds and extraction default to rest."""
    support = {c for c in observation.candidates if c.subject == subject}
    if not any(c.family == "Economy" for c in support):
        raise ValueError("economy unavailable")
    roles = {observation.entities[c.target].concept for c in support if c.family == "assign"}
    if not roles.issuperset(workforce):
        raise ValueError("ineligible profession")
    population, present = observation.entities[subject].feature("population", "people")
    if not present or sum(_int(v) for v in workforce.values()) > population:
        raise ValueError("invalid workforce")
    reserved = sum(n for role, n in workforce.items() if role != "Gatherer")
    if reserved + _int(idle) > population:
        raise ValueError("infeasible idle reservation")
    jobs = []
    goods = set()
    for candidate, quantity in work:
        if candidate not in support or _number(quantity) <= 0:
            raise ValueError("unsupported work")
        job: dict[str, Any] = {"Quantity": quantity}
        if candidate.family == "craft":
            good = observation.entities[candidate.target].concept
        elif candidate.family in ("CanalConstruction", "WeirConstruction"):
            good = candidate.family
            job["Target"] = _address(candidate.target, "tile")
            if good == "CanalConstruction":
                route = [_address(key, "tile") for key in candidate.route]
                if len(route) < 2 or route[-1] != job["Target"]:
                    raise ValueError("missing intake or invalid project route")
                job.update(Source=route[0], Route=route[1:])
        else:
            raise ValueError("expected craft or construction")
        if good in goods:
            raise ValueError("duplicate production request")
        goods.add(good)
        jobs.append(dict(job, Good=good))
    return {
        "Camp": _address(subject, "settlement"),
        "Idle": idle,
        "Intent": {
            "Assignments": [
                {"Role": role, "Population": n} for role, n in sorted(workforce.items()) if n
            ],
            "Labor": {},
        },
        "Work": jobs,
        "Grounds": [],
        "Extraction": [],
    }
