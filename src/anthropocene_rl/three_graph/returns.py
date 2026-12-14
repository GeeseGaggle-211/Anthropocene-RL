"""Physical-time valuation and likelihoods. No optimizer or training permission here."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from anthropocene_rl.autonomous_v7.labor_personality import (
    LaborPersonalityConditioning,
    WorldPersonalities,
)


@dataclass(frozen=True)
class Lineage:
    """One founder evaluation, never summed across overlapping ancestry queries."""

    founder: int
    personalities: Mapping[int, tuple[float, float]]

    @classmethod
    def start(cls, opening: dict, owner: int, preference: tuple[float, float]) -> Lineage:
        societies = {c["Society"] for c in opening["Settlements"] if c["Player"] == owner}
        if len(societies) != 1:
            raise ValueError("expected one founding society")
        founder = societies.pop()
        return cls(founder, {founder: preference})

    def close(
        self, history: dict, opening: dict, days_per_year: float, assignment: WorldPersonalities
    ) -> tuple[Lineage, tuple[float, float]]:
        if history["Turn"] != opening["Turn"] or history["StartDays"] != opening["Days"]:
            raise ValueError("wrong decision root")
        society = {c["Camp"]: c["Society"] for c in opening["Settlements"]}
        labels = [
            (r["Camp"], r["PersonYears"], r["QoL"])
            for r in history["Demographics"]
            if society[r["Camp"]] in self.personalities
        ]
        result = components(labels, history["Duration"] / days_per_year)
        updated = dict(self.personalities)
        for event in history["Fissions"]:
            parent = event["ParentSociety"]
            child = event["DaughterSociety"]
            if parent in updated:
                if child in updated:
                    raise ValueError("duplicate founding")
                updated[child] = assignment.daughter(child, updated[parent])
        return Lineage(self.founder, updated), result


def inherit(seed: int, iteration: int = 0, key: int = 0) -> WorldPersonalities:
    return WorldPersonalities(LaborPersonalityConditioning("dirichlet:1", key), iteration, seed)


def components(rows: Iterable[tuple[int, float, float]], years: float) -> tuple[float, float]:
    """Native person-years are already integrated. QoL uses the interval report as proxy."""
    seen = set()
    population = weighted = 0.0
    if not math.isfinite(years) or years <= 0:
        raise ValueError("invalid interval")
    for camp, exposure, qol in rows:
        if camp in seen or not math.isfinite(exposure) or exposure < 0 or not 0 <= qol <= 1:
            raise ValueError("invalid or duplicate camp exposure")
        seen.add(camp)
        population += exposure
        weighted += qol * exposure
    return (years * weighted / population if population else 0.0, population)


def gae(reward: Tensor, values: Tensor, years: Tensor, terminal: Tensor) -> Tensor:
    """Time-major rollout. values includes a successor bootstrap at a nonterminal cut."""
    if (
        values.shape != (len(reward) + 1, *reward.shape[1:])
        or years.shape != reward.shape
        or (
            terminal.dtype != torch.bool
            or terminal.shape != reward.shape
            or (years <= 0).any()
            or not torch.isfinite(years).all()
        )
    ):
        raise ValueError("bad physical trace")
    discount = torch.exp(-years / 400) * (~terminal)
    trace = 0.95 ** (years / 20)
    delta = reward + discount * values[1:] - values[:-1]
    advantage = torch.zeros_like(delta)
    tail = torch.zeros_like(delta[0])
    for t in reversed(range(len(delta))):
        tail = delta[t] + discount[t] * trace[t] * tail
        advantage[t] = tail
    return advantage.detach()


def clipped_loss(
    current: Tensor, behavior: Tensor, advantages: Tensor, clip: float = 0.2
) -> Tensor:
    """Inputs are joint active-path log densities, one entry per actual decision."""
    if current.shape != behavior.shape or current.shape != advantages.shape or not 0 < clip < 1:
        raise ValueError("incompatible likelihoods")
    ratio = (current.double() - behavior.detach().double()).exp()
    adv = advantages.detach()
    return -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
