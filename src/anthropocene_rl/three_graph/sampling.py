"""Exact likelihood in latent space, with deterministic keyed sampling and replay."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence

import torch
from torch import Tensor

from anthropocene_rl.decision_interface import Draw


class Path:
    """One owner's proposal from a frozen context. Each slot is used at most once."""

    def __init__(self, key: bytes, replay: Sequence[Draw] | None = None):
        self.key = key
        self.replay = replay
        self.draws: list[Draw] = []
        self.terms: list[Tensor] = []
        self.entropies: list[Tensor] = []
        self.slots: set[str] = set()

    def _sample(self, slot: str, support: tuple[str, ...]):
        if slot in self.slots or not support or len(set(support)) != len(support):
            raise ValueError("duplicate slot or invalid support")
        self.slots.add(slot)
        if self.replay is None:
            return random.Random(
                hashlib.blake2b(slot.encode(), key=self.key, digest_size=16).digest()
            )
        i = len(self.draws)
        if i >= len(self.replay):
            raise ValueError("missing draw")
        draw = self.replay[i]
        if (draw.slot, draw.support, len(draw.sample)) != (slot, support, 1):
            raise ValueError("changed conditional support")
        return draw.sample[0]

    def _record(self, slot, support, value, lp, entropy):
        self.draws.append(Draw(slot, support, (value,), float(lp.detach())))
        self.terms.append(lp)
        self.entropies.append(entropy)

    def choose(self, slot: str, support: tuple[str, ...], logits: Tensor) -> int:
        if logits.shape != (len(support),) or not support:
            raise ValueError("invalid categorical shape")
        if len(support) == 1:
            return 0
        sample = self._sample(slot, support)
        logp = logits.double().log_softmax(0)
        if isinstance(sample, random.Random):
            idx = sample.choices(range(len(support)), weights=logp.detach().exp().tolist())[0]
        elif int(sample) == sample and 0 <= sample < len(support):
            idx = int(sample)
        else:
            raise ValueError("invalid categorical index")
        self._record(slot, support, float(idx), logp[idx], -(logp.exp() * logp).sum())
        return idx

    def normal(self, slot: str, row: Tensor, support: tuple[str, ...]) -> float:
        sample = self._sample(slot, support)
        dist = torch.distributions.Normal(row[1].double(), row[2].double().clamp(-5, 2).exp())
        value = (
            sample.gauss(float(dist.mean.detach()), float(dist.stddev.detach()))
            if isinstance(sample, random.Random)
            else sample
        )
        self._record(
            slot,
            support,
            value,
            dist.log_prob(row.new_tensor(value, dtype=torch.float64)),
            dist.entropy(),
        )
        return value

    def fraction(self, slot: str, row: Tensor) -> float:
        x = self.normal(slot, row, ("logit",))
        return math.exp(-max(0.0, -x)) / (1 + math.exp(-abs(x)))

    def gate(self, slot: str, row: Tensor) -> bool:
        return bool(self.choose(slot, ("off", "on"), torch.stack([row[0] * 0, row[0]])))

    def finish(self, reference: Tensor) -> tuple[Tensor, Tensor]:
        if self.replay is not None and len(self.draws) != len(self.replay):
            raise ValueError("extra replay draws")
        zero = reference.sum() * 0.0
        return sum(self.terms, zero), sum(self.entropies, zero)
