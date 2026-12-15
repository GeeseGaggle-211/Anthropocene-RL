"""Match auxiliary loss count and rotate source targets at identical initialization."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from . import harvest_probe as h

VARIANTS = ("repeated", "rotated")
N = len(h.BASE)


def cosine(n=N):
    """Fixed orthonormal DCT-II. This draws no random initializer."""
    i = torch.arange(n, dtype=torch.float64)
    q = (torch.pi * i[:, None] * (i + 0.5) / n).cos() * (2 / n) ** 0.5
    q[0] = 1 / n**0.5
    return q.float()


class Forecast(h.Forecast):
    def __init__(self, arm, variant, spec):
        super().__init__(arm, "sources", spec)
        if variant not in VARIANTS or len(h.SOURCES) != N:
            raise ValueError("unexpected auxiliary comparison")
        self.variant = variant
        self.register_buffer("rotation", cosine(), persistent=False)

    def transform(self, standardized):
        base = standardized[:, :N]
        aux = base if self.variant == "repeated" else standardized[:, N:] @ self.rotation.T
        return torch.cat([base, aux], 1)

    def predict(self, b):
        """Only primary outputs have the same physical meaning in both controls."""
        a, c = super().predict(b)
        return a[:, :N], c[:, :N]

    def objective(self, b, y, x):
        a, c = self(b)
        w = h.p.loss_weight(b.owner, b.graph.size)

        def center(z):
            return h.p.center(z, b.owner, b.graph.size)

        def loss(z):
            return (z.square().mean(1) * w).sum()

        error = a - self.transform((y - self.means) / self.scale)
        delta = center(c - self.transform(y / self.costs))
        return (
            loss(error[:, :N]) + loss(center(error[:, :N])),
            loss(delta[:, :N]),
            loss(error[:, N:]) + loss(center(error[:, N:])) + loss(delta[:, N:]),
        )


def load(path, arm, variant, seed):
    tag = h.tr.name(False, arm, variant, seed)
    info = torch.load(path / f"{tag}.pt", weights_only=True)
    if info["tag"] != tag or info["spec"]["aided"]:
        raise ValueError("different food treatment")
    model = Forecast(arm, variant, info["spec"])
    model.load_state_dict(info["weights"])
    return model.eval(), info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=h.p.SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = h.training(args.path)
    print("batches", len(fit[0]), flush=True)
    h.tr.fit(args.path, args.seed, fit, variants=VARIANTS, network=Forecast)
