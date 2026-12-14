"""Bounded, one-optimizer-seed CPU diagnostic. Never a release gate or policy update."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from anthropocene_rl.decision_interface import DecisionClient, EntityKind

from .bank import Root, collect, produced
from .graph import Registry, pack
from .model import Elder


def mask(root: Root):
    entities = dict(root.observation.entities)
    labels = {}
    for k, n in entities.items():
        if n.kind == EntityKind.TILE and n.provenance == "visible":
            labels[k] = next(f.value for f in n.fields if f.name == "food")
            entities[k] = n._replace(fields=tuple(f for f in n.fields if f.name != "food"))
    if not labels:
        raise ValueError("no visible food measurements")
    return replace(root.observation, entities=entities), labels


def inputs(rows, registry):
    hidden, targets = zip(*(mask(r) for r in rows), strict=True)
    g = pack(hidden, registry)
    indices = torch.tensor([g.addresses[i][key] for i, y in enumerate(targets) for key in y])
    labels = torch.tensor([v for y in targets for v in y.values()])
    public = pack([r.observation for r in rows], registry)
    homes = torch.tensor([public.addresses[i][r.home] for i, r in enumerate(rows)])
    active = torch.tensor([[1 - n / r.population for n in r.idle] for r in rows])
    food = torch.tensor([[amount / r.population for amount in r.production] for r in rows])
    return g, indices, labels, public, homes, active, food


class Diagnostic(nn.Module):
    def __init__(self, registry):
        super().__init__()
        self.actor = Elder(registry, d=32, hidden=64)
        self.reconstruct = nn.Linear(32, 1)
        self.outcome = nn.Sequential(nn.Linear(33, 32), nn.GELU(), nn.Linear(32, 1))
        self.blind = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))

    def forecasts(self, g, homes, active):
        x = self.actor.observe(g).nodes[homes]
        # One graph encoding per root. Only the requested active share varies.
        expanded = x[:, None, :].expand(-1, active.size(1), -1)
        pred = self.outcome(torch.cat((expanded, active[:, :, None]), 2)).squeeze(-1)
        return pred, self.blind(x).expand_as(active)


def run(train: list[Root], validation: list[Root], output: Path | None = None):
    if not train or not validation or {r.world for r in train} & {r.world for r in validation}:
        raise ValueError("require disjoint nonempty world splits")
    registry = Registry.fit(r.observation for r in train)
    # Fixed CPU dimensions, shuffle schedule and update counts before validation.
    torch.set_num_threads(2)
    torch.manual_seed(11)
    model = Diagnostic(registry)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    groups = [inputs(train[i : i + 4], registry) for i in range(0, len(train), 4)]
    labels = torch.cat([group[2] for group in groups])
    food = torch.cat([group[-1] for group in groups])
    active = torch.cat([group[-2] for group in groups])
    band_scale = labels.std().clamp_min(1)
    scale = food.max().clamp_min(1)
    rate = (food * active).sum() / active.square().sum()

    def update(loss: Tensor):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    for _ in range(3):
        for i in torch.randperm(len(groups)).tolist():
            graph, idx, y, *_ = groups[i]
            yhat = model.reconstruct(model.actor.observe(graph).nodes[idx]).flatten()
            update(F.smooth_l1_loss(yhat, (y - labels.mean()) / band_scale))
    for _ in range(6):
        for i in torch.randperm(len(groups)).tolist():
            _, _, _, graph, homes, share, y = groups[i]
            pred, blind = model.forecasts(graph, homes, share)
            target = y / scale
            error = pred - target
            paired = error[:, 1:] - error[:, :1]
            update(
                F.smooth_l1_loss(pred, target)
                + F.smooth_l1_loss(blind, target)
                + F.smooth_l1_loss(paired, torch.zeros_like(paired))
            )

    model.eval()
    if output is not None:
        with output.open("xb") as handle:
            torch.save(
                {
                    "public": model.actor.export(),
                    "forecast": model.outcome.state_dict(),
                    "scale": float(scale),
                    "stage": "diagnostic-no-policy",
                },
                handle,
            )
    with torch.no_grad():
        graph, idx, y, public, homes, share, target = inputs(validation, registry)
        band = (
            model.reconstruct(model.actor.observe(graph).nodes[idx]).flatten() * band_scale
            + labels.mean()
        )
        pred, blind = model.forecasts(public, homes, share)
        pred, blind = pred * scale, blind * scale
        known = []
        history = []
        for i, r in enumerate(validation):
            if any(
                e.source == r.home and r.observation.entities[e.target].concept == "demography"
                for e in r.observation.edges
            ):
                history.append(produced(r.observation, r.home) / r.population)
                known.append(i)
        persistence = torch.tensor(history)[:, None]

        def mae(x, y):
            return float((x - y).abs().mean())

        def delta(x):
            return x[:, 0] - x[:, -1]

        return {
            "training_worlds": sorted({r.world for r in train}),
            "validation_worlds": sorted({r.world for r in validation}),
            "optimizer_seed": 11,
            "train_roots": len(train),
            "validation_roots": len(validation),
            "updates": {"masked": 3 * len(groups), "paired": 6 * len(groups)},
            "visible_tiles": len(y),
            "tile_food_band_mae": {
                "model": mae(band, y),
                "training_median": mae(labels.median(), y),
            },
            "food_per_opening_resident_mae": {
                "model": mae(pred, target),
                "blind_shared_encoder": mae(blind, target),
                "persistence_available_roots": len(known),
                "persistence_when_available": mae(persistence, target[known]) if known else None,
                "model_same_roots": mae(pred[known], target[known]) if known else None,
                "fitted_worker_rate": mae(share * rate, target),
            },
            "full_vs_idle_effect_mae": {
                "model": mae(delta(pred), delta(target)),
                "blind": mae(delta(blind), delta(target)),
                "fitted_worker_rate": mae(delta(share * rate), delta(target)),
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with DecisionClient(["dotnet", str(args.host)]) as client:
        train = [r for seed in (11, 17) for r in collect(client, seed)]
        check = list(collect(client, 23))
    print(json.dumps(run(train, check, args.output), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
