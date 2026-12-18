"""Matched marginal labor forecasts and transfer across domestic animal species."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from . import herd_data as h
from . import opportunity_data as d
from . import opportunity_probe as p
from . import transfer_data as t
from . import transfer_probe as tr

VARIANTS = ("plain", "exposure", "traits")


def interactions(b, attributes, columns):
    """Unpriced quantities and control products. No outcome or trial index."""
    general = t.interactions(torch.cat([b.state, b.common], 1), b.x, b.owner, columns)

    def action(k):
        return b.x[:, d.ACTION_NAMES.index(k)]

    def value(k):
        return b.state[b.owner, columns.index(k)].expm1()

    units = value("herd/count") / 100
    cattle = value("animal/cattle") / 100
    milk = value("technology/Dairying/mastered")
    days = b.common[b.owner, len(d.GOODS) + 1]
    herders = action("assign/Herder:1")
    farmers = action("assign/Farmer:1")
    care = torch.minimum(herders * 2, units)
    away = action("away")
    power = action("traction")
    grazing = action("pasture_biomass")
    terrain = torch.stack(
        [
            value(k)
            for k in (
                "fields/productivity",
                "fields/biomass",
                "pasture/biomass",
                "stock/HerdingTools",
                "stock/FarmTools",
            )
        ],
        1,
    )
    levels = torch.stack([days, units, cattle, milk, milk * units], 1)
    total = attributes[b.owner].expm1()
    quantities = total / b.x.new_tensor([100, 100, 100, 100, 10000, 10])
    # Interact the SAME action factors with each input in both numerical treatments.
    factors = (
        torch.stack(
            [
                herders,
                care,
                herders.square(),
                farmers,
                herders * milk,
                care * milk,
                action("breed"),
                action("buy"),
                action("sell"),
                action("cull"),
                away,
                away * herders,
                away * grazing,
                power,
                power * farmers,
                power * herders,
            ],
            1,
        )
        * days[:, None]
    )

    def outer(z):
        return (z[:, :, None] * factors[:, None, :]).flatten(1)

    return torch.cat([general, outer(terrain), outer(levels)], 1), outer(quantities)


def milk_difference(x):
    z = x.reshape(-1, 2, h.N, len(h.FIELDS))
    return z[:, 1] - z[:, 0]


def query(batch, spec):
    b, y, traits = batch
    named, rules = interactions(b, traits, spec["columns"])
    return b, y, (named, rules)


def setup(cases):
    # Freeze observed state vocabulary on fit. New species have no learned
    # weight for a per-species count. Their total count is still visible.
    columns = tuple(
        sorted(
            {
                k
                for q in cases
                for k, v in q.row.public.items()
                if not k.startswith("rule/") and (not k.startswith("animal/") or v > 0)
            }
        )
    )
    spec = dict(
        registry=d.Registry.fit(q.row.view for q in cases).names,
        columns=columns,
        fields=h.FIELDS,
        action=tuple(d.ACTION_NAMES),
        labels=tuple(d.LABELS),
        rules=cases[0].rules,
        aided=False,
    )
    batches = [query(batch, spec) for batch in h.batches(cases, spec)]
    state = torch.cat([b.state for b, _, _ in batches])
    y = torch.cat([q for _, q, _ in batches])
    costs = torch.cat([p.center(q, b.owner, b.graph.size) for b, q, _ in batches])
    factors = torch.cat([torch.cat(x, 1) for _, _, x in batches])
    scale = costs.square().mean(0).sqrt().clamp_min(0.01)
    spec.update(
        common=batches[0][0].common.size(-1),
        state_mean=state.mean(0),
        state_scale=state.std(0).clamp_min(0.15),
        means=y.mean(0),
        scale=y.std(0).clamp_min(0.01),
        costs=scale,
        exposure_mean=factors.mean(0),
        exposure_sd=factors.std(0).clamp_min(0.01),
        changes=milk_difference(costs)
        .square()
        .mean((0, 1))
        .sqrt()
        .maximum(0.1 * scale)
        .clamp_min(0.1),
    )
    gen = torch.Generator().manual_seed(73)
    order = [torch.randperm(len(batches), generator=gen).tolist() for _ in range(p.EPOCHS)]
    return batches, spec, order


class Forecast(p.PlanEncoder):
    def __init__(self, arm, variant, spec):
        if variant not in VARIANTS or spec["fields"] != h.FIELDS:
            raise ValueError("invalid herd study")
        super().__init__(arm, spec)
        self.variant = variant
        self.shared = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, len(h.FIELDS)))
        self.cost = nn.ModuleList(
            nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, n)) for n in h.GROUPS
        )
        for name in ("exposure_mean", "exposure_sd", "changes"):
            self.register_buffer(name, spec[name])
        self.measured = nn.Sequential(
            nn.Linear(len(self.exposure_mean), 64), nn.GELU(), nn.Linear(64, len(h.FIELDS))
        )

    def forward(self, b, x):
        state, plan = self.encode(b)
        z = torch.cat([state[b.owner], plan], 1)
        q = torch.cat([head(z) for head in self.cost], 1)
        if self.variant != "plain":
            named, traits = x
            numerical = (named - self.exposure_mean[: named.size(1)]) / self.exposure_sd[
                : named.size(1)
            ]
            if self.variant == "traits":
                info = (traits - self.exposure_mean[named.size(1) :]) / self.exposure_sd[
                    named.size(1) :
                ]
            else:
                info = torch.zeros_like(traits)
            q = q + self.measured(torch.cat([numerical, info], 1).clamp(-10, 10))
        return self.shared(z), q

    def predict(self, b, x):
        a, c = self(b, x)
        return a * self.scale + self.means, c * self.costs

    def objective(self, b, y, x):
        a, c = self(b, x)

        def centered(z):
            return p.center(z, b.owner, b.graph.size)

        error = a - (y - self.means) / self.scale
        marginal = centered(c - y / self.costs)
        effect = milk_difference(marginal * self.costs) / self.changes
        return (
            error.square().mean() + centered(error).square().mean(),
            marginal.square().mean(),
            effect.square().mean(),
        )


def load(path, arm, variant, seed):
    tag = tr.name(False, arm, variant, seed)
    payload = torch.load(path / f"{tag}.pt", weights_only=True)
    if payload["tag"] != tag or payload["spec"]["aided"]:
        raise ValueError("unexpected model")
    model = Forecast(arm, variant, payload["spec"])
    model.load_state_dict(payload["weights"])
    return model.eval(), payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=p.SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases = h.read(args.path, p.SEEDS)
    print("loaded", len(cases), flush=True)
    tr.fit(args.path, args.seed, setup(cases), variants=VARIANTS, network=Forecast)
