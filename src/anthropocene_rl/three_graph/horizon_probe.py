"""Predict one action's returns at four dates, conditional on a prescribed continuation."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from . import harvest_probe as h
from . import herd_probe as animals
from . import horizon_data as l
from . import opportunity_report as r

VARIANTS = ("blind", "strategy", "linked")
AUX = len(l.herd.RULES)


def rows(cases):
    result = []
    for example in l.examples(cases):
        # Keep the fixed species-rule lookup out of the main encoder.
        # These six auxiliary fields are stripped from the context before
        # any forward pass, and are only used for the linked treatment.
        attrs = [example.public["rule/" + k] for k in l.herd.RULES]
        public = {
            k: v
            for k, v in example.public.items()
            if not k.startswith("rule/")
            and (not k.startswith("animal/") or k.split("/")[1] in l.herd.SINGLE[:3])
        }
        result.append(replace(example, public=public, common=[*example.common, *attrs]))
    return result


def terms(batch, spec):
    b = replace(batch, common=batch.common[:, :-AUX])
    condition = b.common[b.owner, -1:]
    named, traits = animals.interactions(b, batch.common[:, -AUX:], spec["columns"])

    def x(k):
        return b.x[:, h.d.ACTION_NAMES.index(k)]

    def s(k):
        return b.state[b.owner, spec["columns"].index(k)].expm1()

    e = x("craft/WeirConstruction:1")
    crew = x("assign/Builder:1")
    t = x("traction")
    u = x("buy")
    y = x("cull")
    keep = (s("herd/count") / 100 - 0.8 * y).relu() * (y > 0)
    m = torch.stack(
        [
            e,
            crew,
            crew * e,
            e * s("stock/Wood") / 100,
            e * x("Fisher"),
            e * s("technology/Netmaking/mastered"),
            e * s("stock/FishingTools") / 10,
            t,
            u,
            u * s("stock/PlantFood") / 1000,
            u * s("technology/Dairying/mastered"),
            x("sell"),
            y,
            keep,
            x("bid"),
            x("reserve"),
            x("breed"),
            x("away"),
        ],
        1,
    )
    interactions = torch.cat([named, traits, m], 1)
    return b, torch.cat([interactions, interactions * condition], 1)


def setup(cases):
    batches, spec, order = h.setup(rows(cases), fields=l.FIELDS)
    spec["common"] -= AUX
    ready = []
    for batch, y, _ in batches:
        b, x = terms(batch, spec)
        ready.append((b, y, x))
    values = torch.cat([v for _, _, v in ready])
    if not torch.isfinite(values).all() or values.size(1) % 2:
        raise ValueError("invalid economic factors")
    spec["exposure_mean"] = values.mean(0)
    spec["exposure_sd"] = values.std(0).clamp_min(0.01)
    return ready, spec, order


def queries(cases, spec):
    return [terms(b, spec) for b in r.blocks(rows(cases), spec)]


def withheld(b):
    common = b.common.clone()
    common[:, -1] = 0
    return replace(b, common=common)


class Forecast(h.p.PlanEncoder):
    def __init__(self, arm, variant, spec):
        super().__init__(arm, spec)
        if variant not in VARIANTS or spec["fields"] != l.FIELDS:
            raise ValueError("different continuation schema")
        self.variant = variant
        self.shared = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, len(l.FIELDS)))
        self.cost = nn.ModuleList(
            nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, width))
            for _ in l.TIMES
            for width in l.GROUPS
        )
        for k in ("exposure_mean", "exposure_sd"):
            self.register_buffer(k, spec[k])
        self.measured = nn.Sequential(
            nn.Linear(len(self.exposure_mean), 64), nn.GELU(), nn.Linear(64, len(l.FIELDS))
        )

    def forward(self, b, x):
        state, plan = self.encode(withheld(b) if self.variant == "blind" else b)
        z = torch.cat([state[b.owner], plan], 1)
        marginal = torch.cat([head(z) for head in self.cost], 1)
        if self.variant == "linked":
            info = ((x - self.exposure_mean) / self.exposure_sd).clamp(-10, 10)
            marginal = marginal + self.measured(info)
        return self.shared(z), marginal

    def objective(self, b, y, x):
        a, m = self(b, x)

        def center(q):
            return h.p.center(q, b.owner, b.graph.size)

        err = a - (y - self.means) / self.scale
        move = center(m - y / self.costs)
        return err.square().mean(), center(err).square().mean(), move.square().mean()

    def predict(self, b, x):
        a, m = self(b, x)
        return a * self.scale + self.means, m * self.costs


def load(path, arm, variant, seed):
    tag = h.tr.name(False, arm, variant, seed)
    saved = torch.load(path / f"{tag}.pt", weights_only=True)
    if saved["tag"] != tag or saved["spec"]["aided"]:
        raise ValueError("wrong horizon file")
    model = Forecast(arm, variant, saved["spec"])
    model.load_state_dict(saved["weights"])
    return model.eval(), saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=h.p.SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = setup(l.read(args.path, h.p.SEEDS))
    print("batches", len(fit[0]), flush=True)
    h.tr.fit(args.path, args.seed, fit, variants=VARIANTS, network=Forecast)
