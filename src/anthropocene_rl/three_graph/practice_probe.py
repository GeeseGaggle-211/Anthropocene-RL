"""Useful work, public mastery distance and a shared technology-level readout."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from . import harvest_probe
from . import opportunity_data as d
from . import opportunity_probe as p
from . import practice_data as data
from . import transfer_probe as trainer

VARIANTS = ("plain", "distance", "linked")
# Specialist, opening technology, relevant craft orders, complementary job.
# Expose relationships, never quantities accepted by the simulation.
SOURCES = {
    "Toolmaking": ("Toolmaker", None, ("HandTools", "Tools"), None),
    "Pottery": ("Potter", None, ("Pots",), None),
    "Weaving": ("Weaver", None, ("Cloth", "FishingTools", "AnimalFabric"), None),
    "Carpentry": ("Carpenter", None, ("FarmTools", "HerdingTools"), None),
    "Construction": (
        "Builder",
        None,
        (
            "HousingMaterial",
            "Housing",
            "LightHousing",
            "CivicMaintenance",
            "CivicConstruction",
            "SanitationMaintenance",
            "SanitationConstruction",
        ),
        None,
    ),
    "Plough": ("Carpenter", "Carpentry", ("FarmTools",), "Farmer"),
    "Irrigation": (
        "Builder",
        "Construction",
        (
            "HousingMaterial",
            "Housing",
            "LightHousing",
            "CivicMaintenance",
            "CivicConstruction",
            "SanitationMaintenance",
            "SanitationConstruction",
        ),
        "Farmer",
    ),
    "KilnFiring": ("Potter", "Pottery", ("Pots",), None),
    "Dairying": ("Herder", "AnimalHusbandry", (), None),
    "Netmaking": ("Weaver", "Weaving", ("Cloth", "FishingTools", "AnimalFabric"), "Fisher"),
    "FishWeirs": ("Fisher", "Watercraft", (), None),
}


def links(b, columns):
    def known(k):
        return (b.state[b.owner, columns.index(f"technology/{k}/mastered")] > 0).float()

    def control(k):
        return b.x[:, d.ACTION_NAMES.index(k)]

    def workers(k):
        return control("assign/" + k + ":1")

    duration = b.common[b.owner, len(d.GOODS) + 1]
    one = torch.ones_like(duration)
    general = workers("Craftsperson")
    inputs = []
    for skill in data.SKILLS:
        role, parent, goods, other = SOURCES[skill]
        opening = known(skill)
        stored = (
            b.state[b.owner, columns.index(f"technology/{skill}/craftPractice")].double().expm1()
        )
        remaining = (400 - stored).clamp_min(0).float() * (1 - opening)
        distance = torch.stack([opening, duration, remaining.log1p(), 1 / (1 + remaining)], 1)
        specialist = workers(role)
        eligible = known(parent) if parent else one
        crew = specialist + (general if not parent else 0)
        staffed = workers(other) if other else one
        ordered = (
            sum((control(f"craft/{k}:0") for k in goods), torch.zeros_like(one)) if goods else one
        )
        quantity = (
            sum((control(f"craft/{k}:1") for k in goods), torch.zeros_like(one)) if goods else one
        )
        if skill == "FishWeirs":
            quantity = control("harvest")
        first = sum(
            (control(f"craft/{k}:0") * (control(f"craft/{k}:2") == 0) for k in goods),
            torch.zeros_like(one),
        )
        eligible_staff = eligible * (staffed > 0).float() * crew * duration
        active = (eligible_staff > 0).float() * (ordered > 0).float()
        local = torch.stack(
            [
                eligible,
                specialist,
                general,
                staffed,
                ordered,
                quantity,
                first,
                crew * duration,
                eligible_staff,
                active,
                active * quantity,
                active / (1 + remaining),
                active * eligible_staff,
            ],
            1,
        )
        inputs.append(torch.cat([distance, local], 1))
    return torch.stack(inputs, 1)


def setup(examples):
    rows = [replace(q.row, labels=q.y) for q in examples]
    fit, spec, order = harvest_probe.setup(rows, fields=data.FIELDS)
    batches = [(b, y, links(b, spec["columns"])) for b, y, _ in fit]
    extra = torch.cat([x for _, _, x in batches]).flatten(0, 1)
    spec.update(
        feature_count=extra.shape[1], link_mean=extra.mean(0), link_sd=extra.std(0).clamp_min(0.05)
    )
    return batches, spec, order


class Forecast(p.PlanEncoder):
    def __init__(self, arm, variant, spec):
        super().__init__(arm, spec)
        if (
            variant not in VARIANTS
            or spec["fields"] != data.FIELDS
            or tuple(SOURCES) != data.SKILLS
        ):
            raise ValueError("unexpected learning trial")
        self.variant = variant
        self.shared = nn.Sequential(
            nn.Linear(128, 128), nn.GELU(), nn.Linear(128, len(data.FIELDS))
        )
        self.cost = nn.ModuleList(
            nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, k)) for k in data.GROUPS
        )
        for k in ("link_mean", "link_sd"):
            self.register_buffer(k, spec[k])
        self.measured = nn.ModuleDict(
            {
                "context": nn.Linear(128, 24),
                "skill": nn.Sequential(
                    nn.Linear(24 + len(data.SKILLS) + spec["feature_count"], 48),
                    nn.GELU(),
                    nn.Linear(48, 6),
                ),
            }
        )
        self.register_buffer("identities", torch.eye(len(data.SKILLS)))

    def forward(self, b, x):
        state, plan = self.encode(b)
        z = torch.cat([state[b.owner], plan], 1)
        a = self.shared(z)
        m = torch.cat([head(z) for head in self.cost], 1)
        if self.variant != "plain":
            scaled = ((x - self.link_mean) / self.link_sd).clamp(-10, 10)
            if self.variant == "distance":
                scaled = scaled.clone()
                scaled[..., 4:] = 0
            u = self.measured["context"](z)[:, None].expand(-1, len(data.SKILLS), -1)
            identity = self.identities[None].expand(len(z), -1, -1)
            correction = self.measured["skill"](torch.cat([u, identity, scaled], 2))
            da, dm = correction.transpose(1, 2).reshape(len(z), -1).chunk(2, dim=1)
            k = len(data.FIELDS) - da.size(1)
            a = a + nn.functional.pad(da, (k, 0))
            m = m + nn.functional.pad(dm, (k, 0))
        return a, m

    def predict(self, b, x):
        a, m = self(b, x)
        return a * self.scale + self.means, m * self.costs

    def objective(self, b, y, x):
        a, m = self(b, x)

        def center(t):
            return p.center(t, b.owner, b.graph.size)

        err = a - (y - self.means) / self.scale
        gap = center(m - y / self.costs)
        return err.square().mean(), center(err).square().mean(), gap.square().mean()


def restore(path, arm, variant, seed):
    key = trainer.name(False, arm, variant, seed)
    info = torch.load(path / f"{key}.pt", weights_only=True)
    if info["tag"] != key or info["spec"]["aided"]:
        raise ValueError("different discovery experiment")
    model = Forecast(arm, variant, info["spec"])
    model.load_state_dict(info["weights"])
    return model.eval(), info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=p.SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = setup(data.read(args.path, p.SEEDS))
    print("batches", len(fit[0]), flush=True)
    trainer.fit(args.path, args.seed, fit, variants=VARIANTS, network=Forecast)
