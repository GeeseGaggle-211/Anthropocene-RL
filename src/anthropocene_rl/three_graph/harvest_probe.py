"""Separate farm, terrestrial gathering, lake, marine and active food forecasts."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import torch
from torch import nn

from . import opportunity_data as d
from . import opportunity_probe as p
from . import transfer_probe as tr

GOALS = ("complete", "local", "receipts", "consumed", "missing", "animals", "stock")
TRADE = ("received", "paid", "tools")
SOURCES = (
    "land",
    "crop",
    "lake",
    "marine",
    "fishing",
    "products",
    "hunt",
    "forage",
    "slaughter",
    "wasted",
)
BASE = (*GOALS, *TRADE)
FIELDS = (*BASE, *SOURCES)
GROUPS = (3, 4, 3, 4, 4, 2)
VARIANTS = ("aggregate", "sources")


def outcomes(branch):
    """Supplement the existing native outcomes without consulting them at inference."""
    steps = branch["periods"]
    if len(steps) != 2:
        raise ValueError("incomplete horizon")
    y = branch["y"]

    def check(actual, expected):
        if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"unreconciled harvest {actual} vs {expected}")

    for step in steps:
        if not all(math.isfinite(v) and v >= -1e-6 for v in step.values()):
            raise ValueError("invalid flow")
        check(sum(step[k] for k in SOURCES[:-1]), step["gross"])
        check(step["gross"] - step["wasted"], step["receipts"])
        check(max(0, step["required"] - step["consumed"]), step["missing"])
    z = {k: sum(step[k] for step in steps) for k in steps[0]}
    check(z["land"] + z["crop"], y["land"])
    check(z["fishing"], y["fish"])
    check(z["missing"], y["shortage"])
    for k in ("slaughter", "products"):
        check(z[k], y[k])
    z.update(
        complete=z["gross"] - z["slaughter"],
        local=y["land"] + y["fish"] + y["products"],
        paid=y["paid"],
        received=y["received"],
        tools=y["outputs"][d.OUTPUTS.index("FarmTools")],
        animals=y["animals"],
        stock=y["food"],
    )
    return [z[k] for k in FIELDS]


def decode(original, replay):
    if any(original[k] != replay[k] for k in ("index", "view", "good", "change", "past")):
        raise ValueError("different decision")
    if replay["native"]["y"] != original["native"]:
        raise ValueError("changed automatic outcome")
    for a, b in zip(original["branches"], replay["branches"], strict=True):
        if a != {"tokens": b["tokens"], "y": b["y"]}:
            raise ValueError("changed branch")
    ex = d.decode(original, labelled=False)
    ex.native = torch.tensor(outcomes(replay["native"]))
    ex.labels = torch.tensor([outcomes(q) for q in replay["branches"]])
    return ex


def read(path: Path, seed, panel):
    filename = f"{seed}-{panel}.jsonl"
    with (path.parent / filename).open() as f, gzip.open(path / (filename + ".gz"), "rt") as g:
        rows = []
        for i, (old, new) in enumerate(zip(map(json.loads, f), map(json.loads, g), strict=True)):
            if old["index"] != i:
                raise ValueError("incomplete source panel")
            rows.append(decode(old, new))
    if len(rows) != (d.N_FIT if seed in p.SEEDS else d.PARTITIONS[panel]):
        raise ValueError("wrong count")
    return rows


def setup(rows, *, fields=FIELDS):
    registry = d.Registry.fit(q.view for q in rows)
    columns = tuple(sorted({key for row in rows for key in row.public}))
    rng = torch.Generator().manual_seed(73)
    shuffled = [rows[i] for i in torch.randperm(len(rows), generator=rng)]
    batches = []
    for i in range(0, len(rows), p.BATCH):
        group = shuffled[i : i + p.BATCH]
        b = d.compile_batch(group, registry, columns)
        y = torch.cat([q.labels for q in group])
        batches.append((b, y, None))
    state = torch.cat([b.state for b, _, _ in batches])
    targets = torch.cat([y for _, y, _ in batches])
    centered = torch.cat([p.center(y, b.owner, b.graph.size) for b, y, _ in batches])
    spec = dict(
        columns=columns,
        registry=registry.names,
        labels=tuple(d.LABELS),
        fields=fields,
        action=tuple(d.ACTION_NAMES),
        common=batches[0][0].common.size(1),
        aided=False,
        state_mean=state.mean(0),
        state_scale=state.std(0, correction=int(len(state) > 1)).clamp_min(0.15),
        means=targets.mean(0),
        scale=targets.std(0).clamp_min(0.01),
        costs=centered.square().mean(0).sqrt().clamp_min(0.01),
    )
    order = [torch.randperm(len(batches), generator=rng).tolist() for _ in range(p.EPOCHS)]
    return batches, spec, order


class Forecast(p.PlanEncoder):
    def __init__(self, arm, variant, spec):
        super().__init__(arm, spec)
        if spec["fields"] != FIELDS or variant not in VARIANTS or sum(GROUPS) != len(FIELDS):
            raise ValueError("incorrect source grouping")
        self.variant = variant
        self.shared = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, len(FIELDS)))
        self.cost = nn.ModuleList(
            nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, width)) for width in GROUPS
        )

    def forward(self, b):
        state, plan = self.encode(b)
        z = torch.cat([state[b.owner], plan], 1)
        return self.shared(z), torch.cat([head(z) for head in self.cost], 1)

    def predict(self, b):
        a, c = self(b)
        return a * self.scale + self.means, c * self.costs

    def objective(self, b, y, x):
        a, c = self(b)

        def center(z):
            return p.center(z, b.owner, b.graph.size)

        w = p.loss_weight(b.owner, b.graph.size)

        def loss(z):
            return (z.square().mean(1) * w).sum()

        e = a - (y - self.means) / self.scale
        m = center(c - y / self.costs)
        n = len(BASE)
        absolute = loss(e[:, :n]) + loss(center(e[:, :n]))
        contrasts = loss(m[:, :n])
        other = loss(e[:, n:]) + loss(center(e[:, n:])) + loss(m[:, n:])
        return absolute, contrasts, (other if self.variant == "sources" else other.new_zeros(()))


def load(path, arm, v, seed):
    tag = tr.name(False, arm, v, seed)
    payload = torch.load(path / f"{tag}.pt", weights_only=True)
    if payload["tag"] != tag or payload["spec"]["aided"]:
        raise ValueError("wrong harvest model")
    model = Forecast(arm, v, payload["spec"])
    model.load_state_dict(payload["weights"])
    return model.eval(), payload


def training(path):
    return setup([row for seed in p.SEEDS for row in read(path, seed, "mix")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=p.SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = training(args.path)
    print("decisions", sum(q[0].graph.size for q in fit[0]), flush=True)
    tr.fit(args.path, args.seed, fit, variants=VARIANTS, network=Forecast)
