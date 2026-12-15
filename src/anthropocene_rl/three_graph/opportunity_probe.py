"""Paired public forecasts for ragged native decisions. No production policy update."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn

from . import opportunity_data as data
from .dependency_probe import ARMS
from .model import Elder, total

BATCH = 16
EPOCHS = 8
SEEDS = data.TRAINING
MEASURES = (
    "local",
    "land",
    "products",
    "fish",
    "received",
    "paid",
    "tools",
    "animals",
    "food",
    "timber",
    "slaughter",
    "shortage",
    "agriculture",
    "herding",
    "fishing",
    "livestock",
    "expedition",
    "extraction",
    "traction",
    "grazing",
    "invest",
    "learn",
    "milk",
    "net",
    "weir",
)
BLOCKS = (4, 3, 5, 8, 5)


def outcomes(y):
    def get(key):
        return y[..., data.LABELS.index(key)]

    return torch.stack(
        [
            get("land") + get("products") + get("fish"),
            get("land"),
            get("products"),
            get("fish"),
            get("received"),
            get("paid"),
            get("FarmTools"),
            get("animals"),
            get("food"),
            get("timber"),
            get("slaughter"),
            get("shortage"),
            get("CanalConstruction"),
            get("HerdingTools"),
            get("FishingTools"),
            get("purchase") - get("sold"),
            get("expedition"),
            get("extraction"),
            get("traction"),
            get("grazing"),
            sum(get(k) for k in data.OUTPUTS if k.endswith("Construction")),
            sum(get(k) for k in data.TECHS),
            get("Dairying"),
            get("Netmaking"),
            get("FishWeirs"),
        ],
        -1,
    )


def center(x, owner, n):
    """Subtract the mean per decision. No absolute scale or reference bid needed."""
    count = torch.bincount(owner, minlength=n).clamp_min(1)[:, None]
    return x - (total(x, owner, n) / count)[owner]


def loss_weight(owner, n):
    # Weight native decisions equally, independent of the number of proposals.
    return 1 / (torch.bincount(owner, minlength=n)[owner].float() * n)


def pool(nodes, b):
    z = nodes[b.group_nodes]
    n = len(data.SELECT) * b.graph.size
    count = torch.bincount(b.group_targets, minlength=n).to(z.dtype)
    groups = total(z, b.group_targets, n) / count[:, None].clamp_min(1)
    return torch.cat([groups, count.log1p()[:, None]], 1).reshape(b.graph.size, -1)


def layer(d, h, k):
    return nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, k))


def fit_features(batches, columns):
    x = torch.cat([b.state for b, _ in batches])
    labels = torch.cat([y for _, y in batches])
    margins = torch.cat([center(outcomes(y), b.owner, b.graph.size) for b, y in batches])
    return dict(
        registry=batches[0][0].graph.registry.names,
        columns=columns,
        action=tuple(data.ACTION_NAMES),
        labels=tuple(data.LABELS),
        state_mean=x.mean(0),
        state_scale=x.std(0, correction=int(len(x) > 1)).clamp_min(0.15),
        means=labels.mean(0),
        scale=labels.std(0, correction=int(len(labels) > 1)).clamp_min(0.01),
        costs=margins.square().mean(0).sqrt().clamp_min(0.01),
        common=batches[0][0].common.size(-1),
    )


class PlanEncoder(nn.Module):
    """Encode each legal plan independently from a common frozen context."""

    def __init__(self, arm, spec):
        super().__init__()
        if (
            arm not in ARMS
            or spec["action"] != tuple(data.ACTION_NAMES)
            or spec["labels"] != tuple(data.LABELS)
        ):
            raise ValueError("unexpected architecture or schema")
        self.graph = Elder(data.Registry(spec["registry"]), 32, 64) if arm != "flat" else None
        self.flat = arm != "graph"
        for k in ("state_mean", "state_scale", "means", "scale", "costs"):
            self.register_buffer(k, spec[k])
        size = spec["common"] + int(self.flat) * len(spec["columns"])
        if self.graph:
            size += len(data.SELECT) * 33 + 64
            self.link = layer(32 + 3 + 8, 64, 32)
        # Everyone receives the same physical request. Graph arms additionally
        # bind each component to its actual endpoint and the shared Elder scores.
        self.state = layer(size, 128, 64)
        self.plan = layer(len(data.ACTION_NAMES) + 32 * int(bool(self.graph)), 128, 64)

    def encode(self, b, *, context=None):
        parts = [b.common]
        if self.flat:
            parts.append((b.state - self.state_mean) / self.state_scale)
        choices = [b.x]
        if self.graph:
            ctx = self.graph.observe(b.graph) if context is None else context
            logits = self.graph.scores(b.graph, ctx, b.state.new_full((b.graph.size, 2), 0.5))
            local = self.link(
                torch.cat([ctx.candidates[b.candidate], logits[b.candidate, :3], b.amounts], 1)
            )
            choices.append(total(local, b.action, len(b.x)) / 4)
            parts.extend([pool(ctx.nodes, b), ctx.memory])
        return self.state(torch.cat(parts, 1)), self.plan(torch.cat(choices, 1))


class Forecast(PlanEncoder):
    def __init__(self, arm, spec):
        super().__init__(arm, spec)
        self.shared = nn.Sequential(
            nn.Linear(128, 128), nn.GELU(), nn.Linear(128, len(data.LABELS))
        )
        self.cost = nn.ModuleList(
            nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, k)) for k in BLOCKS
        )

    def forward(self, b, *, detached=False):
        state, plan = self.encode(b)
        z = torch.cat([state[b.owner], plan], 1)
        shared = self.shared(z)
        if detached:
            z = z.detach()
        return shared, torch.cat([head(z) for head in self.cost], 1)

    def objective(self, b, y, detached):
        absolute, marginal = self(b, detached=detached)

        def errors(x):
            return (x.square().mean(1) * loss_weight(b.owner, b.graph.size)).sum()

        dx = absolute - (y - self.means) / self.scale
        dm = marginal - outcomes(y) / self.costs
        return errors(dx) + errors(center(dx, b.owner, b.graph.size)), errors(
            center(dm, b.owner, b.graph.size)
        )

    def predict(self, b):
        raw, d = self(b)
        # Margins are identifiable only up to a state-specific additive constant.
        return raw * self.scale + self.means, d * self.costs


def train_rows(path):
    return [r for seed in data.TRAINING for r in data.cases(path, seed, "mix", data.N_FIT)]


def setup(rows, schema=None):
    if schema is None:
        reg = data.Registry.fit(r.view for r in rows)
        columns = tuple(sorted(set().union(*(r.public for r in rows))))
    else:
        reg, columns = schema
    gen = torch.Generator().manual_seed(73)
    batches = []
    for group in torch.randperm(len(rows), generator=gen).split(BATCH):
        items = [rows[i] for i in group]
        batches.append(
            (data.compile_batch(items, reg, columns), torch.cat([r.labels for r in items]))
        )
    order = [torch.randperm(len(batches), generator=gen).tolist() for _ in range(EPOCHS)]
    return batches, order, fit_features(batches, columns)


def train(path, seed, arms, treatments, *, prepared=None):
    start = time.time()
    batches, order, spec = setup(train_rows(path)) if prepared is None else prepared
    print(f"Prepared {len(batches)} batches in {time.time() - start:.1f} s", flush=True)
    for treatment in treatments:
        for arm in arms:
            tag = f"{arm}-{treatment}-{seed}"
            torch.manual_seed(seed)
            m = Forecast(arm, spec)
            opt = torch.optim.AdamW(m.parameters(), lr=0.003)
            # Clip separately to prevent a detached probe from silently rescaling
            # the shared forecast update through the gradient norm.
            shared = [p for k, p in m.named_parameters() if not k.startswith("cost.")]
            history = []
            for epoch, indices in enumerate(order):
                start = time.time()
                trace = []
                for j in indices:
                    b, y = batches[j]
                    a, d = m.objective(b, y, treatment == "detached")
                    opt.zero_grad(set_to_none=True)
                    (a + d).backward()
                    for params in (shared, m.cost.parameters()):
                        nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
                    opt.step()
                    trace.append(torch.stack([a, d]).detach())
                history.append(torch.stack(trace).mean(0).tolist())
                print(tag, epoch + 1, history[-1], round(time.time() - start, 1), flush=True)
            with (path / f"{tag}.pt").open("xb") as f:
                torch.save(
                    dict(
                        model=m.state_dict(),
                        spec=spec,
                        history=history,
                        seed=seed,
                        arm=arm,
                        treatment=treatment,
                        parameters=sum(p.numel() for p in m.parameters()),
                    ),
                    f,
                )


def restore(path, arm, treatment, seed):
    raw = torch.load(path / f"{arm}-{treatment}-{seed}.pt", weights_only=True)
    if (arm, treatment, seed) != (raw["arm"], raw["treatment"], raw["seed"]):
        raise ValueError("checkpoint identity mismatch")
    m = Forecast(arm, raw["spec"])
    m.load_state_dict(raw["model"])
    return m.eval(), raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument(
        "--treatments", nargs="+", choices=("detached", "joint"), default=("detached", "joint")
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train(args.path, args.seed, args.arms, args.treatments)
