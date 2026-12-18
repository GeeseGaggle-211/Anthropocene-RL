"""Full-program forecast and opportunity readouts on native generated worlds."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn

from . import landscape_data as ldata
from . import opportunity_data as d
from . import opportunity_probe as base
from .model import Elder, total
from .opportunity_baselines import matrices

VARIANTS = ("detached", "joint", "product", "local")
# Group related quantities while retaining their own dimensions and units.
GROUPS = (7, 7, 4, 5, 3)
assert sum(GROUPS) == len(ldata.FIELDS)


def panel(path, split):
    return [ldata.decode(r) for seed, shape in split for r in ldata.read(path, seed, shape)]


def specification(rows, fields=ldata.FIELDS, groups=GROUPS, size=8, *, batcher=ldata.batches):
    columns = tuple(sorted(set().union(*(r.public.keys() for r in rows))))
    acts = tuple(sorted(set().union(*(a.keys() for r in rows for a in r.flat))))
    registry = d.Registry.fit(r.view for r in rows)
    gen = torch.Generator().manual_seed(73)
    shuffled = [rows[i] for i in torch.randperm(len(rows), generator=gen)]
    batches = batcher(shuffled, registry, columns, acts, size)
    x, u, o = matrices(b for b, _ in batches)
    y = torch.cat([y for _, y in batches])
    norms = {}
    for k, z in (
        ("public", x),
        ("actions", u),
        ("absolute", y),
        ("margins", base.center(y, o, len(x))),
    ):
        if not z.isfinite().all():
            raise ValueError("nonfinite training sample")
        norms[k + "_mean"] = z.mean(0)
        norms[k + "_sd"] = z.std(0, correction=int(len(z) > 1)).clamp_min(
            0.005 if k in ("absolute", "margins") else 0.1
        )
    spec = dict(
        names=registry.names, fields=fields, groups=groups, columns=columns, acts=acts, norms=norms
    )
    order = [torch.randperm(len(batches), generator=gen).tolist() for _ in range(base.EPOCHS)]
    return batches, spec, order


class Network(nn.Module):
    def __init__(self, arm, variant, spec):
        super().__init__()
        if (
            arm not in base.ARMS
            or variant not in VARIANTS
            or sum(spec["groups"]) != len(spec["fields"])
        ):
            raise ValueError("unknown specification")
        self.flat = arm != "graph"
        self.graph = None
        self.product = variant == "product"
        self.detached = variant == "detached"
        for key, value in spec["norms"].items():
            self.register_buffer(key, value)
        state, plan = 0, 0
        if self.flat:
            state += len(self.public_mean)
            plan += len(self.actions_mean)
        if arm != "flat":
            self.graph = Elder(d.Registry(spec["names"]), 32, 64, bridges=variant != "local")
            # A requested candidate binds to its entities, control outputs and
            # actual quantities. No hand-engineered flat action on graph-only.
            self.link = base.layer(32 + 3 + 10, 64, 48)
            state += len(d.SELECT) * 33 + 64
            plan += 49
        self.state = base.layer(state, 128, 64)
        self.plan = base.layer(plan, 128, 64)
        self.absolute = nn.Sequential(
            nn.Linear(128, 128), nn.GELU(), nn.Linear(128, len(spec["fields"]))
        )
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, k)) for k in spec["groups"]
        )
        if self.product:
            self.factors = nn.Linear(64, 64)
            self.controls = nn.Linear(64, 64)

    def observe(self, b):
        state = []
        ctx = scores = None
        if self.flat:
            x = torch.cat([b.state, b.common], 1)
            state.append(((x - self.public_mean) / self.public_sd).clamp(-8, 8))
        if self.graph:
            g = b.graph
            ctx = self.graph.observe(g)
            scores = self.graph.scores(g, ctx, b.state.new_full((g.size, 2), 0.5))
            state.extend([base.pool(ctx.nodes, b), ctx.memory])
        return self.state(torch.cat(state, 1)), ctx, scores

    def encode(self, b, observation=None):
        state, ctx, scores = self.observe(b) if observation is None else observation
        plan = []
        if self.flat:
            plan.append(((b.x - self.actions_mean) / self.actions_sd).clamp(-8, 8))
        if self.graph:
            z = self.link(
                torch.cat(
                    [ctx.candidates[b.candidate], scores[b.candidate, :3], b.amounts[:, :10]], 1
                )
            )
            w = b.amounts[:, 10:]
            n = total(w, b.action, len(b.x))
            plan.extend([total(w * z, b.action, len(b.x)) / n.clamp_min(1).sqrt(), n.log1p()])
        return state, self.plan(torch.cat(plan, 1))

    def forward(self, b, observation=None):
        state, act = self.encode(b, observation)
        local = state[b.owner]
        shared = torch.cat([local, act], 1)
        z = shared.detach() if self.detached else shared
        if self.product:
            # Direct test of interactions. Shared outcomes see the unmodified pair.
            z = torch.cat([local, act + self.factors(local) * self.controls(act)], 1)
        return self.absolute(shared), torch.cat([head(z) for head in self.heads], 1)

    def objective(self, b, y, observation=None):
        a, m = self(b, observation)
        n = b.graph.size
        w = base.loss_weight(b.owner, n)

        def mse(z):
            return (z.square().mean(1) * w).sum()

        absolute = a - (y - self.absolute_mean) / self.absolute_sd
        marginal = m - y / self.margins_sd
        return mse(absolute) + mse(base.center(absolute, b.owner, n)), mse(
            base.center(marginal, b.owner, n)
        )

    def predict(self, b):
        a, m = self(b)
        return a * self.absolute_sd + self.absolute_mean, m * self.margins_sd


def fits():
    return [(arm, v) for v in VARIANTS for arm in base.ARMS if v != "local" or arm != "flat"]


def train(path, seed, setup, prefix="world", variants=None, *, network=Network):
    batches, spec, order = setup
    for arm, variant in fits() if variants is None else variants:
        tag = f"{prefix}-{arm}-{variant}-{seed}"
        start = time.time()
        torch.manual_seed(seed)
        model = network(arm, variant, spec)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        shared = []
        auxiliary = []
        for k, p in model.named_parameters():
            (auxiliary if k.startswith(("heads.", "factors.", "controls.")) else shared).append(p)
        history = []
        for indices in order:
            trace = []
            for i in indices:
                a, m = model.objective(*batches[i])
                optimizer.zero_grad(set_to_none=True)
                (a + m).backward()
                for group in (shared, auxiliary):
                    nn.utils.clip_grad_norm_(group, 1, error_if_nonfinite=True)
                optimizer.step()
                trace.append(torch.stack((a, m)).detach())
            history.append(torch.stack(trace).mean(0).tolist())
        with (path / f"{tag}.pt").open("xb") as f:
            torch.save(dict(weights=model.state_dict(), spec=spec, history=history, tag=tag), f)
        print(tag, round(time.time() - start, 1), history[-1], flush=True)


def restore(path, arm, variant, seed, prefix="world", *, network=Network):
    tag = f"{prefix}-{arm}-{variant}-{seed}"
    saved = torch.load(path / f"{tag}.pt", weights_only=True)
    if saved["tag"] != tag:
        raise ValueError("checkpoint mismatch")
    m = network(arm, variant, saved["spec"])
    m.load_state_dict(saved["weights"])
    return m.eval(), saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", choices=d.TRAINING, type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train(args.path, args.seed, specification(panel(args.path, ldata.FIT)))
