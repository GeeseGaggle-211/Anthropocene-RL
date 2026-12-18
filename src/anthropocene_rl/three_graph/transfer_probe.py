"""Matched conditional effects with and without one additional visible game band."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn

from . import opportunity_probe as p
from . import transfer_data as t

VARIANTS = ("ordinary", "paired", "typed")
GROUPS = (5, 3, 4)


class Forecast(p.PlanEncoder):
    def __init__(self, arm, variant, spec):
        if spec["fields"] != t.FIELDS or variant not in VARIANTS:
            raise ValueError("unexpected skill transfer specification")
        super().__init__(arm, spec)
        self.variant = variant
        for key in ("exposure_mean", "exposure_sd", "changes"):
            self.register_buffer(key, spec[key])
        self.shared = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, len(t.FIELDS)))
        self.cost = nn.ModuleList(
            nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, k)) for k in GROUPS
        )
        self.measured = (
            nn.Sequential(
                nn.Linear(len(self.exposure_mean), 64), nn.GELU(), nn.Linear(64, len(t.FIELDS))
            )
            if variant == "typed"
            else None
        )

    def forward(self, b, x):
        state, act = self.encode(b)
        z = torch.cat([state[b.owner], act], 1)
        m = torch.cat([head(z) for head in self.cost], 1)
        if self.measured is not None:
            m = m + self.measured(((x - self.exposure_mean) / self.exposure_sd).clamp(-10, 10))
        return self.shared(z), m

    def predict(self, b, x):
        a, m = self(b, x)
        return a * self.scale + self.means, m * self.costs

    def objective(self, b, y, x):
        return self.objective_terms(b, y, *self(b, x))

    def objective_terms(self, b, y, absolute, margins):
        a = absolute - (y - self.means) / self.scale
        m = margins - y / self.costs

        def center(z):
            return p.center(z, b.owner, b.graph.size)

        raw = a.square().mean() + center(a).square().mean()
        relative = center(m).square().mean()
        effect = t.response(m[:, :5] * self.costs[:5]) / self.changes[:, None, :]
        return raw, relative, effect.square().mean()


def name(aided, arm, variant, seed):
    return f"{'band' if aided else 'public'}-{arm}-{variant}-{seed}"


def restore(path, aided, arm, variant, seed):
    tag = name(aided, arm, variant, seed)
    save = torch.load(path / f"{tag}.pt", weights_only=True)
    if save["tag"] != tag or save["spec"]["aided"] != aided:
        raise ValueError("incompatible transfer checkpoint")
    model = Forecast(arm, variant, save["spec"])
    model.load_state_dict(save["weights"])
    return model.eval(), save


def fit(path, seed, prepared, *, variants=VARIANTS, network=Forecast, arms=p.ARMS):
    batches, spec, order = prepared
    for variant in variants:
        for arm in arms:
            tag = name(spec["aided"], arm, variant, seed)
            start = time.time()
            torch.manual_seed(seed)
            m = network(arm, variant, spec)
            opt = torch.optim.AdamW(m.parameters(), lr=0.003)
            shared, other = [], []
            for key, param in m.named_parameters():
                (other if key.startswith(("cost.", "measured.")) else shared).append(param)
            history = []
            for indices in order:
                trace = []
                for i in indices:
                    a, b, c = m.objective(*batches[i])
                    opt.zero_grad(set_to_none=True)
                    obj = a + b if variant == "ordinary" else a + b + c
                    obj.backward()
                    for group in (shared, other):
                        nn.utils.clip_grad_norm_(group, 1, error_if_nonfinite=True)
                    opt.step()
                    trace.append(torch.stack([a, b, c]).detach())
                history.append(torch.stack(trace).mean(0).tolist())
            with (path / f"{tag}.pt").open("xb") as f:
                torch.save(dict(tag=tag, spec=spec, history=history, weights=m.state_dict()), f)
            print(tag, round(time.time() - start, 2), history[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", choices=p.SEEDS, type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = t.read(args.path, p.SEEDS)
    print("Loaded", len(rows), "paired cubes", flush=True)
    for extra in (False, True):
        fit(args.path, args.seed, t.setup(rows, extra))
