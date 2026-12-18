"""Fixed factorial test of latent reconstruction and multiplicative action effects."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn

from . import opportunity_probe as p
from . import transfer_data as t
from . import transfer_probe as net
from .opportunity_baselines import matrices

TREATMENTS = ("reconstruct", "product", "both")


def scales(fit):
    s, a, _ = matrices(b for b, _, _ in fit)
    result = {}
    for key, x in (("state", s), ("plan", a)):
        sd = x.std(0)
        active = sd > 1e-6
        result[key] = (active, x[:, active].mean(0), sd[active].clamp_min(0.01))
    return result


class TestForecast(net.Forecast):
    def __init__(self, arm, treatment, spec, stats):
        if treatment not in TREATMENTS:
            raise ValueError("unknown treatment")
        super().__init__(arm, "paired", spec)
        # Build all new parameters after the original graph. The inactive
        # weights are never used. All original and overlapping component
        # initializations are paired across the cells.
        self.reconstruct = treatment != "product"
        self.cross = treatment != "reconstruct"
        self.recovery = nn.ModuleDict()
        for key in ("state", "plan"):
            mask, mean, sd = stats[key]
            for name, v in (("mask", mask), ("mean", mean), ("sd", sd)):
                self.register_buffer(f"aux_{key}_{name}", v)
            self.recovery[key + "_head"] = nn.Linear(64, len(mean))
        self.multipliers = nn.ModuleList(
            [nn.Linear(64, 64), nn.Linear(64, 64), nn.Linear(64, len(t.FIELDS))]
        )

    def outputs(self, b):
        h, a = self.encode(b)
        z = torch.cat([h[b.owner], a], 1)
        margin = torch.cat([head(z) for head in self.cost], 1)
        if self.cross:
            left, right, out = self.multipliers
            margin = margin + out(left(h)[b.owner] * right(a))
        return self.shared(z), margin, h, a

    def forward(self, b, x):
        return self.outputs(b)[:2]

    def recover(self, b, h, a):
        errs = []
        for k, x, z in (("state", torch.cat([b.state, b.common], 1), h), ("plan", b.x, a)):
            mask, mean, sd = [getattr(self, f"aux_{k}_{f}") for f in ("mask", "mean", "sd")]
            truth = (x[:, mask] - mean) / sd
            errors = self.recovery[k + "_head"](z) - truth
            errs.append(errors.square().mean())
        return torch.stack(errs).mean()

    def losses(self, b, y):
        raw, cost, state, plan = self.outputs(b)
        a, m, e = self.objective_terms(b, y, raw, cost)
        return a, m, e, self.recover(b, state, plan)


def name(aided, arm, treatment, seed):
    return net.name(aided, arm, treatment, seed)


def load(path, aided, arm, treatment, seed):
    if treatment in net.VARIANTS:
        return net.restore(path, aided, arm, treatment, seed)
    tag = name(aided, arm, treatment, seed)
    raw = torch.load(path / f"{tag}.pt", weights_only=True)
    if raw["tag"] != tag or raw["spec"]["aided"] != aided:
        raise ValueError("wrong treatment")
    model = TestForecast(arm, treatment, raw["spec"], raw["stats"])
    model.load_state_dict(raw["weights"])
    return model.eval(), raw


def train(path, seed, aided, prepared):
    batches, spec, order = prepared
    stats = scales(batches)
    for treatment in TREATMENTS:
        for arm in p.ARMS:
            start = time.time()
            torch.manual_seed(seed)
            model = TestForecast(arm, treatment, spec, stats)
            tag = name(aided, arm, treatment, seed)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            groups = [[], [], []]
            for k, param in model.named_parameters():
                ix = (
                    2 if k.startswith("recovery.") else int(k.startswith(("multipliers.", "cost.")))
                )
                groups[ix].append(param)
            history = []
            for ids in order:
                trace = []
                for i in ids:
                    b, y, _ = batches[i]
                    opt.zero_grad(set_to_none=True)
                    a, m, e, aux = model.losses(b, y)
                    loss = a + m + e
                    if model.reconstruct:
                        loss = loss + aux
                    loss.backward()
                    for group in groups:
                        nn.utils.clip_grad_norm_(group, 1, error_if_nonfinite=True)
                    opt.step()
                    trace.append(torch.stack((a, m, e, aux)).detach())
                history.append(torch.stack(trace).mean(0).tolist())
            with (path / f"{tag}.pt").open("xb") as f:
                torch.save(
                    dict(
                        tag=tag, spec=spec, stats=stats, history=history, weights=model.state_dict()
                    ),
                    f,
                )
            print(tag, round(time.time() - start, 2), history[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=p.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cubes = t.read(args.path, p.SEEDS)
    print("loaded", len(cubes), flush=True)
    for aided in (False, True):
        train(args.path, args.seed, aided, t.setup(cubes, aided))
