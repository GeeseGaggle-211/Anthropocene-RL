"""Recalibrate only the first settlement choice. All conditional controls stay frozen."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import gate_data as d
from . import preview_probe as a

VIEWS = ("weighted", "equal", "ledger", "forecast", "linked")
SIMPLE = ("frequency", "effective")
MODES = (*SIMPLE, *VIEWS, "muted")
METHODS = {f"{arm}_{var}_{s}": (arm, var, s) for arm in a.ARMS for var in MODES for s in a.SEEDS}
N = len(d.MODES)
Y = len(d.QUESTIONS)


def load(path, held=False):
    with np.load(path / ("held.npz" if held else "fit.npz"), allow_pickle=False) as f:
        arr = dict(f)
    d.validate(arr, held)
    if (
        tuple(arr["fields"]) != d.QUESTIONS
        or tuple(arr["modes"]) != d.MODES
        or not np.array_equal(arr["source"], d.prev.source(path))
    ):
        raise ValueError("unknown observation contract")
    return arr


def visible(data, key, mode):
    if mode not in MODES or key not in d.prev.ACTORS:
        raise ValueError("unknown mode policy")
    ledger = (
        np.zeros(data["ledger"].shape, dtype=np.float32)
        if mode in ("weighted", "equal", *SIMPLE)
        else data["ledger"]
    )
    x = torch.tensor(np.concatenate([data[key], ledger], 1), dtype=torch.float32)
    original = torch.tensor(data[key + "_mode"], dtype=torch.float32)
    mask = torch.as_tensor(data["mask"], dtype=torch.bool)
    if not torch.isfinite(x).all() or not torch.isfinite(original).all() or (mask.sum(1) < 2).any():
        raise ValueError("invalid public gate inputs")
    return x, original, mask


def weights(data, weighted):
    w = torch.tensor(data["draws"], dtype=torch.float32)
    return (1 / w) / (1 / w).mean() if weighted else torch.ones_like(w)


def constant(data, name):
    """Legal-set frequency lookup. Smooth only absent or unrepresented classes."""
    if name not in SIMPLE:
        raise ValueError("unknown conditional frequency control")
    weight = weights(data, name == "effective")
    counts = torch.zeros(2**N, N)
    idx = support_index(torch.as_tensor(data["mask"]))
    row = nn.functional.one_hot(torch.as_tensor(data["choice"]), N)
    counts.index_add_(0, idx, row * weight[:, None])
    return counts.clamp_min(1e-6).log()


def support_index(mask):
    return (mask * (1 << torch.arange(N))[None]).sum(1)


def center(y, active):
    return y - (y * active[:, :, None]).sum(1, keepdim=True) / active.sum(1)[
        :, None, None
    ].clamp_min(1)


def normalization(x, y, active):
    return dict(
        avg=x.mean(0),
        sd=x.std(0, correction=0).clamp_min(0.05),
        level=y[active].mean(0),
        scale=y[active].std(0, correction=0).clamp_min(0.005),
        cost=center(y, active)[active].std(0, correction=0).clamp_min(0.005),
    )


class Gate(nn.Module):
    def __init__(self, version, norm):
        super().__init__()
        if version not in (*VIEWS, "muted"):
            raise ValueError("unknown gate version")
        self.aux = version in ("forecast", "linked", "muted")
        self.link = version == "linked"
        for k, v in norm.items():
            self.register_buffer(k, v)
        self.embed = a.base.layer(len(self.avg), 96, 64)
        self.shift = nn.Linear(64, N)
        self.absolute = nn.Linear(64, N * Y)
        self.relative = nn.Linear(64, N * Y)
        self.project = nn.Linear(2 * Y, 1, bias=False)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)
        nn.init.zeros_(self.project.weight)

    def forward(self, x, prior, mask):
        z = self.embed(((x - self.avg) / self.sd).clamp(-8, 8))
        u = self.absolute(z).view(-1, N, Y)
        v = self.relative(z).view(-1, N, Y)
        scores = prior + self.shift(z)
        if self.link:
            scores = scores + self.project(torch.cat([u, v], 2).detach()).squeeze(2)
        return scores.masked_fill(~mask, -torch.inf), u, v

    def predict(self, *inputs):
        scores, u, v = self(*inputs)
        return scores, self.level + u * self.scale, v * self.cost

    def losses(self, idx, data):
        x, prior, mask, teacher, weight, y, active = (t[idx] for t in data)
        scores, u, v = self(x, prior, mask)
        imitate = (weight * nn.functional.cross_entropy(scores, teacher, reduction="none")).mean()
        if not self.aux:
            return imitate, y.new_zeros(()), y.new_zeros(())

        def loss(error):
            row = (error.square().mean(2) * active).sum(1) / active.sum(1).clamp_min(1)
            return row.mean()

        return (
            imitate,
            loss(u - (y - self.level) / self.scale),
            loss(center(v - y / self.cost, active)),
        )


def train(path, seed, rows, *, epochs=a.base.EPOCHS, arms=a.ARMS):
    if seed not in a.SEEDS:
        raise ValueError("unregistered seed")
    y = torch.tensor(rows["outcomes"], dtype=torch.float32)
    active = torch.tensor(rows["frequency"] > 0, dtype=torch.bool)
    targets = torch.tensor(rows["choice"], dtype=torch.long)
    stream = torch.Generator().manual_seed(73)
    order = [torch.randperm(len(y), generator=stream).split(32) for _ in range(epochs)]
    for arm in arms:
        key = a.key(arm, seed)
        for version in VIEWS:
            x, prior, mask = visible(rows, key, version)
            data = x, prior, mask, targets, weights(rows, version == "weighted"), y, active
            norm = normalization(x, y, active)
            torch.manual_seed(seed)
            model = Gate(version, norm)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            log = []
            for batches in order:
                trace = []
                for idx in batches:
                    losses = model.losses(idx, data)
                    opt.zero_grad(set_to_none=True)
                    sum(losses).backward()
                    for part in model.children():
                        nn.utils.clip_grad_norm_(part.parameters(), 1, error_if_nonfinite=True)
                    opt.step()
                    trace.append(torch.stack(losses).detach())
                log.append(torch.stack(trace).mean(0).tolist())
            tag = f"{arm}_{version}_{seed}"
            print(tag, log[-1], flush=True)
            with (path / (tag + ".pt")).open("xb") as f:
                torch.save(
                    dict(
                        tag=tag,
                        source=str(rows["source"][d.prev.ACTORS.index(key)]),
                        questions=d.QUESTIONS,
                        modes=d.MODES,
                        norm=norm,
                        weights=model.state_dict(),
                        log=log,
                    ),
                    f,
                )


def restore(path, method, source):
    arm, version, seed = METHODS[method]
    tag = method.replace("_muted_", "_linked_")
    raw = torch.load(path / (tag + ".pt"), weights_only=True)
    if (
        raw["tag"] != tag
        or raw["source"] != source[d.prev.ACTORS.index(a.key(arm, seed))]
        or tuple(raw["questions"]) != d.QUESTIONS
        or tuple(raw["modes"]) != d.MODES
    ):
        raise ValueError("unexpected gate definition")
    model = Gate(version, raw["norm"])
    model.load_state_dict(raw["weights"], strict=True)
    return model.requires_grad_(False).eval(), raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=a.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(args.path, args.seed, load(args.path))
