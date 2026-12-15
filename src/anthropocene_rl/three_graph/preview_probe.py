"""A shared choice of programs with four questions and physical opportunity forecasts."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import preview_data as d

base = d.p.a.base
VARIANTS = ("choice", *d.REGIMES, "linked")
MODES = (*VARIANTS, "muted")
ARMS = base.ARMS
SEEDS = d.d.TRAINING
METHODS = {
    f"{arm}_{mode}_{seed}": (arm, mode, seed) for arm in ARMS for mode in MODES for seed in SEEDS
}
QUERIES = len(d.GOALS)
ATTRIBUTES = len(d.FIELDS)
BATCH = 8


def load(path, held=False):
    with np.load(path / ("held.npz" if held else "fit.npz"), allow_pickle=False) as f:
        rows = dict(f)
    d.verify_ids(rows, held)
    if (
        tuple(rows["fields"]) != d.FIELDS
        or tuple(rows["menu"]) != d.SLOTS
        or not np.array_equal(rows["source"], d.source(path))
        or len(rows["sizes"]) != (384 if held else 640)
        or not (rows["sizes"] > 0).all()
        or rows["sizes"].sum() != len(rows["truth"])
    ):
        raise ValueError("unexpected training or inspection set")
    return rows


def key(arm, seed):
    name = f"{arm}_joint_{seed}"
    if name not in d.ACTORS:
        raise ValueError("unknown frozen model")
    return name


def layout(sizes, slots):
    sizes = torch.as_tensor(sizes, dtype=torch.long)
    refs = torch.as_tensor(slots, dtype=torch.long)[:, d.SLOTS.index(d.q.REFERENCE)]
    if not torch.all((refs >= 0) & (refs < sizes)):
        raise ValueError("missing explicit continuation")
    owner = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    return sizes, owner, refs + sizes.cumsum(0) - sizes


def representations(data, actor, variant):
    # All paths have identical width, parameter count and initialization.
    # Presence is a treatment decision, not a feature selected from outcomes.
    if variant not in MODES or actor not in d.ACTORS:
        raise ValueError("unknown treatment")
    sizes, owner, ref = layout(data["sizes"], data["slots"])
    rows = [torch.tensor(data[actor], dtype=torch.float32)]
    for field, active in (
        ("ledger", variant not in ("plain", "outlook")),
        ("preview", variant not in ("plain", "ledger")),
    ):
        x = (
            torch.tensor(data[field], dtype=torch.float32)
            if active
            else torch.zeros(data[field].shape)
        )
        rows.append(x)
    state = rows[0][:, :64]
    action = torch.cat([rows[0][:, 64:], *rows[1:]], 1)
    delta = action - action[ref[owner]]
    x = torch.cat([state, action, delta], 1)
    if len(x) != len(owner) or not torch.isfinite(x).all():
        raise ValueError("invalid public inputs")
    return x, sizes, owner


def objectives(y):
    return y[:, d.TARGET]


def norm(x, y, owner, count, *, targets=objectives):
    def moments(v, floor):
        return v.mean(0), v.std(0, correction=0).clamp_min(floor)

    avg, sd = moments(x, 0.05)
    level, scale = moments(y, 0.005)
    cost = base.center(y, owner, count)
    # Same weight per informative opening for each question throughout
    # fitting, even when most of a minibatch lacks a market.
    active = torch.stack(
        [(z.amax(0) > z.amin(0)).float() for z in targets(y).split(torch.bincount(owner).tolist())]
    ).sum(0)
    return dict(
        avg=avg,
        sd=sd,
        level=level,
        scale=scale,
        cost_scale=moments(cost, 0.005)[1],
        frequency=active.clamp_min(1) / count,
    )


def choices(logits, y, sizes, frequency, *, targets=objectives):
    """Give every physically maximizing program the same target mass.

    Skip menus that cannot distinguish a decision for that target.
    A menu contributes at most one vote per identifiable question.
    """
    total = []
    mask = []
    for x, r in zip(logits.split(sizes), targets(y).split(sizes), strict=True):
        best = (r == r.amax(0)).float()
        mask.append(best.sum(0) < len(x))
        total.append(-(best * x.log_softmax(0)).sum(0) / best.sum(0))
    weight = torch.stack(mask).float()
    return (weight * torch.stack(total) / frequency).mean()


class Policy(nn.Module):
    def __init__(self, variant, normalization, *, targets=objectives):
        super().__init__()
        if variant not in MODES:
            raise ValueError("unknown choice path")
        self.use_link = variant == "linked"
        self.targets = targets
        self.supervise = variant != "choice"
        for k, z in normalization.items():
            self.register_buffer(k, z)
        self.embed = base.layer(len(self.avg), 128, 96)
        attributes, questions = len(self.level), len(self.frequency)
        self.action = base.layer(96, 64, questions)
        self.levels = base.layer(96, 64, attributes)
        self.costs = base.layer(96, 64, attributes)
        self.returns = nn.Linear(2 * attributes, questions, bias=False)
        nn.init.zeros_(self.returns.weight)

    def forward(self, x):
        z = self.embed(((x - self.avg) / self.sd).clamp(-8, 8))
        a = self.levels(z)
        m = self.costs(z)
        direct = self.action(z)
        link = self.returns(torch.cat([a, m], 1).detach())
        return a, m, direct + (link if self.use_link else 0)

    def predict(self, x):
        a, m, logits = self(x)
        return a * self.scale + self.level, m * self.cost_scale, logits

    def losses(self, x, y, sizes, owner, *, choice_loss=choices):
        a, m, logits = self(x)
        weights = base.loss_weight(owner, len(sizes))

        def mse(error):
            return (weights * error.square().mean(1)).sum()

        def center(z):
            return base.center(z, owner, len(sizes))

        resid = a - (y - self.level) / self.scale
        cost = center(m - y / self.cost_scale)
        policy = choice_loss(logits, y, sizes, self.frequency, targets=self.targets)
        if not self.supervise:
            return y.new_zeros(()), y.new_zeros(()), policy
        return mse(resid) + mse(center(resid)), mse(cost), policy


def chunks(x, y, sizes):
    if len(sizes) % BATCH:
        raise ValueError("incomplete minibatch")
    start = 0
    for sub in sizes.split(BATCH):
        n = int(sub.sum())
        owner = torch.repeat_interleave(torch.arange(BATCH), sub)
        yield x[start : start + n], y[start : start + n], sub.tolist(), owner
        start += n
    if start != len(y):
        raise ValueError("missing labels")


def train(
    path,
    seed,
    rows,
    *,
    epochs=base.EPOCHS,
    variants=VARIANTS,
    arms=ARMS,
    encode=representations,
    targets=objectives,
    fields=d.FIELDS,
    goals=d.GOALS,
    choice_batches=None,
):
    if seed not in SEEDS or "muted" in variants:
        raise ValueError("unknown initialization or separate mute fit")
    clock = time.monotonic()
    y = torch.tensor(rows["truth"], dtype=torch.float32)
    gen = torch.Generator().manual_seed(73)
    # Deterministic shuffle of individual openings, matched across
    # estimators. Keep all programs on the same side of each comparison.
    sizes = torch.tensor(rows["sizes"], dtype=torch.long)
    perm = torch.randperm(len(sizes), generator=gen)
    groups = torch.arange(len(y)).split(sizes.tolist())
    indices = torch.cat([groups[i] for i in perm])
    order = [torch.randperm(len(sizes) // BATCH, generator=gen).tolist() for _ in range(epochs)]
    objectives_by_batch = (
        [choices] * (len(sizes) // BATCH) if choice_batches is None else choice_batches(rows, perm)
    )
    if len(objectives_by_batch) * BATCH != len(sizes):
        raise ValueError("incorrect number of training blocks")
    for arm in arms:
        actor = key(arm, seed)
        for variant in variants:
            x, _, owner = encode(rows, actor, variant)
            scales = norm(x, y, owner, len(sizes), targets=targets)
            blocks = list(chunks(x[indices], y[indices], sizes[perm]))
            torch.manual_seed(seed)
            policy = Policy(variant, scales, targets=targets)
            optimizer = torch.optim.AdamW(policy.parameters(), lr=0.003)
            tag = f"{arm}_{variant}_{seed}"
            curve = []
            for batches in order:
                history = []
                for j in batches:
                    losses = policy.losses(*blocks[j], choice_loss=objectives_by_batch[j])
                    optimizer.zero_grad(set_to_none=True)
                    sum(losses).backward()
                    for module in (
                        policy.embed,
                        policy.levels,
                        policy.costs,
                        policy.action,
                        policy.returns,
                    ):
                        nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    history.append(torch.stack(losses).detach())
                curve.append(torch.stack(history).mean(0).tolist())
            with (path / (tag + ".pt")).open("xb") as f:
                torch.save(
                    dict(
                        tag=tag,
                        parameters=policy.state_dict(),
                        norm=scales,
                        source=str(rows["source"][d.ACTORS.index(actor)]),
                        fields=fields,
                        goals=goals,
                        history=curve,
                    ),
                    f,
                )
            print(tag, round(time.monotonic() - clock, 2), curve[-1], flush=True)


def restore(path, method, source, *, fields=d.FIELDS, goals=d.GOALS, targets=objectives):
    arm, variant, seed = METHODS[method]
    tag = method.replace("_muted_", "_linked_")
    raw = torch.load(path / (tag + ".pt"), weights_only=True)
    actor = key(arm, seed)
    if (
        raw["tag"] != tag
        or raw["source"] != source[d.ACTORS.index(actor)]
        or tuple(raw["fields"]) != fields
        or tuple(raw["goals"]) != goals
    ):
        raise ValueError("different base or forecasting targets")
    model = Policy(variant, raw["norm"], targets=targets)
    model.load_state_dict(raw["parameters"], strict=True)
    return model.requires_grad_(False).eval(), raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(args.path, args.seed, load(args.path))
