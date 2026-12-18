"""Test opening losses, conditional losses and public forecast residuals on paired proposals."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import herd_prior_data as d

p = d.p
m = p.p
BATCH = m.BATCH
EPOCHS = 8
HEADS = ("policy", "absolute", "cost")


def features(x, key, mode):
    if mode not in d.MODES:
        raise ValueError("unknown herd view")
    value, _, owner = p.encode(x, key, "preview")
    prior = torch.tensor(d.prior(x), dtype=torch.float32)
    baseline = prior[torch.as_tensor(x["off"])]
    calculations = torch.cat([prior, prior - baseline], -1)
    if mode in d.MODES[:2]:
        calculations.zero_()
    return torch.cat([value, calculations], -1), owner, prior


def layout(role, owner):
    """Every declared conditioning set lies within exactly one opening."""
    ids, group = torch.unique(role, sorted=True, return_inverse=True)
    n = len(ids)
    where = torch.zeros(n, dtype=torch.long).scatter_(0, group, owner)
    if not torch.equal(where[group], owner):
        raise ValueError("conditioning set spans openings")
    sizes = torch.bincount(group).float()
    sets = torch.bincount(where).float()
    if not (sets > 0).all():
        raise ValueError("missing opening")
    fraction = 1 / (len(sets) * sets[where])
    return group, fraction, fraction[group] / sizes[group]


def target_loss(logits, y, group, weights):
    """Discrete tie-uniform optimum within each order. Real outcomes even for residuals."""
    index = group[:, None].expand_as(logits)
    n = weights.numel()

    def best(z):
        return torch.full((n, z.size(1)), -torch.inf, dtype=z.dtype).scatter_reduce_(
            0, index, z, "amax", include_self=True
        )[group]

    def total(z):
        return z.new_zeros((n, z.size(1))).index_add_(0, group, z)[group]

    value = p.values(y)
    flags = (value == best(value)).float()
    active = total(1 - flags) > 0
    mass = flags / total(flags)
    relative = logits - best(logits.detach())
    nll = total(relative.exp()).log() - relative
    return (weights[group, None] * mass * active * nll).sum(0).mean()


def objective(model, x, y, prior, idx, *, residual):
    a, c, scores = model(x)
    group, weights, mass = idx

    def center(z):
        return m.base.center(z, group, len(weights))

    def mse(z):
        return (z.square().mean(1) * mass).sum()

    actual = y - prior if residual else y
    dx = a - (actual - model.level) / model.scale
    dm = center(c - actual / model.cost_scale)
    return torch.stack([mse(dx) + mse(center(dx)), mse(dm), target_loss(scores, y, group, weights)])


def blocks(sizes):
    if len(sizes) % BATCH:
        raise ValueError("incomplete batch")
    gen = torch.Generator().manual_seed(73)
    perm = torch.randperm(len(sizes), generator=gen)
    slots = torch.arange(int(sum(sizes))).split(sizes.tolist())
    indices = [torch.cat([slots[i] for i in ids]) for ids in perm.split(BATCH)]
    order = [torch.randperm(len(indices), generator=gen).tolist() for _ in range(EPOCHS)]
    return indices, order


def key(arm, mode, seed):
    return f"{arm}_{mode}_{seed}"


def network(z):
    return m.Policy("preview", z, targets=p.values)


def fit(path, raw, seed):
    if seed not in m.SEEDS or set(raw["stream"]) != set(m.SEEDS):
        raise ValueError("not a fit stream")
    start = time.monotonic()
    digest = d.t.checksum(path.parent / "returns" / "fit.npz")
    y = torch.tensor(raw["truth"], dtype=torch.float32)
    split, order = blocks(raw["sizes"])
    for arm in m.ARMS:
        for mode in d.MODES:
            x, owner, prior = features(d.public(raw), m.key(arm, seed), mode)
            role = owner if mode == "whole" else torch.as_tensor(raw["off"])
            residual = mode == "residual"
            all_groups = layout(role, owner)
            norms = m.norm(
                x, y - prior if residual else y, all_groups[0], len(all_groups[1]), targets=p.values
            )
            torch.manual_seed(seed)
            net = network(norms)
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            batches = []
            for rows in split:
                local = torch.unique(owner[rows], return_inverse=True)[1]
                batches.append((x[rows], y[rows], prior[rows], layout(role[rows], local)))
            trace = []
            for ids in order:
                losses = []
                for k in ids:
                    opt.zero_grad(set_to_none=True)
                    loss = objective(net, *batches[k], residual=residual)
                    loss.sum().backward()
                    for part in (net.embed, net.action, net.levels, net.costs):
                        torch.nn.utils.clip_grad_norm_(
                            part.parameters(), 1.0, error_if_nonfinite=True
                        )
                    opt.step()
                    losses.append(loss.detach())
                trace.append(torch.stack(losses).mean(0).tolist())
            if not np.isfinite(trace).all():
                raise ValueError("nonfinite training")
            name = key(arm, mode, seed)
            with (path / (name + ".pt")).open("xb") as file:
                torch.save(
                    dict(
                        norm=norms,
                        parameters=net.state_dict(),
                        tag=name,
                        fit=digest,
                        actor=str(raw["source"][d.d.d.ACTORS.index(m.key(arm, seed))]),
                        history=trace,
                    ),
                    file,
                )
            print(name, round(time.monotonic() - start, 2), trace[-1], flush=True)


def restore(path, raw, arm, mode, seed, digest):
    name = key(arm, mode, seed)
    checkpoint = torch.load(path / (name + ".pt"), weights_only=True)
    if (
        checkpoint["tag"] != name
        or len(checkpoint["history"]) != EPOCHS
        or checkpoint["fit"] != digest
        or checkpoint["actor"] != raw["source"][d.d.d.ACTORS.index(m.key(arm, seed))]
    ):
        raise ValueError("different model")
    net = network(checkpoint["norm"])
    net.load_state_dict(checkpoint["parameters"])
    return net.eval(), checkpoint["history"]


@torch.inference_mode()
def predict(model, x, q, residual):
    level, margin, logit = [
        torch.cat(items)
        for items in zip(*(model.predict(batch) for batch in x.split(2048)), strict=True)
    ]
    if residual:
        level = level + q
        margin = margin + q
    return logit.numpy(), level.numpy(), margin.numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=m.SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit(args.path, d.fit(args.path), args.seed)
