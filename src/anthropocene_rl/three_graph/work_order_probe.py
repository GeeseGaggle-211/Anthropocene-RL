"""Fitted transfer readouts on frozen pooled actor features and matched simple controls."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import work_order_data as d
from .model import total

VARIANTS = ("state", "order", "local", "averaged")
SEEDS = d.p.d.TRAINING
ARMS = d.p.a.base.ARMS
BASE = d.p.a.base


def check(raw, held):
    n = len(raw["sizes"])
    starts = int(raw["sizes"].sum())
    count = 5 if held else 2
    if (
        tuple(raw["fields"]) != d.d.FIELDS
        or tuple(raw["conditions"]) != d.orders.LISTS[:count]
        or raw["truth"].shape != (starts, count, len(d.d.FIELDS))
        or raw["links"].shape != (starts, count, len(d.QUANTITIES) * len(d.RELATIONS))
        or raw["people"].shape != (starts, 7 + 4 * len(raw["names"]))
        or min(raw["sizes"]) < 2
        or len(raw["roles"]) != starts
        or len(set(zip(raw["panel"], raw["time"], raw["owner"], raw["stream"], strict=True))) != n
        or not set(raw["stream"]) <= ({83} if held else set(SEEDS))
        or any(not np.isfinite(x).all() for x in raw.values() if x.dtype.kind == "f")
    ):
        raise ValueError("invalid conditional data")
    # Training splits have two independent streams using a shared logical
    # time/owner key. Split is part of the identity at serialization.
    if np.any(raw["links"][:, 1]):
        raise ValueError("work leaked into cancelled condition")
    begin = np.r_[0, raw["sizes"].cumsum()[:-1]]
    if np.any(np.add.reduceat(raw["people"][:, 0], begin) != 1):
        raise ValueError("each crew must have a single source")


def inputs(raw, tag):
    y = torch.from_numpy(raw["truth"])
    sizes = torch.as_tensor(raw["sizes"])
    owner = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    c = raw["links"]
    links = torch.from_numpy(c)
    group = (total(links, owner, len(sizes)) / sizes[:, None, None])[owner]
    act = torch.from_numpy(raw["order_" + tag])
    state = torch.from_numpy(raw["state_" + tag])
    people = torch.from_numpy(raw["people"])
    x = torch.cat(
        [torch.cat([state, people], 1)[:, None].expand(-1, y.size(1), -1), act, links], -1
    )
    z = torch.cat([x[:, :, : -links.size(2)], group], -1)
    return dict(
        x=x,
        pooled=z,
        y=center(y, owner, sizes),
        owners=owner,
        sizes=sizes,
        start=x.size(2) - links.size(2) - act.size(2),
        links=links.size(2),
    )


def center(y, index, sizes):
    return y - (total(y, index, len(sizes)) / sizes[:, None, None])[index]


def scales(data):
    x = data["x"]
    return dict(
        mean=x.mean((0, 1)),
        spread=x.std((0, 1), correction=0).clamp_min(0.05),
        scale=data["y"].std((0, 1), correction=0).clamp_min(0.005),
    )


def normalize(data, spec, variant):
    x = data["pooled" if variant == "averaged" else "x"]
    z = ((x - spec["mean"]) / spec["spread"]).clamp(-8, 8)
    if variant == "state":
        z[:, :, data["start"] :] = 0
    elif variant == "order":
        z[:, :, -data["links"] :] = 0
    elif variant not in VARIANTS:
        raise ValueError("unknown information set")
    return z


def batches(sizes, epochs, batch=8):
    gen = torch.Generator().manual_seed(73)
    chunks = torch.arange(int(sizes.sum())).split(sizes.tolist())
    for _ in range(epochs):
        order = torch.randperm(len(sizes), generator=gen)
        samples = []
        for row in order.split(batch):
            n = sizes[row]
            samples.append(
                (
                    torch.cat([chunks[i] for i in row]),
                    torch.repeat_interleave(torch.arange(len(row)), n),
                    n,
                )
            )
        yield samples


def fit(train, held, seed, variant, order):
    spec = scales(train)
    x = normalize(train, spec, variant)
    target = train["y"] / spec["scale"]
    torch.manual_seed(seed)
    model = BASE.layer(x.size(2), 96, target.size(2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    for epoch in order:
        losses = []
        for ids, owner, n in epoch:
            z = center(model(x[ids]), owner, n)
            error = (z - target[ids]).square().mean((1, 2))
            loss = (error / n[owner]).sum() / len(n)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
    with torch.no_grad():
        result = model(normalize(held, spec, variant)) * spec["scale"]
        pred = center(result, held["owners"], held["sizes"])
    return pred.numpy(), history


def run(path, seed):
    train = d.core.r.arrays(path / "fit.npz")
    held = d.core.r.arrays(path / "held.npz")
    check(train, False)
    check(held, True)
    train_readouts(path, seed, train, held)


def train_readouts(path, seed, train, held):
    """Use the same information sets and paired minibatches for each outcome panel."""
    for key in ("names", "links_schema", "fields"):
        np.testing.assert_array_equal(train[key], held[key])
    order = list(batches(torch.tensor(train["sizes"]), BASE.EPOCHS))
    names = []
    scores = []
    loss = []
    for arm in ARMS:
        key = f"{arm}_joint_{seed}"
        a, b = inputs(train, key), inputs(held, key)
        for variant in VARIANTS:
            t0 = time.monotonic()
            prediction, curve = fit(a, b, seed, variant, order)
            names.append(f"{arm}_{variant}_{seed}")
            scores.append(prediction)
            loss.append(curve)
            print(names[-1], round(time.monotonic() - t0, 2), curve[-1], flush=True)
    with (path / f"scores-{seed}.npz").open("xb") as f:
        np.savez_compressed(
            f,
            methods=np.array(names),
            forecast=np.stack(scores),
            history=np.array(loss),
            fit=d.core.checksum(path / "fit.npz"),
            held=d.core.checksum(path / "held.npz"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.seed)
