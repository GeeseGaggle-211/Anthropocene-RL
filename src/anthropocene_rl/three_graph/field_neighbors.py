"""Hold the same four production states fixed and change the pairing used by the loss."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import uneven_fields as u

p, d, g, r, c, f = u.p, u.d, u.g, u.r, u.c, u.f
STEPS = ("far", "near")
LOSSES = ("single", "far", "near", "jobs_far", "jobs_near")
VIEWS = ("ledger", "both")
PANELS = ("field", "uneven", "nearby")
WIDTH = 2 * d.STRIDE
PARTS = d.STRIDE // 2
PAIRS = (
    (c.AWAY, c.FARM),
    *((d.h.CHOICES.index(a), d.h.CHOICES.index(b)) for a, b in f.LABOR.values()),
)
FARM = c.J["complete"]


def load(path, seed):
    if seed == 83:
        u.load(path)
        seen = set(r.arrays(p.location(path, 83) / "summary.npz")["keys"])
        for folder, s in [(path.parent / "uneven", 83), *((path, s) for s in d.SEEDS)]:
            file = p.location(folder, s) / "summary.npz"
            if file.exists() and seen & set(r.arrays(file)["keys"]):
                raise ValueError("duplicate earlier public observation")
    elif seed in d.SEEDS:
        d.run(path, seed, None, nearby=True)
    else:
        raise ValueError("unregistered field stream")


def combine(sources):
    if len(set(x["columns"] for x in sources)) != 1:
        raise ValueError("different occupation features")
    groups = []
    start = 0
    for x in sources:
        groups.append(x["groups"] + start)
        start += x["size"]
    return dict(
        names=[file for src in sources for file in src["names"]],
        groups=torch.cat(groups),
        size=start,
        columns=sources[0]["columns"],
        y=torch.cat([src["y"] for src in sources]),
        digest=hashlib.sha256(" ".join(u["digest"] for u in sources).encode()).hexdigest(),
    )


def interleave(x):
    if len(x) % WIDTH:
        raise ValueError("incomplete production group")
    return x.reshape(2, -1, d.STRIDE, *x.shape[1:]).transpose(0, 1).reshape_as(x)


def training(path):
    original = p.load(path.parent / "field", d.SEEDS)
    neighbors = p.load(path, d.SEEDS)
    if len(original["y"]) != len(neighbors["y"]) or len(original["y"]) != 2 * d.h.TRAIN * d.STRIDE:
        raise ValueError("incomplete training")
    data = combine((original, neighbors))
    for name in ("y", "groups"):
        data[name] = interleave(data[name])
    action = p.read(data, ["action"])["action"][data["groups"]].reshape(
        -1, 2, d.STRIDE, d.N, len(d.d.ACTION_NAMES)
    )
    # audit_pair compared every token via its semantic target. In the
    # numerical representation skip endogenous attributes of that target.
    ix = [d.d.ACTION_NAMES.index(k) for k in d.ACTION if k != "pasture_biomass"]
    torch.testing.assert_close(action[:, 0, ..., ix], action[:, 1, ..., ix], atol=0, rtol=0)
    return data


def contrasts(x, kind):
    """Within each original environment form two disjoint pairs."""
    if len(x) % WIDTH or kind not in STEPS:
        raise ValueError("unknown soil pairing")
    v = x.reshape(-1, 2, 2, PARTS, *x.shape[1:])
    if kind == "near":
        return v[:, 1] - v[:, 0]
    return v[:, :, 1] - v[:, :, 0]


def jobs(x):
    y = x[..., FARM].reshape(*x.shape[:-2], g.PLANS, g.BIDS).mean(-1)
    return torch.stack([y[..., i] - y[..., j] for i, j in PAIRS], -1)


def scales(y, spec):
    advantage = p.delta(y)
    moves = torch.cat([contrasts(advantage, k) for k in STEPS], 0)
    groups = jobs(moves)
    effects = moves.flatten(0, -2).square().mean(0).sqrt()
    floor = 0.1 * spec["base"]
    return dict(
        all=effects.maximum(floor).clamp_min(0.1),
        jobs=groups.flatten(0, -2).square().mean(0).sqrt().clamp_min(0.1),
    )


def terms(net, x, y, scale, kind):
    if kind not in LOSSES:
        raise ValueError("unknown training loss")
    absolute, relative = net(x)
    a = (absolute - (y - net.average) / net.sd).square().mean()
    deviation = p.delta(relative) - p.delta(y) / net.base
    losses = [a, deviation.square().mean()]
    if kind != "single":
        change = contrasts(deviation * net.base, kind.split("_")[-1])
        extra = jobs(change) / scale["jobs"] if kind.startswith("jobs_") else change / scale["all"]
        losses.append(extra.square().mean())
    return torch.stack(losses)


def fit(path, data, seed):
    if seed not in d.SEEDS:
        raise ValueError("unregistered optimization")
    y = data["y"]
    owner = data["groups"]
    extra = p.common(data)
    gen = torch.Generator().manual_seed(73)
    schedule = [
        (
            torch.randperm(len(y) // WIDTH, generator=gen)[:, None] * WIDTH + torch.arange(WIDTH)
        ).flatten()
        for _ in range(p.EPOCHS)
    ]
    for arm in d.ARMS:
        name = d.key(arm, seed)
        latent = p.read(data, [name])[name]
        for mode in VIEWS:
            x = p.join(latent, extra, mode)
            spec = p.norms(x, owner, y)
            gain = scales(y, spec)
            for kind in LOSSES:
                tag = p.name(arm, mode, kind, seed)
                start = time.monotonic()
                torch.manual_seed(seed)
                net = p.Readout(spec)
                opt = torch.optim.AdamW(net.parameters(), lr=0.003)
                history = []
                for order in schedule:
                    losses = []
                    for ix in order.split(p.WINDOW * WIDTH):
                        opt.zero_grad(set_to_none=True)
                        values = terms(net, x[owner[ix]], y[ix], gain, kind)
                        values.mean().backward()
                        nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                        opt.step()
                        losses.append(values.detach())
                    history.append(torch.stack(losses).mean(0).tolist())
                if not np.isfinite(history).all():
                    raise ValueError("unstable finite changes")
                with (path / (tag + ".pt")).open("xb") as file:
                    torch.save(
                        dict(
                            name=tag,
                            source=data["digest"],
                            fields=p.FIELDS,
                            weights=net.state_dict(),
                            spec=spec,
                            history=history,
                        ),
                        file,
                    )
                print(tag, round(time.monotonic() - start, 1), history[-1], flush=True)
            del x


def tests(path):
    seen = set()
    panels = []
    for name in PANELS:
        folder = path.parent / name
        summary = r.arrays(p.location(folder, 83) / "summary.npz")
        keys = set(summary["keys"])
        if seen & keys or d.checksum(folder / "83.gz") != str(summary["sha"]):
            raise ValueError("different or repeated physical trials")
        panels.append(p.load(folder, [83]))
        seen |= keys
    for folder in (path.parent / "field", path):
        for seed in d.SEEDS:
            item = r.arrays(p.location(folder, seed) / "summary.npz")
            if d.checksum(folder / f"{seed}.gz") != str(item["sha"]) or seen & set(item["keys"]):
                raise ValueError("overlap between public fit and inspection")
    return panels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("operation", choices=("load", "fit", "controls"))
    parser.add_argument("--seed", type=int, choices=(*d.SEEDS, 83))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.operation == "load":
        load(args.path, args.seed)
    elif args.operation == "fit":
        fit(args.path, training(args.path), args.seed)
    else:
        u.simple.run(args.path, training(args.path), combine(tests(args.path)))
