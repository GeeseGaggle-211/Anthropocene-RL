"""Regress public outcomes, within-menu opportunity costs and their change across soils."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import field_data as d
from . import opportunity_report as r

MODES = ("plain", "summary", "ledger", "outlook", "both")
COMPONENTS = ("counts", "products")
SOURCES = ("within", "paired")
SIZES = (*d.g.f.h.GROUPS, len(d.FIRST))
FIELDS = (*d.g.f.h.FIELDS, *("first_" + k for k in d.FIRST))
WINDOW = 4
BATCH = WINDOW * d.STRIDE
EPOCHS = 8


def location(path, seed, sample=False):
    return path / (("test-" if sample else "grid-") + str(seed))


def load(path, seeds, *, sample=False):
    folders = [location(path, s, sample) for s in seeds]
    summaries = [r.arrays(p / "summary.npz") for p in folders]
    if any(tuple(s["first_columns"]) != d.FIRST for s in summaries):
        raise ValueError("changed harvest categories")
    if any(
        not np.array_equal(v["columns"], summaries[0]["columns"]) or tuple(v["items"]) != d.ITEMS
        for v in summaries
    ):
        raise ValueError("changed field inventory")
    sha = hashlib.sha256()
    names = []
    groups = []
    start = 0
    for folder, summary in zip(folders, summaries, strict=True):
        ix = summary["groups"]
        if set(ix) != set(range(len(summary["keys"]))) or len(set(summary["keys"])) != len(
            summary["keys"]
        ):
            raise ValueError("changed public mapping")
        groups.append(ix + start)
        start += len(summary["keys"])
        names.extend(sorted(folder.glob("block-*.npz")))
        sha.update(d.checksum(folder / "summary.npz").encode())
    if len(names) != sum(int(s["blocks"]) for s in summaries):
        raise ValueError("unmatched opening batches")
    for file in names:
        sha.update(d.checksum(file).encode())
    targets = np.concatenate([np.concatenate([s["truth"], s["first"]], axis=-1) for s in summaries])
    if targets.shape[1:] != (d.N, len(FIELDS)) or not np.isfinite(targets).all():
        raise ValueError("misaligned measured effects")
    return dict(
        names=names,
        groups=torch.from_numpy(np.concatenate(groups)),
        size=start,
        columns=tuple(summaries[0]["columns"]),
        y=torch.from_numpy(targets),
        digest=sha.hexdigest(),
    )


def read(data, items):
    chunks = {k: [] for k in items}
    for file in data["names"]:
        with np.load(file, allow_pickle=False) as z:
            for k in items:
                chunks[k].append(torch.from_numpy(z[k]))
    result = {k: torch.cat(xs) for k, xs in chunks.items()}
    if any(len(a) != data["size"] for a in result.values()):
        raise ValueError("incomplete public records")
    return result


def ledger(state, plan):
    # Marginals and the joint distribution retain heterogeneity lost in
    # a village average. Explicit products are limited to visible exposures.
    s = state[:, None, :].expand(-1, d.N, -1)
    a = plan[:, :, [d.d.ACTION_NAMES.index(k) for k in d.ACTION]]
    land = s[:, :, :10]
    work = plan[
        :,
        :,
        [d.d.ACTION_NAMES.index(k) for k in ("Farmer", "Herder", "Fisher", "Gatherer", "expand")],
    ]
    return torch.cat([s, a, (land[..., None] * work[:, :, None, :]).flatten(2)], -1)


def summary(local):
    # The 10 marginal counts, 25 joint counts and 50 products are the
    # only differences from the ledger. Coarse terrain means remain.
    z = torch.zeros_like(local)
    z[:, :, 35:-50] = local[:, :, 35:-50]
    return z


def common(data):
    parts = read(data, ["compact", "action", "outlook"])
    return ledger(parts["compact"], parts["action"]), parts["outlook"]


def join(embedding, extra, mode):
    if mode not in (*MODES, *COMPONENTS):
        raise ValueError("unknown visibility")
    local, estimate = extra
    x = local if mode in ("ledger", "both") else torch.zeros_like(local)
    if mode in ("summary", *COMPONENTS):
        x = summary(local)
        if mode == "counts":
            x[:, :, :35] = local[:, :, :35]
        elif mode == "products":
            x[:, :, -50:] = local[:, :, -50:]
    y = estimate if mode in ("outlook", "both") else torch.zeros_like(estimate)
    return torch.cat([embedding, x, y], -1)


def delta(y):
    return y - y.mean(-2, keepdim=True)


def shift(advantage):
    """Change of the relative return of every proposal across the two matched openings."""
    # 12 adjacent cases in a root. The two panels have the same six species/skill rows.
    if advantage.ndim != 3 or len(advantage) % d.STRIDE or advantage.shape[1] != d.N:
        raise ValueError("unpaired soil contrast")
    blocks = advantage.reshape(-1, 2, d.STRIDE // 2, d.N, advantage.size(-1))
    return blocks[:, 1] - blocks[:, 0]


def norms(x, owner, y):
    if len(owner) != len(y) or not (x.ndim == y.ndim == 3):
        raise ValueError("unmatched public and realized decisions")
    # Weight aliases according to their frequency in the fitting panel.
    count = torch.bincount(owner, minlength=len(x)).float()[:, None]
    m = (x.mean(1) * count).sum(0) / len(owner)
    v = (((x - m).square().mean(1)) * count).sum(0) / len(owner)
    c = delta(y)
    base = c.square().mean((0, 1)).sqrt().clamp_min(0.01)
    effect = shift(c).flatten(0, -2).square().mean(0).sqrt().maximum(0.1 * base).clamp_min(0.1)
    return dict(
        mu=m,
        std=v.sqrt().clamp_min(0.015),
        average=y.mean((0, 1)),
        sd=y.flatten(0, 1).std(0).clamp_min(0.01),
        base=base,
        effect=effect,
    )


class Readout(nn.Module):
    def __init__(self, spec):
        super().__init__()
        for name, x in spec.items():
            self.register_buffer(name, x)
        self.layers = nn.Sequential(
            nn.Linear(len(self.mu), 64), nn.GELU(), nn.Linear(64, 64), nn.GELU()
        )
        self.level = nn.Linear(64, len(FIELDS))
        self.relative = nn.ModuleList(nn.Linear(64, n) for n in SIZES)
        if sum(SIZES) != len(FIELDS):
            raise ValueError("changed outcome groups")

    def forward(self, x):
        a = self.layers(((x - self.mu) / self.std).clamp(-10, 10))
        return self.level(a), torch.cat([head(a) for head in self.relative], -1)

    def predict(self, x):
        absolute, relative = self(x)
        return self.average + absolute * self.sd, delta(relative) * self.base

    def losses(self, x, y):
        absolute, relative = self(x)
        a = (absolute - (y - self.average) / self.sd).square().mean()
        residual = delta(relative) - delta(y) / self.base
        b = residual.square().mean()
        c = (shift(residual) * self.base / self.effect).square().mean()
        return torch.stack([a, b, c])


def name(arm, mode, contrast, seed):
    return f"{arm}_{mode}_{contrast}_{seed}"


def fit(path, data, seed, *, epochs=EPOCHS, arms=d.ARMS, destination=None, components=False):
    if seed not in d.SEEDS:
        raise ValueError("fit stream")
    root = destination or path
    extra = common(data)
    y = data["y"]
    owner = data["groups"]
    gen = torch.Generator().manual_seed(73)
    base = torch.arange(d.STRIDE)
    schedule = [
        (torch.randperm(len(y) // d.STRIDE, generator=gen)[:, None] * d.STRIDE + base).flatten()
        for _ in range(epochs)
    ]
    start = time.perf_counter()
    for arm in arms:
        k = d.key(arm, seed)
        embedding = read(data, [k])[k]
        for mode in COMPONENTS if components else MODES:
            x = join(embedding, extra, mode)
            spec = norms(x, owner, y)
            for contrast in ("paired",) if components else SOURCES:
                key = name(arm, mode, contrast, seed)
                torch.manual_seed(seed)
                net = Readout(spec)
                optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
                history = []
                for indices in schedule:
                    losses = []
                    for ix in indices.split(BATCH):
                        optimizer.zero_grad(set_to_none=True)
                        values = net.losses(x[owner[ix]], y[ix])
                        terms = 3 if contrast == "paired" else 2
                        values[:terms].mean().backward()
                        nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                        optimizer.step()
                        losses.append(values.detach())
                    history.append(torch.stack(losses).mean(0).tolist())
                if not np.isfinite(history).all():
                    raise ValueError("unstable field fit")
                with (root / (key + ".pt")).open("xb") as file:
                    torch.save(
                        dict(
                            name=key,
                            source=data["digest"],
                            fields=FIELDS,
                            weights=net.state_dict(),
                            spec=spec,
                            history=history,
                        ),
                        file,
                    )
                print(key, round(time.perf_counter() - start, 1), history[-1], flush=True)
            del x


def restore(path, key, digest):
    raw = torch.load(path / (key + ".pt"), weights_only=True)
    if raw["name"] != key or raw["source"] != digest or tuple(raw["fields"]) != FIELDS:
        raise ValueError("mismatched soil study")
    net = Readout(raw["spec"])
    net.load_state_dict(raw["weights"])
    return net.eval(), raw["history"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=d.SEEDS, required=True)
    parser.add_argument(
        "--components", type=Path, help="Fit paired count/product controls in this directory."
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit(
        args.path,
        load(args.path, d.SEEDS),
        args.seed,
        destination=args.components,
        components=args.components is not None,
    )
