"""Paired action return readouts on fixed economic states and submitted rival orders."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import order_forecast_data as d

BATCH = 96
EPOCHS = 8
HEADS = ("absolute", "cost")


def arrays(path, split):
    x = d.book.r.arrays(path / (split + ".npz"))
    if str(x["split"]) != split or tuple(x["fields"]) != d.COLUMNS:
        raise ValueError("unknown order forecast source")
    n = len(x["truth"])
    if x["truth"].shape != (n, 2, len(d.COLUMNS)) or not np.isfinite(x["truth"]).all():
        raise ValueError("misaligned job histories")
    if split == "fit" and (len(set(x["owner"])) != 232 or n != 2784):
        raise ValueError("unmatched fit set")
    if split == "held" and (len(set(x["owner"])) != 171 or n != 2052):
        raise ValueError("unmatched decision set")
    if len(np.unique(x["keys"])) != len(x["keys"]):
        raise ValueError("duplicate panel")
    return x


def features(view, z, embedding, *, mute=False):
    if mute and view not in ("rough", "continuous"):
        raise ValueError("no magnitude to remove")
    public = d.visible(z, view, without_magnitude=mute)
    if embedding is None:
        return public
    h = z[embedding]
    if h.shape != (*public.shape[:2], 256) or not np.isfinite(h).all():
        raise ValueError("foreign encoding")
    return torch.tensor(np.concatenate([h, public], -1), dtype=torch.float32)


def center(y):
    return y - y.mean(1, keepdim=True)


def scale(x, y):
    return dict(
        xmean=x.mean((0, 1)),
        xsd=x.flatten(0, 1).std(0).clamp_min(0.01),
        average=y.mean((0, 1)),
        sd=y.flatten(0, 1).std(0).clamp_min(0.01),
        effect=center(y).square().mean((0, 1)).sqrt().clamp_min(0.005),
    )


class Returns(nn.Module):
    """Score either order with the same weights. Choice is external to forecasting."""

    def __init__(self, norms):
        super().__init__()
        for k, z in norms.items():
            self.register_buffer(k, z)
        self.base = nn.Sequential(
            nn.Linear(len(self.xmean), 64), nn.GELU(), nn.Linear(64, 64), nn.GELU()
        )
        self.level = nn.Linear(64, len(d.COLUMNS))
        self.change = nn.Linear(64, len(d.COLUMNS))

    def forward(self, x):
        h = self.base(((x - self.xmean) / self.xsd).clamp(-10, 10))
        return self.level(h), center(self.change(h))

    def predict(self, x):
        a, b = self(x)
        return self.average + self.sd * a, self.effect * b

    def loss(self, x, y):
        a, b = self(x)
        absolute = (a - (y - self.average) / self.sd).square().mean()
        margin = (b - center(y) / self.effect).square().mean()
        return torch.stack([absolute, margin])


def name(arm, seed, mode):
    return f"{arm}_{mode}_{seed}"


def fit_model(x, y, seed, order):
    if seed not in d.SEEDS:
        raise ValueError("not a fitting stream")
    norms = scale(x, y)
    torch.manual_seed(seed)
    model = Returns(norms)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    for indices in order:
        epoch = []
        for ids in indices:
            opt.zero_grad(set_to_none=True)
            values = model.loss(x[ids], y[ids])
            values.mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            epoch.append(values.detach())
        history.append(torch.stack(epoch).mean(0).tolist())
    if not np.isfinite(history).all():
        raise ValueError("training diverged")
    return model, history, norms


def train(folder, declared, seed, *, epochs=EPOCHS, arms=d.ARMS):
    if seed not in d.SEEDS or str(declared["split"]) != "fit":
        raise ValueError("not a fitting stream")
    start = time.perf_counter()
    sha = d.book.checksum(folder / "fit.npz")
    y = torch.tensor(declared["truth"], dtype=torch.float32)
    rng = torch.Generator().manual_seed(73)
    order = [torch.randperm(len(y), generator=rng).split(BATCH) for _ in range(epochs)]
    for arm in arms:
        for mode in d.VIEWS:
            tag = name(arm, seed, mode)
            x = features(mode, declared, d.identifier(arm, seed))
            model, history, norms = fit_model(x, y, seed, order)
            with (folder / (tag + ".pt")).open("xb") as f:
                torch.save(
                    dict(
                        weights=model.state_dict(),
                        tag=tag,
                        labels=d.COLUMNS,
                        norms=norms,
                        fit=sha,
                        history=history,
                    ),
                    f,
                )
            print(tag, round(time.perf_counter() - start, 1), history[-1], flush=True)


def read(folder, tag, digest):
    record = torch.load(folder / (tag + ".pt"), weights_only=True)
    if (
        record["tag"] != tag
        or record["fit"] != digest
        or tuple(record["labels"]) != d.COLUMNS
        or len(record["history"]) != EPOCHS
    ):
        raise ValueError("different action forecast")
    net = Returns(record["norms"])
    net.load_state_dict(record["weights"])
    return net.eval(), record["history"]


def fit_controls(mu, z, y):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor

    center = mu.mean(0)
    stdev = mu.std(0, ddof=1).clip(min=0.01)
    # Same public numerical columns. No learned state representation.
    cols = mu.std(0) > 1e-10
    x = ((mu - center) / stdev).clip(-10, 10)[:, cols]
    obs = ((z - center) / stdev).clip(-10, 10)[:, cols]
    for key, est in (
        ("nearest", KNeighborsRegressor(n_neighbors=1, n_jobs=1)),
        ("ridge", Ridge(alpha=1.0, solver="cholesky")),
        (
            "trees",
            ExtraTreesRegressor(n_estimators=48, random_state=73, min_samples_leaf=2, n_jobs=1),
        ),
    ):
        prediction = est.fit(x, y).predict(obs)
        yield key, prediction.reshape(-1, 2, len(d.COLUMNS))


def controls(fit, held):
    y = fit["truth"].reshape(-1, len(d.COLUMNS)).astype(float)
    for mode in d.VIEWS[1:]:
        mu, z = [
            features(mode, q, None).reshape(len(q["truth"]) * 2, -1).astype(float)
            for q in (fit, held)
        ]
        for key, prediction in fit_controls(mu, z, y):
            yield key + "_" + mode, prediction


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=d.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(args.path, arrays(args.path, "fit"), args.seed)
