"""Do projected input capacities improve estimates of a labor change or input substitution?"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import textile_data as x

d = x.d
q = d.q
f = x.f
VIEWS = ("request", "bands", "capacity")
SIMPLE = ("mean", "nearest", "ridge", "interaction", "trees")
HEADS = ("absolute", "cost")
READOUT = ("fraction", "log_quantity")


def targets(data):
    y = data["details"][..., x.TEXTILE, x.OUTPUT]
    n = data["request"][..., x.TEXTILE]
    if np.any(y < 0) or np.any(n <= 0) or np.any(y > n + 1e-6):
        raise ValueError("invalid textile target")
    return torch.from_numpy(np.stack([(y / n).clip(0, 1), np.log1p(y)], axis=-1)).float()


def inputs(data, view, tag=None):
    if view not in VIEWS:
        raise ValueError("incorrect input condition")
    request = data["request"]
    n, m, _ = request.shape

    def repeat(a):
        return np.broadcast_to(a[:, None, :], (n, m, a.shape[-1]))

    state = repeat(np.concatenate((data["local"], data["people"]), -1))
    if tag:
        state = np.concatenate((state, repeat(data["state_" + tag])), -1)
    opening = np.log1p(data["opening"])
    asks = np.log1p(request)
    ranks = np.log1p(data["rank"])
    bands = np.log1p(data["bands"]).reshape(n, m, -1)
    cap = np.log1p(data["capacity"])
    if view == "request":
        bands = np.zeros_like(bands)
    if view != "capacity":
        cap = np.zeros_like(cap)
    return torch.from_numpy(
        np.concatenate([state, opening, asks, ranks, bands, cap], axis=-1)
    ).float()


def scale(fit, held):
    if fit.ndim != 3 or fit.size(1) != 1 or held.size(2) != fit.size(2):
        raise ValueError("expected one intact training list")
    center = fit[:, 0].mean(0)
    dev = fit[:, 0].std(0, correction=0).clamp_min(0.05)
    return [((v - center) / dev).clamp(-8, 8) for v in (fit[:, 0], held)]


def weights(sizes):
    return torch.repeat_interleave(1.0 / sizes.float(), sizes)


def standardized(y):
    """Use the same training scales for the two outputs in every joint loss."""
    mu, dev = y.mean(0), y.std(0, correction=0).clamp_min(0.01)
    return (y - mu) / dev, mu, dev


def ridge(fit, y, held, w):
    a, b = fit.double(), held.double()
    mu = (y.double() * w[:, None]).sum(0) / w.sum()
    loc = (a * w[:, None]).sum(0) / w.sum()
    a, b = a - loc, b - loc
    lhs = a.T @ (a * w[:, None])
    rhs = a.T @ ((y.double() - mu) * w[:, None])
    beta = torch.linalg.solve(lhs + torch.eye(a.size(1), dtype=torch.float64) * 0.1, rhs)
    return (b @ beta + mu).float()


def crossed(a, flags):
    return torch.cat([a, (a[..., None] * flags[..., None, :]).flatten(-2)], -1)


def flags(data):
    v = np.stack([data["people"][:, 0], *(data["roles"] == k for k in x.t.TARGETS)], -1)
    return torch.from_numpy(v).float()


def regressors(a, b, y, sizes, training_flags, other_flags):
    from sklearn.ensemble import ExtraTreesRegressor

    if a.ndim != 2 or b.ndim != 3 or y.ndim != 2 or len(y) != len(a) or len(a) != int(sizes.sum()):
        raise ValueError("misaligned observations")
    w = weights(sizes)
    shape = (*b.shape[:2], y.size(-1))
    mean = (w[:, None] * y).sum(0) / w.sum()
    result = {"mean": mean.expand(shape)}
    # Each training opening can supply at most one neighbor.
    rows = []
    starts = sizes.cumsum(0) - sizes
    for block in b.flatten(0, 1).split(128):
        distances = torch.cdist(block, a).split(sizes.tolist(), 1)
        near = [z.min(1) for z in distances]
        values, idx = (torch.stack(v, 1) for v in zip(*near, strict=True))
        selected = values.topk(min(len(sizes), 8), largest=False).indices
        rows.append(y[(idx + starts).gather(1, selected)].mean(1))
    result["nearest"] = torch.cat(rows).reshape(shape)
    result["ridge"] = ridge(a, y, b, w)

    ca, cb = crossed(a, training_flags), crossed(b, other_flags[:, None, :])
    result["interaction"] = ridge(ca, y, cb, w)
    model = ExtraTreesRegressor(
        n_estimators=48, min_samples_leaf=5, max_features=0.35, n_jobs=1, random_state=73
    )
    unit, mu, dev = standardized(y)
    model.fit(a.numpy(), unit.squeeze(-1).numpy(), sample_weight=w.numpy())
    estimate = torch.tensor(model.predict(b.flatten(0, 1).numpy()), dtype=torch.float32).reshape(
        shape
    )
    result["trees"] = estimate * dev + mu
    return result


def controls(train, held, view):
    a, b = scale(inputs(train, view), inputs(held, view))
    return regressors(
        a, b, targets(train)[:, 0], torch.from_numpy(train["sizes"]), flags(train), flags(held)
    )


class Predictor(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(width, 96), nn.GELU(), nn.Linear(96, 64), nn.GELU())
        self.level = nn.Linear(64, 2)
        self.cost = nn.Linear(64, 2)

    def forward(self, a):
        h = self.shared(a)
        return self.level(h), self.cost(h)


def center(rows, owner, n):
    sums = rows.new_zeros(n, rows.size(-1)).index_add_(0, owner, rows)
    return rows - (sums / torch.bincount(owner)[:, None])[owner]


def objective(model, rows, y, owner, sizes):
    a, b = model(rows)
    diff = a - y
    point = diff.square().mean(-1)
    change = center(diff, owner, len(sizes)).square().mean(-1)
    cost = center(b - y, owner, len(sizes)).square().mean(-1)
    return (torch.stack([point, change, cost], 1) * weights(sizes)[:, None]).sum(0) / len(sizes)


def fit(train, held, seed, arm, view):
    if seed not in q.SEEDS or arm not in q.ARMS:
        raise ValueError("unregistered training run")
    tag = f"{arm}_joint_{seed}"
    a, b = scale(inputs(train, view, tag), inputs(held, view, tag))
    y, mu, dev = standardized(targets(train)[:, 0])
    torch.manual_seed(seed)
    net = Predictor(a.size(-1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    history = []
    for epoch in q.batches(torch.from_numpy(train["sizes"]), q.BASE.EPOCHS):
        errors = []
        for ix, owner, sizes in epoch:
            losses = objective(net, a[ix], y[ix], owner, sizes)
            opt.zero_grad(set_to_none=True)
            losses.sum().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            errors.append(losses.detach())
        history.append(torch.stack(errors).mean(0).tolist())
    with torch.no_grad():
        estimate, opportunity = net.eval()(b)
    return dict(absolute=estimate * dev + mu, cost=opportunity * dev), history


def run(path, method):
    train, held = [x.r.arrays(path / (k + ".npz")) for k in ("fit", "held")]
    for data, active in [(train, False), (held, True)]:
        x.validate(data, active)
    if set(train["signatures"]) & set(held["signatures"]):
        raise ValueError("repeated request across panels")
    forecasts = {}
    logs = {}
    for view in VIEWS:
        start = time.monotonic()
        if method == "controls":
            predictions = controls(train, held, view)
            for name in SIMPLE:
                if name != "mean" or view == VIEWS[0]:
                    forecasts["mean" if name == "mean" else name + "_" + view] = predictions[
                        name
                    ].numpy()
        else:
            for arm in q.ARMS:
                seed = int(method)
                values, history = fit(train, held, seed, arm, view)
                logs[f"{arm}_{view}_{seed}"] = history
                for head, z in values.items():
                    forecasts[f"{arm}_{view}_{head}_{seed}"] = z.numpy()
        print(view, len(forecasts), round(time.monotonic() - start, 1), flush=True)
    with (path / f"answers-{method}.npz").open("xb") as h:
        np.savez_compressed(
            h,
            methods=np.array(list(forecasts)),
            predictions=np.stack(list(forecasts.values())),
            runs=np.array(list(logs), dtype=str),
            losses=np.array(list(logs.values())),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("method", choices=("controls", *map(str, q.SEEDS)))
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(a.path, a.method)
