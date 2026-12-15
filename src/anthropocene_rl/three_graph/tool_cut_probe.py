"""Fixed, exposed and matched training on the same staff and public state representations."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import textile_probe as old
from . import tool_cut_data as source

x = old.x
VARIANTS = ("intact", "exposed", "paired")
ANCHORS = ("zero", "midpoint")
LOSSES = ("square", "absolute")
PAIRS = ((0, 1), (0, 2), (0, 0), (1, 0), (2, 0))
CHECKS = ("removed", "quarter", "self", "restore", "increase")
LEVELS = ("intact", "removed", "quarter")


def thin(data):
    return {k: v[:, :1] if k in source.CHANGES else v for k, v in data.items()}


def pairs(v, fit):
    endpoints = [(0, 1)] if fit else PAIRS
    if v.ndim != 3 or v.size(1) != (2 if fit else 3):
        raise ValueError("unexpected endpoints")
    a, b = zip(*endpoints, strict=True)
    return v[:, list(a)], v[:, list(b)]


def as_pair(v, fit):
    a, b = pairs(v, fit)
    return torch.cat((a, b - a), -1)


def fixed(data, fit, kind):
    counts = data["request"][:, :, x.TEXTILE]
    if kind == "midpoint":
        projected = data["bands"][:, :, x.f.BANDS.index("Cloth"), :2].mean(-1)
    elif kind == "optimistic":
        projected = data["capacity"][..., -1]
    elif kind == "zero":
        projected = np.zeros_like(counts)
    else:
        raise ValueError("unknown basis")
    fraction = torch.from_numpy(np.clip(projected / counts, 0, 1))[..., None]
    a, b = pairs(fraction, fit)
    return b - a


def levels(train, held, view, tag=None):
    fit = old.inputs(train, view, tag)
    inspect = old.inputs(held, view, tag)
    a, b = old.scale(fit.reshape(-1, 1, fit.size(-1)), inspect)
    return a.reshape_as(fit), b


def difference(train, held, view, tag=None):
    return old.scale(
        as_pair(old.inputs(train, view, tag), True), as_pair(old.inputs(held, view, tag), False)
    )


def joint_loss(model, rows, target, owner, sizes, paired):
    a, b = model(rows)
    diff = a - target

    def relative(e):
        return torch.stack([old.center(v, owner, len(sizes)) for v in e.unbind(1)], 1)

    terms = [
        diff.square().mean((1, 2)),
        relative(diff).square().mean((1, 2)),
        relative(b - target).square().mean((1, 2)),
    ]
    if paired:
        terms.append((diff[:, 1] - diff[:, 0]).square().mean(1))
    return (torch.stack(terms, 1) * old.weights(sizes)[:, None]).sum(0) / len(sizes)


def update(model, sizes, loss):
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    for epoch in old.q.batches(sizes, old.q.BASE.EPOCHS):
        per = []
        for index, owner, count in epoch:
            opt.zero_grad(set_to_none=True)
            err = loss(index, owner, count)
            err.sum().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            per.append(err.detach().sum())
        history.append(float(torch.stack(per).mean()))
    model.eval()
    return history


def paired_models(train, held, view, arm, seed):
    sizes = torch.from_numpy(train["sizes"])
    a, b = levels(train, held, view, f"{arm}_joint_{seed}")
    y = old.targets(train)
    unit, mu, dev = old.standardized(y.flatten(0, 1))
    target = unit.reshape_as(y)
    for name in VARIANTS[1:]:
        torch.manual_seed(seed)
        model = old.Predictor(a.size(-1))

        def loss(ix, owner, count, model=model, paired=(name == "paired")):
            return joint_loss(model, a[ix], target[ix], owner, count, paired)

        trace = update(model, sizes, loss)
        with torch.no_grad():
            level, cost = model(b)
        yield name, dict(absolute=level * dev + mu, cost=cost * dev), trace


def changes(train):
    # Scale the same physical change in both anchored and unanchored fits.
    y = old.targets(train)[:, :, 0]
    return (y[:, 1] - y[:, 0])[:, None]


def direct(train, held, view, arm, seed):
    sizes = torch.from_numpy(train["sizes"])
    a, b = difference(train, held, view, f"{arm}_joint_{seed}")
    y = changes(train)
    scale = y.std(correction=0).clamp_min(0.01)
    for mode in ANCHORS:
        target = (y - fixed(train, True, mode)[:, 0].float()) / scale
        anchor = fixed(held, False, mode)
        for criterion in LOSSES:
            torch.manual_seed(seed)
            model = nn.Sequential(
                nn.Linear(a.size(-1), 96), nn.GELU(), nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 1)
            )

            def loss(ix, owner, count, model=model, target=target, criterion=criterion):
                diff = (model(a[ix]) - target[ix]).squeeze(1)
                row = diff.square() if criterion == "square" else diff.abs()
                return (row * old.weights(count)).sum() / len(count)

            trace = update(model, sizes, loss)
            with torch.no_grad():
                yield f"{mode}_{criterion}", (anchor + scale * model(b)).squeeze(-1), trace


def neural(train, held, view, arm, seed):
    base, history = old.fit(thin(train), held, seed, arm, view)

    def name(stage, part):
        return f"{arm}_{view}_{stage}_{part}_{seed}"

    for head, values in base.items():
        yield "levels", name("intact", head), values, [float(sum(row)) for row in history]
    for variant, outputs, trace in paired_models(train, held, view, arm, seed):
        for head, values in outputs.items():
            yield "levels", name(variant, head), values, trace
    for variant, values, trace in direct(train, held, view, arm, seed):
        yield "changes", name("direct", variant), values, trace


def simple(train, held, view):
    for kind, v in old.controls(thin(train), held, view).items():
        yield "levels", f"{kind}_{view}_intact", v, []
    a, b = levels(train, held, view)
    sizes = torch.from_numpy(train["sizes"])
    flags, seen = old.flags(train), old.flags(held)
    result = old.regressors(
        a.flatten(0, 1),
        b,
        old.targets(train).flatten(0, 1),
        2 * sizes,
        flags.repeat_interleave(2, dim=0),
        seen,
    )
    for kind, v in result.items():
        yield "levels", f"{kind}_{view}_exposed", v, []
    a, b = difference(train, held, view)
    for mode in ANCHORS:
        y = changes(train) - fixed(train, True, mode)[:, 0].float()
        anchor = fixed(held, False, mode)
        for kind, v in old.regressors(a, b, y, sizes, flags, seen).items():
            yield "changes", f"{kind}_{view}_direct_{mode}", (anchor + v).squeeze(-1), []


def fit(path, method):
    if method not in ("controls", *map(str, old.q.SEEDS)):
        raise ValueError("unregistered practice run")
    train, held = source.read(path)
    scores = {"levels": {}, "changes": {}}
    traces = {}
    for view in old.VIEWS:
        start = time.monotonic()
        for arm in ["controls"] if method == "controls" else old.q.ARMS:
            z = (
                simple(train, held, view)
                if arm == "controls"
                else neural(train, held, view, arm, int(method))
            )
            for family, tag, v, trace in z:
                if not v.isfinite().all() or tag in scores[family]:
                    raise ValueError("missing or repeated prediction")
                scores[family][tag] = v.numpy()
                if trace:
                    traces[tag] = trace
            print(method, view, arm, round(time.monotonic() - start, 2), flush=True)
    batch = dict(runs=np.array(list(traces)), history=np.asarray(list(traces.values())))
    for split in ("fit", "held"):
        batch[split] = x.d.d.core.checksum(path / (split + ".npz"))
    for family, record in scores.items():
        batch[family + "_names"] = np.array(list(record))
        batch[family] = np.stack(list(record.values()))
    with (path / f"predictions-{method}.npz").open("xb") as out:
        np.savez_compressed(out, **batch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("method", choices=("73", "79", "controls"))
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit(a.path, a.method)
