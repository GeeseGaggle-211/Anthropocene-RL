"""Measure how equal weight per opening changes grouped means and ridge controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import harvest_probe as h
from . import harvest_report as z
from . import opportunity_baselines as base
from . import opportunity_report as r
from .landscape_report import checksum

METHODS = ("mean", "ridge", "interaction")


def fit_ridge(x, y, owner, scale):
    """Joint weighted intercept, unpenalized. Scale is supplied by the reference fit."""
    if (
        len(x) != len(y)
        or len(x) != len(owner)
        or scale.shape != (x.shape[1],)
        or (scale <= 0).any()
        or not scale.isfinite().all()
        or not len(x)
    ):
        raise ValueError("invalid controls")
    w = 1.0 / torch.bincount(owner)[owner, None].double()
    x, y = x.double(), y.double()
    m = (x * w).sum(0) / w.sum()
    intercept = (y * w).sum(0) / w.sum()
    design = (x - m) / scale.double()
    beta = torch.linalg.solve(
        design.T @ (design * w) + 0.1 * torch.eye(x.size(1), dtype=torch.float64),
        design.T @ ((y - intercept) * w),
    )
    return m.float(), scale, beta.float(), intercept.float()


def averages(bins, y, owner, count):
    w = 1.0 / torch.bincount(owner)[owner, None].double()
    response = y.double() * w
    total = w.new_zeros((count, y.size(1))).index_add_(0, bins, response)
    mass = w.new_zeros((count, 1)).index_add_(0, bins, w)
    return torch.where(mass > 0, total / mass.clamp_min(1e-12), response.sum(0) / w.sum()).float()


class Balanced(base.Controls):
    def __init__(self, inputs, targets, columns):
        self.data, self.y, self.names = inputs, targets, columns
        s, a, o = inputs
        self.means = averages(base.strata(s, a, o, columns), targets, o, len(base.d.GOODS) * 16)
        self.ridge = {}
        self.forest = None
        for name, extra in (("ridge", False), ("interaction", True)):
            x = base.design(inputs, columns, extra)
            sd = x.std(0).clamp_min(0.05)
            self.ridge[name] = fit_ridge(x, targets, o, sd)


def controls(path):
    data = torch.load(path / "controls.pt", weights_only=True)
    spec = data["spec"]
    return spec, Balanced(data["inputs"], data["targets"], spec["columns"])


def choices(model, test, sizes, local):
    return {
        ("prior_" if local else "") + k: z.choices(
            sizes, model.predict(test, only=k)[k].numpy(), old=local
        )
        for k in METHODS
    }


def summary(previous, raw):
    truth = previous["truth"].astype(float)
    sizes = previous["sizes"]
    ids = previous["policies"].tolist()
    panels = previous["panels"]
    scores = {}
    if list(raw["policies"]) != [prefix + k for prefix in ("prior_", "") for k in METHODS]:
        raise ValueError("unexpected predictors")
    start = np.cumsum(sizes) - sizes
    for index, name in enumerate(raw["policies"]):
        field = "local" if name.startswith("prior_") else "complete"
        values = truth[:, z.COLUMN[field]]

        def evaluate(data, i, values=values):
            u = data["picks"][i]
            if (u[:, :3] < 12).any() or (u[:, :6] >= sizes[:, None]).any() or (u[:, :6] < 0).any():
                raise ValueError("invalid ranking")
            optimum = np.array([v[12:].max() for v in np.split(values, start[1:])])
            return dict(
                mixed=optimum - values[start + u[:, 0]],
                top3=optimum - values[start[:, None] + u[:, :3]].max(1),
                all=np.maximum.reduceat(values, start) - values[start + u[:, 3]],
            )

        old = ids.index(name)
        initial = evaluate(previous, old)
        new = evaluate(raw, index)
        changes = dict(
            changed=previous["picks"][old, :, 0] != raw["picks"][index, :, 0],
            crew_changed=(previous["crew"][old] != raw["crew"][index]).mean(1),
            bid_changed=(previous["bid"][old] != raw["bid"][index]).mean((1, 2)),
            improved=(initial["mixed"] - new["mixed"]) > 1e-5,
            worsened=(new["mixed"] - initial["mixed"]) > 1e-5,
        )
        scores[name] = {}
        for group in ("all", *z.PANELS):
            select = panels == group if group != "all" else np.ones(len(sizes), bool)
            scores[name][group] = {
                label: z.means({k: v[select] for k, v in data.items()})
                for label, data in (("original", initial), ("balanced", new), ("changes", changes))
            }
    return scores


def run(path, out):
    previous = r.arrays(out / "harvest.npz")
    sizes = previous["sizes"]
    before, local = controls(path)
    fit, spec, _ = h.training(path / "harvest")
    inputs = base.matrices(b for b, _, _ in fit)
    labels = torch.cat([v for _, v, _ in fit])
    if spec["columns"] != before["columns"] or spec["registry"] != before["registry"]:
        raise ValueError("different features")
    for x, y in zip(local.data, inputs, strict=True):
        if not torch.equal(x, y):
            raise ValueError("different ordering")
    counts = torch.bincount(inputs[2])
    del fit
    full = Balanced(inputs, labels, spec["columns"])
    rows = [row for label in z.PANELS for row in h.read(path / "harvest", 83, label)]
    np.testing.assert_array_equal(previous["truth"], torch.cat([q.labels for q in rows]))
    np.testing.assert_array_equal(sizes, [len(q.x) for q in rows])
    test = r.blocks(rows, spec)
    results = choices(local, test, sizes, True) | choices(full, test, sizes, False)
    raw = {
        k: np.stack(v)
        for k, v in zip(("picks", "crew", "bid"), zip(*results.values(), strict=True), strict=True)
    }
    raw["policies"] = np.array(list(results))
    doc = dict(
        source=checksum(out / "harvest.npz"),
        comparison=summary(previous, raw),
        minimum=int(counts.min()),
        maximum=int(counts.max()),
        roots=len(counts),
    )
    with (out / "market-weighting.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "market-weighting.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
