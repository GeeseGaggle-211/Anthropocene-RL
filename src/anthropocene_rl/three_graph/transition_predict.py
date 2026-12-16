"""Run frozen public predictors and retain the full forecast tensor for paired scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import transition_controls as ctl

f = ctl.f
m = f.m
d = f.data
t = f.t
MEAN = "attention-average"


def runs(physical):
    yield from ctl.controls()
    yield from f.neural(physical)


def paired(physical):
    for seed in f.SEEDS:
        for condition in d.TREATMENTS:
            yield f.Run(MEAN, condition, seed)


class Frozen:
    def __init__(self, directory, run, sha):
        if not f.complete(directory, run, sha):
            raise ValueError(f"not fitted: {run.name}")
        self.run = run
        self.meta = json.loads((directory / (run.name + ".json")).read_text())
        path = directory / self.meta["file"]
        if run.kind in m.ARCHES:
            bundle = torch.load(path, map_location="cpu", weights_only=True)
            self.scale = bundle["scale"].numpy()
            self.net = m.Network(run.kind, self.scale.shape[0])
            self.net.load_state_dict(bundle["weights"])
            self.net.eval()
        else:
            with np.load(path, allow_pickle=False) as store:
                self.control = dict(store)
            self.scale = self.control["scale"]
            self.net = None

    @torch.no_grad()
    def score(self, x, edges):
        if self.net is None:
            return ctl.predict(self.control, x)
        links = m.batch_edges(edges, x.shape[1]) if self.net.graph else None
        return self.net(torch.from_numpy(x), links).numpy()


def batch(model, panel):
    if not panel.inspection:
        raise ValueError("expected inspection split")
    scores = []
    b = panel.data
    for start in range(0, panel.n, 8):
        take = slice(start, start + 8)
        inputs = m.assemble(
            b["state"][take], b["request"][take], outlook=model.run.variant != "no-preview"
        )
        scores.append(model.score(inputs, panel.edges[take]))
    y = np.concatenate(scores, axis=0)
    fixed = np.flatnonzero(panel.town & ~b["switched"])
    later = np.flatnonzero(b["switched"])
    if not np.array_equal(b["key"][fixed], b["key"][later]) or not np.allclose(
        y[fixed], y[later], atol=1e-5, rtol=1e-5
    ):
        raise ValueError("hidden supplier future influenced prediction")
    # Eliminate floating point noise on duplicates caused by different GEMM batch sizes.
    y[later] = y[fixed]
    if not np.isfinite(y).all():
        raise FloatingPointError(model.run.name)
    return y


def freeze(path, out, physical, part, parts):
    tag = f.study(physical)
    inspection = f.Panel(out, physical, True)
    fit_hash = d.c.read(out / (tag + "-fit.json.gz"))["sha256"]
    storage = path / "predictions" / tag
    storage.mkdir(parents=True, exist_ok=True)
    for run in list(runs(physical))[part::parts]:
        model = Frozen(path / "fits" / tag, run, fit_hash)
        value = batch(model, inspection)
        np.savez(
            storage / (run.name + ".npz"),
            z=value,
            scale=model.scale,
            fit=model.meta["sha256"],
            inspection=inspection.sha,
        )
        print(tag, run.name, value.shape, flush=True)


def supported(run, z):
    if run.variant == "next":
        z = z.copy()
        z[:, :, 1:] = np.nan
    return z


def results(path, panel):
    """Scores in standardized units. The mean of the two encoders is fixed at 50/50."""
    tag = f.study(panel.physical)
    source = path / "predictions" / tag
    active = None

    def read(run):
        with np.load(source / (run.name + ".npz"), allow_pickle=False) as row:
            meta = json.loads((path / "fits" / tag / (run.name + ".json")).read_text())
            if row["fit"] != meta["sha256"] or row["inspection"] != panel.sha:
                raise ValueError("unpaired artifacts")
            return row["z"], row["scale"]

    for run in runs(panel.physical):
        z, scale = read(run)
        if active is None:
            active = scale
            yield f.Run("persistence", "common", 0), np.zeros_like(z), scale
        if not np.array_equal(active, scale):
            raise ValueError("different standardizers")
        yield run, supported(run, z), scale
    for run in paired(panel.physical):
        values = [read(f.Run(k, run.curriculum, run.seed))[0] for k in ("transformer", "graph")]
        yield run, (values[0] + values[1]) * 0.5, active


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--calendar", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    f.setup()
    freeze(args.path, args.out, args.calendar, args.part, args.parts)
