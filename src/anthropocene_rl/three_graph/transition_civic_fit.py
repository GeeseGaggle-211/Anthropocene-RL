"""Substitute single-policy edits at native-history openings, keeping every sampled row."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_civic_data as panel
from . import transition_predict as predict
from .transition_supplier_fit import predict_batch

g, f, t = panel.g, panel.f, panel.t
EDIT = "separate"


def substitute(b, extra, columns):
    # Keep the seven original draw positions and all 72 paired-town fitting rows.
    # The column positions on replaced menus now denote the six isolated edits.
    for key in ("hashes", "request", "y", "years"):
        original = b[key][:, columns]
        np.testing.assert_equal(original[extra["index"], 0], extra[key][:, 0])
        original[extra["index"]] = extra[key]
        b[key] = original


class Mixed(f.Panel):
    def __init__(self, out, physical):
        super().__init__(out, physical, False)
        self.primary = self.sha
        self.scale = t.standardizer(self.deltas())
        extra, self.source = panel.load(out, self)
        self.index = extra["index"]
        substitute(self.data, extra, self.slots("varied"))
        self.names = f.data.TREATMENTS["varied"]
        self.sha = g.signature([self.primary, self.source, "replace-native-policy-v1"])
        np.testing.assert_equal(t.standardizer(self.deltas()), self.scale)


def methods(physical):
    return [run for run in predict.runs(physical) if run.variant == "full"]


def fits(physical):
    return [run for run in methods(physical) if run.curriculum == "varied"]


def learn(path, out, physical, part, parts):
    train = Mixed(out, physical)
    for job in fits(physical)[part::parts]:
        fit = f.fit if job.kind in f.m.ARCHES else predict.ctl.fit
        fit(train, path / "fits" / panel.prefix(physical), job)


def scheduled(physical):
    for job in methods(physical):
        yield job.curriculum, job
    for job in fits(physical):
        yield EDIT, job


def label(group, job):
    return f.Run(job.kind, group, job.seed).name


def infer(path, out, physical, part, parts):
    train = Mixed(out, physical)
    base = f.Panel(out, physical, True)
    extra, digest = panel.load(out, base)
    idx = extra["index"]
    edges = [base.edges[k] for k in idx]
    directory = path / "predictions" / panel.prefix(physical)
    directory.mkdir(parents=True, exist_ok=True)
    for group, job in list(scheduled(physical))[part::parts]:
        changed = group == EDIT
        tag = panel.prefix(physical) if changed else f.study(physical)
        net = predict.Frozen(path / "fits" / tag, job, train.sha if changed else train.primary)
        np.testing.assert_equal(net.scale, train.scale)
        z = predict_batch(net, base.data["state"][idx], extra["request"], edges)
        if changed:
            original = predict.batch(net, base)
        else:
            with np.load(
                path / "predictions" / tag / (job.name + ".npz"), allow_pickle=False
            ) as prior:
                if prior["fit"] != net.meta["sha256"] or prior["inspection"] != base.sha:
                    raise ValueError("changed primary forecasts")
                original = prior["z"]
        if not np.isfinite(z).all() or not np.isfinite(original).all():
            raise ValueError("invalid predicted state")
        np.testing.assert_allclose(z[:, 0], original[idx, 0], atol=3e-5, rtol=1e-5)
        # Same local requests can occur in distinct joint profiles.
        for j, row in enumerate(extra["hashes"]):
            first = np.unique(row, return_index=True, return_inverse=True)
            same = first[1][first[2]]
            np.testing.assert_allclose(z[j], z[j, same], rtol=1e-5, atol=3e-5)
            z[j] = z[j, same]
        name = label(group, job)
        np.savez(
            directory / (name + ".npz"),
            z=z,
            original=original,
            fit=net.meta["sha256"],
            inspection=base.sha,
            source=digest,
        )
        print(tag, name, z.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "predict"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    f.setup()
    for mode in (False, True):
        (learn if args.stage == "fit" else infer)(args.path, args.out, mode, args.part, args.parts)
