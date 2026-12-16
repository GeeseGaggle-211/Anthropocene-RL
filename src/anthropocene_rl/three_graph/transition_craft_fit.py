"""Fit on the singleton and double interventions, leaving the triple off the fitting menu."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_craft_data as data
from . import transition_predict as predict
from . import transition_supplier_fit as shared

f, t, d, c, w, crafts = data.f, data.t, data.d, data.c, data.w, data.crafts
PRIMARY = len(crafts.p.HELD)
FACTOR = [0, *range(PRIMARY, len(crafts.UNION))]
MIX = "crafts"
PREVIOUS = "decision"


class Panel(f.Panel):
    def __init__(self, out):
        super().__init__(out, False, False)
        self.original = self.sha
        self.reference = t.standardizer(self.deltas())
        extra, checksum = data.load(out, self)
        b = self.data
        i = extra["index"]
        towns = np.flatnonzero(self.town)
        order = np.r_[np.repeat(i, 2), towns]
        columns = super().slots("varied")
        self.map_count = len(i)
        self.names = d.TREATMENTS["varied"]
        self.data = {k: b[k][order] for k in ("key", "owner", "state", "opening", "scheduled")}
        for k in ("hashes", "request", "years", "y"):
            arr = b[k][order[:, None], columns]
            arr[1 : 2 * len(i) : 2] = extra[k]
            self.data[k] = arr
        self.n = len(order)
        self.town = self.town[order]
        self.edges = [self.edges[j] for j in order]
        self.units = t.units(self.data["opening"], self.data["scheduled"], self.horizons, False)
        self.sha = w.pc.signature([self.original, checksum, "factor-training-v1"])
        if (
            self.map_count != 1211
            or self.town.sum() != 72
            or any(not k.startswith(("73-", "79-")) for k in self.data["key"])
        ):
            raise ValueError("changed training split")

    def samples(self, seed):
        chosen = super().samples(seed)
        generator = np.random.default_rng(seed)
        expected = generator.choice(self.map_count, (f.STEPS, f.BATCH - 4))
        np.testing.assert_equal(chosen[:, :-4] // 2, expected)
        np.testing.assert_equal(
            chosen[:, -4:] - 2 * self.map_count, generator.choice(72, (f.STEPS, 4))
        )
        return chosen

    def supervision(self, curriculum):
        if curriculum != "varied":
            raise ValueError("unexpected program")
        return (self.deltas() / self.reference).astype(np.float32), self.reference


def train(path, out, part, parts):
    panel = Panel(out)
    for run in shared.runs()[part::parts]:
        method = f.fit if run.kind in f.m.ARCHES else predict.ctl.fit
        method(panel, path / "fits" / MIX, run)


def methods():
    for run in predict.runs(False):
        if run.variant == "full":
            yield PREVIOUS, run
    for run in shared.runs():
        yield MIX, run


def union(panel, extra, name):
    return np.concatenate((panel.data[name][extra["index"]], extra[name][:, 1:]), axis=1)


def evaluate(path, out, part, parts):
    base = f.Panel(out, False, True)
    supplemental, digest = data.load(out, base)
    i = supplemental["index"]
    orders = union(base, supplemental, "request")
    states = base.data["state"][i]
    edges = [base.edges[k] for k in i]
    train = Panel(out)
    directory = path / "predictions" / MIX
    directory.mkdir(exist_ok=True, parents=True)
    for group, run in list(methods())[part::parts]:
        frozen = predict.Frozen(
            path / "fits" / group, run, train.sha if group == MIX else train.original
        )
        np.testing.assert_equal(frozen.scale, train.reference)
        values = shared.predict_batch(frozen, states, orders, edges)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite forecasts")
        if group == PREVIOUS:
            with np.load(
                path / "predictions" / PREVIOUS / (run.name + ".npz"), allow_pickle=False
            ) as source:
                if source["fit"] != frozen.meta["sha256"] or source["inspection"] != base.sha:
                    raise ValueError("different primary input")
                np.testing.assert_allclose(
                    values[:, :PRIMARY], source["z"][i], rtol=1e-5, atol=3e-5
                )
        np.savez(
            directory / (group + "-" + run.name + ".npz"),
            z=values,
            weights=frozen.meta["sha256"],
            source=digest,
        )
        print(group, run.name, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    a.add_argument("--mode", choices=("train", "predict"), required=True)
    args = a.parse_args()
    if not 0 <= args.part < args.parts:
        a.error("invalid partition")
    f.setup()
    method = train if args.mode == "train" else evaluate
    method(args.path, args.out, args.part, args.parts)
