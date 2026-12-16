"""Exogenous comparison policies fitted on the identical restricted historical roots."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import dagger_data as d
from . import transition_controls as control

STAGES = ("varied", "expanded")


@dataclass(frozen=True)
class Simple:
    stage: str
    kind: str
    seed: int

    @property
    def name(self):
        return f"{self.stage}-{self.kind}-{self.seed}"


def runs(stage):
    if stage not in STAGES:
        raise ValueError(stage)
    return [
        Simple(stage, kind, seed)
        for kind in control.BASELINES
        for seed in (d.f.SEEDS if kind == "trees" else d.f.SEEDS[:1])
    ]


def records(out, stage):
    old = d.old("fit")
    panels = [old]
    if stage == "expanded":
        panels.extend(d.visits(out, "rotation", wave) for wave in d.WAVES)
    elif stage != "varied":
        raise ValueError(stage)
    return panels, d.scale(old)


def data(panels, rms):
    rows = []
    for j, q in enumerate(panels):
        q.check("fit")
        share = 1 if len(panels) == 1 else 0.5 if j == 0 else 0.5 / (len(panels) - 1)
        valid = q.valid()
        weights = np.where(q.town, 0.25 / q.town.sum(), 0.75 / (~q.town).sum()) * share
        effective = weights / valid.sum(1)
        x = d.m.assemble(q.b["state"], q.b["request"])
        z = (q.deltas() / rms).astype(np.float32)
        rows.append((x[valid], z[valid], np.repeat(effective, valid.sum(1))))
    x, z, w = [np.concatenate(col) for col in zip(*rows, strict=True)]
    np.testing.assert_allclose(w.sum(), 1.0)
    # The control's flattening is by order. Give each menu equal mass within its stratum.
    return x[:, None], z[:, None], w * len(w)


def location(path, run):
    file = path / "simple" / (run.name + ".npz")
    return file, file.with_suffix(".json.gz")


def load(path, run):
    file, meta = location(path, run)
    info = d.c.read(meta)
    if info["sha256"] != d.f.data.digest(file) or info["run"] != run.name:
        raise ValueError("stale simple control")
    mapper = d.read_array(file)
    return mapper, info


def fit(path, out, stage):
    panels, rms = records(out, stage)
    sources = [q.origin for q in panels]
    batch = None
    for job in runs(stage):
        file, meta = location(path, job)
        if meta.exists():
            if load(path, job)[1]["sources"] != sources:
                raise ValueError("changed control data")
            continue
        if batch is None:
            batch = data(panels, rms)
        print("fitting", job.name, batch[0].shape[0], "orders", flush=True)
        bundle, size = control.estimate(*batch, job.kind, job.seed)
        d.save_array(file, **bundle, scale=rms)
        d.c.dump(
            meta, dict(run=job.name, sources=sources, sha256=d.f.data.digest(file), size=int(size))
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    args = parser.parse_args()
    d.f.setup()
    fit(args.path, args.out, args.stage)


if __name__ == "__main__":
    main()
