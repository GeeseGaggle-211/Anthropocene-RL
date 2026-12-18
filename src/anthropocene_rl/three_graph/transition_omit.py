"""Withhold each focal program, replacing its training slot at the same nominal strength."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_predict as predict

f, d = predict.f, predict.d
c, p = d.c, d.p
STYLES = p.STYLES
GROUPS = ("narrow", "varied", *STYLES)
TAG = "omission"


def jobs(group):
    if group not in GROUPS:
        raise ValueError("unknown style")
    curriculum = "narrow" if group == "narrow" else "varied"
    return [
        job for job in predict.runs(False) if job.variant == "full" and job.curriculum == curriculum
    ]


def columns(names, style):
    if style not in STYLES:
        raise ValueError("unknown omitted style")
    substitute = p.REPEAT[STYLES.index(style)]
    return [names.index(k if k != style else substitute) for k in d.TREATMENTS["varied"]]


def fingerprint(sha, names, style):
    return d.w.pc.signature(["omit-one-v1", sha, style, columns(names, style)])


class Without(f.Panel):
    def __init__(self, out, style):
        super().__init__(out, False, False)
        self.style = style
        self.primary = self.sha
        self.sha = fingerprint(self.primary, self.names, self.style)

    def slots(self, curriculum):
        if curriculum != "varied":
            raise ValueError("omission uses the varied schedule only")
        return columns(self.names, self.style)


def collect(path, out, style, train, part=0, parts=1):
    b = Without(out, style)
    store = path / "fits" / TAG / style
    target = path / "predictions" / TAG / style
    holdout = None if train else f.Panel(out, False, True)
    if holdout:
        target.mkdir(parents=True, exist_ok=True)
    for job in jobs(style)[part::parts]:
        if train:
            fit = f.fit if job.kind in f.m.ARCHES else predict.ctl.fit
            fit(b, store, job)
        else:
            model = predict.Frozen(store, job, b.sha)
            value = predict.batch(model, holdout)
            np.savez(
                target / (job.name + ".npz"),
                z=value,
                scale=model.scale,
                fit=model.meta["sha256"],
                inspection=holdout.sha,
            )
            print(job.name, value.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--style", nargs="+", choices=STYLES, default=STYLES)
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts or len(set(args.style)) != len(args.style):
        parser.error("invalid shard or repeated style")
    f.setup()
    for style in args.style:
        print("withhold", style, flush=True)
        collect(args.path, args.out, style, not args.infer, args.part, args.parts)
