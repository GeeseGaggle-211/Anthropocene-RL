"""Assess meal coverage and animals retained, including changes within an identical workforce."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import economic_contrasts as pair
from . import opportunity_report as r
from . import relief_probe as p
from .landscape_report import checksum

d = p.d
c = d.c
CHARGES = np.array(d.CHARGES)
J = d.J
KEPT = (
    "truth",
    "native",
    "by_ask",
    "native_ask",
    "fields",
    "menu",
    "slots",
    "sizes",
    "t",
    "stream",
    "need",
    "wood",
    "population",
    "stock",
    "animals",
    "mixed",
    "pressure",
    "cells",
    "hints",
    "weights",
    "source",
    "inputs",
)
DECISIONS = (
    "gap",
    "animals",
    "consumed",
    "people",
    "wood",
    "imports",
    "second_animals",
    "total_gap",
)
COLUMNS = [J[k] for k in DECISIONS]


def score(y):
    return -y[..., 0, None] + CHARGES * y[..., 1, None]


def rules(raw):
    gap = raw["cells"][:, -2]
    gain, loss = raw["hints"].T
    return dict(
        uniform=np.zeros((len(gap), len(CHARGES))),
        bands=score(np.column_stack([gap, np.ones_like(gap)])),
        rough=score(np.column_stack([np.maximum(0.0, gap - gain), np.maximum(0.0, 1 + loss)])),
    )


@torch.inference_mode()
def predictions(path, fit, held, spec):
    scores = rules(held)
    physical = {}
    curves = {}
    for mode in p.p.d.REGIMES:
        predictions = p.controls(fit, held, spec, mode)
        for k, v in predictions.items():
            scores[k] = score(v)
            physical[k] = v[:, 0:2]
        print("controls", mode, flush=True)
    neural(path, held, scores, physical, curves)
    return dict(
        names=np.array(list(scores)),
        scores=np.stack(list(scores.values())),
        physical=np.array(list(physical)),
        components=np.stack(list(physical.values())),
    ), curves


@torch.inference_mode()
def neural(path, held, scores, physical, curves):
    for name, (arm, mode, seed) in p.p.METHODS.items():
        model, raw = p.restore(path, name, held["source"])
        x, *_ = p.encode(held, p.p.key(arm, seed), mode)
        level, cost, logits = model.predict(x)
        key = f"{arm}_{mode}"
        scores[f"{key}_policy_{seed}"] = logits.numpy()
        if mode != "muted":
            curves[name] = raw["history"]
        if mode in ("choice", "muted"):
            continue
        for kind, response in (("absolute", level), ("cost", cost)):
            tag = f"{key}_{kind}_{seed}"
            z = response.numpy()
            physical[tag] = z[:, :2]
            scores[tag] = score(z)


def forecasts(path, fit, held, spec):
    results, curves = predictions(path, fit, held, spec)
    return {**{k: held[k] for k in KEPT}, **results}, curves


def achieved(y, scores, sizes):
    result = []
    start = 0
    for n in sizes:
        proposals = scores[:, start : start + n]
        active = proposals == proposals.max(1, keepdims=True)
        selected = np.einsum("mnh,nq->mhq", active.astype(float), y[start : start + n])
        result.append(selected / active.sum(1)[..., None])
        start += n
    return np.stack(result)


def groups(raw):
    masks = {k: raw["t"] % 3 == i for i, k in enumerate(("low", "middle", "ample"))}
    masks.update(
        all=np.ones(len(raw["sizes"]), bool),
        single=~raw["mixed"],
        mixed=raw["mixed"],
        mixed_low=raw["mixed"] & masks["low"],
    )
    return {k: v for k, v in masks.items() if v.any()}


def within(raw):
    # Equal weight on each requested staffing. If moving workers is
    # unavailable, its no-change baseline still receives the full comparison.
    x = d.lookup(raw)[:, : len(c.ROLES) * len(c.TARGETS)].reshape(-1, len(c.TARGETS))
    sizes = np.full(len(x), len(c.TARGETS))
    y = raw["truth"][x.ravel()]
    return pair.measures(score(y), raw["scores"][:, x.ravel()], sizes)


def calibration(raw):
    ix, actual = d.responses(raw)
    opening = d.owner(raw)[ix]
    denom = np.column_stack([raw["need"], raw["animals"]])[opening]
    true = actual / denom
    projection = raw["hints"][ix]
    report = {}
    for name, take in groups(raw).items():
        mask = take[opening]
        x = true[mask]
        y = projection[mask]
        report[name] = dict(
            n=len(x),
            mean=x.mean(0).tolist(),
            predicted=y.mean(0).tolist(),
            zero_mae=np.abs(x).mean(0).tolist(),
            mae=np.abs(x - y).mean(0).tolist(),
            missed=((y == 0) & (x != 0)).sum(0).tolist(),
            false_positive=((y != 0) & (x == 0)).sum(0).tolist(),
        )
    return report


def substitutions(raw):
    # Hold the exact continuing workforce and all other requests constant.
    pointers = d.lookup(raw)

    def cell(tag):
        return pointers[:, c.SLOTS.index(tag)]

    orders = raw["truth"]
    base = cell("continue/off")
    maximum = cell("continue/zero")
    estimate = raw["cells"][:, -4:]
    by_group = {}
    for name, take in groups(raw).items():
        results = {}
        for t in c.TARGETS:
            i = cell("continue/" + t)
            if not np.array_equal(estimate[i], estimate[base]):
                raise ValueError("estimates depend on an unmodeled choice")
            z = orders[i]
            results[t] = dict(
                mean=z[take].mean(0).tolist(),
                food_gap=float((z[take, 0] * raw["need"][take]).mean()),
                animals=float((z[take, 1] * raw["animals"][take]).mean()),
                effective=int(((z[:, 0] < orders[base, 0] - 1e-6) & take).sum()),
                preserves=int(
                    (
                        take
                        & (z[:, 0] <= orders[maximum, 0] + 1e-6)
                        & (z[:, 1] > orders[maximum, 1] + 1e-6)
                    ).sum()
                ),
            )
        price = {}
        for t in ("off", "half"):
            a, b = (raw["by_ask"][cell(mode + "/" + t)] for mode in c.PRICE)
            if not np.array_equal(a[:, :, :11], b[:, :, :11]):
                raise ValueError("new offer changed first settlement")
            price[t] = (b - a)[take].mean(0).tolist()
        by_group[name] = dict(
            targets=results,
            price_difference=price,
            native=raw["native"][take].mean(0).tolist(),
            native_missing=float((raw["native"][take, 0] * raw["need"][take]).mean()),
        )
    return by_group


def report(raw, *, n=c.f.ROOTS):
    d.validate(raw, True, n)
    names = list(raw["names"])
    y = raw["truth"]
    scores = raw["scores"]
    if (
        len(names) != len(set(names))
        or scores.shape != (len(names), len(y), len(CHARGES))
        or not set(raw["physical"]) <= set(names)
        or not np.isfinite(raw["components"]).all()
        or raw["components"].shape != (len(raw["physical"]), len(y), 2)
    ):
        raise ValueError("invalid relief forecast")
    for key, z in zip(raw["physical"], raw["components"], strict=True):
        if not np.array_equal(score(z), scores[names.index(key)]):
            raise ValueError("physical predictions changed")
    mask = np.array(["_policy_" not in key for key in names])
    full = pair.measures(score(y), scores, raw["sizes"])
    fixed = within(raw)
    realized = achieved(y[:, COLUMNS], scores, raw["sizes"])
    np.testing.assert_allclose(
        np.diagonal(score(realized), axis1=-2, axis2=-1), full["achieved"], atol=1.0e-7
    )
    panels = {}
    for name, take in groups(raw).items():
        panels[name] = dict(
            full=pair.summarize(full, take, mask),
            conditional=pair.summarize(fixed, np.repeat(take, len(c.ROLES)), mask),
            chosen=realized[take].mean(0).round(7).tolist(),
            native=score(raw["native"][take]).mean(0).tolist(),
        )
    return dict(
        charges=list(d.CHARGES),
        methods=[str(k) for k in names],
        fields=list(d.FIELDS),
        choices=list(DECISIONS),
        panels=panels,
        calibration=calibration(raw),
        fixed=substitutions(raw),
    )


def run(path, out):
    fit, held = d.load(path, False), d.load(path, True)
    x, y, b = d.hints(fit, held)
    if any(
        not np.array_equal(a, c)
        for a, c in (
            (x, fit["hints"]),
            (y, held["hints"]),
            (b, held["weights"]),
            (b, fit["weights"]),
        )
    ):
        raise ValueError("changed cross-fitted projection")
    actors, spec = d.d.controllers(path)
    del actors
    data, history = forecasts(path, fit, held, spec)
    summary = report(data)
    hashes = {
        f.name: checksum(f)
        for f in [path / "fit.npz", path / "held.npz", *sorted(path.glob("*.pt"))]
    }
    with (out / "relief.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    r.write(out / "relief.json", dict(**summary, history=history, sha256=hashes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
