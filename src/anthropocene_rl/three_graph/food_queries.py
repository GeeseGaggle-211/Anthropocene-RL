"""Separate four physical food questions without training a new policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import forecast_food as base

p, d, r, fresh = base.q, base.d, base.r, base.fresh
KEY = "food-queries"
GOALS = ("first_food", "first_non_slaughter", "first_missing", "first_people")
SIGNED = np.array([1, 1, -1, 1])
TARGET = tuple(d.FIELDS.index(k) for k in GOALS)
COLS = tuple(base.COLS.index(k) for k in GOALS)
MODES = ("preview", "linked")
CONTROLS = ("mean", "nearest", "ridge", "interaction", "trees")
LEARNED = tuple(
    f"{a}_{regime}_{head}_{s}"
    for regime in MODES
    for a, s in base.f.PAIRS
    for head in ("absolute", "cost")
)
METHODS = (*CONTROLS, *LEARNED)
INPUTS = (
    "preview.npz",
    "forecast-fresh.npz",
    "forecast-food.npz",
    "preview.json",
    "forecast-fresh.json",
)


@torch.inference_mode()
def generate(path, out):
    root = path.parent / "reviewed"
    meta = json.loads((out / INPUTS[-2]).read_text())["sha256"]
    for source in [root / "fit.npz", root / "held.npz", *sorted(root.glob("*.pt"))]:
        if fresh.checksum(source) != meta[source.name]:
            raise ValueError("adapted forecasts or studies differ")
    fit, held = p.p.load(root), p.p.load(root, True)
    actors, spec = d.controllers(root)
    if set(fit["stream"]) != {73, 79} or set(held["stream"]) != {83}:
        raise ValueError("invalid fitting stream")
    truth = torch.tensor(fit["truth"][:, TARGET], dtype=torch.float32)
    model = p.simple.Controls([(p.covariates(fit, "preview"), truth)], spec)

    def evaluate(view, take):
        controls = model.predict([p.covariates(view, "preview")])
        scores, curves = p.networks(root, view, TARGET)
        if json.loads((out / INPUTS[-2]).read_text())["history"] != curves:
            raise ValueError("changed adapters")
        return np.stack(
            [(controls[k].numpy() if k in CONTROLS else scores[k])[take] for k in METHODS]
        )

    edits = evaluate(held, slice(None))
    print("checked edited orders", edits.shape, flush=True)
    np.testing.assert_array_equal(held["truth"], r.arrays(out / INPUTS[0])["truth"])
    public, detail = fresh.assemble(path, actors, spec)
    known = r.arrays(out / INPUTS[1])
    for field, value in detail.items():
        np.testing.assert_array_equal(value, known[field])
    keep = np.concatenate(
        [np.arange(n) < m for n, m in zip(public["sizes"], known["limits"][:, -1], strict=True)]
    )
    wide = evaluate(public, keep)
    print("checked fresh orders", wide.shape, flush=True)
    return dict(methods=np.array(METHODS), goals=np.array(GOALS), edits=edits, wide=wide)


def outcomes(archive, scores, known, groups):
    y = base.accounts(archive["truth"])
    native = base.accounts(archive["native"])
    sizes = archive["sizes"]
    if scores.shape != (len(METHODS), len(y), len(COLS)) or not np.isfinite(scores).all():
        raise ValueError("missing or invalid food forecasts")
    for k in LEARNED:
        j = known["names"].tolist().index(k)
        np.testing.assert_array_equal(
            scores[METHODS.index(k)][:, [0, 3]], known["score"][j][:, [1, 0]]
        )
    truth = y[:, COLS] * SIGNED
    stats = p.pair.measures(truth, scores * SIGNED, sizes)
    results = {}
    for j, name in enumerate(GOALS):
        choices = np.vstack([np.zeros(len(y)), truth[:, j], scores[:, :, j] * SIGNED[j]])
        chosen = base.choose(y, choices, sizes, "top")
        np.testing.assert_allclose(chosen[1, :, COLS[j]] * SIGNED[j], stats["best"][:, j])
        np.testing.assert_allclose(
            chosen[2:, :, COLS[j]].T * SIGNED[j], stats["achieved"][:, :, j], atol=1e-9
        )
        achieved = np.concatenate([native[None], chosen])
        sections = {}
        for panel in (*base.f.PANELS, "weighted"):
            keep = groups["all" if panel == "weighted" else panel]
            weights = archive["population"][keep] if panel == "weighted" else None
            mean = np.average(achieved[:, keep], weights=weights, axis=1)
            gap = SIGNED[j] * (mean[2, COLS[j]] - mean[:, COLS[j]])
            np.testing.assert_allclose(
                gap[3:], np.average(stats["loss"][keep, :, j], weights=weights, axis=0), atol=1e-9
            )
            sections[panel] = dict(
                n=int(keep.sum()),
                active=int((stats["uniform_loss"][keep, j] > 0).sum()),
                amounts=mean.round(10).tolist(),
                loss=gap.round(10).tolist(),
            )
        results[name] = sections
    return results


def report(data, old, wide, food):
    if (
        tuple(data["methods"]) != METHODS
        or tuple(data["goals"]) != GOALS
        or tuple(food["fields"]) != d.FIELDS
    ):
        raise ValueError("different questions")
    p.check(old)
    fresh.validate(wide)
    for k, j in (
        ("t", "time"),
        ("panel", "panel"),
        ("population", "population"),
        ("owner", "owner"),
    ):
        np.testing.assert_array_equal(food[k], wide[k])
        np.testing.assert_array_equal(food[k], old[j])
    np.testing.assert_array_equal(food["sizes"], wide["limits"][:, -1])
    np.testing.assert_array_equal(food["truth"][:, d.TARGET], wide["truth"])
    np.testing.assert_array_equal(food["native"], old["native"])
    groups = p.regimes(old)
    results = dict(methods=["native", "uniform", "best", *METHODS], columns=list(base.COLS))
    for k, archive, known in (("edits", old, old), ("wide", food, wide)):
        results[k] = outcomes(archive, data[k], known, groups)
    return results


def save(out, data):
    result = report(data, *(r.arrays(out / k) for k in INPUTS[:3]))
    with (out / (KEY + ".npz")).open("xb") as h:
        np.savez_compressed(h, **data)
    r.write(
        out / (KEY + ".json"), dict(**result, sha256={k: fresh.checksum(out / k) for k in INPUTS})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    save(args.out, generate(args.path, args.out))
