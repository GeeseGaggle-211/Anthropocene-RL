"""Regroup the two supervised food quantities that coincide in this particular dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import forecast_fields as fields

s, d, r = fields.s, fields.d, fields.r
KEY = "forecast-aliases"
INPUTS = (*fields.INPUTS[:3], "forecast-food.npz", fields.KEY + ".npz")
GROSS = d.FIELDS.index("first_gross")
RECEIVED = d.FIELDS.index("first_food")
FOOD = d.GOALS.index("first_food")


def collect(capture):
    if len(capture) != 2 * len(s.RUNS):
        raise ValueError("missing duplicate target")
    result = {}
    for j, key in enumerate(fields.MENUS):
        values = capture[len(s.RUNS) * j : len(s.RUNS) * (j + 1)]
        result[key] = np.stack(
            [
                np.stack(
                    [a[:, GROSS] * w[FOOD, GROSS], b[:, GROSS] * w[FOOD, GROSS + len(d.FIELDS)]]
                )
                for a, b, w in values
            ]
        )
    return result


def check(y):
    np.testing.assert_array_equal(y[:, GROSS], y[:, RECEIVED])
    duplicates = {
        (d.FIELDS[i], d.FIELDS[j])
        for i in range(y.shape[1])
        for j in range(i)
        if np.array_equal(y[:, i], y[:, j])
    }
    if duplicates != {("first_gross", "first_food"), ("harvest", "food")}:
        raise ValueError("unexpected duplicate goal")


def report(data, edits, wide, parts, food, removed):
    out = {}
    groups = s.f.q.regimes(edits)
    np.testing.assert_array_equal(food["truth"][:, d.TARGET], wide["truth"])
    for key, raw, labels in (("edits", edits, edits), ("wide", wide, food)):
        check(labels["truth"])
        n = labels["sizes"]
        np.testing.assert_array_equal(
            n, edits["sizes"] if key == "edits" else wide["limits"][:, -1]
        )
        x = labels["truth"][:, RECEIVED, None]
        base, full = [s.scores(raw, k)[:, :, FOOD, None].astype(float) for k in ("muted", "linked")]
        terms = parts[key][:, :, :, FOOD, None].astype(float)
        gross = data[key][..., None].astype(float)
        if gross.shape != terms[:, :2].shape or not np.isfinite(gross).all():
            raise ValueError("wrong gross production predictions")
        terms[:, :2] += gross
        terms[:, 2:] -= gross
        table, removed_gross = [], []
        for start, count in zip(n.cumsum() - n, n, strict=True):
            ix = slice(start, start + count)
            logits = base[:, ix] + np.einsum("st,btnq->sbnq", s.MASK, terms[:, :, ix])
            np.testing.assert_allclose(logits[-1], full[:, ix], atol=2e-5, rtol=2e-5)
            logits[-1] = full[:, ix]
            values = s.value(x[ix], logits)[..., 0]
            table.append(np.vstack([s.paths(values), values[[3, 12, 15]] - values[0]]))
            drop = full[:, ix] - gross[:, :, ix].sum(1)
            removed_gross.append(values[-1] - s.value(x[ix], drop)[:, 0])
        np.testing.assert_allclose(removed_gross, removed[key][:, :, GROSS, FOOD], atol=1e-8)
        out[key] = {}
        for k in (*s.f.PANELS, "weighted"):
            mask = groups["all" if k == "weighted" else k]
            w = raw["population"][mask] if k == "weighted" else None
            out[key][k] = np.average(np.stack(table)[mask], axis=0, weights=w).round(10).tolist()
    return dict(pairs=list(s.f.PAIR_NAMES), terms=[*s.TERMS, "own", "others", "gain"], menus=out)


def save(out, capture):
    data = collect(capture)
    result = report(data, *(r.arrays(out / k) for k in INPUTS))
    with (out / (KEY + ".npz")).open("xb") as h:
        np.savez_compressed(h, **data)
    r.write(
        out / (KEY + ".json"), dict(**result, sha256={k: s.fresh.checksum(out / k) for k in INPUTS})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(s.p.load(args.path.parent / "reviewed")["truth"])
    blocks = []
    s.generate(args.path, args.out, *(r.arrays(args.out / k) for k in INPUTS[:2]), blocks)
    save(args.out, blocks)
