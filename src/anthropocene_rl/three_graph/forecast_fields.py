"""Expected change under removal of each named pair of predictions in the fitted link."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import forecast_sources as s

p, d, r = s.p, s.d, s.r
KEY = "forecast-fields"
MENUS = ("edits", "wide")
INPUTS = (*s.SOURCES[:2], s.KEY + ".npz", s.KEY + ".json")


def omit(y, full, muted, sizes, predictions):
    """Return full minus ablated expected output for one model and each opening."""
    level, cost, weights = predictions
    n, width = level.shape
    if (
        cost.shape != level.shape
        or full.shape != muted.shape
        or full.shape != y.shape
        or len(full) != n
        or weights.shape != (full.shape[1], 2 * width)
        or (sizes <= 0).any()
        or sizes.sum() != n
        or any(not np.isfinite(v).all() for v in (y, full, muted, *predictions))
    ):
        raise ValueError("invalid contribution data")
    starts = np.cumsum(sizes) - sizes
    # Every removal uses the same probabilities before intervention and the
    # same physical alternatives afterwards. Only the projection onto one
    # level/difference pair disappears. Keep the direct logits fixed.
    parts = np.add(
        level[:, :, None] * weights[:, :width].T,
        cost[:, :, None] * weights[:, width:].T,
        dtype=float,
    )
    np.testing.assert_allclose(muted + parts.sum(1, dtype=float), full, atol=2e-5, rtol=2e-5)
    logits = np.concatenate([full[:, None, :], full[:, None, :] - parts], 1).astype(float)
    logits -= np.repeat(np.maximum.reduceat(logits, starts), sizes, axis=0)
    prob = np.exp(logits)
    mean = np.add.reduceat(prob * y[:, None, :], starts) / np.add.reduceat(prob, starts)
    return mean[:, :1] - mean[:, 1:]


def collect(raw, blocks):
    if len(blocks) != len(MENUS) * len(s.RUNS):
        raise ValueError("incomplete forecast fields")
    data = dict(fields=np.array(d.FIELDS), goals=np.array(d.GOALS), pairs=np.array(s.f.PAIR_NAMES))
    for k, table in zip(MENUS, raw, strict=True):
        muted = s.scores(table, "muted").astype(float)
        full = s.scores(table, "linked").astype(float)
        y = table["truth"][:, d.TARGET] if k == "edits" else table["truth"]
        widths = table["sizes"] if k == "edits" else table["limits"][:, -1]
        offset = MENUS.index(k) * len(s.RUNS)
        data[k] = np.stack(
            [
                omit(y, linked, base, widths, blocks[offset + i])
                for i, (linked, base) in enumerate(zip(full, muted, strict=True))
            ],
            axis=1,
        )
    return data


def report(data, edits, held, parts, doc):
    if (
        tuple(data["fields"]) != d.FIELDS
        or tuple(data["goals"]) != d.GOALS
        or tuple(data["pairs"]) != s.f.PAIR_NAMES
        or tuple(doc["pairs"]) != s.f.PAIR_NAMES
        or tuple(doc["goals"]) != d.GOALS
    ):
        raise ValueError("mismatched field labels")
    groups = s.f.q.regimes(edits)
    for a, b in (
        ("time", "t"),
        ("panel", "panel"),
        ("owner", "owner"),
        ("population", "population"),
    ):
        np.testing.assert_array_equal(edits[a], held[b])
    result = {}
    for k, table in zip(MENUS, (edits, held), strict=True):
        v = data[k]
        if (
            v.shape != (len(edits["panel"]), len(s.RUNS), len(d.FIELDS), len(d.GOALS))
            or not np.isfinite(v).all()
        ):
            raise ValueError("missing field removal")
        widths = table["sizes"] if k == "edits" else table["limits"][:, -1]
        x = table["truth"][:, d.TARGET] if k == "edits" else table["truth"]
        start = widths.cumsum() - widths
        span = np.maximum.reduceat(x, start) - np.minimum.reduceat(x, start)
        if np.any(abs(v) > span[:, None, None, :] + 1e-8):
            raise ValueError("change exceeds range of feasible outcomes")
        # Independently recompute removal of the requested pair against
        # the four-way forecast audit for every opening, before aggregation.
        base = s.scores(table, "linked").astype(float)
        delta = parts[k][:, :2].sum(1, dtype=float)
        expected = []
        for i, n in zip(start, widths, strict=True):
            ix = slice(i, i + n)
            expected.append(
                s.value(x[ix], base[:, ix]) - s.value(x[ix], base[:, ix] - delta[:, ix])
            )
        own = v[:, :, d.TARGET, range(len(d.TARGET))]
        np.testing.assert_allclose(own, expected, atol=1e-8)
        result[k] = {}
        for label in (*s.f.PANELS, "weighted"):
            mask = groups["all" if label == "weighted" else label]
            w = table["population"][mask] if label == "weighted" else None
            score = np.average(v[mask], axis=0, weights=w)
            prev = doc["menus"][k][label]
            np.testing.assert_allclose(
                score[:, d.TARGET, range(len(d.TARGET))],
                np.array(prev["gain"]) - prev["others"],
                atol=2e-6,
            )
            result[k][label] = score.round(10).tolist()
    return dict(
        fields=list(d.FIELDS), pairs=list(s.f.PAIR_NAMES), goals=list(d.GOALS), menus=result
    )


def save(out, raw, captured):
    parts = r.arrays(out / INPUTS[2])
    doc = json.loads((out / INPUTS[3]).read_text())
    data = collect(raw, captured)
    result = report(data, *raw, parts, doc)
    with (out / (KEY + ".npz")).open("xb") as h:
        np.savez_compressed(h, **data)
    r.write(
        out / (KEY + ".json"), dict(**result, sha256={k: s.fresh.checksum(out / k) for k in INPUTS})
    )


def run(path, out):
    raw = [r.arrays(out / name) for name in INPUTS[:2]]
    capture = []
    check = s.generate(path, out, *raw, capture)
    for k, v in r.arrays(out / INPUTS[2]).items():
        np.testing.assert_array_equal(v, check[k])
    save(out, raw, capture)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
