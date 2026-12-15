"""Match the food objective to gross harvest, slaughter, overflow and first unmet demand."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import forecast_decisions as f

q, fresh, r = f.q, f.fresh, f.q.r
d = fresh.d
KEY = "forecast-food"
SOURCES = ("preview.npz", "forecast-fresh.npz", "forecast-fresh.json", "forecast-decisions.json")
COLS = (
    "first_food",
    "first_non_slaughter",
    "first_slaughter",
    "overflow",
    "first_missing",
    "first_people",
    "people",
    "trades",
)


def capture(path, out):
    original = json.loads((out / SOURCES[2]).read_text())["sha256"]
    rows = []
    for shape in fresh.m.INSPECT:
        receipt = fresh.c.receipts(path, shape)
        if fresh.checksum(receipt) != original[receipt.name]:
            raise ValueError("different fresh resolutions")
        for _, info, y, base, regime, n in fresh.cases(path, shape, all_fields=True):
            rows.append((info["t"], info["owner"], regime, n, info["limits"][-1], y, base))
        print("matched", shape, len(rows), flush=True)
    t, owner, pan, n, width, data, native = zip(*rows, strict=True)
    return dict(
        t=np.array(t),
        owner=np.array(owner),
        panel=np.array(pan),
        population=np.array(n),
        sizes=np.array(width),
        fields=np.array(d.FIELDS),
        truth=np.vstack(data),
        native=np.stack(native),
    )


def accounts(y):
    columns = dict(zip(d.FIELDS, y.T, strict=True))
    columns["first_slaughter"] = columns["first_gross"] - columns["first_non_slaughter"]
    columns["overflow"] = columns["first_gross"] - columns["first_food"]
    result = np.column_stack([columns[k] for k in COLS])
    if not np.isfinite(result).all() or (result[:, :7] < -1e-7).any():
        raise ValueError("invalid physical flow")
    return result


def choose(y, scores, sizes, mode):
    """Within-opening selection. Outcomes are used only to measure chosen programs."""
    if (
        len(sizes) == 0
        or (sizes <= 0).any()
        or sum(sizes) != len(y)
        or scores.ndim != 2
        or scores.shape[1] != len(y)
        or mode not in ("top", "draw")
        or not np.isfinite(scores).all()
    ):
        raise ValueError("invalid menu decisions")
    starts = sizes.cumsum() - sizes
    peak = np.repeat(np.maximum.reduceat(scores, starts, axis=1), sizes, axis=1)
    w = np.exp(scores - peak) if mode == "draw" else (scores == peak).astype(float)
    w /= np.repeat(np.add.reduceat(w, starts, axis=1), sizes, axis=1)
    return np.stack([np.add.reduceat(w * v, starts, axis=1) for v in y.T], -1)


def review(raw, scores, groups, topic, prior):
    y, base = accounts(raw["truth"]), accounts(raw["native"])
    sizes = raw["sizes"]
    names = scores["names"].tolist()
    neural = [names.index(k) for k in f.NAMES]
    methods = [
        "native",
        "maximum_received",
        "maximum_other",
        "minimum_unmet",
        "maximum_residents",
        *names,
        *("draw/" + k for k in f.NAMES),
    ]
    perfect = choose(y, np.stack([y[:, 0], y[:, 1], -y[:, 4], y[:, 5]]), sizes, "top")
    panels = {}
    for j, question in enumerate(("first_people", "first_food")):
        z = scores["score"][:, :, j].astype(float)
        greedy = choose(y, z, sizes, "top")
        sampled = choose(y, z[neural], sizes, "draw")
        results = np.concatenate([base[None], perfect, greedy, sampled])
        ix = 5 if j == 0 else 0
        best = perfect[3 if j == 0 else 0, :, ix]
        np.testing.assert_allclose(best, np.maximum.reduceat(y[:, ix], sizes.cumsum() - sizes))
        for group in (*f.PANELS, "weighted"):
            mask = groups["all" if group == "weighted" else group]
            weights = raw["population"][mask] if group == "weighted" else None

            def average(v, mask=mask, weights=weights):
                return np.average(v[:, mask], axis=1, weights=weights)

            baseline = prior["menus"][topic][group]
            for tag, seen in (("greedy", greedy[neural]), ("sampled", sampled)):
                gap = average(best - seen[:, :, ix])
                np.testing.assert_allclose(gap, np.array(baseline[tag])[:, j], atol=1e-9)
            if group not in panels:
                peaks = perfect[0, mask, 0]
                large = peaks > 10
                panels[group] = dict(
                    count=int(mask.sum()),
                    above_ten=int(large.sum()),
                    most=float(peaks.max()),
                    opening_median=float(np.median(peaks)),
                    large=np.average(
                        perfect[0, mask][large],
                        axis=0,
                        weights=None if weights is None else weights[large],
                    ).tolist()
                    if large.any()
                    else None,
                    votes="population" if weights is not None else "opening",
                )
            panels[group][question] = average(results).round(9).tolist()
    return dict(methods=methods, panels=panels)


def report(edits, wide, data, prior):
    q.check(edits)
    fresh.validate(wide)
    if tuple(data["fields"]) != d.FIELDS or tuple(prior["modes"]) != f.NAMES:
        raise ValueError("incorrect forecast fields")
    for k, j in (
        ("panel", "panel"),
        ("t", "time"),
        ("owner", "owner"),
        ("population", "population"),
    ):
        np.testing.assert_array_equal(data[k], wide[k])
        np.testing.assert_array_equal(data[k], edits[j])
    np.testing.assert_array_equal(data["sizes"], wide["limits"][:, -1])
    np.testing.assert_array_equal(data["truth"][:, d.TARGET], wide["truth"])
    np.testing.assert_array_equal(data["native"], edits["native"])
    np.testing.assert_array_equal(data["native"][:, d.TARGET], wide["native"])
    panels = q.regimes(edits)
    return dict(
        columns=list(COLS),
        edits=review(edits, edits, panels, "edits", prior),
        wide=review(data, wide, panels, "wide", prior),
    )


def save(out, data):
    files = [out / name for name in SOURCES]
    doc = report(r.arrays(files[0]), r.arrays(files[1]), data, json.loads(files[-1].read_text()))
    with (out / (KEY + ".npz")).open("xb") as h:
        np.savez_compressed(h, **data)
    r.write(
        out / (KEY + ".json"),
        dict(**doc, sha256={file.name: fresh.checksum(file) for file in files}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    save(args.out, capture(args.path, args.out))
