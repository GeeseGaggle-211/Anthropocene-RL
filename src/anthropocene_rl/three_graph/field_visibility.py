"""Which visible change is sufficient to distinguish two neighboring economic situations?"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import gradient_probe as g
from . import gradient_report as c
from . import opportunity_report as r
from .landscape_report import checksum

SIGNALS = ("food", "productivity")
MASKS = ("hide_food", "hide_productivity", "hide_both")


def cultivated(view):
    """Yield the public tile measurements, preserving the visible site and field ordering."""
    for e in view["Entities"]:
        if e["Kind"] == 7 and e["Provenance"] == "visible":
            fields = {item["Name"]: item for item in e["Fields"]}
            if fields.get("cultivation", {}).get("Value", 0) > 0:
                yield fields


def signatures(q):
    """Hide two values without hiding units, presences, neighbors, menus or other attributes."""
    values = {k: [] for k in SIGNALS}
    masked = []
    for row in cultivated(q["view"]):
        for k in SIGNALS:
            item = row[k]
            if item["Unit"] != "band." + k or item["Value"] is None:
                raise ValueError("changed public band")
            values[k].append(item["Value"])
            masked.append((item, item["Value"]))
    try:
        for item, _ in masked:
            item["Value"] = None
        base = g.public_key(q)
    finally:
        for item, value in masked:
            item["Value"] = value
    # Restoring the other channel by position preserves exact equivalence.
    return ((base, tuple(values["productivity"])), (base, tuple(values["food"])), base)


def groups(path, raw):
    if checksum(path) != raw["digest"]:
        raise ValueError("unmatched raw observations")
    catalogs = [{} for _ in MASKS]
    by_view = np.full((len(MASKS), len(raw["keys"])), -1, dtype=np.int32)
    with gzip.open(path) as reader:
        for row, j in zip(reader, raw["group"].flat, strict=True):
            if by_view[0, j] >= 0:
                continue
            q = json.loads(row)["source"]
            if g.public_key(q) != raw["keys"][j]:
                raise ValueError("unmatched offer")
            for a, (index, key) in enumerate(zip(catalogs, signatures(q), strict=True)):
                by_view[a, j] = index.setdefault(key, len(index))
            if j % 100 == 0:
                print("masked", j, flush=True)
    if (by_view < 0).any():
        raise ValueError("unused observations")
    return dict(zip(MASKS, by_view, strict=True))


def relations(original, reduced):
    def same(x):
        return x[:, 1:] == x[:, :-1]

    full = same(original)
    food, productivity, both = [same(reduced[k]) for k in MASKS]
    if not np.array_equal(full, food & productivity) or ((food | productivity) & ~both).any():
        raise ValueError("inconsistent coarsening")
    return {
        "equal": full,
        "only_food": food & ~full,
        "only_productivity": productivity & ~full,
        "both": both & ~(food | productivity),
        "other": ~both,
    }


def sensitivity(mask, x, z, names):
    """Use exact paired changes, keeping the direction of a switch separate from its size."""
    left, right = x[:, :-1], x[:, 1:]
    a, b = z[:, :, :-1], z[:, :, 1:]
    live = (abs(left) > 1) & (abs(right) > 1) & mask
    switch = live & (left * right < 0)
    stable = live & ~switch
    dx, dz = right - left, b - a
    correct = (np.sign(a) == np.sign(left)) & (np.sign(b) == np.sign(right))
    summary = dict(pairs=int(mask.sum()), switches=int(switch.sum()), stable=int(stable.sum()))
    if mask.any():
        summary["mean_change"] = float(dx[mask].mean())
        summary["mean_abs_change"] = float(abs(dx[mask]).mean())
        scores = dict(
            change=dz[:, mask].mean(1),
            magnitude=abs(dz[:, mask]).mean(1),
            mae=abs(dz - dx)[:, mask].mean(1),
            moved=(abs(dz[:, mask]) > 1).mean(1),
        )
        if switch.any():
            summary["switch_magnitude"] = float(abs(dx[switch]).mean())
            scores["switch_magnitude"] = abs(dz[:, switch]).mean(1)
            scores["right"] = correct[:, switch].mean(1)
            scores["confident"] = (correct & (abs(a) > 1) & (abs(b) > 1))[:, switch].mean(1)
        if stable.any():
            scores["false"] = (a * b < 0)[:, stable].mean(1)
        summary.update(c.stats(names, scores, both=True))
    return summary


def report(raw, masks):
    c.validate(raw)
    ids = raw["group"]
    y = raw["truth"][..., c.J["complete"]].astype(float).mean(-1)
    x = y[..., c.AWAY] - y[..., c.FARM]
    z = (raw["scores"][..., c.AWAY] - raw["scores"][..., c.FARM])[:, ids].astype(float)
    reduced = {k: masks[k][ids] for k in MASKS}
    floors = {}
    for key, index in dict(original=ids, **reduced).items():
        floors[key] = dict(
            distinct=len(np.unique(index)),
            binary=c.lower_bound(np.stack([x, np.zeros_like(x)], -1), index),
            menu=c.lower_bound(y, index),
        )
    categories = relations(ids, reduced)
    cuts = np.arange(1, len(g.LEVELS))[None, :, None, None, None]
    categories.update(
        {
            f"to_{level}": np.broadcast_to(cuts == j, categories["equal"].shape)
            for j, level in enumerate(g.LEVELS[1:], 1)
        }
    )
    return dict(
        floors=floors,
        comparisons={k: sensitivity(m, x, z, raw["policies"]) for k, m in categories.items()},
    )


def run(path, out):
    source = out / "crossover.npz"
    raw = r.arrays(source)
    reduced = groups(path / "83.jsonl.gz", raw)
    document = report(raw, reduced)
    with (out / "field-visibility.npz").open("xb") as f:
        np.savez_compressed(f, **reduced)
    r.write(out / "field-visibility.json", dict(reference=checksum(source), **document))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
