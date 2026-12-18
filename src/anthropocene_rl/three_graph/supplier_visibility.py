"""Upper bound on exploiting supplier changes with an entire public history."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import supplier_response as q

s = q.s


def check(source, raw):
    same = np.empty((len(raw["action"]), s.STEPS, 2), bool)
    with gzip.open(source) as file:
        for i in range(len(same)):
            for t in range(s.STEPS):
                pair = []
                for side in (0, 1):
                    row = json.loads(next(file))
                    x, y = row["input"], row["labels"]
                    if set(x) != {"good", "view", "past", "branches"} or (
                        y["i"],
                        y["t"],
                        y["side"],
                        y["choice"],
                    ) != (i, t, side, raw["action"][i, side, t]):
                        raise ValueError("different supplier decision")
                    np.testing.assert_array_equal(y["grid"], raw["grid"][i, side, t])
                    pair.append(x)
                a, b = pair
                same[i, t] = (
                    all(a[k] == b[k] for k in ("good", "view", "branches")),
                    a["past"] == b["past"],
                )
        if file.read(1):
            raise ValueError("extra supplier history")
    return same


def report(raw, same):
    s.validate(raw)
    if same.shape != (len(raw["action"]), s.STEPS, 2) or same.dtype != bool:
        raise ValueError("changed publication dimensions")
    traces = (raw["trace"][:, 0] == raw["trace"][:, 1]).all((-2, -1))
    np.testing.assert_array_equal(same[..., 1], traces)
    historical = np.logical_and.accumulate(same.all(-1), axis=1)
    before = ~s.slices(raw)["later"][:, 0]
    if not historical[before].all():
        raise ValueError("unpublished supplier information")
    # With paired draws a deterministic policy that only sees identical
    # histories must submit a common bid for each corresponding job.
    for k in ("price", "work"):
        if (raw[k][:, :, 0][:, historical] != raw[k][:, :, 1][:, historical]).any():
            raise ValueError("choice differed before observable evidence")
    rows, times = np.where(~before)
    v = s.grid(raw)[rows, :, times, ..., s.J["value"]].astype(float)
    short, conflict, bound = q.conflicts(v)
    hidden = historical[rows, times, None]
    groups = dict(
        identical_history=hidden[:, 0],
        changed_current=~same[rows, times, 0],
        changed_past_only=~hidden[:, 0] & same[rows, times, 0],
        identical_tape=same[rows, times, 1],
    )
    tables = {}
    for k, mask in groups.items():
        tables[k] = dict(
            paired_dates=int(mask.sum()),
            comparisons=int(conflict[mask].size),
            must_change=int(conflict[mask].sum()),
            contribution=s.mean(bound * mask[:, None]),
        )
    return dict(
        slices=tables,
        common=s.mean(bound),
        unavoidable=s.mean(bound * hidden),
        low=s.mean(short[..., 1]),
        incompatible=int(conflict.sum()),
        hidden=int((conflict & hidden).sum()),
    )


def run(path, out):
    file = path / "83.jsonl.gz"
    source = out / "supplier.npz"
    digest = s.checksum(file)
    if digest != json.loads((out / "supplier.json").read_text())["sha256"]["83"]:
        raise ValueError("changed stream")
    raw = s.r.arrays(source)
    same = check(file, raw)
    results = report(raw, same)
    s.r.write(
        out / "supplier-visibility.json",
        dict(reference=s.checksum(source), sha256=digest, same=same.tolist(), results=results),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=s.r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
