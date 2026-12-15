"""A fixed skill-to-work control and the food cost of a successful first acquisition."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import practice_data as d
from . import practice_report as p

STRUCTURED = 19


def counts(path):
    # Use only the fit streams. Every structured role and work pairing has
    # a fixed meaning, even when staffing, quantities or technology differ.
    result = np.zeros((STRUCTURED, len(d.SKILLS)), dtype=int)
    n = 0
    for seed in d.d.TRAINING:
        with gzip.open(path / f"{seed}.jsonl.gz", "rt") as f:
            for case in map(json.loads, f):
                arms = case["branches"][: STRUCTURED * 3 : 3]
                result += np.array([a["first"]["opened"] for a in arms])
                n += 1
    if n != 2 * 2 * d.FIT * len(d.d.TRAINING):
        raise ValueError("wrong exposure")
    return result


def compare(raw, table):
    if table.shape != (STRUCTURED, p.S) or np.any(table < 0):
        raise ValueError("invalid training denominator")
    x = raw["truth"].astype(float)
    y = x[..., d.LEARN].astype(bool)
    food = x[..., p.J["production"], None]
    ceiling = np.where(y, food, -np.inf).max(1)
    decisive = y.any(1) & ~y.all(1)
    fixed = np.broadcast_to(table.argmax(0) * 3, ceiling.shape)
    hold = np.broadcast_to(raw["food"][..., None], raw["first"].shape)
    want = p.selector(y, fixed[None])[0]
    groups = {}
    rows = [
        ("fixed", ["script"], fixed[None]),
        ("food", raw["names"], hold),
        ("first", raw["names"], raw["first"]),
        ("practice", raw["names"], raw["practice"]),
        *[(k, raw["names"][raw["absolute"]], raw[k][raw["absolute"]]) for k in ("direct", "rule")],
    ]
    for key, mask in {
        "all": decisive,
        "mixed": decisive & ~np.isin(raw["keys"][:, 1:2], [0, 31]),
        "fixed_misses": decisive & ~want,
        "dairy": decisive & (np.arange(p.S) == d.SKILLS.index("Dairying")),
        "nets": decisive & (np.arange(p.S) == d.SKILLS.index("Netmaking")),
        "weirs": decisive & (np.arange(p.S) == d.SKILLS.index("FishWeirs")),
    }.items():
        metrics = {}
        if not mask.any():
            continue
        for label, names, choices in rows:
            hit = p.selector(y, choices)[:, mask]
            harvest = p.selector(np.broadcast_to(food, y.shape), choices)[:, mask]
            best = ceiling[mask]
            metrics[label] = p.table(
                names,
                dict(
                    hit=hit,
                    within_tenth=hit & (harvest + 1e-5 >= best * 0.9),
                    extra=np.where(hit, best - harvest, np.nan),
                ),
            )
        groups[key] = dict(
            count=int(mask.sum()),
            worlds=len(np.unique(raw["keys"][mask.any(1), 0])),
            comparisons=metrics,
        )
    return groups


def run(path, out):
    src = out / "practice.npz"
    info = json.loads((out / "practice.json").read_text())
    for seed in d.d.TRAINING:
        if p.checksum(path / f"{seed}.jsonl.gz") != info["sha256"][str(seed)]:
            raise ValueError("wrong training panel")
    table = counts(path)
    result = compare(p.r.arrays(src), table)
    p.r.write(
        out / "practice-costs.json",
        dict(groups=result, source=p.checksum(src), counts=table.tolist(), skills=d.SKILLS),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=p.r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
