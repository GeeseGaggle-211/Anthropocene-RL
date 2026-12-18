"""Account for every initialized trajectory, including direct controls and paired comparisons."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import anchored_wego as a
from . import economic_play as p
from .landscape_report import checksum
from .preview_collect import PROJECTS

w = a.w
METHODS = ("native", *p.TAGS)
MAINTENANCE = ("CanalMaintenance", "CivicMaintenance", "SanitationMaintenance")
PROJECT_FIELDS = ("project_turns", "maintenance_turns", *PROJECTS, *MAINTENANCE)
MEASURES = (
    "relative_population",
    "people_time",
    "coverage",
    "non_slaughter",
    "first_pop_ratio",
    "first_received",
    "survival",
    "away",
    "trades",
    "plans_per_owner",
    "ordered",
    "filled",
    "capital",
    *PROJECT_FIELDS,
    "upkeep",
    "builders",
    "farming",
    "husbandry",
    "collecting",
    "assigned_gatherers",
    "material_gathering",
    "fishing",
    "idle",
    "years",
)


def origin(record):
    return record["origin"]["shape"], record["origin"]["t"]


def investments(row):
    # Count each type once in each world turn, across all resident settlements.
    counts = {
        k: sum(t["construction"].get(k, 0) > 0 for t in row["intervals"])
        for k in (*PROJECTS, *MAINTENANCE)
    }
    return dict(
        **counts,
        project_turns=sum(counts[k] for k in PROJECTS),
        maintenance_turns=sum(counts[k] for k in MAINTENANCE),
    )


def parity(rows, previous):
    targets = {p.method(tag): name for name, tag in p.a.NAMES.items() if tag in p.m.FIXED}
    existing = {(origin(row), row["name"]): row for row in previous}
    seen = set()
    for row in rows:
        if row["name"] not in targets:
            continue
        key = (origin(row), targets[row["name"]])
        if key in seen:
            raise ValueError("repeated control")
        seen.add(key)
        if dict(row, name=key[1]) != existing[key]:
            raise ValueError("unchanged fixed controller did not replay")
    if seen != {(x, k) for x in w.ORIGINS for k in targets.values()}:
        raise ValueError("incomplete controls")
    return len(seen)


def comparisons(arm):
    for version in ("frequency", "linked", "constant", "separate"):
        yield f"{arm}_{version}", f"{arm}_joint"
    yield f"{arm}_linked", f"{arm}_frequency"
    yield f"{arm}_separate", f"{arm}_constant"


def paired(delta):
    if len(delta) != len(p.p.d.TRAINING) or not np.isfinite(delta).all():
        raise ValueError("missing paired starts")
    return dict(
        by_seed=delta.mean(1).tolist(),
        mean=float(delta.mean()),
        increases=int((delta > 0).sum()),
        decreases=int((delta < 0).sum()),
        by_origin=delta.T.tolist(),
    )


def summary(rows, previous, controls):
    native = [r for r in previous if r["name"] == "native"]
    result = w.summary([*native, *rows], methods=METHODS, menus=())
    result["replayed_controls"] = parity(rows, controls)
    keep = result["complete"]
    starts = {origin(r): max(r["closing"]["people"], 1) for r in native}
    production = [investments(r) for r in native if origin(r) in keep]
    result["native_investments"] = {
        k: float(np.mean([z[k] for z in production])) for k in PROJECT_FIELDS
    }
    scored = {}
    for row in rows:
        root = origin(row)
        if root not in keep:
            continue
        z = w.totals(row)
        z.update(a.labor(row))
        z.update(investments(row))
        z["relative_population"] = z["people"] / starts[root]
        scored[row["name"], root] = z

    def entries(k, metric):
        return np.array(
            [[scored[p.method(f"{k}_{s}"), root][metric] for root in keep] for s in p.p.d.TRAINING]
        )

    result["labor_and_returns"] = {
        k: {metric: float(entries(k, metric).mean()) for metric in MEASURES}
        for k in sorted({tag[:-3] for tag in p.TAGS.values()})
    }
    result["changes"] = {
        left + " minus " + right: {
            metric: paired(entries(left, metric) - entries(right, metric)) for metric in MEASURES
        }
        for arm in p.g.p.a.ARMS
        for left, right in comparisons(arm)
    }
    return result


def run(path, out):
    previous = out / "wego.json.gz"
    controls = out / "anchor-play.json.gz"
    rows = []
    for shape, t in w.ORIGINS:
        for method in p.TAGS:
            row = json.loads((path / "economic" / f"{shape}-{t}-{method}.json").read_text())
            if (origin(row), row["name"]) != ((shape, t), method):
                raise ValueError("changed deployment")
            rows.append(row)
    doc = summary(rows, w.load(previous), w.load(controls))
    archive = out / "economic-play.json.gz"
    with archive.open("xb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g:
        for row in rows:
            g.write(
                (
                    json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode()
            )
    if w.load(archive) != rows:
        raise ValueError("archive failed to reproduce")
    doc["sha256"] = {f.name: checksum(f) for f in (previous, controls, archive)}
    w.r.write(out / "economic-play.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=w.r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
