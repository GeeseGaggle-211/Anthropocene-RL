"""Repeated work assignments with the same public workforce offsets used at training."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import anchored_play as a
from . import opportunity_report as r
from . import wego_report as w

PREVIOUS = {k: "original-" + k.removeprefix("direct-") for k in a.w.DIRECT}
METHODS = ["native", *PREVIOUS.values(), *a.NAMES]


def labor(row):
    total = Counter()
    for step in row["log"]:
        total.update(step["audit"])
    # Idle and the material crews are subsets of the assigned gatherers.
    residents = sum(n for k, n in total.items() if k.startswith("labor/"))
    material = total["labor/Gatherer"] - total["idle"] - total["gather"]
    if material < -1e-5:
        raise ValueError("inconsistent gatherer receipt")

    def share(jobs):
        return sum(total["labor/" + job] for job in jobs) / max(1, residents)

    return dict(
        managed=residents,
        idle=total["idle"] / max(1, residents),
        farming=share(("Farmer",)),
        husbandry=share(("Herder",)),
        fishing=share(("Fisher",)),
        collecting=total["gather"] / max(1, residents),
        material_gathering=max(0.0, material) / max(1, residents),
        assigned_gatherers=share(("Gatherer",)),
        stewards=share(("Steward",)),
        builders=share(("Builder",)),
        upkeep=sum(total["filled/" + x] for x in ("CivicMaintenance", "SanitationMaintenance")),
        requests=sum(total["work/" + x] for x in ("CivicMaintenance", "SanitationMaintenance")),
    )


def summary(rows, previous):
    base = [
        dict(x, name=PREVIOUS.get(x["name"], x["name"]))
        for x in previous
        if x["name"] == "native" or x["name"] in PREVIOUS
    ]
    report = w.summary([*base, *rows], methods=METHODS, menus=())
    chosen = set(report["complete"])
    runs = defaultdict(dict)
    people = {}
    for row in [*base, *rows]:
        origin = row["origin"]["shape"], row["origin"]["t"]
        if origin not in chosen:
            continue
        main = w.totals(row)
        if row["name"] == "native":
            people[origin] = max(1, main["people"])
        else:
            main.update(labor(row))
            runs[origin][row["name"]] = main
    start = {}
    for key in METHODS[1:]:
        start[key] = {
            k: np.array([runs[root][key][k] for root in report["complete"]], float)
            for k in runs[report["complete"][0]][key]
        }
        start[key]["relative_population"] = start[key]["people"] / np.array(
            [people[x] for x in report["complete"]]
        )
    # Pair actual trajectories. Each key is measured once per opening and
    # seed. Do not select decisions after seeing outcomes from either seed.
    controllers = sorted(set(map(w.controller, start)))
    pairs = {}
    for arm in a.p.a.base.ARMS:
        name = "direct-" + arm + "_joint"
        for reference in (
            "direct-" + arm + "_neutral",
            "direct-" + arm + "_detached",
            "original-" + arm + "_joint",
            "direct-previous",
            "direct-trees",
        ):
            results = {}
            for measure in (
                "relative_population",
                "coverage",
                "first_pop_ratio",
                "welfare",
                "away",
                "trades",
                "upkeep",
                "years",
            ):
                delta = np.stack(
                    [
                        start[f"{name}-{s}"][measure] - start[f"{reference}-{s}"][measure]
                        for s in a.p.d.TRAINING
                    ]
                )
                average = delta.mean(0)
                results[measure] = dict(
                    per_seed=delta.mean(1).round(7).tolist(),
                    mean=r.summarize(average),
                    positive=int((average > 1e-7).sum()),
                    negative=int((average < -1e-7).sum()),
                    per_world=average.round(7).tolist(),
                )
            pairs[f"{name} minus {reference}"] = results
    report["contrasts"] = pairs
    fields = set(labor(rows[0]))
    report["workforce"] = {
        c: {
            k: r.summarize(np.stack([start[f"{c}-{s}"][k] for s in a.p.d.TRAINING]))
            for k in sorted(fields)
        }
        for c in controllers
    }
    return report


def run(path, out):
    previous = out / "wego.json.gz"
    rows = []
    for shape, t in w.ORIGINS:
        for method in a.NAMES:
            row = json.loads((path / "anchor" / f"{shape}-{t}-{method}.json").read_text())
            if (row["origin"]["shape"], row["origin"]["t"], row["name"]) != (shape, t, method):
                raise ValueError("wrong deployment")
            rows.append(row)
    doc = summary(rows, w.load(previous))
    archive = out / "anchor-play.json.gz"
    with archive.open("xb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g:
        for row in rows:
            g.write(
                (
                    json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode()
            )
    if w.load(archive) != rows:
        raise ValueError("archive mismatch")
    doc["sha256"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (previous, archive)
    }
    r.write(out / "anchor-play.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
