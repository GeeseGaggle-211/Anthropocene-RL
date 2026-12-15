"""Measure joint and individual effects of the two mobility interventions."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import mobility_probe as m
from . import opportunity_report as r
from . import wego_probe as w
from . import wego_report as wr

METRICS = (
    "relative_population",
    "coverage",
    "away",
    "received",
    "first_pop_ratio",
    "land",
    "fish",
    "hunt",
    "years",
    "deaths_per_k",
    "births_per_k",
    "trades",
    "daughters",
    "plans",
    "return_per_owner",
    "moves_per_owner",
    "dispatch_per_owner",
)


def participation(row):
    counts = Counter()
    for step in row["log"]:
        cell = row["cell"]
        people = Counter()
        for detail in step["metadata"].values():
            if detail["intervention"] != cell:
                raise ValueError("mismatched intervention")
            people.update(detail["opportunities"])
        if cell.startswith("stay") and people["economic"] != step["audit"].get("plans", 0):
            raise ValueError("eligible workforce skipped")
        if people["rejoin"] > step["audit"].get("order/Reintegrate", 0):
            raise ValueError("missed reintegration")
        if cell.endswith("recall") and people["directed"] > people["flagged"]:
            raise ValueError("unflagged party")
        if people["directed"] > people["parties"] or (cell == "stay" and people["directed"]):
            raise ValueError("missed movement scope")
        counts.update(people)
    return counts


def summary(records, base):
    panel = defaultdict(dict)
    failures = []
    counts = defaultdict(Counter)
    ids = set()

    def enter(row, key):
        wr.check(row)
        shape = row["origin"]["shape"]
        who = shape, row["name"]
        ids.add(row["build"])
        if row["origin"]["t"] != 6 or who in panel[key]:
            raise ValueError("wrong deployment")
        if row["failure"]:
            failures.append(
                dict(cell=key, shape=shape, name=row["name"], reason=row["failure"]["reason"])
            )
        panel[key][who] = row

    for row in base:
        if row["origin"]["t"] == 6 and row["name"] in ["native", *w.DIRECT]:
            enter(row, "open")
    for row in records:
        counts[row["cell"]].update(participation(row))
        enter(row, row["cell"])
    if len(ids) != 1 or set(panel) != {"open", *m.CELLS}:
        raise ValueError("missing cell or changed build")
    keep = []
    for shape in w.ld.SHAPES:
        ref = panel["open"][shape, "native"]
        valid = ref["failure"] is None
        for arm in w.DIRECT:
            for pairs in panel.values():
                row = pairs[shape, arm]
                if row["origin"] != ref["origin"]:
                    raise ValueError("different seed or initial history")
                valid &= row["failure"] is None
        if valid:
            keep.append(shape)
    if len(records) != len(w.ld.SHAPES) * len(w.DIRECT) * len(m.CELLS) or not keep:
        raise ValueError("incomplete panel")
    pairs = defaultdict(list)
    values = {}
    for name in w.DIRECT:
        pairs[wr.controller(name)].append(name)
        values[name] = {}
        for cell in panel:
            group = []
            for shape in keep:
                z = wr.totals(panel[cell][shape, name])
                z["relative_population"] = z["people"] / max(
                    1, panel["open"][shape, "native"]["closing"]["people"]
                )
                group.append([z[k] for k in METRICS])
            values[name][cell] = np.asarray(group)

    def means(b):
        return {k: round(float(v), 7) for k, v in zip(METRICS, b.mean(0), strict=True)}

    summaries = {}
    for name, arms in pairs.items():
        z = {cell: np.stack([values[a][cell] for a in arms]).mean(0) for cell in panel}
        effects = {k: v - z["open"] for k, v in z.items() if k != "open"}
        for k in ("return", "recall"):
            effects["interaction_" + k] = z["stay-" + k] - z[k] - z["stay"] + z["open"]
        summaries[name] = dict(
            mean={k: means(v) for k, v in z.items()},
            delta={k: means(v) for k, v in effects.items()},
            per_map={k: v[:, 0].round(7).tolist() for k, v in z.items()},
        )
    return dict(
        shapes=keep,
        failures=failures,
        counts={k: dict(v) for k, v in counts.items()},
        arms=summaries,
        individual={k: {q: means(x) for q, x in vals.items()} for k, vals in values.items()},
    )


def run(path, out):
    records = []
    for cell in m.CELLS:
        for shape in w.ld.SHAPES:
            for name in w.DIRECT:
                file = path / ("movement-" + cell) / f"{shape}-6-{name}.json"
                records.append(dict(cell=cell, **json.loads(file.read_text())))
    base = wr.load(out / "wego.json.gz")
    metrics = summary(records, base)
    file = out / "mobility.json.gz"
    with file.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as g:
        for row in records:
            g.write(
                (
                    json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
                ).encode()
            )
    if wr.load(file) != records:
        raise ValueError("trace did not round trip")
    metrics["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    r.write(out / "mobility.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
