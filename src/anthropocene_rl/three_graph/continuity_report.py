"""Verify all-village service rollouts, pairing heads, objectives and public inputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import continuity_probe as p
from . import opportunity_report as r
from . import wego_report as wr


def decisions(rows):
    trace = Counter()
    services = Counter()
    for row in rows:
        name = row["name"]
        for step in row["log"]:
            counts = step["audit"]
            trace["owners"] += len(step["owners"])
            trace["workforce"] += sum(v for k, v in counts.items() if k.startswith("labor/"))
            for key in ("Steward", "Farmer"):
                trace[key] += counts.get("labor/" + key, 0)
            for k in p.p.c.MAINTENANCE:
                for tag in ("work/", "filled/"):
                    trace[tag + k] += counts.get(tag + k, 0)
            for meta in step["metadata"].values():
                old = meta["original"]
                if not 0 <= old <= min(len(p.w.lc.PROFILES), meta["choices"]) or meta[
                    "choices"
                ] - old > len(p.p.SLOTS):
                    raise ValueError("invalid menu prefix")
                if meta["source"] not in ("template", *p.p.SLOTS):
                    raise ValueError("unknown source")
                if old == 0:
                    if name not in p.SCRIPTS or meta["source"] == "template":
                        raise ValueError("unknown script")
                else:
                    if name in p.SCRIPTS or not math.isfinite(meta["spread"]) or meta["spread"] < 0:
                        raise ValueError("different comparison")
                    if meta["index"] >= old and meta["source"] == "template":
                        raise ValueError("missing service proposal")
                    trace["extra"] += int(meta["index"] >= old)
                    for k in ("diff_target", *(("diff_readout",) if name in p.MODELS else ())):
                        if meta[k] not in (0, 1):
                            raise ValueError("invalid decision contrast")
                        trace[k] += meta[k]
                services[meta["source"]] += 1
    return dict(
        counts=dict(trace),
        sources=dict(services),
        by_owner={
            k: round(v / trace["owners"], 7)
            for k, v in trace.items()
            if k in ("extra", "diff_target", "diff_readout")
        },
        staffing={
            k: round(trace[k] / max(1, trace["workforce"]), 7) for k in ("Steward", "Farmer")
        },
    )


def changes(table, policies, origins):
    cells = {}
    for origin in origins:
        native = wr.totals(table[origin, "native"])
        group = {}
        for m in policies:
            q = wr.totals(table[origin, m])
            group.setdefault(wr.controller(m), []).append(
                [
                    q["people"] / max(native["people"], 1),
                    q["coverage"],
                    q["people_time"] / native["people_time"],
                    q["years"],
                ]
            )
        for m, rows in group.items():
            cells.setdefault(m, []).append(np.mean(rows, 0))
    diff = {}

    def add(a, b):
        if a in cells and b in cells:
            delta = np.array(cells[a]) - np.array(cells[b])
            diff[a + " minus " + b] = dict(
                wins=int((delta[:, 0] > 0).sum()),
                losses=int((delta[:, 0] < 0).sum()),
                relative_population=delta[:, 0].round(7).tolist(),
                mean=dict(
                    zip(
                        ("relative_population", "coverage", "relative_person_time", "years"),
                        delta.mean(0).round(7).tolist(),
                        strict=True,
                    )
                ),
            )

    for m in cells:
        if m.endswith("_cost"):
            add(m, m.removesuffix("_cost") + "_absolute")
        if m.startswith("first_people_"):
            add(m, m.replace("first_people", "first_food"))
        if "_services_" in m:
            add(m, m.replace("_services_", "_plain_"))
        if m.startswith("hold-") and m != "hold-keep-3":
            add(m, "hold-keep-3")
    return diff


def summary(rows, base, *, origins=wr.ORIGINS, policies=p.POLICIES):
    native = [
        q
        for q in base
        if q["name"] == "native" and (q["origin"]["shape"], q["origin"]["t"]) in origins
    ]
    records = native + rows
    report = wr.summary(
        records, origins, ["native", *policies], menus=policies, max_choices=p.MAX_CHOICES
    )
    groups = {}
    for q in rows:
        groups.setdefault(wr.controller(q["name"]), []).append(q)
    report["choices"] = {name: decisions(group) for name, group in groups.items()}
    report["paired"] = changes(
        {((q["origin"]["shape"], q["origin"]["t"]), q["name"]): q for q in records},
        policies,
        report["complete"],
    )
    trace = Counter()
    for row in rows:
        for step in row["log"]:
            for info in step["metadata"].values():
                if info["original"]:
                    trace["ranked"] += info["choices"]
                else:
                    trace["scripted"] += 1
    # A script has no forecast. The base checker validates indices on all the slates.
    report["activity"].pop("scored_programs", None)
    report["activity"].update(trace)
    return report


def run(path, out):
    base = out / "wego.json.gz"
    rows = []
    for shape, t in wr.ORIGINS:
        for name in p.POLICIES:
            q = json.loads((path / "continuity" / f"{shape}-{t}-{name}.json").read_text())
            if (q["origin"]["shape"], q["origin"]["t"], q["name"]) != (shape, t, name):
                raise ValueError("misfiled deployment")
            rows.append(q)
    doc = summary(rows, wr.load(base))
    output = out / "continuity.json.gz"
    with output.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as g:
        for row in rows:
            g.write(
                (
                    json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
                ).encode()
            )
    if wr.load(output) != rows:
        raise ValueError("stored deployment changed")
    doc["sha256"] = {q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in (base, output)}
    r.write(out / "continuity.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
