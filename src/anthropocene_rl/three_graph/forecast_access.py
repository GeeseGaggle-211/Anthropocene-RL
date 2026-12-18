"""Separate missing projection coverage from choices the policy could make."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import forecast_openings as op

w, d, f = op.w, op.d, op.f
KEY = "forecast-access"
FLAGS = ("agriculture", "husbandry", "fishing")


def entry(view):
    has = {q.subject for q in view.candidates if q.family == "Economy"}
    homes = {}
    for name, v in view.entities.items():
        if v.kind != d.K.SETTLEMENT or v.provenance != "owned":
            continue
        z = d.d.measures(v)
        homes[name] = {k: int(z[k]) for k in ("population", "linked", *FLAGS)}
    expected = {key for key, h in homes.items() if h["population"] > 0 and any(h[k] for k in FLAGS)}
    if has != expected:
        raise ValueError("native capability and observable conditions differ")
    parties = sum(v.kind == d.K.PARTY and v.provenance == "owned" for v in view.entities.values())
    return dict(homes=homes, parties=parties, eligible=sorted(has))


def read_access(path, probe):
    records = []
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for shape in w.ld.SHAPES:
            for origin, save in w.roots(path, shape):
                root = client.load(w.Checkpoint(client.build, save, ()))
                records.append(
                    dict(
                        origin=origin,
                        build=client.build,
                        actors={str(i): entry(client.observe(root, i)) for i in root.players},
                    )
                )
    return records


def summary(table, records):
    if len(table) != 2 * len(records):
        raise ValueError("unmatched public frames")
    counts = defaultdict(Counter)
    for x, left, right in zip(records, table[::2], table[1::2], strict=True):
        root = x["origin"]
        for other in (left, right):
            if (root, x["build"]) != (other["origin"], other["build"]):
                raise ValueError("observation from another root")
        actors = x["actors"]
        if any(
            [str(row["owner"]) for row in block["cells"]] != list(actors) for block in (left, right)
        ):
            raise ValueError("incomplete owner set")
        for a, b in zip(left["cells"], right["cells"], strict=True):
            owner = actors[str(a["owner"])]
            houses = list(owner["homes"].values())
            resident = sum(h["population"] for h in houses)
            linked = sum(h["linked"] for h in houses)
            knows = bool(owner["eligible"])
            if any(bool(z["queries"]) != knows for z in [a, b]):
                raise ValueError("incorrect plan access")
            for k in ("all", str(root["t"]), root["shape"]):
                counts[k].update(owners=1, residents=resident, people=linked, enabled=int(knows))
                if not knows:
                    counts[k].update(
                        no_residents=int(resident == 0),
                        no_capability=int(resident > 0),
                        no_parties=int(not owner["parties"]),
                        unserved_people=linked,
                    )
    return {key: dict(v) for key, v in counts.items()}


def variation(raw):
    offsets = raw["sizes"].cumsum() - raw["sizes"]
    missing = np.maximum.reduceat(raw["preview"][:, 0], offsets) == 0
    active = {}
    for k in ("first_people", "first_food", "first_missing"):
        y = raw["truth"][:, d.FIELDS.index(k)]
        gap = np.maximum.reduceat(y, offsets) - np.minimum.reduceat(y, offsets)
        active[k] = int((missing & (gap > 1e-7)).sum())
    return dict(openings=len(missing), unserved=int(missing.sum()), changed=active)


def run(path, probe, out):
    scored = json.loads((out / "preview.json").read_text())["sha256"]
    records = read_access(path, probe)
    table, _ = op.read(out)
    training = {}
    for k in ("fit", "held"):
        file = path.parent / "reviewed" / (k + ".npz")
        if f.r.checksum(file) != scored[file.name]:
            raise ValueError("different archive of public estimates")
        training[k] = variation(f.p.load(file.parent, held=k == "held"))
    files = [out / "preview.json", out / (op.KEY + ".json.gz")]
    op.wr.r.write(
        out / (KEY + ".json"),
        dict(
            access=summary(table, records),
            evidence=records,
            menus=training,
            source={q.name: f.r.checksum(q) for q in files},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--out", default=op.wr.r.OUTPUT, type=Path)
    args = parser.parse_args()
    run(args.path, args.probe, args.out)
