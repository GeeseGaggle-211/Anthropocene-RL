"""Supervised coastal interventions for the isolated Sailing engine. No save import."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import Candidate, Edge, Entity, Field, Observation
from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Relation as R

from . import landscape_data as ld
from . import landscape_probe as net
from . import opportunity_data as d

SKILLS = ("Sailing", "FoodPreservation", "Netmaking")
ROLES = ("Fisher", "Weaver", "Gatherer")
FIELDS = ("food", "fish", "land", "offshore", "stock", "cloth", *SKILLS)
GROUPS = (4, 2, 3)
VARIANTS = [(a, v) for a, v in net.fits() if v in ("detached", "joint", "product")]


def observation(x):
    """Only the permitted subset of public measurements available on #69."""
    sites = {}
    edges = []

    def add(k, kind, concept, *fields, link=R.OWNS, public=False):
        sites[k] = Entity(
            kind, concept, "visible" if public else "owned", tuple(Field(*f) for f in fields)
        )
        if k != "home":
            edges.append(Edge(link, "home", k, ()))

    n = x["Population"]
    add(
        "home",
        K.SETTLEMENT,
        "village",
        ("population", "people", n),
        ("reserves", "band", x["FoodCondition"]),
    )
    for good, key in [("Pots", "pots"), ("FishingTools", "FishingTools")]:
        add(good, K.ACCOUNT, good, ("balance", "items", x[key]))
    add(
        "land",
        K.TILE,
        "land",
        ("food", "band", x["land"]),
        ("aquatic", "flag", 0),
        link=R.AT,
        public=True,
    )
    for role in ROLES:
        add(role, K.PROFESSION, role, link=R.ELIGIBLE)
    for skill, opened in zip(SKILLS, x["skills"], strict=True):
        add(skill, K.TECHNOLOGY, skill, ("mastered", "flag", int(opened)), link=R.KNOWS)
    for i, g in enumerate(x["sites"]):
        k = f"site/{i}"
        add(
            k,
            K.GROUND,
            "ocean" if g["ocean"] else "shallows",
            ("ocean", "flag", int(g["ocean"])),
            ("distance", "tiles", g["dist"]),
            ("food", "band", g["AccessibleFood"]),
            ("biomass", "band", g["Biomass"]),
            ("productivity", "band", g["Productivity"]),
            ("condition", "band", g["Condition"]),
            link=R.NEIGHBORS,
            public=True,
        )
        edges.append(Edge(R.DRAWS, "Fisher", k, ()))
        if g["ocean"]:
            edges.append(Edge(R.UNLOCKS, "Sailing", k, ()))
    edges.extend(
        [
            Edge(R.DRAWS, "Gatherer", "land", ()),
            Edge(R.USES, "Fisher", "FishingTools", ()),
            Edge(R.USES, "FoodPreservation", "Pots", ()),
            Edge(R.USES, "Netmaking", "FishingTools", ()),
        ]
    )
    options = tuple(Candidate("home", "assign", role, (), ()) for role in ROLES)
    return Observation(
        0, 0, x["years"] * 365, 365, x["years"] * 365, None, sites, tuple(edges), options
    )


def decode(row):
    # The label includes discovery at the close. Never encode this or the
    # exact native stocks, the menu ID, fixture ID, or future catches.
    x = row["view"]
    v = observation(x)
    public, _, groups, n = d.state(v, "", [])
    common = [0.0, math.log1p(x["years"])]
    flat, links = [], []
    for y in row["branches"]:
        a, pairs = {}, []
        counts = [y["fishers"], y["weavers"], n - y["fishers"] - y["weavers"]]
        if min(counts) < 0:
            raise ValueError("overcommitted coastal crews")
        for i, (role, m) in enumerate(zip(ROLES, counts, strict=True)):
            if not m:
                continue
            name = "assign/" + role
            a[name], a[name + "/0"], a[name + "/1"] = 1.0, m / n, math.log1p(m)
            pairs.append((i, [m / n, math.log1p(m), *([0.0] * 8), 1.0]))
        links.append(pairs)
        flat.append(a)

    def result(y):
        return [
            *(
                y[k] / n
                for k in (
                    "FoodReceived",
                    "FishFood",
                    "TerrestrialFood",
                    "offshore",
                    "closing",
                    "cloth",
                )
            ),
            *map(float, y["learned"]),
        ]

    labels = torch.tensor([result(y) for y in row["branches"]])
    native = torch.tensor(result(row["native"]))
    counts = Counter({"offshore": int((labels[:, 3] > 0).sum())})
    for k, skill in enumerate(SKILLS):
        counts["open/" + skill] += int(x["skills"][k])
        counts["learned/" + skill] += int(labels[:, 6 + k].sum())
    mask = sum(int(z) << i for i, z in enumerate(x["skills"]))
    if (mask % 2 == 0 and counts["offshore"]) or len(flat) != 10:
        raise ValueError("invalid coastal fixture")
    return ld.Decision(v, public, common, groups, flat, links, labels, native, counts, mask)


def panel(path, seeds):
    out = []
    for s in seeds:
        with (path / f"{s}.jsonl").open() as f:
            rows = [json.loads(line) for line in f]
        expected = [(i, j) for i in range(48) for j in range(8 if s == 83 else 7)]
        part = [decode(row) for row in rows]
        if [(r["i"], a.t) for r, a in zip(rows, part, strict=True)] != expected:
            raise ValueError("incomplete coastal factorial")
        out.extend(part)
    return out


def setup(path):
    return net.specification(panel(path, d.TRAINING), FIELDS, GROUPS, size=16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", choices=d.TRAINING, type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net.train(args.path, args.seed, setup(args.path), prefix="coast", variants=VARIANTS)
