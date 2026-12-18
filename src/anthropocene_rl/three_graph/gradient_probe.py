"""Locate the crop-versus-herd crossover using only frozen predictions."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import herd_food as f
from . import horizon_report as horizons
from . import opportunity_report as r
from .landscape_report import checksum
from .proposal_collect import signature

LEVELS = (20, 50, 90, 130, 180, 240, 330, 490)
GRAZING = (20, 620)
WIDTH = (len(LEVELS), len(GRAZING), 2, 2)
STARTS = 32
BIDS = 3
PLANS = len(f.cattle.CHOICES)
HOLD = f.cattle.HERDS
N = f.cattle.N


def public_key(q):
    """Exact offer and observation equality, excluding outcomes, root and regime."""
    if q["past"] or q["change"]:
        raise ValueError("unexpected past terms")
    return signature((q["view"], q["good"], q["past"], [a["tokens"] for a in q["branches"]]))


def band(row):
    return math.expm1(row.public["fields/food"])


def indices(i):
    j = i // 2 % len(HOLD)
    return j, (j + 3) % len(HOLD)


def orders(q):
    """Hold the actual request fixed, including the identity of each ground.

    Candidate offsets can move and the public biomass of a named ground can
    change under the intervention. Neither is an amount chosen by the Elder.
    """
    candidates = q["view"]["Candidates"]

    def request(t):
        c = candidates[t["address"]]
        return c["Subject"], c["Family"], c["Target"], c["Route"], t["x"]

    return [[request(t) for t in a["tokens"]] for a in q["branches"]]


def read(file, n=STARTS):
    unique = {}
    scores = []
    observed = []
    labels = []
    counts = []
    catalog = []
    species = []
    definition = None
    with gzip.open(file, "rt") as g:
        for i in range(n):
            types = indices(i)
            species.append(types)
            fixed = None
            for level, grass, index, milk in product(LEVELS, GRAZING, types, (False, True)):
                raw = json.loads(next(g))
                q = raw["source"]
                if (q["index"], q["field"], q["grass"], q["species"], q["dairy"], q["q"]) != (
                    i,
                    level,
                    grass,
                    HOLD[index],
                    milk,
                    0.4,
                ) or len(q["branches"]) != N:
                    raise ValueError("changed agricultural stress test")
                key = public_key(q)
                original, physical = f.decode(q, raw)
                if key not in unique:
                    herd = f.cattle.decode(q)
                    if definition is not None and herd.rules != definition:
                        raise ValueError("species drift")
                    definition = herd.rules
                    unique[key] = len(scores)
                    scores.append((original, herd))
                    catalog.append(key)
                    observed.append(band(original))
                j = unique[key]
                if scores[j][0] != original:
                    raise ValueError("different public program")
                if fixed is None:
                    f.cattle.check_moves(original)
                    fixed = orders(q)
                if orders(q) != fixed:
                    raise ValueError("changed semantic order")
                counts.append(j)
                labels.append(physical)
            print("matched", i + 1, len(unique), flush=True)
        if g.read():
            raise ValueError("extra openings")
    shape = (n, *WIDTH)
    y = np.stack(labels)
    return scores, dict(
        keys=np.array(catalog),
        group=np.array(counts).reshape(shape),
        types=np.array(species),
        choices=np.array(f.cattle.CHOICES),
        fields=np.array(f.h.FIELDS),
        levels=np.array(LEVELS),
        pasture=np.array(GRAZING),
        truth=y[:, 1:].reshape(*shape, PLANS, BIDS, -1),
        native=y[:, 0].reshape(*shape, -1),
        food_band=np.array(observed),
    )


def rank(values, price, unique):
    qty = values.reshape(unique, PLANS, BIDS)
    if not np.isfinite(qty).all() or not np.isfinite(price).all():
        raise ValueError("nonfinite frozen prediction")
    bid = price.reshape(qty.shape).argmax(-1)
    return qty.mean(-1), bid.astype(np.uint8)


@torch.inference_mode()
def markets(path, scores):
    fit, spec, _ = f.h.training(path)
    inputs = r.blocks([q for q, _ in scores], spec)
    forecasts, _ = f.z.forecasts(path, fit, spec, inputs)
    return {
        "market_" + k: rank(z[:, f.FOOD], f.price(z.astype(float)), len(scores))
        for k, z in forecasts.items()
    }


def specialist(path, scores):
    forecasts = horizons.herd_predictions(path, [q for _, q in scores])
    return {k: rank(z[:, 0], f.herd.price(z), len(scores)) for k, z in forecasts.items()}


def extreme_bands(path):
    values = []
    with gzip.open(path / "83.jsonl.gz", "rt") as g:
        for row in map(json.loads, g):
            v = f.h.d.Observation.decode(row["view"])
            state = f.h.d.state(v, f.h.d.GOODS[row["good"]], row["past"])
            values.append(math.expm1(state[0]["fields/food"]))
    return np.array(values).reshape(f.herd.SHAPE)


def run(path, where):
    source = path / "83.jsonl.gz"
    scores, raw = read(source)
    print("different public records", len(scores), Counter(raw["food_band"]), flush=True)
    if where == "market":
        out = markets(path.parent / "harvest", scores)
    else:
        out = specialist(path.parent / "herds", scores)
        raw["extreme_band"] = extreme_bands(path.parent / "herds")
    with (path / (where + ".npz")).open("xb") as g:
        names = list(out)
        skills, bids = zip(*out.values(), strict=True)
        np.savez_compressed(
            g,
            **raw,
            policies=np.array(names),
            scores=np.stack(skills),
            bids=np.stack(bids),
            digest=checksum(source),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("where", choices=("market", "herd"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.where)
