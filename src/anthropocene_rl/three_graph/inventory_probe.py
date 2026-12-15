"""Economic contrasts over alternate units for the same posted price."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn

from . import landscape_probe as net
from . import price_collect as c

GOODS = tuple(g for g in c.GOODS if g != "Wood")
FIELDS = (
    *net.ldata.FIELDS,
    *("received_" + k for k in GOODS),
    "received",
    "paid",
    "consumed",
    "traction",
    "acquired",
)
GROUPS = (*net.GROUPS, len(GOODS), 2, 3)
DIMS = 4 * len(c.GOODS)
REGIMES = ("plain", "current")


@dataclass
class Market:
    row: net.ldata.Decision
    goods: str
    panel: str
    ids: list
    metadata: list
    unique: int
    native: list
    species: str


def exposure(program, stock):
    q = {k: [0.0] * 4 for k in c.GOODS}
    for home, schedule in c.policies(program):
        key = schedule["Good"]
        x = stock[home][key]
        V, N = schedule["V"], schedule["N"]
        if q[key][0] or not V >= 0 or not N > 0:
            raise ValueError("invalid exponential offer")
        slope = x / N
        marginal = V * math.exp(-slope)
        q[key] = [1.0, math.log1p(marginal), math.log1p(slope), float(x > schedule["Floor"])]
    return [z for k in c.GOODS for z in q[k]]


def observed(record, label):
    imports = [
        record.get("2/imports/" + g, 0)
        + int(g == "Cloth") * record.get("2/imports/AnimalFabric", 0)
        for g in GOODS
    ]
    paid = record.get("2/exports/Wood", 0)
    return [
        *imports,
        sum(imports),
        paid,
        label["consumed"],
        record.get("2/traction", 0) + record.get("1/traction", 0),
        record.get("2/buy", 0),
    ]


def decode(raw, item, direct=False, *, methods=None):
    view = c.u.c.Observation.decode(raw["view"])
    programs, index = c.proposals(view, raw["requests"])
    settled = item["settled"]
    if (
        item["t"] != raw["t"]
        or index != item["index"]
        or item["hash"] != c.u.c.pc.signature(programs)
    ):
        raise ValueError("changed price semantics")
    c.verify(raw, settled, index)
    measured = net.ldata.decode(
        dict(raw, requests=programs, labels=settled["labels"], native=settled["native"])
    )
    extra = torch.tensor(
        [observed(r, y) for r, y in zip(settled["outcomes"][1:], settled["labels"], strict=True)],
        dtype=torch.float32,
    )
    combined = torch.cat([measured.y, extra], 1)
    at_open = c.positions(view)
    # Only actual request terms and public balances. The identity of the
    # supplying good and the price interpretation are withheld.
    for x, program in zip(measured.flat, programs, strict=True):
        for i, t in enumerate(exposure(program, at_open)):
            x[f"public-price/{i}"] = t
    ids = [i for group in index for i in group]
    expanded = replace(
        measured,
        flat=[measured.flat[i] for i in ids],
        links=[measured.links[i] for i in ids],
        y=combined[ids],
    )
    trace = []
    for a in raw["requests"]:
        offers = list(c.policies(a))
        clamped = sum(at_open[h][x["Good"]] / x["N"] > c.CAP for h, x in offers)
        food = any(x["Good"] == "Food" for h, x in offers)
        offer = [(h, x) for h, x in offers if x["Good"] == raw["offered"]]
        trace.append(
            [
                len(offers),
                clamped,
                int(food),
                int(any(x["Good"] == "Wood" for _, x in offers)),
                int(bool(offer)),
                sum(at_open[h][x["Good"]] / x["N"] for h, x in offer),
            ]
        )
    if direct:
        from .union_probe import METHODS

        keys = METHODS if methods is None else methods
        if set(keys) != set(raw["traces"]):
            raise ValueError("changed proposal identities")
        groups = [raw["traces"][k]["index"] for k in keys]
    else:
        groups = raw["index"]
    native = [*measured.native.tolist(), *observed(settled["outcomes"][0], settled["native"])]
    return Market(
        expanded, raw["offered"], raw["panel"], groups, trace, len(programs), native, raw["species"]
    )


def read(path, seed, *, direct=False, n=None, drafts=None, methods=None):
    with (
        gzip.open(drafts or c.source(path, seed, direct), "rt") as f,
        gzip.open(c.file(path, seed, direct), "rt") as reports,
    ):
        for i in range(n or c.u.COUNT[seed]):
            raw, item = json.loads(next(f)), json.loads(next(reports))
            if raw["t"] != i or raw["owner"] != 2:
                raise ValueError("unexpected town")
            yield decode(raw, item, direct=direct, methods=methods)
        if n is None and (f.readline() or reports.readline()):
            raise ValueError("extra price decisions")


def setup(rows):
    data, spec, order = net.specification(rows, FIELDS, GROUPS)
    spec["price"] = tuple(spec["acts"].index(f"public-price/{i}") for i in range(DIMS))
    spec["norms"]["actions_mean"][list(spec["price"])] = 0
    return data, spec, order


def strip(batch, indices):
    x = batch.x.clone()
    x[:, indices] = 0
    return replace(batch, x=x)


def same_program(v):
    cells = v.reshape(-1, len(c.MODES), v.shape[-1])
    return (cells - cells.mean(1, keepdim=True)).reshape_as(v)


class Forecast(net.Network):
    def __init__(self, arm, variant, spec):
        if variant not in REGIMES or spec["fields"] != FIELDS:
            raise ValueError("invalid price model")
        super().__init__(arm, "joint", spec)
        self.current = variant == "current"
        self.factors = nn.Sequential(nn.Linear(DIMS, 64), nn.GELU(), nn.Linear(64, len(FIELDS)))
        self.public = spec["price"]

    def forward(self, b, observation=None):
        # The residual opportunity readout is the only consumer of explicit
        # marginal values on both flat and graph paths.
        a, m = super().forward(strip(b, self.public), observation)
        if self.current:
            m = m + self.factors(b.x[:, self.public])
        return a, m

    def objective(self, b, y):
        a, m = self(b)
        w = net.base.loss_weight(b.owner, b.graph.size)

        def mse(z):
            return (w * z.square().mean(1)).sum()

        def subtract(z):
            return net.base.center(z, b.owner, b.graph.size)

        delta = a - (y - self.absolute_mean) / self.absolute_sd
        cost = m - y / self.margins_sd
        return mse(delta) + mse(subtract(delta)), mse(subtract(cost)) + mse(same_program(cost))


def fitting(path):
    rows = [item.row for seed in net.d.TRAINING for item in read(path, seed)]
    return setup(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=net.d.TRAINING, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net.train(
        args.path,
        args.seed,
        fitting(args.path),
        prefix="price",
        variants=[(a, v) for v in REGIMES for a in net.base.ARMS],
        network=Forecast,
    )
