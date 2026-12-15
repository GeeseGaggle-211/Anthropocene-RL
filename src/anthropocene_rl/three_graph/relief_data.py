"""Cross-fitted approximations of visible herd and meal consequences, before resolution."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import preview_data as d
from . import relief_collect as c
from .landscape_report import checksum

FIELDS = (
    "gap",
    "animals",
    "consumed",
    "required",
    "people",
    "harvest",
    "carcass",
    "products",
    "fishing",
    "terrestrial",
    "first_balance",
    "wood",
    "imports",
    "deliveries",
    "second_animals",
    "total_consumed",
    "total_gap",
    "second_people",
    "closing_food",
    "lake",
    "marine",
    "crop",
    "forage",
    "hunt",
)
J = {k: i for i, k in enumerate(FIELDS)}
CHARGES = (0.05, 0.25, 1.0)
REFERENCE = c.SLOTS.index("continue/off")


def physical(record, n, need, animals, wood):
    a = record["first"]
    b = record["both"]
    if b["initial"] != n:
        raise ValueError("different opening population")
    return [
        a["starvation"] / need,
        record["animals"] / animals,
        a["consumed"] / need,
        a["required"] / need,
        a["people"] / n,
        a["harvest"] / need,
        a["slaughter"] / need,
        a["products"] / need,
        a["fish"] / need,
        record["sources"]["terrestrial"] / need,
        a["closingFood"] / need,
        record["paidWood"] / wood,
        b["imports"] / need,
        b["deliveries"],
        record["closing"] / animals,
        b["consumed"] / need,
        b["starvation"] / need,
        b["people"] / n,
        b["closingFood"] / need,
        *(record["sources"][k] / need for k in ("lake", "marine", "crop", "forage", "hunt")),
    ]


def public(v, proposals, outlook, *, external=False):
    rate, pop, linked = d.measure(v)
    (n,) = pop.values()
    if linked != n:
        raise ValueError("unexpected attached party")
    need = rate * n
    animals = np.array(c.herd(v))
    (stock,) = d.q.prices.positions(v).values()
    h = animals.sum()
    x, terms = [], []
    for program, projection in zip(proposals, outlook, strict=True):
        (plan,) = program["plans"]
        (context,) = projection
        intent = plan["Intent"]
        free = {a["Role"]: a["Population"] for a in intent["Assignments"]}
        chosen = float(intent.get("HerdTargetSet", False))
        target = intent.get("HerdTarget", 0)
        if target < 0 or (not external and target > h) or (not chosen and target):
            raise ValueError("unexpected herd target")
        herd = free.get("Herder", 0)
        fraction = max(0, h - target) * chosen / h
        # Simple proxy for exposure by species. The eventual change also
        # depends on breeding, exchanges, grouping and the carrying limit.
        active = animals * chosen
        breeding = intent["ManagedBreedingIntensity"]
        x.append([*(active * fraction), *active, chosen * herd, chosen * breeding * h])
        food = np.asarray(context["items"]["Food"]).reshape(4, 2).mean(1)
        terms.append(
            [
                *(animals / n),
                h / n,
                chosen,
                target / n,
                herd / n,
                breeding,
                stock["Food"] / need,
                stock["Wood"] / n,
                *(food / need),
            ]
        )
    return dict(
        pressure=np.array(x),
        cells=np.array(terms),
        stock=stock["Food"] / need,
        need=need,
        population=n,
        animals=h,
        mixed=(animals > 0).sum() > 1,
        wood=stock["Wood"],
    )


def make(v, raw, orders, seed):
    z = public(v, orders, raw["outlook"])
    t = raw["t"]
    if not math.isclose(z["stock"], (c.HELD if seed == 83 else c.FIT)[t % 3], rel_tol=1.0e-6):
        raise ValueError("different opening stock")

    def side(part):
        return np.array(
            [
                physical(x, z["population"], z["need"], z["animals"], z["wood"])
                for x in [part["native"], *part["labels"]]
            ]
        )

    settled = np.stack([side(s) for s in raw["outcomes"]], 1)
    truth = settled.mean(1)
    return dict(
        **z,
        stream=seed,
        t=t,
        slots=np.array([raw["slots"][k] for k in c.SLOTS]),
        truth=truth[1:],
        native=truth[0],
        by_ask=settled[1:],
        native_ask=settled[0],
    )


def assemble(rows, actors, spec):
    x = d.public([(v, p, r["outlook"]) for v, r, p, _ in rows], actors, spec)
    individual = [make(*r) for r in rows]
    for key in individual[0]:
        merge = np.concatenate if key in ("pressure", "cells", "truth", "by_ask") else np.stack
        x[key] = merge([q[key] for q in individual])
    return x


def lookup(data):
    return data["slots"] + data["sizes"].cumsum()[:, None] - data["sizes"][:, None]


def owner(data):
    return np.repeat(np.arange(len(data["sizes"])), data["sizes"])


def responses(fit):
    # One entry for every distinct query on a given staffing. Ignore the
    # crossed quotes since they cannot change the opening receipt.
    slots = lookup(fit)[:, : len(c.ROLES) * len(c.TARGETS)].reshape(-1, len(c.TARGETS))
    target, indices = np.unique(slots[:, 1:].ravel(), return_index=True)
    baseline = np.repeat(slots[:, 0], len(c.TARGETS) - 1)[indices]
    if not np.array_equal(owner(fit)[target], owner(fit)[baseline]):
        raise ValueError("different paired opening")
    y = fit["truth"][:, [J["carcass"], J["animals"]]]
    scale = np.column_stack([fit["need"], fit["animals"]])[owner(fit)[target]]
    return target, (y[target] - y[baseline]) * scale


def fit_proxy(fit, take):
    idx, y = responses(fit)
    active = take[owner(fit)[idx]]
    if not active.any():
        raise ValueError("no independent fitting examples")
    x = fit["pressure"][idx[active]]
    # Fixed regularization and no intercept. An inactive target gives zero
    # difference from its own controls exactly.
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y[active])


def rough(value):
    """Geometric bands using the same minimum width as the public outlook."""
    absolute = np.abs(value)
    low = 2.0 ** np.floor(np.log2(np.maximum(absolute, 2.0**-10)))
    return np.sign(value) * np.where(absolute < 2.0**-10, 2.0**-11, 1.5 * low)


def project(x, beta):
    # Inputs to this function are public counts and requests only.
    scale = np.column_stack([x["need"], x["animals"]])[owner(x)]
    hints = rough(x["pressure"] @ beta) / scale
    if not np.isfinite(hints).all():
        raise ValueError("nonfinite herd estimate")
    return hints


def hints(fit, held):
    if set(fit["stream"]) != set(d.d.TRAINING) or set(held["stream"]) != {83}:
        raise ValueError("crossed fitting sets")
    who = owner(fit)
    projected = np.zeros((len(who), 2))
    coefficients = []
    for seed in d.d.TRAINING:
        keep = fit["stream"] != seed
        weight = fit_proxy(fit, keep)
        coefficients.append(weight)
        projected[~keep[who]] = project(fit, weight)[~keep[who]]
    combined = fit_proxy(fit, np.ones(len(fit["stream"]), bool))
    return projected, project(held, combined), np.stack([*coefficients, combined])


def read(path, seed, n=c.f.ROOTS):
    prior = None
    with gzip.open(c.file(path, seed), "rt") as stream:
        for t in range(3 * n):
            raw = json.loads(next(stream))
            if raw["t"] != t or raw["owner"] != 2:
                raise ValueError("wrong opening order")
            v, orders = c.check(raw, seed)
            # Recreate the workforce exactly across opening sibling stocks.
            signature = [
                [
                    (x["Role"], x["Population"])
                    for x in orders[raw["slots"][role + "/off"]]["plans"][0]["Intent"][
                        "Assignments"
                    ]
                ]
                for role in c.ROLES
            ]
            if t % 3 and signature != prior:
                raise ValueError("different labor by stock")
            prior = signature
            yield v, raw, orders, seed
        if stream.readline():
            raise ValueError("surplus reserve rows")


def materialize(path):
    actors, spec = d.controllers(path)

    def build(seeds):
        pieces = []
        for s in seeds:
            pending = []
            for row in read(path, s):
                pending.append(row)
                if len(pending) == 8:
                    pieces.append(assemble(pending, actors, spec))
                    pending = []
            if pending:
                raise ValueError("incomplete minibatch")
            print("public inputs", s, flush=True)
        return {k: np.concatenate([x[k] for x in pieces]) for k in pieces[0]}

    fit, held = build(d.d.TRAINING), build((83,))
    first, second, weights = hints(fit, held)
    for key, data, projection, seeds in (
        ("fit", fit, first, d.d.TRAINING),
        ("held", held, second, (83,)),
    ):
        data.update(
            hints=projection,
            weights=weights,
            fields=np.array(FIELDS),
            menu=np.array(c.SLOTS),
            source=d.source(path),
            inputs=np.array([checksum(c.file(path, s)) for s in seeds]),
        )
        validate(data, key == "held")
        with (path / (key + ".npz")).open("xb") as f:
            np.savez_compressed(f, **data)


def validate(data, held, n=c.f.ROOTS):
    streams = (83,) if held else d.d.TRAINING
    count = len(streams) * 3 * n
    total = data["sizes"].sum()
    if (
        tuple(data["fields"]) != FIELDS
        or tuple(data["menu"]) != c.SLOTS
        or not np.array_equal(data["stream"], np.repeat(streams, 3 * n))
        or not np.array_equal(data["t"], np.tile(np.arange(3 * n), len(streams)))
        or data["slots"].shape != (count, len(c.SLOTS))
        or (data["slots"] < 0).any()
        or (data["slots"] >= data["sizes"][:, None]).any()
        or not all(
            np.array_equal(np.unique(z), np.arange(s))
            for z, s in zip(data["slots"], data["sizes"], strict=True)
        )
        or data["truth"].shape != (total, len(FIELDS))
        or data["by_ask"].shape != (total, 2, len(FIELDS))
        or not np.array_equal(data["truth"], data["by_ask"].mean(1))
        or not np.array_equal(data["native"], data["native_ask"].mean(1))
        or not np.array_equal(data["by_ask"][:, 0, :11], data["by_ask"][:, 1, :11])
        or not np.array_equal(data["by_ask"][:, 0, 19:], data["by_ask"][:, 1, 19:])
        or not all(
            np.isfinite(data[k]).all() for k in ("truth", "native", "hints", "pressure", "weights")
        )
        or data["hints"].shape != (total, 2)
    ):
        raise ValueError("invalid opening relief panel")


def load(path, held):
    with np.load(path / ("held.npz" if held else "fit.npz"), allow_pickle=False) as f:
        rows = dict(f)
    validate(rows, held)
    if not np.array_equal(rows["source"], d.source(path)):
        raise ValueError("changed pretrained actor")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    materialize(args.path)
