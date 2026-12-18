"""Transfer the field forecasters to equal-potential farms with varied spatial layouts."""

from __future__ import annotations

import argparse
import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import field_controls as simple
from . import field_report as f

p, d, g, r, c = f.p, f.d, f.g, f.r, f.c
ROOTS = 16
LAYOUT = ("uniform", "concentrated", "reversed")
LEVELS = (208, 256, 320)
SHAPE = (ROOTS, len(LAYOUT), len(LEVELS), 2, 2)
FACTORS = np.array([0.125, 0.25, 0.5, 1, 1.625, 2.5])
SCORES = ("policies", "scores", "bids", "immediate")
GRID = "field-components"
DEST = "uneven-fields"
SOURCES = ("crossover.npz", "field-forecast.npz")


def fixture(raw, root, layout, level, index, milk):
    q = raw["source"]
    observed = (q["index"], raw["layout"], q["field"], q["grass"], q["species"], q["dairy"], q["q"])
    expected = (root, layout, level, g.GRAZING[root // 2 % 2], g.HOLD[index], milk, 0.4)
    if (
        observed != expected
        or raw["slot"] in (0, 1)
        or len(q["branches"]) != d.N
        or raw["opening"]["periods"][0] != raw["periods"][0][0]
    ):
        raise ValueError("changed farm, supplier or native opening")
    factors = (np.ones(6), FACTORS, FACTORS[::-1])[layout]
    np.testing.assert_array_equal(raw["potential"], factors * level)
    if sum(raw["potential"]) != 6 * level:
        raise ValueError("total land changed")


def blocks(stream, matched, starts=ROOTS):
    for i in range(starts):
        fixed = None
        for layout, level, index, milk in product(
            range(len(LAYOUT)), LEVELS, g.indices(i), (False, True)
        ):
            view = json.loads(next(stream))
            raw = json.loads(next(stream))
            fixture(raw, i, layout, level, index, milk)
            q = raw["source"]
            if fixed is None:
                g.f.cattle.check_moves(g.f.h.d.decode(q, labelled=False))
                fixed = g.orders(q)
            if fixed != g.orders(q):
                raise ValueError("different actions across economic states")
            matched.append(g.f.h.outcomes(raw["opening"]))
            yield q, d.forecasts(view, q), d.receipts(raw)
        print("matched", i + 1, flush=True)


def load(path):
    matched = []
    with gzip.open(path / "83.gz", "rt") as stream:
        d.run(path, 83, None, extra_inspection=blocks(stream, matched))
        if stream.read(1) or len(matched) != np.prod(SHAPE):
            raise ValueError("incomplete or additional rows")
    with (path / "follow.npz").open("xb") as out:
        np.savez_compressed(out, native=np.asarray(matched, dtype=np.float32))
    a = r.arrays(p.location(path, 83) / "summary.npz")
    for s in (*d.SEEDS, 83):
        old = r.arrays(p.location(path.parent / "field", s) / "summary.npz")
        if set(old["keys"]) & set(a["keys"]):
            raise ValueError("duplicate old public inputs")


def histogram(compact):
    result = []
    for n in (2, 4):
        unique, ix = np.unique(compact[:, 35 : 35 + n], axis=0, return_inverse=True)
        ambiguity = sum(
            len(z)
            for i in range(len(unique))
            if len(np.unique(z := compact[ix == i, :35], axis=0)) > 1
        )
        result.append([len(unique), ambiguity])
    return [len(compact), *result]


def replay(data, old, source):
    names = data["policies"].tolist()
    other = old["policies"].tolist()
    if set(other) - set(names) or len(names) != len(set(names)):
        raise ValueError("missing or duplicate prior readouts")
    ids = [names.index(k) for k in other]
    for key in old:
        np.testing.assert_array_equal(data[key][ids] if key in SCORES else data[key], old[key])
    new = [i for i, k in enumerate(names) if k not in other]
    if len(new) != len(d.ARMS) * len(d.SEEDS) * len(p.COMPONENTS) * 2:
        raise ValueError("incomplete paired fits")
    return {k: data[k][new] for k in SCORES}


def grid_report(raw, old, source):
    cases = source["group"]
    names = raw["policies"]
    np.testing.assert_array_equal(cases.ravel(), old["public"])
    joint = dict(source, **{k: raw[k] for k in SCORES[:3]})
    c.validate(joint)
    food = source["truth"][..., c.J["complete"]].astype(float).mean(-1)
    advantage = f.gap_difference(food)
    z = f.gap_difference(raw["scores"][:, cases].astype(float))
    return dict(
        field=c.compare(g.LEVELS, advantage, z, source["food_band"][cases], names, cases),
        decisions=c.offer_loss(joint, food),
    )


def original(path, out):
    home = path.parent / "field"
    train = p.load(home, d.SEEDS)
    data, history = f.forecasts(home, train, p.load(home, [83]), components=path)
    raw, old = (r.arrays(out / k) for k in SOURCES)
    extra = replay(data, old, raw)
    counts = {
        str(s): histogram(p.read(p.load(home, [s]), ["compact"])["compact"].numpy())
        for s in (*d.SEEDS, 83)
    }
    doc = grid_report(extra, old, raw)
    with (out / f"{GRID}.npz").open("xb") as dest:
        np.savez_compressed(dest, **extra)
    curves = {k: v for k, v in history.items() if k.split("_")[1] in p.COMPONENTS}
    r.write(
        out / f"{GRID}.json",
        dict(
            history=curves,
            reference={k: d.checksum(out / k) for k in SOURCES},
            support=counts,
            **doc,
        ),
    )


def controls(path):
    simple.run(path, p.load(path.parent / "field", d.SEEDS), p.load(path, [83]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("mode", choices=("grid", "load", "controls"))
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == "grid":
        original(args.path, args.out)
    elif args.mode == "load":
        load(args.path)
    else:
        controls(args.path)
