"""Run only the declared decisions and all their ties through six native resolutions."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from . import household_data as d
from . import reserve_collect as m

c = d.c
POLICIES = (
    "original",
    "rough",
    "preview_cost",
    *(f"{k}_{q}" for k in d.h.d.MODES for q in ("policy", "cost")),
)
LEARNED = (*[f"pooled_{k}_joint" for k in d.h.m.ARMS], *[f"{k}_linked" for k in d.h.m.ARMS])
SIMPLE = tuple(dict.fromkeys(n[:-3] for n in c.c.ACTORS if n[:-3] not in LEARNED))
J = m.J


def elections(a, z):
    merged = d.h.combined(a, z, c.ROOTS)
    methods = list(merged["selectors"])
    actors = list(a["actors"])
    if len(LEARNED) != 6 or len(SIMPLE) != 7 or tuple(a["charges"]) != (0.05, 0.25, 1):
        raise ValueError("different continuation cohort")
    weights = {}
    columns = {}
    for family in (*LEARNED, *SIMPLE):
        for seed in d.h.m.SEEDS:
            name = f"{family}_{seed}"
            j = actors.index(name)
            slots = merged["slots"][:, j]
            for policy in POLICIES if family in LEARNED else ("original",):
                if policy == "original":
                    bits = np.ones(len(slots), np.uint16)
                else:
                    (arm,) = set(family.split("_")) & set(d.h.m.ARMS)
                    k = "rough" if policy == "rough" else f"{arm}_{policy}_{seed}"
                    bits = merged["fine"][methods.index(k), :, j, 1]
                key = (family, str(seed), policy)
                # Retain a singleton charge axis so each request is checked
                # against its own row, including mobile and repeated slots.
                weights[key] = d.t.weights(bits[:, None], slots)[:, 0]
                columns[key] = slots
    keys = np.asarray(list(weights))
    ids = np.stack(list(columns.values()), axis=1)
    w = np.stack(list(weights.values()), axis=1)
    np.testing.assert_allclose(w.sum(-1), 1, atol=1e-12, rtol=0)
    return dict(keys=keys, ids=ids, weights=w)


def series(row, previous):
    y = m.path(row, previous["both"])
    earlier = previous["first"]
    if y[0, J["animals"]] != previous["animals"] or y[1, J["animals"]] != previous["closing"]:
        raise ValueError("changed end-of-turn herd")
    for k, j in J.items():
        if k != "animals" and not math.isclose(y[0, j], earlier[k], rel_tol=1.0e-7, abs_tol=1.0e-6):
            raise ValueError("first household decision changed")
    return y


def take(e, t):
    return np.unique(e["ids"][t][e["weights"][t] > 0])


def result_path(path, t):
    return path / f"later-{t}.npz"


def collect(path, probe, start, n):
    a, z = d.arrays(path)
    e = elections(a, z)
    submitted = list(c.proposals(path))
    offset = a["sizes"].cumsum() - a["sizes"]
    begin = time.monotonic()
    with subprocess.Popen(
        c.command(probe, "follow", start, n),
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        try:
            for t in range(start * 3, (start + n) * 3):
                q = json.loads(proc.stdout.readline())
                c.opening(q, t)
                with gzip.open(c.c.file(path, t), "rt") as stream:
                    raw = json.load(stream)
                if any(q[k] != raw[k] for k in q):
                    raise ValueError("changed follow-up opening")
                _, bodies, _ = c.inspect(raw, submitted[t], t)
                ids = take(e, t)
                ix = ids - offset[t]
                if ix.min() < 0 or ix.max() >= len(bodies):
                    raise ValueError("foreign decision")
                orders = [bodies[i] for i in ix]
                print(
                    json.dumps(orders, allow_nan=False, separators=(",", ":")),
                    file=proc.stdin,
                    flush=True,
                )
                chosen = []
                native = []
                for ask, old in zip(c.f.ASK, raw["outcomes"], strict=True):
                    current = json.loads(proc.stdout.readline())
                    if (
                        current["ask"] != old["ask"]
                        or old["ask"] != ask
                        or len(current["labels"]) != len(ix)
                    ):
                        raise ValueError("price or choice drift")
                    native.append(series(current["native"], old["native"]))
                    chosen.append(
                        [
                            series(y, old["labels"][i])
                            for y, i in zip(current["labels"], ix, strict=True)
                        ]
                    )
                with result_path(path, t).open("xb") as file:
                    np.savez_compressed(
                        file,
                        ids=ids,
                        physical=np.stack(chosen, axis=1),
                        native=np.stack(native),
                        view=a["queries"][t],
                        origin=a["inputs"][t],
                    )
                print(t, len(orders), round(time.monotonic() - begin, 2), flush=True)
            if proc.stdout.readline() or proc.wait() != 0:
                raise ValueError("incomplete native continuation")
        finally:
            if proc.poll() is None:
                proc.terminate()


def pack(path, a, z):
    e = elections(a, z)
    indices, actual, native = [], [], []
    for t in range(c.N):
        part = d.r.arrays(result_path(path, t))
        if str(part["view"]) != a["queries"][t] or str(part["origin"]) != a["inputs"][t]:
            raise ValueError("different sample")
        np.testing.assert_array_equal(part["ids"], take(e, t))
        indices.append(part["ids"])
        actual.append(part["physical"])
        native.append(part["native"])
    return dict(
        ids=np.concatenate(indices),
        physical=np.concatenate(actual),
        native=np.stack(native),
        fields=np.array(m.FIELDS),
        asks=np.array(c.f.ASK),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=c.ROOTS)
    args = parser.parse_args()
    collect(args.path, args.probe, args.start, args.count)
