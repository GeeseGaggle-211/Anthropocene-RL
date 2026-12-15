"""Check whether automated animal management had the same access to ordinary markets."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import harvest_probe as h
from . import horizon_data as long
from . import landscape_report as report
from . import opportunity_report as r

LABELS = ("herd", "gradient", "horizon")
SOURCES = {"herd": "herd-food", "gradient": "crossover", "horizon": "horizon"}
INPUT = {"herd": "forage", "gradient": "gradient", "horizon": "horizon"}
ACCOUNT = ("native", "direct")
TAGS = ("index", "species", "field", "grass", "site", "q", "good")


def orders(key, n):
    if key == "horizon":
        return (13 * np.arange(n) + 7) % long.OPTIONS
    root, cell = np.divmod(np.arange(n), 64)
    return (root * 7 + cell * 13 + 3) % long.herd.N


def short(q):
    return np.array(h.outcomes(q), dtype=np.float32)


def trajectory(branch, contexts):
    days = branch["opening"]["days"]
    return np.array([long.labels(branch, k, days) for k in contexts], dtype=np.float32)


def pair(key, original, replay, j):
    if key == "horizon":
        q = original
        if replay["direct"]["tokens"] != q["branches"][j]["tokens"]:
            raise ValueError("different direct order")
        values = {}
        for name, paths, a, b in (
            ("native", (*long.CONTEXTS, "automatic"), q["native"], replay["native"]),
            ("direct", long.CONTEXTS, q["branches"][j], replay["direct"]),
        ):
            values[name] = np.stack([trajectory(x, paths) for x in (a, b)])
    else:
        q = original["source"]
        values = {}
        for name, index, y, b in (
            ("native", 0, q["native"], replay["automatic"]),
            ("direct", j + 1, q["branches"][j]["y"], replay["direct"]),
        ):
            a = dict(y=y, periods=original["periods"][index])
            values[name] = np.stack([short(a), short(b)])
    tags = TAGS if key == "horizon" else (*TAGS, "dairy")
    if any(q[k] != replay[k] for k in tags) or j != replay["choice"] or not replay["same"]:
        raise ValueError("changed public opening")
    return values


def read(path, key, roots=32):
    original = path.parent / INPUT[key] / "83.jsonl.gz"
    twin = path / (key + ".gz")
    n = roots if key == "horizon" else roots * 64
    choice = orders(key, n)
    with gzip.open(original, "rt") as a, gzip.open(twin, "rt") as b:
        items = []
        for j in choice:
            items.append(pair(key, json.loads(next(a)), json.loads(next(b)), j))
        if a.readline() or b.readline():
            raise ValueError("longer panel than expected")
    raw = {key + "_" + t: np.stack([v[t] for v in items]) for t in ACCOUNT}
    raw[key + "_choice"] = choice
    return raw, {str(f.relative_to(path.parent)): report.checksum(f) for f in (original, twin)}


def check(raw, key, ref):
    choices = raw[key + "_choice"]
    n = len(choices)
    np.testing.assert_array_equal(choices, orders(key, n))
    long_term = key == "horizon"
    if n != (32 if long_term else 2048):
        raise ValueError("incomplete slot audit")
    if long_term:
        values = ref["truth"].reshape(
            n, len(long.CONTEXTS), long.OPTIONS, len(long.TIMES), len(long.MEASURES)
        )
        match = values[np.arange(n), :, choices]
    else:
        values = ref["truth"].reshape(n, long.herd.N, len(h.FIELDS))
        match = values[np.arange(n), choices]
    for tag, y in zip(
        ACCOUNT, (ref["native"].reshape(n, *raw[key + "_native"].shape[2:]), match), strict=True
    ):
        z = raw[key + "_" + tag]
        if z.shape != (n, 2, *y.shape[1:]) or not np.isfinite(z).all():
            raise ValueError("invalid paired outcomes")
        np.testing.assert_array_equal(z[:, 0], y)


def effect(z, fields, pop=None):
    # [opening, eligibility, measure], one row for each world and protocol.
    if z.shape[1:] != (2, len(fields)):
        raise ValueError("wrong economic table")
    d = z.astype(float)
    if pop is not None:
        d = d / pop[:, None, None]
    changed = np.abs(z[:, 0] - z[:, 1]) > 1.0e-6
    received = z[..., fields.index("received")] > 1.0e-6

    def named(x):
        return dict(zip(fields, x.tolist(), strict=True))

    return dict(
        count=len(z),
        changed=int(changed.any(-1).sum()),
        altered=named(changed.sum(0)),
        openings_trading=received.sum(0).tolist(),
        original=named(d[:, 0].mean(0).round(7)),
        ordinary=named(d[:, 1].mean(0).round(7)),
        delta=named((d[:, 1] - d[:, 0]).mean(0).round(7)),
    )


def tables(raw, out):
    result = {}
    for key in LABELS:
        reference = r.arrays(out / (SOURCES[key] + ".npz"))
        check(raw, key, reference)
        if key != "horizon":
            result[key] = {v: effect(raw[key + "_" + v], h.FIELDS) for v in ACCOUNT}
            continue
        q = raw[key + "_native"]
        p = reference["population"]
        table = {}
        offers = reference["truth"].astype(float).mean(3)
        for label, branches in (("native", q), ("direct", raw[key + "_direct"])):
            table[label] = {
                context: {
                    t: effect(branches[:, :, c, i], long.MEASURES, p)
                    for i, t in enumerate(long.TIMES)
                }
                for c, context in enumerate(
                    (*long.CONTEXTS, "automatic") if label == "native" else long.CONTEXTS
                )
            }
        table["above"] = {}
        for k in ("people", "consumed", "complete"):
            j = long.MEASURES.index(k)
            ceiling = offers[:, :, :, -1, j].max(-1)
            auto = q[:, :, 2, -1, j].astype(float)
            table["above"][k] = dict(
                mean_ceiling=r.summarize(ceiling / p[:, None]),
                gap=((auto[:, :, None] - ceiling[:, None]) / p[:, None, None])
                .mean((0, 2))
                .round(7)
                .tolist(),
                ahead=(auto[:, :, None] > ceiling[:, None] + 1.0e-4).sum((0, 2)).tolist(),
            )
        result[key] = table
    return result


def run(path, out):
    raw = {}
    hashes = {}
    for key in LABELS:
        arrays, inputs = read(path, key)
        raw.update(arrays)
        hashes.update(inputs)
        print(key, flush=True)
    references = {k: report.checksum(out / (s + ".npz")) for k, s in SOURCES.items()}
    doc = dict(tables=tables(raw, out), source=references, sha256=hashes)
    with (out / "access.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "access.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
