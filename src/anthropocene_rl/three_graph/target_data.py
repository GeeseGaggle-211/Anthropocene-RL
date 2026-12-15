"""Public action inputs and separate adjudication for previously unseen combinations of goals."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import relief_report as r
from . import target_collect as c
from .landscape_report import checksum

d = r.d
BATCH = 4
BITS = 1 << np.arange(len(c.TARGETS), dtype=np.uint16)


def read(path, n):
    for (t, draws), previous in zip(c.inputs(path, 0, n), c.previous(path, 0, n), strict=True):
        with gzip.open(c.file(path, t), "rt") as f:
            raw = json.load(f)
        if raw["t"] != t or raw["owner"] != 2:
            raise ValueError("different inspection opening")
        visible = {k: raw[k] for k in ("t", "owner", "view")}
        v, orders, links = c.check(visible, {"outlook": raw["outlook"]}, draws)
        if raw["slots"] != links or raw["signature"] != c.c.pc.signature(orders):
            raise ValueError("changed alternatives")
        c.verify(visible, draws, links, orders, raw["outcomes"], previous)
        yield (v, orders, raw["outlook"]), links, raw["outcomes"]


def target(order):
    if not order["plans"]:
        return -2
    (plan,) = order["plans"]
    x = plan["Intent"]
    return x["HerdTarget"] if x.get("HerdTargetSet") else -1


def visible(example):
    v, orders, outlook = example
    which = np.array([target(body) for body in orders])
    taken = which != -2
    if not taken.any():
        raise ValueError("no proposer used a management order")
    active = [p for p, t in zip(orders, taken, strict=True) if t]
    forecasts = [q for q, t in zip(outlook, taken, strict=True) if t]
    # No reference from a second proposer. Identify the same request
    # with the target bit removed, even when the original was itself unset.
    lookup = {c.c.pc.signature(p): j for j, p in enumerate(active)}
    off = np.array([lookup[c.c.pc.signature(c.alter(x, None))] for x in active])
    facts = d.public(v, active, forecasts, external=True)
    return (v, active, forecasts), dict(**facts, off=off), dict(which=which, taken=taken)


def labels(facts, slots, results, t):
    def side(part):
        return np.array(
            [
                d.physical(q, facts["population"], facts["need"], facts["animals"], facts["wood"])
                for q in (part["native"], *part["labels"])
            ]
        )

    if not math.isclose(facts["stock"], c.f.STOCK[t % 3], rel_tol=1e-6):
        raise ValueError("wrong reserve")
    raw = np.stack([side(part) for part in results], axis=1)
    return dict(
        by_ask=raw[1:],
        native_ask=raw[0],
        slots=np.array(slots),
        **{k: facts[k] for k in ("population", "need", "animals", "mixed", "stock", "wood")},
    )


def batch(block, actors, spec):
    samples, facts, indices = zip(*(visible(x[0]) for x in block), strict=True)
    raw = d.d.public(samples, actors, spec)
    for key in ("pressure", "cells", "need", "animals"):
        values = [q[key] for q in facts]
        raw[key] = np.concatenate(values) if key in ("cells", "pressure") else np.array(values)
    sizes = raw["sizes"]
    raw["off"] = np.concatenate(
        [q["off"] + a for q, a in zip(facts, sizes.cumsum() - sizes, strict=True)]
    )
    return raw, facts, indices


def build(path, n=c.f.ROOTS, *, records=None):
    actors, spec = d.d.controllers(path)
    tables, receipts = [], []
    rows = []

    def flush():
        z, facts, pointers = batch(rows, actors, spec)
        z["off"] += sum(len(t["off"]) for t in tables)
        tables.append(z)
        for (_, slots, outcomes), facts0, index in zip(rows, facts, pointers, strict=True):
            receipts.append(dict(**index, **labels(facts0, slots, outcomes, len(receipts))))
        rows.clear()

    for t, record in enumerate(read(path, n) if records is None else records):
        rows.append(record)
        if len(rows) == BATCH:
            flush()
        if (t + 1) % 12 == 0:
            print("replayed", t + 1, flush=True)
    if rows:
        flush()
    x = {k: np.concatenate([q[k] for q in tables]) for k in tables[0]}
    x["source"] = d.d.source(path)
    amounts = np.array([len(q["which"]) for q in receipts])
    audit = {}
    for key in receipts[0]:
        join = np.concatenate if key in ("by_ask", "which", "taken") else np.stack
        audit[key] = join([q[key] for q in receipts])
    audit["sizes"] = amounts
    audit["slots"] += (amounts.cumsum() - amounts)[:, None, None]
    if not np.array_equal(
        x["sizes"], np.add.reduceat(audit["taken"].astype(int), amounts.cumsum() - amounts)
    ):
        raise ValueError("changed number of active orders")
    return x, audit, spec


def unique(indices):
    valid = np.ones(indices.shape, dtype=bool)
    for j in range(1, indices.shape[-1]):
        valid[..., j] = ~(indices[..., :j] == indices[..., j, None]).any(-1)
    return valid


def pick(scores, indices):
    """Encode the exact set of equally good distinct requests in the supplied list."""
    z = scores[indices]
    valid = unique(indices)
    if not np.isfinite(z).all() or z.shape[-1] != len(d.CHARGES):
        raise ValueError("invalid choice scores")
    best = np.where(valid[..., None], z, -np.inf).max(-2, keepdims=True)
    win = valid[..., None] & (z == best)
    return np.sum(win * BITS[: indices.shape[-1], None], axis=-2, dtype=np.uint16)


def pack(audit, predictions):
    flags = audit["taken"]
    slots = audit["slots"]
    fine, coarse = [], []
    for values in predictions["scores"]:
        scores = np.zeros((len(flags), len(d.CHARGES)), dtype=values.dtype)
        scores[flags] = values
        fine.append(pick(scores, slots))
        coarse.append(pick(scores, slots[..., list(c.COARSE)]))
    return dict(
        **audit,
        selectors=predictions["names"],
        actors=np.array(c.ACTORS),
        fields=np.array(d.FIELDS),
        targets=np.array(c.TARGETS),
        charges=np.array(d.CHARGES),
        fine=np.stack(fine),
        coarse=np.stack(coarse),
    )


def forecast(path, info, spec):
    train = path.parent / "returns"
    fit = d.load(train, False)
    if any(
        k in info
        for k in (
            "truth",
            "by_ask",
            "native",
            "native_ask",
            "slots",
            "which",
            "actors",
            "mixed",
            "stock",
        )
    ):
        raise ValueError("unexpected settlement input")
    beta = d.fit_proxy(fit, np.ones(len(fit["stream"]), bool))
    if not np.array_equal(beta, fit["weights"][-1]):
        raise ValueError("changed return forecast")
    visible = dict(info, hints=d.project(info, beta))
    return r.predictions(train, fit, visible, spec)


def paired_reference(train, path, n):
    with np.load(train / "held.npz", allow_pickle=False) as held:
        if (
            n != len(held["sizes"])
            or not np.array_equal(held["t"], np.arange(n))
            or not (held["stream"] == 83).all()
        ):
            raise ValueError("different reference openings")
        offsets = d.lookup(held)[:, d.REFERENCE]
        prefix = {k: held[k][offsets] for k in (*d.d.ACTORS, "ledger", "cells", "preview", "hints")}
    # Match public records directly. Only opening columns and the continuation
    # action above are supplied to the policy.
    with gzip.open(c.base.file(train, 83), "rt") as stream:
        for t in range(n):
            with gzip.open(c.file(path, t), "rt") as f:
                current = json.load(f)
            benchmark = json.loads(next(stream))
            if any(current[k] != benchmark[k] for k in ("view", "t", "owner")):
                raise ValueError("unmatched public continuation")
    return prefix


def alternative_reference(train, info, ref, history):
    with np.load(train / "fit.npz", allow_pickle=False) as inputs:
        hints = d.project(info, inputs["weights"][-1])
    scores, curves = {}, {}
    r.neural(train, dict(info, hints=hints, continuation=ref), scores, {}, curves)
    if history != curves:
        raise ValueError("changed neural forecast")
    return dict(
        names=np.array(["common_" + name for name in scores]),
        scores=np.stack(list(scores.values())),
    )


def run(path, out):
    reference = json.loads((out / "relief.json").read_text())
    train = path.parent / "returns"
    for name, digest in reference["sha256"].items():
        if checksum(train / name) != digest:
            raise ValueError("different reference fit or inspection inputs")
    x, audit, spec = build(path)
    forecasts, history = forecast(path, x, spec)
    if reference["history"] != history or reference["methods"] != forecasts["names"].tolist():
        raise ValueError("changed comparison")
    raw = pack(audit, forecasts)
    del forecasts
    other = alternative_reference(train, x, paired_reference(train, path, len(x["sizes"])), history)
    comparison = pack(audit, other)
    for name in ("selectors", "fine", "coarse"):
        raw[name] = np.concatenate([raw[name], comparison[name]])
    raw["inputs"] = np.array([checksum(c.file(path, i)) for i in range(3 * c.f.ROOTS)])
    raw["reference"] = checksum(out / "relief.npz")
    with (path / "selected.npz").open("xb") as f:
        np.savez_compressed(f, **raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
