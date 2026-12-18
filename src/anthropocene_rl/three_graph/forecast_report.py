"""Select submitted orders from progressively larger held menus, under one public forecast."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from . import forecast_collect as c
from . import preview_report as p
from .landscape_report import checksum

d = c.d
q = d.q
m = c.m


def reference_match(actual, expected):
    # A newly generated hunting directive has integer keys. Stored proposals
    # have JSON string keys even when they identify exactly the same parties.
    return c.c.pc.signature(actual) == c.c.pc.signature(expected)


def delivered(v, panel, pair, index, orders, settled, *, all_fields=False):
    x = d.targets(v, panel)
    ref = panel["slots"][q.REFERENCE]
    n = index["limits"][-1]
    at = index["ref"]
    if (
        not reference_match(orders[at], panel["requests"][ref])
        or index["outlook"][at] != panel["outlook"][ref]
        or settled["native"] != panel["native"]
        or settled["benchmark"] != panel["benchmark"]
        or settled["observations"][at] != panel["observations"][ref]
    ):
        raise ValueError("changed reference program, projection or settlement")
    # Count all owned output, including camps retaining previous assignments.
    ledger = d.targets(v, dict(**settled, requests=orders))
    measured = ledger[:, list(d.TARGET)]
    old = {
        c.c.pc.signature(z): result
        for z, result in zip(panel["requests"], x[1:, list(d.TARGET)], strict=True)
    }
    catalog = {c.c.pc.signature(z): i for i, z in enumerate(orders[:n])}
    seen = set()
    for row in pair:
        if row["native"] != panel["native"] or row["sources"][0] != settled["sources"][0]:
            raise ValueError("changed native action")
        for order, y, audit, food in zip(
            row["requests"], row["labels"], row["execution"], row["sources"][1:], strict=True
        ):
            digest = c.c.pc.signature(order)
            i = catalog[digest]
            if (
                y != settled["labels"][i]
                or audit != settled["execution"][i]
                or food != settled["sources"][i + 1]
                or (digest in old and not np.array_equal(old[digest], measured[i + 1]))
            ):
                raise ValueError("duplicate proposal with different settlement")
            seen.add(digest)
    if len(seen) != n or not np.array_equal(measured[0], x[0, list(d.TARGET)]):
        raise ValueError("missing or inconsistent submission")
    mismatch = sum(
        any(
            (audit.get("made/" + good, 0) > 0) != (facts["production"].get(good, 0) > 0)
            for good in q.PROJECTS
        )
        for audit, facts in zip(settled["execution"][:n], settled["observations"][:n], strict=True)
    )
    if all_fields:
        return ledger[1 : n + 1], ledger[0], mismatch
    return measured[1 : n + 1], measured[0], mismatch


def cases(path, shape, *, all_fields=False):
    with (
        gzip.open(c.filename(path, shape), "rt") as f,
        gzip.open(c.receipts(path, shape), "rt") as receipts,
    ):
        records = zip(
            d.panel(path.parent / "reviewed", 83, shape),
            c.drafts(path, shape),
            c.drafts(path, shape, True),
            map(json.loads, f),
            map(json.loads, receipts),
            strict=True,
        )
        for (v, panel, regime), drafts, pair, index, settled in records:
            for pending, realized in zip(drafts, pair, strict=True):
                if any(realized[k] != val for k, val in pending.items()):
                    raise ValueError("order changed between drafting and execution")
            meta = {k: panel[k] for k in ("t", "owner", "view_hash")}
            orders, audit = c.requests(v, meta, drafts, shape)
            if set(index) != {*audit, "outlook"} or any(index[k] != z for k, z in audit.items()):
                raise ValueError("wrong forecast query")
            if any(settled[k] != z for k, z in audit.items()):
                raise ValueError("wrong settlement index")
            y, baseline, mismatch = delivered(
                v, panel, pair, index, orders, settled, all_fields=all_fields
            )
            index["receipt_disagreements"] = mismatch
            yield (
                (v, orders, index["outlook"]),
                index,
                y,
                baseline,
                regime,
                panel["native"]["initial"],
            )


def assemble(path, actors, spec):
    blocks = []
    info = []
    for shape in m.INSPECT:
        batch = []
        for example, *data in cases(path, shape):
            batch.append(example)
            info.append(data)
            if len(batch) == 8:
                blocks.append(d.public(batch, actors, spec))
                batch = []
        if batch:
            raise ValueError("incomplete inspection group")
        print("public", shape, len(info), flush=True)
    public = {k: np.concatenate([block[k] for block in blocks]) for k in blocks[0]}
    recorded, truth, native, panel, population = zip(*info, strict=True)
    # Only the fixed continuation address is needed to compute the differences.
    public.update(slots=np.array([[k["ref"]] for k in recorded]), source=d.source(path))
    detail = dict(
        truth=np.vstack(truth),
        native=np.vstack(native),
        panel=np.array(panel),
        population=np.array(population),
        **{
            k: np.array([row[k] for row in recorded])
            for k in ("t", "owner", "ids", "limits", "receipt_disagreements")
        },
    )
    return public, detail


def selection(rows, detail, forecasts):
    all_scores = {
        "uniform": np.zeros((rows["sizes"].sum(), len(d.GOALS))),
        "bands": p.ad_hoc(rows),
        **forecasts,
    }
    keep = np.concatenate(
        [
            np.arange(n) < limit
            for n, limit in zip(rows["sizes"], detail["limits"][:, -1], strict=True)
        ]
    )
    return dict(
        **detail,
        methods=np.array(list(c.METHODS)),
        names=np.array(list(all_scores)),
        score=np.stack([v[keep] for v in all_scores.values()]).astype(np.float32),
        physical=np.array(["_policy_" not in k and k != "bands" for k in all_scores]),
        fields=np.array(d.GOALS),
        reference=rows["slots"][:, 0],
    )


def validate(raw):
    limits = raw["limits"]
    if (
        tuple(raw["methods"]) != tuple(c.METHODS)
        or tuple(raw["fields"]) != d.GOALS
        or raw["ids"].shape != (len(limits), len(c.METHODS))
        or limits.shape != (len(raw["native"]), 3)
        or (np.diff(limits, axis=1) < 0).any()
        or np.any(limits <= 0)
        or (raw["reference"] > limits[:, -1]).any()
        or (raw["reference"] < 0).any()
        or raw["truth"].shape != (limits[:, -1].sum(), len(d.GOALS))
        or raw["score"].shape != (len(raw["names"]), len(raw["truth"]), len(d.GOALS))
        or len(np.unique(raw["names"])) != len(raw["names"])
        or len(set(zip(raw["panel"], raw["t"], raw["owner"], strict=True))) != len(limits)
        or not np.isfinite(raw["score"]).all()
        or not np.isfinite(raw["truth"]).all()
    ):
        raise ValueError("invalid external menu")
    for row, sizes in zip(raw["ids"], limits, strict=True):
        for end, n in zip(c.ENDS, sizes, strict=True):
            if not np.array_equal(np.unique(row[:end]), np.arange(n)):
                raise ValueError("non-nested programs")


def report(raw):
    validate(raw)
    sizes = raw["limits"][:, -1]
    position = np.arange(sizes.sum()) - np.repeat(sizes.cumsum() - sizes, sizes)
    masks = p.groups.regions(raw["panel"])
    subsets = {
        name: v for name, v in masks.items() if name in ("all", "towns", "maps", "Archipelagos")
    }
    result = {}
    prior = None
    for j, level in enumerate(c.LEVELS):
        width = raw["limits"][:, j]
        take = position < np.repeat(width, sizes)
        terms = p.pair.measures(raw["truth"][take], raw["score"][:, take], width)
        groups = {}
        for key, z in subsets.items():
            stats = p.pair.summarize(terms, z, raw["physical"])
            weights = raw["population"][z]
            stats.update(
                n_distinct=int(width[z].sum()),
                native=raw["native"][z].mean(0).tolist(),
                weighted_native=np.average(raw["native"][z], axis=0, weights=weights).tolist(),
                weighted=np.average(terms["achieved"][z], axis=0, weights=weights)
                .round(8)
                .tolist(),
            )
            if prior is not None:
                value = terms["achieved"][z] - prior["achieved"][z]
                extra = terms["best"][z] - prior["best"][z]
                if (extra < 0).any():
                    raise ValueError("lost a feasible choice")
                stats.update(
                    ceiling_gain=extra.mean(0).tolist(),
                    gain=value.mean(0).round(8).tolist(),
                    improves=(value > 1e-7).sum(0).tolist(),
                    hurts=(value < -1e-7).sum(0).tolist(),
                    lost=np.maximum(0.0, -value).mean(0).round(8).tolist(),
                )
            groups[key] = stats
        result[level] = groups
        prior = terms
    return dict(
        receipt_disagreements=int(raw["receipt_disagreements"].sum()),
        levels=result,
        fields=list(d.GOALS),
        names=raw["names"].tolist(),
        n_proposers=list(c.ENDS),
    )


def run(path, out):
    training = path.parent / "reviewed"
    fit = p.p.load(training)
    actors, spec = d.controllers(training)
    public, detail = assemble(path, actors, spec)
    del actors
    forecasts = {}
    for variant in d.REGIMES:
        forecasts.update(p.controls(fit, public, spec, variant))
        print("controls", variant, flush=True)
    learned, history = p.networks(training, public)
    raw = selection(public, detail, {**forecasts, **learned})
    doc = report(raw)
    original = p.r.arrays(out / "preview.npz")
    for a, b in (
        ("panel", "panel"),
        ("t", "time"),
        ("owner", "owner"),
        ("population", "population"),
        ("names", "names"),
    ):
        if not np.array_equal(raw[a], original[b]):
            raise ValueError("mismatched held proposals")
    if not np.array_equal(original["native"][:, d.TARGET], raw["native"]):
        raise ValueError("different reference program")
    if json.loads((out / "preview.json").read_text())["history"] != history:
        raise ValueError("different adapters")
    sources = [f(path, shape) for shape in m.INSPECT for f in (c.filename, c.receipts)]
    files = [*sources, training / "fit.npz", out / "preview.npz", *sorted(training.glob("*.pt"))]
    with (out / "forecast-fresh.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    p.r.write(out / "forecast-fresh.json", dict(**doc, sha256={f.name: checksum(f) for f in files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=p.r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
