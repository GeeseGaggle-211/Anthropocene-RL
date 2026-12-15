"""Bind the paired order to the same state, prices, reference receipt and workforce."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import textile_data as x
from . import tool_cuts as t

c = x.c
PHYSICAL = ("details", "outcomes", "limits", "by_role")
CHANGES = (*x.PUBLIC, *PHYSICAL)


def audit(base, public, resolved, inspection):
    spec = t.trial(base, inspection)
    if x.seen(base) != x.seen(public) or x.seen(base) != x.seen(resolved):
        raise ValueError("wrong decision identity")
    if any(resolved[k] != v for k, v in spec.items()) or public["roles"] != spec["roles"]:
        raise ValueError("different intervention")
    if public["orders"] != [c.p.signature(body) for body in spec["requests"]]:
        raise ValueError("forecast order mismatch")
    origin = base["index"][0][base["roles"].index(base["donor"])] if base["shift"] else 0
    if base["native"] != resolved["native"] or any(
        base[k][origin] != resolved[k][0] for k in ("funding", "labels", "execution", "requests")
    ):
        raise ValueError("reference receipt mismatch")
    if len(public["values"]) != (1 + len(spec["roles"]) if spec["roles"] else 0):
        raise ValueError("missing reference observation")
    return spec


def stream(path, seed, shape):
    held = (seed, shape) in c.HELD
    with (
        gzip.open(t.public.filename(path, seed, shape), "rt") as forecasts,
        gzip.open(c.filename(path, seed, shape), "rt") as interventions,
    ):
        base = x.d.source(path.parent / "delivery", held, seed, shape)
        for row, q, out in zip(
            base, map(json.loads, forecasts), map(json.loads, interventions), strict=True
        ):
            spec = audit(row, q, out, held)
            if spec["roles"]:
                yield row, q, out


def validate(data, held):
    n = int(data["sizes"].sum())
    conditions = 3 if held else 2
    if set(data["stream"]) != ({83} if held else {73, 79}) or data["signatures"].shape != (
        n,
        conditions,
    ):
        raise ValueError("incorrect practice support")
    if any(data[k].shape[:2] != (n, conditions) or not np.isfinite(data[k]).all() for k in CHANGES):
        raise ValueError("missing or nonfinite proposal")
    if not np.all(data["request"][:, 0, [x.TEXTILE, x.HAND]] > 0):
        raise ValueError("missing upstream request")
    for j in range(1, conditions):
        original = data["request"][:, 0].copy()
        original[:, x.HAND] *= 0 if j == 1 else t.QUARTER
        np.testing.assert_array_equal(data["request"][:, j], original)
        np.testing.assert_array_equal(data["opening"][:, 0], data["opening"][:, j])
        if np.any(data["signatures"][:, j, None] == data["signatures"][:, :j]):
            raise ValueError("duplicate submission")
    np.testing.assert_array_equal(data["request"], data["details"][..., 0])
    np.testing.assert_allclose(
        data["by_role"].sum(-1), data["details"][:, :, [x.HAND, x.TEXTILE], x.OUTPUT], atol=1e-8
    )
    np.testing.assert_array_equal(data["details"][:, 1, x.HAND, x.OUTPUT], 0)
    if held:
        np.testing.assert_array_equal(data["rank"][:, 2], data["rank"][:, 0])


def make(path, held):
    tag = "held" if held else "fit"
    prior = x.r.arrays(path.parent / "textile" / (tag + ".npz"))
    x.validate(prior, held)
    counts = prior["sizes"]
    start = cursor = index = 0
    additions = {k: [] for k in CHANGES}
    signatures = []
    for seed, shape in c.HELD if held else c.FIT:
        for base, query, result in stream(path, seed, shape):
            full = [c.p.signature(z) for z in x.t.planned(base)[1]]
            n = len(full)
            old_n = n * (2 if held else 1)
            previous = prior["signatures"][cursor : cursor + old_n].reshape(-1, n).T
            if (
                n != counts[index]
                or list(previous[:, 0]) != full
                or list(prior["roles"][start : start + n]) != result["roles"]
                or (seed, shape, base["t"], base["owner"])
                != tuple(prior[k][index] for k in ("stream", "panel", "time", "owner"))
            ):
                raise ValueError("changed original menu")
            for k in x.PUBLIC:
                np.testing.assert_array_equal(query["values"][0][k], prior[k][start, 0])
                additions[k].extend(v[k] for v in query["values"][1:])
            for j in range(1, n + 1):
                for k, v in zip(PHYSICAL, x.outcome(result, j), strict=True):
                    additions[k].append(v)
            signatures.append(np.column_stack([previous, query["orders"][1:]]))
            start += n
            cursor += old_n
            index += 1
    if index != len(counts) or cursor != len(prior["signatures"]):
        raise ValueError("missing original menus")
    merged = {k: v for k, v in prior.items() if k not in CHANGES and not k.startswith("omitted_")}
    merged["signatures"] = np.concatenate(signatures)
    for k, v in additions.items():
        merged[k] = np.concatenate([prior[k], np.asarray(v, dtype=prior[k].dtype)[:, None]], axis=1)
    validate(merged, held)
    return merged


def read(path):
    train, held = [x.r.arrays(path / (name + ".npz")) for name in ("fit", "held")]
    validate(train, False)
    validate(held, True)
    if set(train["signatures"].flat) & set(held["signatures"].flat):
        raise ValueError("order shared with inspection")
    return train, held


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("split", choices=("fit", "held"))
    a = parser.parse_args()
    data = make(a.path, a.split == "held")
    print(a.split, len(data["sizes"]), data["signatures"].shape)
    with (a.path / (a.split + ".npz")).open("xb") as h:
        np.savez_compressed(h, **data)
