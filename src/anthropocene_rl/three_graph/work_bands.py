"""Link projected work by account to the same crew, request and first-turn receipt."""

from __future__ import annotations

import argparse
import gzip
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from . import work_queries as w

d, c, q, old = w.d, w.c, w.q, w.old
u, r = d.d, d.r
CHANNELS = ("active", "request", "account", "low", "high", "short_low", "short_high", "midpoint")
POT = [d.GOODS.index(name) for name in ("Pots", "KilnPots")]


def ratio(x, n):
    return np.divide(x, n, out=np.zeros_like(x, dtype=float), where=n > 0).clip(0, 1)


def bands(public):
    if (
        not np.isfinite(public).all()
        or np.any(public < 0)
        or public.shape[-2:] != (len(d.GOODS), len(old.TERMS))
    ):
        raise ValueError("bad public job forecast")
    request, account, low, high, gap, end = np.moveaxis(public, -1, 0)
    expected = request.copy()
    group = request[..., POT].sum(-1, keepdims=True)
    expected[..., POT] = group * (request[..., POT] > 0)
    np.testing.assert_allclose(expected, account, rtol=1e-7, atol=1e-12)
    if (
        np.any((request == 0) & np.any(public != 0, axis=-1))
        or np.any(low > high)
        or np.any(gap > end)
    ):
        raise ValueError("invalid request projection")
    both = (request[..., POT] > 0).all(-1)
    np.testing.assert_array_equal(public[both][:, POT[0], 1:], public[both][:, POT[1], 1:])
    # A shared Pots balance cannot identify how much came from each recipe.
    # Apportion its midpoint in proportion to the two submitted amounts.
    midpoint = ratio((low + high) * 0.5, account)
    array = np.stack(
        [
            request > 0,
            np.log1p(request),
            np.log1p(account),
            ratio(low, account),
            ratio(high, account),
            ratio(gap, account),
            ratio(end, account),
            midpoint,
        ],
        -1,
    )
    rule = np.stack([np.zeros_like(midpoint), midpoint > 0, midpoint >= d.LIMIT, midpoint], -1)
    result = np.concatenate((rule.sum(-2), rule[..., d.SITES, :].sum(-2)), -1)
    values = np.concatenate([array.reshape(*array.shape[:-2], -1), result], -1)
    return values.astype(np.float32), result.astype(np.float32)


def projections(path, raw, held):
    records = []
    meta = []
    roles = []
    for seed, shape in c.HELD if held else c.FIT:
        row = r.arrays(w.filename(path, seed, shape))
        source = c.filename(path.parent / ("work" if held else "crew"), seed, shape)
        if (
            tuple(row["fields"]) != old.TERMS
            or tuple(row["goods"]) != d.GOODS
            or str(row["source"]) != u.core.checksum(source)
            or len(row["roles"]) != len(row["public"])
            or len(row["roles"]) != row["groups"][:, 2].sum()
        ):
            raise ValueError("unmatched forecast receipt")
        records.append(row["public"])
        meta.extend((seed, shape, *group) for group in row["groups"])
        roles.extend(row["roles"])
    for k, v in zip(
        ("stream", "panel", "time", "owner", "sizes"), zip(*meta, strict=True), strict=True
    ):
        np.testing.assert_array_equal(raw[k], v)
    np.testing.assert_array_equal(raw["roles"], roles)
    public = np.concatenate(records)
    m = len(w.orders.LISTS) if held else len(w.PRACTICE)
    if public.shape != (len(roles), m, len(d.GOODS), len(old.TERMS)):
        raise ValueError("wrong number of projected jobs")
    return public


def samples(path, seed, shape):
    """Rebuild from the fitting proposals, with every original effect checked."""
    if (seed, shape) not in c.FIT:
        raise ValueError("practice on fitting streams only")
    original = d.source(path.parent / "delivery", False, seed, shape)
    signed = r.arrays(w.filename(path, seed, shape))["programs"]
    with gzip.open(c.filename(path, seed, shape), "rt") as f:
        rows = u.panel(path, seed, shape, False)
        for before, cell, signature in zip(original, map(json.loads, f), signed, strict=True):
            w.orders.compare(before, cell)
            n = len(before["requests"])
            if cell["funding"][:n] != before["funding"]:
                raise ValueError("receipt changed in practice")
            fixed = {k: before[k] for k in ("requests", "source", "shift", "roles", "index")}
            if before["shift"]:
                fixed.update(
                    {
                        k: before[k]
                        for k in ("plan", "donor", "fraction", "population", "camp", "work")
                    }
                )
            expected = w.practice(fixed, seed, shape, before["t"], before["owner"])
            if c.p.signature(expected) != signature or any(
                cell[k] != v for k, v in expected.items()
            ):
                raise ValueError("unprojected practice list")
            measured = d.ledger(cell)
            if not cell["shift"]:
                continue
            row, prior, meta = next(rows)
            if any(before[k] != v for k, v in prior.items()):
                raise ValueError("changed exposure baseline")
            if len(cell["index"]) != len(w.PRACTICE) or measured is None:
                raise ValueError("incomplete assignment")
            yield (u.core.restricted(row, cell), cell, meta), measured[0]
        if next(rows, None) is not None:
            raise ValueError("missing fitting opening")


def extra(path, raw, detail):
    common = path.parent / "common"
    _, state = u.p.restore(common / "pooled", u.mix.LEARNED[0])
    spec = state["spec"]
    models = u.mix.load_models(common, "pooled", spec)
    blocks = []
    receipts = []
    for seed, shape in c.FIT:
        rows = samples(path, seed, shape)
        while batch := list(islice(rows, 8)):
            examples, received = zip(*batch, strict=True)
            blocks.append(u.encode(examples, spec, models, None, False))
            receipts.extend(received)
        print(seed, shape, len(receipts), flush=True)
    features = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    data = raw.copy()
    for k, x in features.items():
        if k == "truth":
            continue
        original = raw[k]
        selected = x if original.shape == x.shape else x[:, :2]
        if selected.dtype.kind == "f":
            np.testing.assert_allclose(selected, original, atol=3e-5, rtol=3e-5)
        else:
            np.testing.assert_array_equal(selected, original)
        data[k] = x
    items = np.concatenate(receipts)
    np.testing.assert_array_equal(items[:, :2], detail["details"])
    np.testing.assert_array_equal(items[:, 0, :, 0], items[:, 2, :, 0])
    np.testing.assert_array_equal(
        (items[:, 3, :, 0] > 0).sum(1), np.repeat(raw["work"] // 2, raw["sizes"])
    )
    data["truth"] = d.quantity(items).astype(np.float32)
    data["conditions"] = np.array(w.PRACTICE)
    return data, items


def build(path, kind):
    held = kind == "held"
    raw, detail = d.load(path.parent / "delivery", held)
    public = projections(path, raw, held)
    if kind == "expanded":
        raw, items = extra(path, raw, detail)
    else:
        items = detail["details"]
        public = public[:, : len(raw["conditions"])]
    np.testing.assert_array_equal(public[..., 0], items[..., 0])
    np.testing.assert_array_equal(raw["truth"], d.quantity(items).astype(np.float32))
    # Keep forecast and label construction independent.
    values, rule = bands(public)
    remove = ("prior_",)
    data = {k: t for k, t in raw.items() if not k.startswith(remove)}
    data.update(public=public, bands=values, rule_mid=rule)
    with (path / f"{kind}.npz").open("xb") as f:
        np.savez_compressed(f, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("kind", choices=("fit", "held", "expanded"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    build(args.path, args.kind)
