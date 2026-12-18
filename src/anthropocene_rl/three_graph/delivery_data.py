"""Verify paired receipts and measure first-turn production in the camp moving the crew."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import work_order_probe as q

d = q.d
c = d.c
r = d.core.r
GOODS = (
    "HandTools",
    "Pots",
    "Cloth",
    "FarmTools",
    "Housing",
    "Tools",
    "AnimalFabric",
    "LightHousing",
    "HerdingTools",
    "HousingMaterial",
    "FishingTools",
    "CanalConstruction",
    "CanalMaintenance",
    "CivicConstruction",
    "CivicMaintenance",
    "SanitationConstruction",
    "SanitationMaintenance",
    "KilnConstruction",
    "KilnPots",
    "WeirConstruction",
)
SITES = np.array([name.endswith(("Construction", "Maintenance")) for name in GOODS])
VALUES = ("Requested", "Ceiling", "Output", "ExportOutput", "WorkerIntervals")
MEASURES = ("labor", "positive", "filled", "equivalent")
FIELDS = (*MEASURES, *("site_" + k for k in MEASURES))
CONTEXT = ("industry", "sites", "firstFood", "firstPeople", "people", "deliveries")
LIMIT = 1 - 1e-9


def receipt(body, labels, events, details, camp):
    # Native Receipt iterates camps in increasing ID then each work list in order.
    planned = [
        (p["Camp"], item["Good"], item["Quantity"])
        for p in sorted(body["plans"], key=lambda x: x["Camp"])
        for item in p["Work"]
    ]
    actual = [(x["Camp"], x["Good"], x["Requested"]) for x in details]
    if planned != actual or len(set((k, g) for k, g, _ in actual)) != len(planned):
        raise ValueError("work receipt has wrong order, quantity, or camp")
    counts = Counter()
    rows = np.zeros((len(GOODS), len(VALUES)), dtype=np.float64)
    delivered = 0
    for item in details:
        name = item["Good"]
        amounts = [item[k] for k in VALUES]
        amount, _, out, export, _ = amounts
        if not np.isfinite(amounts).all() or min(amounts) < 0 or amount <= 0 or export > out + 1e-9:
            raise ValueError("invalid receipt")
        counts[f"requested/{name}"] += 1
        if out > 0:
            delivered += 1
            counts[f"made/{name}"] += 1
        status = "Unfilled" if out <= 0 else "Filled" if out >= amount * LIMIT else "Partial"
        counts[f"work/{name}/{status}"] += 1
        if item["Camp"] == camp:
            rows[GOODS.index(name)] = amounts
    seen = {k: v for k, v in events.items() if k.startswith(("requested/", "made/", "work/"))}
    if counts != seen or len(details) != labels["requests"] or delivered != labels["delivered"]:
        raise ValueError("different receipt counts")
    return rows


def ledger(cell):
    rows = np.stack(
        [
            receipt(body, y, e, a, cell.get("camp"))
            for body, y, e, a in zip(
                cell["requests"], cell["labels"], cell["execution"], cell["funding"], strict=True
            )
        ]
    )
    if not cell["shift"]:
        return None
    take = np.array(cell["index"]).T
    details = rows[take]
    if np.any(details[:, 1]) or not np.all(details[..., 0] == details[:1, ..., 0]):
        raise ValueError("request totals changed with labor")
    if details.shape[1] == 5:
        np.testing.assert_array_equal(details[:, 0, :, 0], details[:, 2, :, 0])
        if np.any(details[:, 3, :, 0] * details[:, 4, :, 0]):
            raise ValueError("sublists overlap")
    context = np.asarray([[y[k] for k in CONTEXT] for y in cell["labels"]])[take]
    return details, context


def quantity(details):
    req, out, workers = (
        details[..., VALUES.index(k)] for k in ("Requested", "Output", "WorkerIntervals")
    )
    if np.any((req == 0) & (out != 0)):
        raise ValueError("unrequested output")
    frac = np.minimum(1, np.divide(out, req, out=np.zeros_like(out, dtype=float), where=req > 0))
    earned = np.stack((workers, out > 0, (req > 0) & (out >= LIMIT * req), frac), axis=-1)
    return np.concatenate([earned.sum(-2), earned[..., SITES, :].sum(-2)], axis=-1)


def source(path, held, seed, shape):
    # The held map orders already include detailed receipts. The
    # earlier two-town menus were collected before this diagnostic.
    previous = path.parent / ("work" if held else "crew")
    find = c.filename(previous, seed, shape)
    replay = c.filename(previous if held and shape != c.u.TOWN else path, seed, shape)
    with gzip.open(find, "rt") as a, gzip.open(replay, "rt") as b:
        for raw, cell in zip(map(json.loads, a), map(json.loads, b), strict=True):
            if raw != {k: v for k, v in cell.items() if k != "funding" or k in raw}:
                raise ValueError("worker, prices, execution or settlement changed")
            yield cell


def packed(path, held):
    name = "held.npz" if held else "fit.npz"
    features = path.parent / "work" / name
    inputs = r.arrays(features)
    q.check(inputs, held)
    rows = []
    sources = []
    roles = []
    contexts = []
    for seed, shape in c.HELD if held else c.FIT:
        for cell in source(path, held, seed, shape):
            record = ledger(cell)
            if record is not None:
                detail, context = record
                rows.append(detail)
                contexts.append(context)
                sources.append((seed, shape, cell["t"], cell["owner"], len(cell["roles"])))
                roles.extend(cell["roles"])
    for k, x in zip(
        ("stream", "panel", "time", "owner", "sizes"), zip(*sources, strict=True), strict=True
    ):
        np.testing.assert_array_equal(x, inputs[k])
    np.testing.assert_array_equal(roles, inputs["roles"])
    data = dict(
        details=np.concatenate(rows),
        context=np.concatenate(contexts),
        roles=np.asarray(roles),
        fields=np.array(FIELDS),
        goods=np.array(GOODS),
        values=np.array(VALUES),
        metrics=np.array(CONTEXT),
        donor=inputs["people"][:, 0].astype(bool),
        reference=np.array(d.core.checksum(features)),
    )
    for k in ("stream", "panel", "time", "owner", "sizes", "conditions", "work", "regime"):
        data[k] = inputs[k]
    check(data, held)
    return data


def check(data, held):
    sizes = data["sizes"]
    n = int(sizes.sum())
    m = 5 if held else 2
    a = data["details"]
    if (
        tuple(data["conditions"]) != d.orders.LISTS[:m]
        or tuple(data["fields"]) != FIELDS
        or tuple(data["metrics"]) != CONTEXT
        or tuple(data["goods"]) != GOODS
        or tuple(data["values"]) != VALUES
        or a.shape != (n, m, len(GOODS), len(VALUES))
        or data["context"].shape != (n, m, len(CONTEXT))
        or not np.isfinite(a).all()
        or not np.isfinite(data["context"]).all()
        or np.any(a < 0)
        or np.any(a[:, 1])
        or np.any(a[..., 3] > a[..., 2] + 1e-9)
        or np.any(a[..., 0] != np.repeat(a[np.r_[0, sizes.cumsum()[:-1]], ..., 0], sizes, axis=0))
        or not np.all(
            np.add.reduceat(data["donor"].astype(int), np.r_[0, sizes.cumsum()[:-1]]) == 1
        )
        or not set(data["stream"]) <= ({83} if held else set(q.SEEDS))
    ):
        raise ValueError("invalid delivery data")
    if held:
        np.testing.assert_array_equal(a[:, 0, :, 0], a[:, 2, :, 0])
        np.testing.assert_array_equal((a[:, 3, :, 0] > 0).sum(-1), (a[:, 4, :, 0] > 0).sum(-1))
    np.testing.assert_array_equal((a[:, 0, :, 0] > 0).sum(-1), np.repeat(data["work"], sizes))


def load(path, held):
    name = "held.npz" if held else "fit.npz"
    previous = path.parent / "work" / name
    data = r.arrays(path / name)
    check(data, held)
    if d.core.checksum(previous) != str(data["reference"]):
        raise ValueError("different frozen features")
    raw = r.arrays(previous)
    q.check(raw, held)
    for k in ("sizes", "stream", "owner", "time", "panel", "work", "roles", "conditions", "regime"):
        np.testing.assert_array_equal(raw[k], data[k])
    np.testing.assert_array_equal(raw["people"][:, 0], data["donor"])
    raw["truth"] = quantity(data["details"]).astype(np.float32)
    raw["fields"] = data["fields"]
    return raw, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--held", action="store_true")
    args = parser.parse_args()
    out = packed(args.path, args.held)
    with (args.path / ("held.npz" if args.held else "fit.npz")).open("xb") as f:
        np.savez_compressed(f, **out)
