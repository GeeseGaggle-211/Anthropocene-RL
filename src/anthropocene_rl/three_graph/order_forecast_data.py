"""Action-conditioned public coverage, with paired work requests and frozen encoders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import order_book_report as book
from . import priority_probe as p

b = book.b
ARMS = p.net.base.ARMS
SEEDS = p.d.TRAINING
OUT = book.r.OUTPUT
COLUMNS = ("fill", "rival_fill", "first_food", "trades")
VIEWS = ("frozen", "ledger", "direction", "rough", "continuous")
KINDS = ("material", "labor", "joint")
FEATURES = len(KINDS) * 2
EPS = 1e-7


def account(terms):
    """Approximate capacity for one proposed job from publicly requested earlier work."""
    x = np.asarray(terms, dtype=float)
    if x.ndim != 2 or x.shape[1] != p.DIM or not np.isfinite(x).all():
        raise ValueError("unknown resource row")
    if not np.all(x[:, :3].sum(1) == 1) or (x[:, :3] < 0).any():
        raise ValueError("unknown resource type")
    # priority_probe.Recipe.inputs records log1p of requirement, stock, other claims,
    # planned output, earlier claims, earlier supply. Use only comparable quantities.
    qty, stock, _, _, prior, supply = np.expm1(x[:, [4, 5, 6, 7, 11, 12]]).T
    if (qty <= 0).any() or min(stock) < -1e-7 or (np.minimum(prior, supply) < 0).any():
        raise ValueError("invalid resource requirement")
    material = (x[:, 0] == 1) & (x[:, 3] == 0)
    labor = x[:, 1] == 1
    room = np.maximum(0, stock + supply - prior) / qty
    m = float(min(1, room[material].min(initial=1)))
    # Eligible professions are labor substitutes. The earlier load is charged
    # against each eligible role independently and can overstate contention.
    h = float(min(1, room[labor].sum())) if labor.any() else 1.0
    measures = []
    # Position of a job is represented only by its actual proposed obligations.
    for ix in (material, labor, (x[:, 0] == 1) & ~material, x[:, 2] == 1):
        block = x[ix, 4:]
        measures.append(float(len(block)))
        if len(block):
            for fn in (np.min, np.mean, np.max):
                measures.extend(fn(block, axis=0))
        else:
            measures.extend([0.0] * (3 * (p.DIM - 4)))
    return np.asarray(measures), np.array([m, h, min(m, h)])


def physical(units, labor):
    a = np.asarray([units, labor], dtype=float)
    if a.shape != (2, 2) or not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("invalid order size")
    return np.r_[np.log1p(a).flatten(), np.log(a[:, 0] / a[:, 1])]


def inputs(rows):
    ledger, coverage, positions, owners = [], [], [], []
    offset = 0
    for j, item in enumerate(rows):
        for (name, _, ids), q in zip(item.triplets, item.comparisons, strict=True):
            if q["rival"] != name or len(ids) != 2 or len(set(ids)) != 2:
                raise ValueError("incomplete ordering")
            fixed = physical(q["units"], q["labor"])
            pair, expected = [], []
            for i in ids:
                if len(item.rivals[i]) != 1:
                    raise ValueError("not a single named alternative")
                left, f = account(item.features[i][0])
                right, g = account(item.rivals[i][0][0])
                pair.append(np.r_[fixed, left, right])
                expected.append(np.r_[f, g])
            ledger.append(pair)
            coverage.append(expected)
            positions.append([offset + i for i in ids])
            owners.append(j)
        offset += len(item.features)
    idx = np.asarray(positions)
    np.testing.assert_array_equal(np.sort(idx.ravel()), np.arange(offset))
    return dict(
        ledger=np.asarray(ledger, np.float32),
        coverage=np.array(coverage, np.float32),
        owner=np.array(owners),
        position=idx,
    )


def visible(x, view, *, without_magnitude=False):
    if view not in VIEWS:
        raise ValueError("bad visibility condition")
    a = x["ledger"]
    forecast = x["coverage"]
    if (
        forecast.shape != (*a.shape[:2], FEATURES)
        or a.shape[1] != 2
        or not np.isfinite(forecast).all()
        or (forecast < 0).any()
        or (forecast > 1).any()
        or not np.isfinite(a).all()
    ):
        raise ValueError("invalid public estimate")
    # Each side gets an estimate for itself relative to the proposed alternative.
    delta = forecast - forecast[:, ::-1]
    delta = np.where(abs(delta) > EPS, delta, 0)
    sign = np.sign(delta) if view in VIEWS[2:] else np.zeros_like(delta)
    magnitude = np.zeros_like(delta)
    if not without_magnitude:
        if view == "rough":
            magnitude = np.floor(abs(delta) * 4 + 0.5) / 4
        if view == "continuous":
            magnitude = abs(delta)
    return np.concatenate([a if view != "frozen" else np.zeros_like(a), sign, magnitude], -1)


def identifier(arm, seed):
    return f"{arm}_{seed}"


def snapshot(model, batch):
    state, action = p.net.Network.encode(model, batch)
    left = b.dual.combine(model.resource(batch.features), batch.row_id, len(action))
    right = b.dual.combine(model.resource(batch.inputs), batch.job, len(batch.proposal))
    if not torch.equal(batch.proposal, torch.arange(len(action))):
        raise ValueError("one rival per full program required")
    return torch.cat([state[batch.owner], action, left, right], -1)


@torch.inference_mode()
def encode(path, rows, held):
    raw = inputs(rows)
    idx = raw["position"]
    actual = torch.cat([x.y for x in rows]).numpy()
    raw["truth"] = actual[:, [p.FIELDS.index(k) for k in COLUMNS]][idx]
    raw["fields"] = np.array(COLUMNS)
    forecasts = {}
    first = None
    for arm in ARMS:
        for seed in SEEDS:
            model, saved = p.net.restore(
                path, arm, "individual", seed, "book-full", network=b.dual.Network
            )
            if first is None:
                first = saved["spec"]
                batches = book.batches(rows, first)
            elif not book.matches(saved["spec"], first):
                raise ValueError("mismatched encoder")
            hidden = torch.cat([snapshot(model, t) for t in batches]).numpy()
            if not np.isfinite(hidden).all() or hidden.shape != (len(actual), 256):
                raise ValueError("frozen features")
            raw[identifier(arm, seed)] = hidden[idx]
            if held:
                results = [model.predict(q) for q in batches]
                for k, pred in zip(("absolute", "cost"), zip(*results, strict=True), strict=True):
                    forecasts[f"full_{arm}_{k}_{seed}"] = torch.cat(pred)
            del model
    if held:
        replay = book.capture(rows, forecasts)
        np.testing.assert_array_equal(raw["truth"][:, :, :2], replay["truth"])
        np.testing.assert_array_equal(raw["owner"], replay["cases"])
        return raw, replay
    return raw, None


def replay_check(source, record):
    for k in source.keys() - {"policies", "delta"}:
        np.testing.assert_array_equal(source[k], record[k])
    previous = list(record["policies"])
    for i, k in enumerate(source["policies"]):
        np.testing.assert_array_equal(source["delta"][i], record["delta"][previous.index(k)])


def extract(folder, reference, training):
    source = folder.parent / "live"
    files = p.ld.FIT if training else p.ld.HELD
    old = json.loads((reference / "order-book.json").read_text())
    keys = []
    for s, shape in files:
        name = f"order-book-{s}-{shape}.gz"
        digest = book.checksum(source / name)
        if old["sha256"][name] != digest:
            raise ValueError("changed physical sample")
        keys.append(digest)
    rows = b.panel(source, files, "full")
    raw, rep = encode(source, rows, not training)
    if not training:
        replay_check(rep, book.r.arrays(reference / "order-book.npz"))
    raw["keys"] = np.array(keys)
    raw["split"] = np.array("fit" if training else "held")
    save = folder / (str(raw["split"]) + ".npz")
    with save.open("xb") as f:
        np.savez_compressed(f, **raw)
    print(save, len(rows), len(raw["truth"]), book.checksum(save), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--split", choices=("fit", "held"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    extract(args.folder, args.out, args.split == "fit")
