"""Check pairing, replay original policies and score all three physical field panels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import field_neighbors as n

p, d, u, r, c, g, f = n.p, n.d, n.u, n.r, n.c, n.g, n.f
SHAPES = ((g.STARTS, *g.WIDTH), u.SHAPE, u.SHAPE)
KEY = "field-neighbors"
REF = ("crossover", "field-forecast", "uneven-fields")


def fit_keys(path, train):
    tables = []
    for folder in (path.parent / "field", path):
        for seed in d.SEEDS:
            raw = r.arrays(p.location(folder, seed) / "summary.npz")
            tables.append(np.column_stack([raw["keys"], raw["forecasts"]]))
    identifiers = np.concatenate(tables)
    if len(identifiers) != train["size"]:
        raise ValueError("unmatched training identifiers")
    return identifiers[train["groups"].numpy()]


def coverage(adv, identifiers=None):
    summaries = {}
    if identifiers is not None:
        if identifiers.shape != (len(adv), 2):
            raise ValueError("wrong public identities")
        keys = {}
        for key, forecast in identifiers:
            if keys.setdefault(key, forecast) != forecast:
                raise ValueError("changed projection on identical public data")
        _, inverse = np.unique(identifiers[:, 0], return_inverse=True)
        orders = torch.from_numpy(inverse.reshape(-1, 2, 2, n.PARTS))
    for k in n.STEPS:
        state = adv.reshape(-1, 2, 2, n.PARTS, adv.shape[-1])
        axis = 1 if k == "near" else 2
        a, b = state.unbind(axis)
        active = (a.abs() > 1) & (b.abs() > 1)
        changes = active & (a * b < 0)
        moved = (a - b).abs()
        summaries[k] = dict(
            pairs=a[..., 0].numel(),
            active=active.flatten(0, -2).sum(0).tolist(),
            switches=changes.flatten(0, -2).sum(0).tolist(),
            starts=changes.flatten(1, -2).any(1).sum(0).tolist(),
            absolute=moved.flatten(0, -2).mean(0).tolist(),
            rms=moved.double().square().flatten(0, -2).mean(0).sqrt().tolist(),
        )
        if identifiers is not None:
            left, right = orders.unbind(axis)
            same = left == right
            summaries[k].update(
                public=len(keys),
                identical=int(same.sum()),
                hidden=changes[same].sum(0).tolist(),
                visible=changes[~same].sum(0).tolist(),
                indistinguishable_loss=(
                    torch.minimum(a.abs(), b.abs()) * changes * same.unsqueeze(-1)
                )
                .flatten(0, -2)
                .sum(0)
                .div(2 * same.numel())
                .tolist(),
            )
    return summaries


@torch.inference_mode()
def forecasts(path, train, panels):
    test = n.combine(panels)
    simple = r.arrays(path / "controls.npz")
    if str(simple.pop("fit")) != train["digest"] or str(simple.pop("held")) != test["digest"]:
        raise ValueError("different public cases in controls")
    preds = {k: f.collapse(v)[:2] for k, v in simple.items()}
    del simple
    bundle = p.read(test, ["compact", "action", "projected"])
    f.matched_labor(bundle["action"].numpy())
    food = np.expm1(bundle["compact"][:, 36].double().numpy())
    for name, v in (
        ("food_mid", bundle["projected"][:, :, 0]),
        ("food_parts", bundle["projected"][:, :, 1:].sum(-1)),
    ):
        preds[name] = g.rank(v.numpy(), np.zeros(v.shape), len(v))
    del bundle
    original = path.parent / "field"
    source = p.load(original, d.SEEDS)["digest"]
    history = {}
    for j, panel in enumerate(panels):
        extra = p.common(panel)
        part = {}
        for arm in d.ARMS:
            for seed in d.SEEDS:
                key = d.key(arm, seed)
                embedding = p.read(panel, [key])[key]
                for mode in n.VIEWS:
                    x = p.join(embedding, extra, mode)
                    for kind in ("paired", *n.LOSSES):
                        label = p.name(arm, mode, kind, seed)
                        net, curve = p.restore(
                            original if kind == "paired" else path,
                            label,
                            source if kind == "paired" else train["digest"],
                        )
                        if j and history[label] != curve:
                            raise ValueError("changed fitted head")
                        history[label] = curve
                        pred = torch.cat([net.predict(v)[1] for v in x.split(32)])
                        part[label] = f.collapse(pred.numpy())[:2]
        for label, values in part.items():
            if label in preds:
                values = tuple(
                    np.concatenate(pair) for pair in zip(preds[label], values, strict=True)
                )
            preds[label] = values
        print("scored", n.PANELS[j], len(part), flush=True)
    scores, bids = zip(*preds.values(), strict=True)
    return dict(
        policies=np.asarray(list(preds)), scores=np.stack(scores), bids=np.stack(bids), food=food
    ), history


def metric(case, food, grid):
    group = case["group"]
    qty = case["truth"][..., c.J["complete"]].astype(float).mean(-1)
    pred = case["scores"][:, group]
    y, z = f.gap_difference(qty), f.gap_difference(pred)
    methods = case["policies"]
    levels, axis = (g.LEVELS, 1) if grid else (u.LEVELS, 2)
    actual = c.compare(levels, y, z, food, methods, group, axis=axis)
    menu = c.offer_loss(case, qty)
    top = pred == pred.max(-1, keepdims=True)
    n_best = top.sum(-1)
    tied = (qty * top).sum(-1) / n_best
    menu["uniform_ties"] = c.stats(
        methods,
        dict(
            ties=(n_best > 1).reshape(len(methods), -1).sum(-1),
            complete=tied.reshape(len(methods), -1).mean(-1),
        ),
    )["mean"]
    by_role = {}
    for key, (a, b) in zip(("home", "away"), n.PAIRS[1:], strict=True):
        by_role[key] = c.compare(
            levels,
            qty[..., a] - qty[..., b],
            pred[..., a] - pred[..., b],
            food,
            methods,
            group,
            axis=axis,
        )
    per_root = (
        (np.maximum(0, y) - 0.5 * (np.sign(z) + 1) * y)
        .reshape(len(methods), len(group), -1)
        .mean(-1)
    )
    values = r.pool_seeds(dict(zip(methods, per_root, strict=True)))
    summaries = {}
    for mode in n.VIEWS:
        for arm in d.ARMS:
            for prefix in ("", "jobs_"):
                model = f"{arm}_{mode}_" + prefix
                difference = values[model + "near"] - values[model + "far"]
                summaries[model + "near_minus_far"] = dict(
                    roots=len(difference),
                    better=int((difference < -1e-6).sum()),
                    worse=int((difference > 1e-6).sum()),
                    change=float(difference.mean()),
                )
    # The NPZ retains every policy, including each initialization.
    for v in (*by_role.values(), menu):
        v.pop("individual")
    result = dict(field=actual, menu=menu, changes=summaries, by_role=by_role)
    if not grid:
        opening = case["opening"]
        if opening.shape != case["native"].shape or not np.isfinite(opening).all():
            raise ValueError("missing matched native opening")
        menu["native_then_script"] = {
            k: float(np.mean(opening[..., j], dtype=float)) for k, j in c.J.items()
        }
        menu["native_then_script_over"] = int(
            (opening[..., c.J["complete"]] > qty.max(-1) + 1e-4).sum()
        )
        tables = {}
        for i, layout in enumerate(u.LAYOUT):
            _, ids = np.unique(group[:, i], return_inverse=True)
            tab = c.compare(
                levels, y[:, i], z[:, :, i], food[:, i], methods, ids.reshape(group[:, i].shape)
            )
            tab.pop("individual")
            tables[layout] = tab
        result["by_layout"] = tables
    return result


def summary(data, old):
    methods = data["policies"].tolist()
    shape = (len(methods), len(data["food"]), g.PLANS)
    if (
        len(methods) != 95
        or len(set(methods)) != len(methods)
        or not np.issubdtype(data["bids"].dtype, np.integer)
        or data["scores"].shape != shape
        or data["bids"].shape != shape
        or np.any(data["bids"] >= g.BIDS)
        or np.any(data["bids"] < 0)
        or any(not np.isfinite(v).all() for v in data.values() if v.dtype.kind == "f")
    ):
        raise ValueError("changed field forecasts")
    raw, original, uneven = old
    np.testing.assert_array_equal(raw["group"].ravel(), original["public"])
    fresh = {k: data[k] for k in ("group", "keys", "truth", "native", "opening")}
    offset = 0
    result = {}
    for index, (panel, source, sizes, ref) in enumerate(
        zip(n.PANELS, (raw, uneven, fresh), SHAPES, (original, uneven, None), strict=True)
    ):
        group = source["group"]
        count = len(source["keys"])
        block = slice(offset, offset + count)
        if (
            group.shape != sizes
            or set(group.flat) != set(range(count))
            or len(set(source["keys"])) != count
            or source["truth"].shape != (*sizes, g.PLANS, g.BIDS, len(c.J))
            or source["native"].shape != (*sizes, len(c.J))
        ):
            raise ValueError("unmatched cases")
        np.testing.assert_array_equal(data["index_" + panel], group.ravel())
        np.testing.assert_array_equal(data["ids_" + panel], source["keys"])
        current = {k: source[k] for k in ("truth", "group", "native", "keys")}
        if index:
            current["opening"] = source["opening"]
        current.update(
            policies=data["policies"], scores=data["scores"][:, block], bids=data["bids"][:, block]
        )
        if ref is not None:
            for i, name in enumerate(methods):
                if "_paired_" not in name and name not in ("food_mid", "food_parts"):
                    continue
                key = ref["policies"].tolist().index(name.replace("_paired_", "_paired_cost_"))
                np.testing.assert_allclose(
                    current["scores"][i], ref["scores"][key], atol=2e-5, rtol=2e-5
                )
                np.testing.assert_array_equal(current["bids"][i], ref["bids"][key])
        result[panel] = metric(current, data["food"][block][group], index == 0)
        offset += count
    if offset != len(data["food"]) or data["training"].shape != (
        2 * d.h.TRAIN * n.WIDTH,
        len(n.PAIRS),
    ):
        raise ValueError("orphaned prediction")
    result["coverage"] = coverage(torch.from_numpy(data["training"]), data["training_ids"])
    return result


def run(path, out):
    train = n.training(path)
    panels = n.tests(path)
    preds, history = forecasts(path, train, panels)
    for label, panel in zip(n.PANELS, panels, strict=True):
        record = r.arrays(p.location(path.parent / label, 83) / "summary.npz")
        preds["index_" + label] = panel["groups"].numpy()
        preds["ids_" + label] = record["keys"]
    preds.update(
        group=record["groups"].reshape(u.SHAPE),
        keys=record["keys"],
        truth=record["truth"].reshape(*u.SHAPE, g.PLANS, g.BIDS, len(c.J)),
        native=record["native"].reshape(*u.SHAPE, len(c.J)),
        opening=r.arrays(path / "follow.npz")["native"].reshape(*u.SHAPE, len(c.J)),
        training=n.jobs(train["y"]).numpy(),
        training_ids=fit_keys(path, train),
    )
    refs = [out / f"{key}.npz" for key in REF]
    doc = summary(preds, [r.arrays(ref) for ref in refs])
    with (out / f"{KEY}.npz").open("xb") as stream:
        np.savez_compressed(stream, **preds)
    r.write(
        out / f"{KEY}.json",
        dict(
            **doc,
            history=history,
            source=train["digest"],
            held=[s["digest"] for s in panels],
            sha256={k.name: d.checksum(k) for k in refs},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
