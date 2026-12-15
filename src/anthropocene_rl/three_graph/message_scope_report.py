"""Compare precise message delivery with pooling and model size on unchanged decisions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import message_scope as q
from . import redraw_report as rd

u = rd.u
r = u.r
SEEDS = q.p.d.TRAINING
HEADS = ("absolute", "cost")
TAGS = (*q.MODELS, *q.FROZEN)


def scorer(tag, head):
    key, seed = tag.rsplit("_", 1)
    return f"{key}_{head}_{seed}"


def capacity(actor):
    active, rest = q.counts(actor)
    unused = sum(w.numel() for k, w in actor.named_parameters() if k.endswith("gru.weight_hh"))
    return dict(
        actor=active,
        other=rest,
        total=active + rest,
        zero_prior_weights=unused,
        actor_excluding_hidden_matrix=active - unused,
        widths=[actor.state[0].out_features, actor.plan[0].out_features] if actor.flat else [],
    )


@torch.inference_mode()
def forecasts(path, rows, alternate):
    samples = [q.restore(path, tag) for tag in TAGS]
    spec = samples[0][1]["spec"]
    counts = {}
    for tag in u.m.LEARNED:
        net, weights = q.p.restore(path.parent / "common" / "pooled", tag)
        if not u.m.matches(weights["spec"], spec):
            raise ValueError("different pooled training data")
        counts[tag] = capacity(net)
    log = {}

    def predict(parts):
        reg = q.p.d.Registry(spec["names"])
        batches = [b for b, _ in q.p.ld.batches(parts, reg, spec["columns"], spec["acts"])]
        outputs = {}
        for tag, (model, state) in zip(TAGS, samples, strict=True):
            if not u.m.matches(state["spec"], spec):
                raise ValueError("different forecast inputs")
            if tag not in q.FROZEN:
                log[tag] = state["history"]
            counts[tag] = capacity(model)
            forecasts = [model.predict(b) for b in batches]
            for i, head in enumerate(HEADS):
                outputs[scorer(tag, head)] = torch.cat([y[i][:, u.TOP] for y in forecasts]).numpy()
            print(tag, len(parts), flush=True)
        return outputs

    initial = predict(rows)
    fresh = predict(alternate)
    return dict(
        scorers=np.array(list(initial)),
        forecast=np.stack(list(initial.values())),
        redraw=np.stack(list(fresh.values())),
    ), dict(capacity=counts, training=log)


def validate(data, old, redraw):
    rd.validate(redraw, old)
    for k in (
        "fields",
        "side",
        "panel",
        "time",
        "owner",
        "regime",
        "offered",
        "species",
        "population",
        "primary",
        "native",
        "truth",
        "sizes",
    ):
        np.testing.assert_array_equal(data[k], old[k])
    n = len(old["panel"])
    choices = data["counts"]
    m = len(q.MODELS)
    if (
        tuple(data["methods"]) != tuple(q.MODELS)
        or list(data["scorers"]) != [scorer(tag, head) for tag in TAGS for head in HEADS]
        or data["forecast"].shape != (2 * len(TAGS), len(data["truth"]), len(u.TOP))
        or data["redraw"].shape != (2 * len(TAGS), len(redraw["outputs"]), len(u.TOP))
        or data["traces"].shape != (n, m, 2)
        or data["indices"].shape != (m, n)
        or data["outputs"].shape != (choices.sum(), len(u.J))
        or data["behavior"].shape != (choices.sum(), len(u.old.SIDE))
        or any(not np.isfinite(z).all() for z in data.values() if z.dtype.kind == "f")
    ):
        raise ValueError("incomplete controls")
    if any(
        set(ix) != set(range(count)) for ix, count in zip(data["indices"].T, choices, strict=True)
    ):
        raise ValueError("wrong policy indices")


def group(data, old, redraw):
    key = [n.rsplit("_", 1)[0] for n in data["scorers"].tolist() if n.endswith("_73")]
    names = [*rd.RANKERS, *key]
    indices = []
    for seed in SEEDS:
        base = [rd.name(k, seed) for k in rd.RANKERS]
        indices.append(
            (
                [old["scorers"].tolist().index(k) for k in base],
                [redraw["scorers"].tolist().index(k) for k in base],
                [data["scorers"].tolist().index(f"{k}_{seed}") for k in key],
            )
        )
    initial = np.stack(
        [np.concatenate([old["forecast"][a], data["forecast"][b]]) for a, _, b in indices], axis=1
    )
    fresh = np.stack(
        [np.concatenate([redraw["forecasts"][v], data["redraw"][b]]) for _, v, b in indices], axis=1
    )
    return names, initial, fresh


def gains(y, z):
    # Return regret per method, start, opening and outcome. Split ties by draw.
    # A common cost calculation applies to extended, base and frozen rankers.
    tied = z == z.max(-2, keepdims=True)
    return y.max(-2) - (tied * y).sum(-2) / tied.sum(-2)


def compare(values, names, mask, *, forecast):
    means = values[:, :, mask].mean(2)
    result = dict(average=means.mean(1).round(8).tolist(), by_seed=means.round(8).tolist())
    better = []
    for k, key in enumerate(names):
        if not key.startswith(("flat_", "combined_", "graph_")):
            better.append(None)
            continue
        arm = key.split("_")[0]
        peer = arm + "_" + key.split("_")[-1] if forecast else "pooled_" + arm + "_joint"
        effect = values[k][:, mask] - values[names.index(peer)][:, mask]
        # Positive means higher on the quantity being tabulated. For
        # forecasts this is regret, so a decrease is an improvement.
        better.append(
            dict(
                increases=(effect > 1e-7).sum(1).tolist(),
                decreases=(effect < -1e-7).sum(1).tolist(),
            )
        )
    result["paired"] = better
    return result


def menus(data, old, redraw):
    names, initial, fresh = group(data, old, redraw)
    breaks = np.cumsum(data["sizes"])[:-1]
    table = {}
    outcomes = data["truth"][:, u.TOP].astype(float)
    groups = u.split(old)
    cost = np.stack(
        [
            gains(y, z)
            for y, z in zip(
                np.split(outcomes, breaks), np.split(initial, breaks, axis=2), strict=True
            )
        ],
        axis=2,
    )
    table["profiles"] = {k: compare(cost, names, mask, forecast=True) for k, mask in groups.items()}
    y = redraw["outputs"][:, u.TOP].astype(float)
    for name, ix in rd.menus(redraw):
        if name.endswith(("/1", "/2")):
            continue
        predicted = np.stack([fresh[:, i, j] for i, j in enumerate(ix)], axis=1)
        z = gains(y[ix], predicted)
        table[name] = {
            k: compare(z, names, mask, forecast=True)
            for k, mask in groups.items()
            if k in ("all", "maps", u.m.u.TOWN) and ("independent" not in name or k == "all")
        }
    return dict(names=names, fields=list(u.PRIMARY), regret=table)


def direct(data, old):
    def draws(raw):
        pos = raw["indices"] + raw["counts"].cumsum() - raw["counts"]
        val = np.concatenate([raw["outputs"], raw["behavior"]], axis=1)
        return dict(zip(raw["methods"].tolist(), val[pos].astype(float), strict=True))

    prior = {k: v for k, v in draws(old).items() if k.startswith("pooled_") or k in u.m.FIXED}
    merged = {**prior, **draws(data)}
    names = list(r.pool_seeds(merged))
    values = np.stack([np.stack([merged[f"{k}_{s}"] for s in SEEDS]) for k in names])
    parts = {}
    for k, mask in u.split(old).items():
        row = compare(values, names, mask, forecast=False)
        row.update(
            n=int(mask.sum()), native=data["native"][mask].astype(float).mean(0).round(8).tolist()
        )
        parts[k] = row
    return dict(names=names, fields=[*u.J, *u.old.SIDE], outcomes=parts)


def report(data, old, redraw):
    validate(data, old, redraw)
    return dict(direct=direct(data, old), ranking=menus(data, old, redraw))


def run(path, out):
    rows, data, coverage = u.inspect(path, tuple(q.MODELS), path.parent / "common")
    old = r.arrays(out / "union.npz")
    redraw = r.arrays(out / "redraw.npz")
    other = [
        v for shape in u.m.INSPECT for v, _ in u.m.panel(path.parent / "redraw", shape, direct=True)
    ]
    if len(other) != len(rows) or any(v.view != w.view for v, w in zip(rows, other, strict=True)):
        raise ValueError("different opening")
    np.testing.assert_array_equal(torch.cat([v.y for v in other]).numpy(), redraw["outputs"])
    estimates, training = forecasts(path, rows, other)
    data.update(estimates)
    doc = report(data, old, redraw)
    doc.update(
        **training,
        inspection=coverage,
        sha256={
            f.name: u.checksum(f)
            for f in [out / "union.npz", out / "redraw.npz", *sorted(path.glob("direct-*.gz"))]
        },
    )
    with (out / "scope.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    r.write(out / "scope.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
