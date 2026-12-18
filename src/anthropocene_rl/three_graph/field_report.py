"""Score forecast-assisted switches and bid choices on the native field grid."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import field_probe as p
from . import field_visibility as v
from . import gradient_report as c

r, d, g = c.r, p.d, c.g
FIRST = p.FIELDS.index("first_complete")
LABOR = {"home": ("herd", "farm"), "away": ("herd_away", "farm_away")}


def matched_labor(actions):
    allowed = {"Farmer", "Herder", "assign/Farmer:1", "assign/Herder:1"}
    matrix = actions.reshape(len(actions), g.PLANS, g.BIDS, -1)
    for left, right in LABOR.values():
        a, b = [matrix[:, d.h.CHOICES.index(label)] for label in (left, right)]
        equal = a == b
        for j, name in enumerate(d.d.ACTION_NAMES):
            if not np.all(equal[..., j] == (name not in allowed)):
                raise ValueError(f"unmatched staffing contrast in {name}")


def collapse(prediction):
    n = len(prediction)
    if prediction.shape != (n, d.N, len(p.FIELDS)) or not np.isfinite(prediction).all():
        raise ValueError("invalid forecaster")
    value = g.f.price(prediction.astype(float))
    score, bids = g.rank(prediction[..., c.J["complete"]], value, n)
    first = prediction[..., FIRST].reshape(n, g.PLANS, g.BIDS).mean(-1)
    return score, bids, first


@torch.inference_mode()
def forecasts(path, fit, test, *, controls=None, components=None):
    matched_labor(p.read(test, ["action"])["action"].numpy())
    raw = r.arrays((controls or path) / "controls.npz")
    if str(raw.pop("fit")) != fit["digest"] or str(raw.pop("held")) != test["digest"]:
        raise ValueError("mismatched agricultural controls")
    results = {k: collapse(x) for k, x in raw.items()}
    del raw
    history = {}
    extra = p.common(test)
    for arm in d.ARMS:
        for seed in d.SEEDS:
            name = d.key(arm, seed)
            embedding = p.read(test, [name])[name]
            for mode in (*p.MODES, *(p.COMPONENTS if components is not None else ())):
                x = p.join(embedding, extra, mode)
                extra_mode = mode in p.COMPONENTS
                for source in ("paired",) if extra_mode else p.SOURCES:
                    key = p.name(arm, mode, source, seed)
                    net, history[key] = p.restore(
                        components if extra_mode else path, key, fit["digest"]
                    )
                    preds = [net.predict(chunk) for chunk in x.split(32)]
                    for head, z in zip(("absolute", "cost"), zip(*preds, strict=True), strict=True):
                        label = f"{arm}_{mode}_{source}_{head}_{seed}"
                        results[label] = collapse(torch.cat(z).numpy())
        print("scored", arm, flush=True)
    projection = p.read(test, ["projected"])["projected"].numpy()
    # The outlook has no trade forecast. Keep the closed quote as explicit
    # reference. Projected quantities retain their one-turn scale.
    for label, qty in (
        ("food_mid", projection[:, :, 0]),
        ("food_parts", projection[:, :, 1:].sum(-1)),
    ):
        score, bids = g.rank(qty, np.zeros_like(qty), len(qty))
        results[label] = score, bids, score
    score, bid, immediate = zip(*results.values(), strict=True)
    return dict(
        policies=np.array(list(results)),
        scores=np.stack(score),
        bids=np.stack(bid),
        immediate=np.stack(immediate),
        projected=projection,
        realized=test["y"][:, :, FIRST:].numpy(),
        public=test["groups"].numpy(),
    ), history


def gap_difference(z):
    return z[..., c.AWAY] - z[..., c.FARM]


def meal(y, names, forecast):
    # A symmetric diagnostic on the value of switching the two roles,
    # without an arbitrary constant level penalty for the relative head.
    x = gap_difference(y)
    z = gap_difference(forecast)
    losses = np.maximum(0, x) - 0.5 * (np.sign(z) + 1) * x
    valid = abs(x) > 1
    error = z - x
    measures = dict(
        loss=losses.reshape(len(z), -1).mean(1),
        signed=error.reshape(len(z), -1).mean(1),
        mae=abs(error).reshape(len(z), -1).mean(1),
    )
    if valid.any():
        measures["correct"] = (np.sign(z[:, valid]) == np.sign(x[valid])).mean(1)
    return dict(decisive=int(valid.sum()), **c.stats(names, measures, both=True))


def public_projection(projection, first, groups):
    # Each raw midpoint is repeated for aliases before averaging, like
    # the cost and action selection measures on the measured grid.
    mid = projection[groups.ravel()]
    if mid.shape != (*first.shape[:2], len(d.FOODS)) or first.shape[2] != len(d.FIRST):
        raise ValueError("projection mapping")
    if not np.isfinite(mid).all() or (mid < 0).any() or not np.isfinite(first).all():
        raise ValueError("invalid receipts")
    summary = {}
    for j, k in enumerate((*d.FOODS, "modeled_sources")):
        if j == len(d.FOODS):
            x, y = mid[:, :, 0], first[:, :, 1:4].sum(-1)
        else:
            x, y = mid[:, :, j], first[:, :, j]
        live = np.ptp(y, axis=1) > 1
        estimates = np.ptp(x, axis=1) > 0
        summary[k] = dict(
            real=float(y.mean()),
            forecast=float(x.mean()),
            mae=float(np.abs(x - y).mean()),
            active=int(live.sum()),
            varies=int(estimates.sum()),
            unchanged=int((live & ~estimates).sum()),
        )
    return summary


def report(source, masks, raw):
    original = source["group"]
    np.testing.assert_array_equal(raw["public"], original.ravel())
    combined = dict(source, **{k: raw[k] for k in ("policies", "scores", "bids")})
    c.validate(combined)
    n = len(raw["policies"])
    first = raw["realized"]
    if (
        raw["immediate"].shape != raw["scores"].shape
        or not np.isfinite(raw["immediate"]).all()
        or first.shape != (original.size, d.N, len(d.FIRST))
    ):
        raise ValueError("first receipts are missing")
    if raw["projected"].shape != (len(source["keys"]), d.N, len(d.FOODS)):
        raise ValueError("missing public signals")
    projection = public_projection(raw["projected"], first, original)
    for label, values in (
        ("food_mid", raw["projected"][..., 0]),
        ("food_parts", raw["projected"][..., 1:].sum(-1)),
    ):
        j = list(raw["policies"]).index(label)
        np.testing.assert_array_equal(
            raw["scores"][j], values.reshape(-1, g.PLANS, g.BIDS).mean(-1)
        )
        if raw["bids"][j].any():
            raise ValueError("the outlook cannot bid")
    food = source["truth"][..., c.J["complete"]].astype(float).mean(-1)
    actual = first[..., 0].reshape(*original.shape, g.PLANS, g.BIDS).astype(float).mean(-1)
    names = raw["policies"]
    z = raw["scores"][:, original].astype(float)
    immediate = raw["immediate"][:, original].astype(float)
    bands = source["food_band"][original]
    x = gap_difference(food)
    predicted = gap_difference(z)
    categories = v.relations(original, {k: masks[k][original] for k in v.MASKS})
    productivity = v.sensitivity(categories["only_productivity"], x, predicted, names)
    paired = c.compare(g.LEVELS, x, predicted, bands, names, original)
    labor = {}
    for place, (left, right) in LABOR.items():
        i, j = [d.h.CHOICES.index(label) for label in (left, right)]
        labor[place] = c.compare(
            g.LEVELS, food[..., i] - food[..., j], z[..., i] - z[..., j], bands, names, original
        )
    if (
        paired["hidden"]
        and (predicted[:, :, 1:] - predicted[:, :, :-1])[:, categories["equal"]].any()
    ):
        raise ValueError("responded to a hidden change")
    # Keep per-start attribution to distinguish a systematic improvement
    # from a switch on a handful of closely related fixtures.
    pair_loss = np.maximum(x, 0) - 0.5 * (np.sign(predicted) + 1) * x
    start = pair_loss.reshape(n, len(original), -1).mean(-1)
    signed = {}
    for arm in d.ARMS:
        for seed in d.SEEDS:
            for head in ("cost", "absolute"):
                for mode in p.MODES:
                    base, matched = [
                        start[list(names).index(f"{arm}_{mode}_{key}_{head}_{seed}")]
                        for key in p.SOURCES
                    ]
                    difference = matched - base
                    signed[f"{arm}_{mode}_{head}_{seed}"] = dict(
                        change=float(difference.mean()),
                        better=int((difference < -1e-6).sum()),
                        worse=int((difference > 1e-6).sum()),
                        by_start=difference.round(7).tolist(),
                    )
    return dict(
        first=meal(actual, names, immediate),
        cumulative=meal(food, names, z),
        projection=projection,
        field=paired,
        labor=labor,
        productivity=productivity,
        decisions=c.offer_loss(combined, food),
        pairing=signed,
    )


def run(path, out):
    fit = p.load(path, d.SEEDS)
    held = p.load(path, [83])
    raw, history = forecasts(path, fit, held)
    references = [out / "crossover.npz", out / "field-visibility.npz"]
    summary = report(*(r.arrays(file) for file in references), raw)
    with (out / "field-forecast.npz").open("xb") as file:
        np.savez_compressed(file, **raw)
    r.write(
        out / "field-forecast.json",
        dict(
            reference={f.name: d.checksum(f) for f in references},
            fit=fit["digest"],
            held=held["digest"],
            history=history,
            **summary,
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
