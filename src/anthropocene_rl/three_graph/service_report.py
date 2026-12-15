"""Resident and decision-weighted results of the public service experiment."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import landscape_controls as ctrl
from . import landscape_report as lr
from . import opportunity_report as r
from . import service_probe as p

PRIMARY = ("first_people", "first_food", "people", "food", "shortfall")
SIDE = (
    *PRIMARY,
    "trades",
    "first_births",
    "first_deaths",
    "first_arrivals",
    "first_exits",
    "first_crowding",
    "first_disease",
    "first_exposure",
    "first_starvation",
    "first_additional",
    "first_missing",
    "first_civic",
    "first_sanitation",
)
CONTRASTS = {
    "withdraw_stewards": ("withdraw-3", "keep-3"),
    "cut_half": ("half-3", "keep-3"),
    "add_six_points": ("add-3", "keep-3"),
    "add_three_points": ("some-3", "keep-3"),
    "upkeep": ("keep-3", "keep-0"),
    "civic": ("keep-3", "keep-2"),
    "sanitation": ("keep-3", "keep-1"),
    "work": ("keep-3", "empty"),
    "upkeep_without_stewards": ("withdraw-3", "withdraw-0"),
}
WEIGHTS = ("per_decision", "per_person")


def augmented(b, view):
    if view == "plain":
        return b
    x = [b.x]
    if view in ("both", "services"):
        x.append(b.services)
    if view in ("both", "outlook"):
        x.append(b.estimates)
    return replace(b, x=torch.cat(x, 1))


def controls(fit, spec, batches, *, trees=True):
    forecasts = {}
    for view in p.VIEWS:
        model = ctrl.Controls([(augmented(b, view), y) for b, y in fit], spec, trees=trees)
        predicted = model.predict([augmented(b, view) for b in batches])
        for k, values in predicted.items():
            if k != "mean" or view == "plain":
                forecasts[f"{k}_{view}"] = values
    return forecasts


@torch.inference_mode()
def neural(path, spec, batches):
    scores = {}
    logs = {}
    for arm, variant in p.VARIANTS:
        for seed in p.d.TRAINING:
            model, save = p.net.restore(path, arm, variant, seed, "services", network=p.Network)
            if not lr.matches(spec, save["spec"]):
                raise ValueError("different training data or normalization")
            out = [model.predict(b) for b in batches]
            key = f"{arm}_{variant}"
            for label, z in zip(("absolute", "cost"), zip(*out, strict=True), strict=True):
                scores[f"{key}_{label}_{seed}"] = torch.cat(z)
            logs[f"{key}_{seed}"] = dict(
                parameters=sum(w.numel() for w in model.parameters()), history=save["history"]
            )
    return scores, logs


def pack(held, scores):
    sizes = np.array([len(q.y) for q in held])
    top = np.array([p.FIELDS.index(k) for k in PRIMARY])
    sign = np.array([-1 if k == "shortfall" else 1 for k in PRIMARY])
    cols = [p.FIELDS.index(k) for k in SIDE]
    score = torch.stack(list(scores.values())).numpy()[:, :, top]
    choices = [a.argmax(1) for a in np.split(score * sign, sizes.cumsum()[:-1], 1)]
    if not np.isfinite(score).all():
        raise ValueError("nonfinite scores")
    return dict(
        fields=np.array(SIDE),
        policies=np.array(list(scores.keys())),
        sign=sign,
        truth=torch.cat([q.y[:, cols] for q in held]).numpy(),
        native=torch.stack([q.native[cols] for q in held]).numpy(),
        sizes=sizes,
        n=np.array([q.n for q in held]),
        original=np.array([q.original for q in held]),
        owner=np.array([q.owner for q in held]),
        time=np.array([q.t for q in held]),
        panel=np.array([q.shape for q in held]),
        slots=np.array(p.SLOTS),
        scripts=np.array([[q.slots[k] for k in p.SLOTS] for q in held]),
        score=score[:, :, 0],
        picks=np.stack(choices, 1),
        advice=np.array([f for q in held for f in q.guidance]),
        economic=np.array([s[0] for q in held for s in q.services], dtype=int),
    )


def audit(raw):
    n = raw["sizes"]
    y = raw["truth"]
    totals = raw["n"]
    if list(raw["fields"]) != list(SIDE) or list(raw["slots"]) != list(p.SLOTS):
        raise ValueError("wrong service schema")
    if (
        len(y) != n.sum()
        or raw["picks"].shape != (len(raw["policies"]), len(n), len(PRIMARY))
        or raw["score"].shape != (len(raw["policies"]), len(y))
        or raw["scripts"].shape != (len(n), len(p.SLOTS))
        or np.any(raw["picks"] < 0)
        or np.any(raw["picks"] >= n[None, :, None])
        or np.any(raw["scripts"] < 0)
        or np.any(raw["scripts"] >= n[:, None])
        or np.any(raw["original"] > n)
        or np.any(totals <= 0)
    ):
        raise ValueError("missing actions or people")
    for k in ("truth", "native", "advice", "score"):
        if not np.isfinite(raw[k]).all():
            raise ValueError("nonfinite archive")
    for z in (y, raw["native"]):
        births, deaths, incoming, outgoing = z[:, 6:10].T
        if not np.allclose(
            z[:, 0], 1 + births - deaths + incoming - outgoing, atol=3e-6, rtol=1e-6
        ):
            raise ValueError("unreconciled population")
    for j, block in enumerate(np.split(raw["score"], n.cumsum()[:-1], axis=1)):
        if not np.array_equal(block.argmax(1), raw["picks"][:, j, 0]):
            raise ValueError("changed first population choice")
    return n.cumsum() - n


def avg(arr, weights):
    return np.average(arr, axis=0, weights=weights)


def values(z, weights):
    return dict(zip(SIDE, avg(z, weights).round(7).tolist(), strict=True))


def masked(values, denom):
    if not len(denom) or denom.sum() == 0:
        return None
    return round(float(np.average(values, weights=denom)), 7)


def vectors(scores, names, *, pool=True):
    pooled = r.pool_seeds(scores) if pool else scores
    return {k: dict(zip(names, v.round(7).tolist(), strict=True)) for k, v in pooled.items()}


def compare(raw, y, values_by_name, weights):
    """Only proposals that really differ are included in each paired result."""
    out = {}
    for name, (a, b) in CONTRASTS.items():
        i, j = values_by_name[a], values_by_name[b]
        changed = i != j
        if not changed.any():
            continue
        x, z = i[changed], j[changed]
        w = weights[changed]
        diff = y[x] - y[z]
        actual = diff[:, 0]
        error = raw["score"][:, x].astype(float) - raw["score"][:, z]
        effect = np.abs(actual) > 0.01
        mae = avg(np.abs(error - actual).T, w)
        mae_active = (
            avg(np.abs(error[:, effect] - actual[effect]).T, w[effect]) if effect.any() else None
        )
        model = {}
        for j, key in enumerate(raw["policies"]):
            scores = [mae[j], avg(error[j], w)]
            if effect.any():
                direction = np.sign(error[j, effect]) == np.sign(actual[effect])
                scores.extend([mae_active[j], avg(direction, w[effect])])
            model[key] = np.array(scores)
        out[name] = dict(
            opens=int(changed.sum()),
            active=int(effect.sum()),
            positive=int((actual > 0.01).sum()),
            negative=int((actual < -0.01).sum()),
            difference=values(diff, w),
            zero_mae=masked(np.abs(actual), w),
            model=vectors(
                model, ["mae", "mean", *(["active_mae", "direction"] if effect.any() else [])]
            ),
        )
    return out


def selection(raw, actual, start, weights):
    y = actual[:, : len(PRIMARY)]
    sign = raw["sign"]
    native = raw["native"].astype(float)[:, : len(PRIMARY)]
    best = np.maximum.reduceat(y * sign, start, axis=0) * sign
    uniform = np.add.reduceat(y, start, axis=0) / raw["sizes"][:, None]
    actions = start[None, :, None] + raw["picks"]
    scores = {}
    for name, selected in zip(raw["policies"], actions, strict=True):
        pay = y[selected, np.arange(len(PRIMARY))]
        vals = avg((best - pay) * sign, weights)
        at_primary = y[selected[:, 0]]
        scores[name] = np.r_[
            vals,
            avg(at_primary, weights),
            avg((at_primary[:, 0] > native[:, 0] + 1e-6).astype(float), weights),
            avg(y[selected[:, 1]], weights),
            avg(y[selected[:, 2]], weights),
            avg(y[selected[:, 3]], weights),
        ]
    labels = [
        *("gap_" + k for k in PRIMARY),
        *("at_pop_" + k for k in PRIMARY),
        "beats_native_pop",
        *(tag + k for tag in ("at_food_", "at_late_pop_", "at_late_food_") for k in PRIMARY),
    ]
    # Is optimizing food intrinsically in conflict with preserving residents,
    # or is the apparent cost due to prediction error and tie breaking?
    ties = []
    for block in np.split(y, start[1:]):
        top = block[:, 1] >= block[:, 1].max() - 1e-6
        pop = block[top, 0]
        ties.append([pop.max(), pop.mean(), pop.min(), len(pop), block[:, 0].max() - pop.max()])
    ties = np.array(ties)

    def summary(v):
        return dict(zip(PRIMARY, avg(v, weights).round(7).tolist(), strict=True))

    return dict(
        native=summary(native),
        best=summary(best),
        uniform=summary(uniform),
        outside=summary((native * sign > best * sign + 1.0e-6).astype(float)),
        best_food=dict(
            high=masked(ties[:, 0], weights),
            uniform=masked(ties[:, 1], weights),
            low=masked(ties[:, 2], weights),
            multiple=int((ties[:, 3] > 1).sum()),
            different=int((ties[:, 4] > 0.01).sum()),
        ),
        mean=vectors(scores, labels),
        individual=vectors(scores, labels, pool=False),
    )


def population_ceiling(raw, union, start, y, weights):
    if any(
        not np.array_equal(raw[k], union[key])
        for k, key in (("owner", "owner"), ("panel", "panel"), ("time", "index"))
    ):
        raise ValueError("unmatched union")
    ix = [list(union["fields"]).index(k) for k in PRIMARY]
    old = union["truth"][:, ix].astype(float)
    if not np.array_equal(union["native"][:, ix], raw["native"][:, : len(PRIMARY)]):
        raise ValueError("native drift")
    sizes = union["sizes"]
    offsets = sizes.cumsum() - sizes
    for a, b, m in zip(start, offsets, raw["original"], strict=True):
        if not np.array_equal(y[a : a + m, : len(PRIMARY)], old[b : b + m]):
            raise ValueError("original proposals changed")
    sign = raw["sign"]
    prior = np.maximum.reduceat(old * sign, offsets, axis=0)
    extended = np.maximum.reduceat(y[:, : len(PRIMARY)] * sign, start, axis=0)
    joint = np.maximum(prior, extended)
    native = raw["native"][:, : len(PRIMARY)] * sign

    def table(z):
        return dict(zip(PRIMARY, avg(z, weights).round(7).tolist(), strict=True))

    direct = union["samples"][:, :, 0].astype(int) + offsets[None, :]
    earlier = {}
    for k, picks in zip(union["actors"], direct, strict=True):
        earlier["direct/" + k] = avg(old[picks], weights)
    for k, picks in zip(union["policies"], union["picks"], strict=True):
        for key in ("food", "first_people"):
            earlier["select_" + key + "/" + k] = avg(
                old[offsets + picks[:, list(union["fields"]).index(key)]], weights
            )
    return dict(
        prior=table(prior * sign),
        with_services=table(joint * sign),
        outside_prior=table((native > prior + 1e-6).astype(float)),
        outside_joint=table((native > joint + 1e-6).astype(float)),
        previous=vectors(earlier, PRIMARY),
    )


def report(raw, union):
    start = audit(raw)
    y = raw["truth"].astype(float)
    slots = {k: start + indices for k, indices in zip(p.SLOTS, raw["scripts"].T, strict=True)}
    n = raw["n"]
    measured = raw["economic"] > 0
    advice = []
    for idx, k in zip(start, raw["sizes"], strict=True):
        a = raw["advice"][idx : idx + k]
        if measured[idx : idx + k].any():
            eligible = measured[idx : idx + k]
            top = a == a[eligible].max()
            advice.append(y[idx : idx + k][eligible & top].mean(0))
        else:
            advice.append(np.full(y.shape[1], np.nan))
    advice = np.array(advice)
    valid = np.isfinite(advice[:, 0])
    result = dict(
        decisions=len(n),
        programs=len(y),
        initial=int(n.sum()),
        outlook_programs=int(measured.sum()),
        outlook_roots=int(valid.sum()),
    )
    for name, w in zip(WEIGHTS, (np.ones(len(n)), n), strict=True):
        fixed = {k: values(y[q], w) for k, q in slots.items()}
        fixed["native"] = values(raw["native"].astype(float), w)
        result[name] = dict(
            scripts=fixed,
            conditional_outlook=values(advice[valid], w[valid]) if valid.any() else {},
            contrasts=compare(raw, y, slots, w),
            select=selection(raw, y, start, w),
            ceiling=population_ceiling(raw, union, start, y, w),
        )
    return result


def evaluate(path, out):
    rows = p.panel(path, p.ld.FIT)
    fit, spec, _ = p.setup(rows)
    held = p.panel(path, p.ld.HELD)
    batches = [
        b for b, _ in p.batches(held, p.d.Registry(spec["names"]), spec["columns"], spec["acts"])
    ]
    pred = controls(fit, spec, batches)
    scores, history = neural(path, spec, batches)
    raw = pack(held, {**pred, **scores})
    files = [path / f"services-{s}-{m}.gz" for s, m in p.ld.FIT + p.ld.HELD]
    summary = report(raw, r.arrays(out / "proposals.npz"))
    summary.update(
        fit=dict(decisions=len(rows), programs=sum(len(q.y) for q in rows)),
        sha256={q.name: lr.checksum(q) for q in files},
        training=history,
    )
    json.dumps(summary, allow_nan=False)
    with (out / "services.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "services.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evaluate(args.path, args.out)
