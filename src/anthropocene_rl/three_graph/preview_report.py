"""Match opening information, individual edits, choice logits and delivered work."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import economic_contrasts as pair
from . import gate_report as groups
from . import landscape_controls as simple
from . import opportunity_report as r
from . import preview_probe as p
from .landscape_report import checksum

d = p.d
q = d.q
TRANSFER = (
    "panel",
    "time",
    "owner",
    "stream",
    "old",
    "slots",
    "population",
    "rate",
    "sizes",
    "truth",
    "native",
    "actual",
    "work",
    "coverage",
    "trading",
    "staff",
    "bounds",
    "source",
    "raw",
    "fields",
    "menu",
)
FOCUS = d.TARGET
CONTEXT = d.GOALS


def covariates(raw, mode):
    if mode not in d.REGIMES:
        raise ValueError("missing public treatment")
    x = [raw["x"]]
    if mode in ("ledger", "preview"):
        x.append(raw["ledger"])
    if mode in ("outlook", "preview"):
        x.append(raw["preview"])
    # The pre-existing simple controls read proposal features in x.
    # They can also match neighboring states using the current ledger.
    state = raw["state"]
    starts = raw["sizes"].cumsum() - raw["sizes"]
    ledger = raw["ledger"]
    if mode in ("ledger", "preview"):
        width = (
            3
            + len(d.DEMOGRAPHY)
            + 3 * len(d.LEDGER_ITEMS)
            + 2 * len(d.ROLES)
            + 6 * len(d.GOODS)
            + 12
        )
        opening = ledger[starts, :width]
        if not np.array_equal(np.repeat(opening, raw["sizes"], axis=0), ledger[:, :width]):
            raise ValueError("an opening feature depends on the action")
        state = np.column_stack((state[:, :-2], opening, state[:, -2:]))
    plan = np.column_stack(x)
    return SimpleNamespace(
        state=torch.tensor(state[:, :-2], dtype=torch.float32),
        common=torch.tensor(state[:, -2:], dtype=torch.float32),
        x=torch.tensor(plan, dtype=torch.float32),
        owner=torch.tensor(np.repeat(np.arange(len(starts)), raw["sizes"])),
    )


def ad_hoc(data):
    # No public prediction of population or a trade partner's acceptance.
    # These two questions use a uniform tie. Food uses the midpoint, capital
    # uses breadth of forecast positive production in the six named goods.
    out = np.zeros((len(data["bounds"]), len(CONTEXT)))
    out[:, 1] = data["bounds"][:, 0].mean(-1)
    out[:, 2] = (data["bounds"][:, -len(q.PROJECTS) :, 1] > 0).sum(1)
    return out


@torch.inference_mode()
def controls(fit, held, spec, regime, focus=FOCUS):
    y = torch.tensor(fit["truth"][:, focus], dtype=torch.float32)
    train = covariates(fit, regime)
    evaluation = covariates(held, regime)
    estimator = simple.Controls([(train, y)], spec)
    return {f"{k}_{regime}": v.numpy() for k, v in estimator.predict([evaluation]).items()}


@torch.inference_mode()
def networks(path, data, focus=FOCUS):
    scores, curves = {}, {}
    for key, (arm, mode, seed) in p.METHODS.items():
        model, raw = p.restore(path, key, data["source"])
        x, *_ = p.representations(data, p.key(arm, seed), mode)
        a, m, s = model.predict(x)
        name = f"{arm}_{mode}"
        scores[f"{name}_policy_{seed}"] = s.numpy()
        if mode != "muted":
            curves[key] = raw["history"]
        if mode not in ("choice", "muted"):
            scores[f"{name}_absolute_{seed}"] = a[:, focus].numpy()
            scores[f"{name}_cost_{seed}"] = m[:, focus].numpy()
    return scores, curves


def pack(held, forecasts):
    scores = {
        "uniform": np.zeros((len(held["truth"]), len(CONTEXT))),
        "bands": ad_hoc(held),
        **forecasts,
    }
    values = np.stack(list(scores.values())).astype(np.float32)
    return dict(
        **{k: held[k] for k in TRANSFER},
        names=np.array(list(scores)),
        score=values,
        physical=np.array(["_policy_" not in k and k != "bands" for k in scores]),
    )


def check(raw):
    n = len(raw["sizes"])
    count = raw["sizes"].sum()
    if (
        tuple(raw["menu"]) != d.SLOTS
        or tuple(raw["fields"]) != d.FIELDS
        or raw["slots"].shape != (n, len(d.SLOTS))
        or raw["truth"].shape != (count, len(d.FIELDS))
        or raw["native"].shape != (n, len(d.FIELDS))
        or not (raw["sizes"] >= raw["old"]).all()
        or (raw["old"] < 1).any()
        or (raw["slots"] < 0).any()
        or (raw["slots"] >= raw["sizes"][:, None]).any()
        or raw["score"].shape != (len(raw["names"]), count, len(CONTEXT))
        or len(np.unique(raw["names"])) != len(raw["names"])
        or raw["bounds"].shape != (count, len(d.PREVIEW), 2)
        or raw["actual"].shape != (count, len(d.PREVIEW))
        or raw["coverage"].shape != (count, 4)
        or raw["work"].shape != (count, len(d.PROJECT))
        or raw["staff"].shape != (count, len(d.ROLES))
        or raw["trading"].shape != (count, 6)
        or raw["physical"].shape != raw["names"].shape
        or (raw["trading"][:, 0] > raw["trading"][:, 1]).any()
        or (raw["bounds"][:, :, 0] > raw["bounds"][:, :, 1]).any()
        or (raw["coverage"] < 0).any()
        or (raw["coverage"][:, 1::2] > raw["coverage"][:, ::2]).any()
        or not (raw["rate"] > 0).all()
        or not (raw["population"] > 0).all()
        or not np.array_equal(raw["trading"][:, 2:4].sum(1), raw["truth"][:, FOCUS[-1]])
        or not all(
            np.isfinite(raw[x]).all()
            for x in ("native", "score", "bounds", "truth", "actual", "trading", "work")
        )
    ):
        raise ValueError("invalid preview comparison")
    d.verify_ids(raw, True)


def ids(raw, key):
    return raw["sizes"].cumsum() - raw["sizes"] + raw["slots"][:, d.SLOTS.index(key)]


def regimes(raw):
    split = groups.regions(raw["panel"])
    if "maps" in split:
        split["late"] = split["maps"] & (raw["time"] >= 42)
    return {k: z for k, z in split.items() if z.any()}


def headline(raw):
    y = raw["truth"][:, FOCUS]
    score = raw["score"]
    starts = raw["sizes"].cumsum() - raw["sizes"]
    keep = np.arange(len(y)) - np.repeat(starts, raw["sizes"]) < np.repeat(raw["old"], raw["sizes"])
    all_terms = pair.measures(y, score, raw["sizes"])
    prior = pair.measures(y[keep], score[:, keep], raw["old"])
    result = {}
    for name, take in regimes(raw).items():
        row = pair.summarize(all_terms, take, raw["physical"])
        choice = all_terms["achieved"][take]
        weights = raw["population"][take]
        native = raw["native"][take][:, FOCUS]
        holds = y[ids(raw, q.REFERENCE)][take]
        row.update(
            native=native.mean(0).tolist(),
            continuation=holds.mean(0).tolist(),
            weighted=np.average(choice, axis=0, weights=weights).round(8).tolist(),
            native_weighted=np.average(native, axis=0, weights=weights).tolist(),
            continuation_weighted=np.average(holds, axis=0, weights=weights).tolist(),
            ceiling_weighted=np.average(all_terms["best"][take], axis=0, weights=weights).tolist(),
            old_best=prior["best"][take].mean(0).tolist(),
            old_choice=prior["achieved"][take].mean(0).round(8).tolist(),
        )
        result[name] = row
    return result


def calibration(raw, root):
    who = np.repeat(np.arange(len(root)), raw["sizes"])
    den = raw["population"][who]
    exposure = den * raw["rate"][who]
    scale = np.repeat(den[:, None], len(d.PREVIEW), axis=1).astype(float)
    scale[:, :4] = exposure[:, None]
    actual = raw["actual"] / scale
    gross = raw["truth"][:, d.FIELDS.index("first_gross")]
    low, high = np.moveaxis(raw["bounds"] / scale[:, :, None], -1, 0)
    center = (low + high) * 0.5
    all_camps, count, total, n = np.moveaxis(raw["coverage"], -1, 0)
    valid = root[who]
    full = valid & (count == all_camps) & (n == total) & (count > 0)
    partial = valid & ~full & (count > 0)

    def summarize(active):
        z = actual[active]
        mid = center[active]
        return dict(
            n=int(active.sum()),
            observed=z.mean(0).tolist(),
            estimate=mid.mean(0).tolist(),
            mae=np.abs(z - mid).mean(0).tolist(),
            outside=((z < low[active]) | (z > high[active])).mean(0).tolist(),
            false_zero=((high[active] == 0) & (z > 0)).sum(0).tolist(),
            spurious=((mid > 0) & (z == 0)).sum(0).tolist(),
            gross_mae=float(np.abs(gross[active] - mid[:, 0]).mean()),
        )

    result = dict(
        programs=int(valid.sum()),
        absent=int((valid & (count == 0)).sum()),
        partial=int(partial.sum()),
        full=int(full.sum()),
    )
    if (full | partial).any():
        result["matched"] = summarize(full | partial)
    if full.any():
        result["complete"] = summarize(full)
    return result


def named_contrast(raw, before, after):
    """Hold the opening fixed. Distinguish blocked edits, ties and reversed decisions."""
    i, j = ids(raw, before), ids(raw, after)
    take = i != j
    actual = raw["truth"][j][:, FOCUS] - raw["truth"][i][:, FOCUS]
    scores = raw["score"][:, j].astype(float) - raw["score"][:, i]
    difference = np.abs(actual)
    size = difference.sum(0)
    wrong = ((difference - actual * np.sign(scores)) * 0.5).sum(1)
    mae = np.abs(actual - scores).sum(1)
    errors = pair.divide_or_missing(mae, size)
    y = raw["bounds"][j].mean(-1) - raw["bounds"][i].mean(-1)
    if not np.all(actual[~take] == 0) or not np.all(scores[:, ~take] == 0):
        raise ValueError("a duplicate proposal changed")
    return dict(
        edits=int(take.sum()),
        changed=(actual != 0).sum(0).tolist(),
        increases=(actual > 0).sum(0).tolist(),
        decreases=(actual < 0).sum(0).tolist(),
        forecast_changed=(y != 0).sum(0).tolist(),
        total=actual.sum(0).round(8).tolist(),
        magnitude=size.round(8).tolist(),
        indifferent=((scores == 0) & (actual != 0)).sum(1).tolist(),
        sign=pair.divide_or_missing(wrong, size),
        error=[e if ok else [None] * len(e) for e, ok in zip(errors, raw["physical"], strict=True)],
    )


def capital(raw, root):
    def program(prefix, project):
        return project if prefix == q.REFERENCE else prefix + "/" + project

    out = {}
    for project in q.PROJECTS:
        k = d.PROJECT.index(project)
        changes = {}
        results = {}
        for prefix in (q.REFERENCE, *q.PREFIX):
            i = ids(raw, prefix)[root]
            j = ids(raw, program(prefix, project))[root]
            a, b = raw["actual"][i, 4 + k], raw["actual"][j, 4 + k]
            effort = raw["work"][j, k]
            band = raw["bounds"][j, 4 + k, 1]
            active = i != j
            changes[prefix] = b - a
            results[prefix] = dict(
                offered=int(active.sum()),
                worked=int((active & (effort > 0)).sum()),
                produced=int((active & (b > 0)).sum()),
                gained=int((b > a).sum()),
                lost=int((b < a).sum()),
                units=float((b - a).sum()),
                projected=int((active & (band > 0)).sum()),
                surprise=int((active & (b > 0) & (band == 0)).sum()),
                zero_realized=int((active & (b == 0) & (band > 0)).sum()),
                increased_builders=int(
                    (
                        active
                        & (
                            raw["staff"][j, d.ROLES.index("Builder")]
                            > raw["staff"][ids(raw, q.REFERENCE)[root], d.ROLES.index("Builder")]
                        )
                    ).sum()
                ),
            )
        # Difference in the return of the same request with additional labor
        # and then with additional input requests. A prefix may itself be a no-op.
        for lo, hi in zip((q.REFERENCE, q.PREFIX[0]), q.PREFIX, strict=True):
            extra = changes[hi] - changes[lo]
            results[hi]["difference_in_differences"] = dict(
                improves=int((extra > 0).sum()),
                hurts=int((extra < 0).sum()),
                units=float(extra.sum()),
            )
        out[project] = results
    return out


def market(raw, root):
    out = {}
    for k in (q.REFERENCE, *q.MARKETS):
        j = ids(raw, k)[root]
        z = raw["trading"][j]
        out[k] = dict(
            eligible=int(z[:, 0].sum()),
            residents=int(z[:, 1].sum()),
            any_eligible=int((z[:, 0] > 0).sum()),
            first=int(z[:, 2].sum()),
            second=int(z[:, 3].sum()),
            participants=int((z[:, 3] > 0).sum()),
            food=float(z[:, 4].sum()),
            wood=float(z[:, 5].sum()),
        )
    lo, hi = (ids(raw, k)[root] for k in ("low", "high"))
    for field in ("bounds", "work", "staff", "actual"):
        if not np.array_equal(raw[field][lo], raw[field][hi]):
            raise ValueError("price changed physical work or projection at publication")
    if not np.array_equal(raw["trading"][lo, 2], raw["trading"][hi, 2]):
        raise ValueError("anticipatory trade")
    n = raw["trading"][hi] - raw["trading"][lo]
    out["changed"] = (n != 0).sum(0).tolist()
    return out


def interventions(raw):
    edits = [(q.REFERENCE, k) for k in (*q.SCRIPTS[1:], *q.ROLES, *q.PROJECTS, *q.MARKETS)]
    edits += [(k, k + "/" + project) for k in q.PREFIX for project in q.PROJECTS]
    edits += [("Builder", "supplies"), ("low", "high")]
    return {a + "->" + b: named_contrast(raw, a, b) for a, b in edits}


def report(raw):
    check(raw)
    focus = {
        k: v
        for k, v in regimes(raw).items()
        if k in ("all", "maps", "towns", "Archipelagos", "late")
    }
    return dict(
        goals=list(CONTEXT),
        projections=list(d.PREVIEW),
        methods=raw["names"].tolist(),
        counts=dict(submissions=int(raw["sizes"].sum()), original=int(raw["old"].sum())),
        panels=headline(raw),
        edits=interventions(raw),
        calibration={k: calibration(raw, v) for k, v in focus.items()},
        investment={k: capital(raw, v) for k, v in focus.items()},
        exchange={k: market(raw, v) for k, v in focus.items()},
    )


def run(path, out):
    fit, held = p.load(path), p.load(path, True)
    actors, spec = d.controllers(path)
    del actors
    forecasts = {}
    for variant in d.REGIMES:
        forecasts.update(controls(fit, held, spec, variant))
        print("controls", variant, flush=True)
    learned, history = networks(path, held)
    table = pack(held, {**forecasts, **learned})
    doc = report(table)
    files = [path / "fit.npz", path / "held.npz", *sorted(path.glob("*.pt"))]
    with (out / "preview.npz").open("xb") as f:
        np.savez_compressed(f, **table)
    r.write(
        out / "preview.json",
        dict(**doc, history=history, sha256={f.name: checksum(f) for f in files}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
