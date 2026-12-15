"""Compare public job forecasts with native delivery, including forecast corrections."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import job_projection as m
from . import order_forecast_report as ref

d, p, q, book, r = m.d, m.p, m.q, ref.book, ref.r
FILES = ("order-book.npz", "order-forecast.npz")
DEST = "job-outlook"


def rule(delta):
    return np.where(abs(delta) > d.EPS, delta, 0)


def roles(raw):
    return np.stack((raw["focus"][raw["cases"]], raw["rival"]), axis=-1)


def literal(raw, public):
    estimates = m.estimate(public)
    midpoint, known = estimates["midpoint"], estimates["gap"]
    gear = np.isin(roles(raw), ["FarmTools", "FishingTools", "HerdingTools"])
    safe = np.where(gear[:, None, :], midpoint, known)
    methods = {
        f"outlook_{k}": rule(x[:, 1] - x[:, 0])
        for k, x in (("midpoint", midpoint), ("gap", known), ("conservative", safe))
    }
    methods["outlook_sign"] = np.sign(methods["outlook_gap"])
    return methods


def groups(raw, public):
    jobs = roles(raw)
    water = np.isin(jobs, ["HerdingTools", "FishingTools"]).any(-1)
    gear = water | (jobs == "FarmTools").any(-1)
    overlap = (public[..., 1] > public[..., 0]).any(axis=(1, 2))
    incompatible = m.estimate(public)["detail"][..., -2].astype(bool).any(axis=(1, 2))
    return dict(
        all=np.ones(len(jobs), bool),
        equipment=water,
        coverage=gear,
        other=~gear,
        shared_firing=overlap,
        ambiguous_gap=incompatible,
        capital=np.isin(jobs, book.p.c.supply.CAPITAL).any(-1),
        shared_worker=raw["crew"],
        separate_worker=~raw["crew"],
        shared_input=raw["shared"],
        separate_input=~raw["shared"],
    )


def changes(source, x, estimates, public):
    result = {}
    active = abs(x).max(-1) > book.LARGE
    for name, take in groups(source, public).items():
        if not take.any():
            result[name] = dict(n=0)
            continue
        summary = {}
        for key, y in estimates.items():
            detected = abs(y).max(-1) > book.LARGE
            mask = take & active
            summary[key] = dict(
                hit=int((mask & detected).sum()),
                false=int((take & ~active & detected).sum()),
                wrong_direction=int((mask & detected & ((x * y) < 0).any(-1)).sum()),
                mae=abs(y[take] - x[take]).mean(0).round(7).tolist(),
            )
        result[name] = dict(
            n=int(take.sum()),
            active=int((take & active).sum()),
            roots=len(set(source["cases"][take])),
            methods=summary,
        )
    return result


def comparisons(raw, names, x, z):
    pooled, _ = book.pair_integral(x, z)
    source = {"gap": "outlook_gap"}
    pairs = [
        ("base", "direction"),
        ("capacity", "direction"),
        ("direction", "magnitude"),
        ("magnitude", "bands"),
        ("bands", "residual"),
        ("gap", "residual"),
        *((k + "_less", k) for k in m.MASK),
    ]
    result = {}
    for first, last in pairs:
        details = {}
        for seed in d.SEEDS:
            for arm in d.ARMS:
                for head in p.HEADS:
                    keys = [
                        source.get(mode, f"job_{arm}_{mode}_{head}_{seed}")
                        for mode in (first, last)
                    ]
                    i, j = map(names.index, keys)
                    delta = pooled[j] - pooled[i]
                    a = np.bincount(raw["cases"], weights=delta) / np.bincount(raw["cases"])
                    details[f"{arm}_{head}_{seed}"] = dict(
                        change=float(delta.mean()),
                        helped=int((a < -1e-6).sum()),
                        hurt=int((a > 1e-6).sum()),
                        switch=int((np.sign(z[j].sum(1)) != np.sign(z[i].sum(1))).sum()),
                        by_owner=a.round(8).tolist(),
                    )
        result[first + "_to_" + last] = details
    return result


def report(data, raw, previous):
    ref.inspect(previous, raw)
    public = data["public"]
    np.testing.assert_array_equal(data["cases"], raw["cases"])
    np.testing.assert_array_equal(data["columns"], q.TERMS)
    np.testing.assert_array_equal(raw["units"], public[:, 0, :, 0])
    bands = m.estimate(public)
    # No job outside the three service accounts should have a
    # genuinely incompatible gap, even when both firings are present.
    ambiguous = bands["detail"][..., -2].astype(bool)
    terms = literal(raw, public)
    n = len(raw["cases"])
    if (
        data["delta"].shape != (len(data["names"]), n, len(d.COLUMNS))
        or not np.isfinite(data["delta"]).all()
        or not all(name.startswith("job_") for name in data["names"])
    ):
        raise ValueError("invalid public readouts")
    joint = dict(
        raw,
        policies=np.concatenate(
            [
                raw["policies"],
                previous["policies"],
                ["literal_capacity", "literal_direction", "literal_quarters"],
                list(terms),
                data["names"],
            ]
        ),
        delta=np.concatenate(
            [
                raw["delta"],
                previous["delta"][:, :, :2],
                ref.comparators(previous["literal"]),
                np.stack(list(terms.values())),
                data["delta"][:, :, :2],
            ]
        ),
    )
    names, x, z = book.predictions(joint)
    target = previous["truth"].astype(float)
    measured = target[:, 1] - target[:, 0]
    extra = abs(data["delta"] - measured).mean(1)
    estimators = dict(zip(names, z, strict=True))
    keep = {k: v for k, v in estimators.items() if k.startswith(("outlook_", "literal_", "job_"))}
    return dict(
        **book.report(joint),
        changes=changes(raw, x, keep, public),
        effect_mae=book.table(list(data["names"]), dict(zip(d.COLUMNS, extra.T, strict=True))),
        comparisons=comparisons(raw, names, x, z),
        inconsistent=int(ambiguous.sum()),
        shared=int((public[..., 1] > public[..., 0]).sum()),
        levels_mae={
            k: abs(bands[k] - target[..., :2]).mean(axis=(0, 1)).round(7).tolist()
            for k in ("midpoint", "gap")
        },
    )


def publish(path, out):
    fit, held = (q.inputs(path, k) for k in ("fit", "held"))
    if set(fit["keys"]) & set(held["keys"]):
        raise ValueError("shared archive")
    scores, curves = m.predict(path, held)
    for name, y in m.controls(fit, held):
        scores[name] = y
        print(name, flush=True)
    table = np.stack(list(scores.values())).astype(float)
    data = dict(
        names=np.array(list(scores)),
        delta=table[:, :, 1] - table[:, :, 0],
        cases=held["owner"],
        public=held["public"],
        columns=np.array(q.TERMS),
    )
    doc = report(data, *(r.arrays(out / file) for file in FILES))
    reference = {file: book.checksum(out / file) for file in FILES}
    with (out / f"{DEST}.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    r.write(
        out / f"{DEST}.json",
        dict(
            **doc,
            reference=reference,
            history=curves,
            fit=m.digest(path, "fit"),
            held=m.digest(path, "held"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=d.OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    publish(args.path, args.out)
