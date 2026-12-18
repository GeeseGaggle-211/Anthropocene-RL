"""Reassign strategy forecasts among owners of the same world with the same nominal dose."""

from __future__ import annotations

import argparse
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import transition_score as scoring

predict, f, t, d = scoring.predict, scoring.f, scoring.t, scoring.d
c, p, w = d.c, d.c.p, d.w
STRENGTHS = "program-strengths.npz"
PROGRAMS = ("hold", *p.STYLES)


def slots(panel):
    return [panel.names.index(name) for name in PROGRAMS]


def materials(path, panel):
    b = panel.data
    latest = None
    ix = np.flatnonzero(~panel.town)
    offset = []
    for i in ix:
        key = b["key"][i]
        if key != latest:
            base = c.read(path / "matched" / key / "base.json.gz")
            latest = key
        record = base["public"][str(b["owner"][i])]
        view = c.Observation.decode(record["observation"])
        draws = p.menu(view, PROGRAMS)
        sig = np.array([bytes.fromhex(w.pc.signature(draws[s])) for s in PROGRAMS], dtype="S32")
        np.testing.assert_equal(sig, b["hashes"][i, slots(panel)])
        offset.append(p.schedule(view, "strength")[0] % len(p.LEVELS))
    return dict(
        key=b["key"][ix],
        owner=b["owner"][ix],
        hashes=b["hashes"][ix][:, slots(panel)],
        offset=np.array(offset),
        panel=panel.sha,
    )


def strengths(path, out):
    d.calendar.check_code()
    data = {}
    for name, held in (("fit", False), ("inspection", True)):
        x = materials(path, f.Panel(out, False, held))
        data.update({name + "_" + k: v for k, v in x.items()})
        print(name, len(x["owner"]), flush=True)
    np.savez_compressed(out / STRENGTHS, **data, programs=PROGRAMS, levels=p.LEVELS)


def offsets(out, panel):
    name = "inspection" if panel.inspection else "fit"
    b = panel.data
    ix = np.flatnonzero(~panel.town)
    with np.load(out / STRENGTHS, allow_pickle=False) as archive:
        np.testing.assert_equal(archive["levels"], p.LEVELS)
        np.testing.assert_equal(archive["programs"], PROGRAMS)
        x = {
            k.removeprefix(name + "_"): archive[k]
            for k in archive.files
            if k.startswith(name + "_")
        }
    if x["panel"] != c.read(out / ("decision-" + name + ".json.gz"))["sha256"]:
        raise ValueError("different short histories")
    lookup = {(k, i): j for j, (k, i) in enumerate(zip(x["key"], x["owner"], strict=True))}
    if len(lookup) != len(x["key"]):
        raise ValueError("duplicate strength")
    j = [lookup[(b["key"][i], b["owner"][i])] for i in ix]
    np.testing.assert_equal(x["hashes"][j], b["hashes"][ix][:, slots(panel)])
    offset = x["offset"][j]
    if not np.all((offset >= 0) & (offset < len(p.LEVELS))):
        raise ValueError("unknown dose")
    return ix, offset


def groups(keys, levels):
    group = defaultdict(list)
    for i, key in enumerate(zip(keys, levels, strict=True)):
        group[key].append(i)
    return [np.asarray(indices) for indices in group.values() if len(indices) >= 2]


def fixed_tables(y, train_keys, offset, keys, held_offset):
    def cohort(ids):
        return np.array([int(k.split("-")[2]) for k in ids])

    train, held = cohort(train_keys), cohort(keys)
    counts = 0
    results = {"label-mean": np.zeros((len(keys), *y.shape[1:]))}
    results["label-median"] = np.zeros_like(results["label-mean"])
    for age in np.unique(held):
        for value in np.unique(held_offset[held == age]):
            keep = (held == age) & (held_offset == value)
            overall = train == age
            local = overall & (offset == value)
            counts += np.count_nonzero(~np.isfinite(y[local]).any(0)) * int(keep.sum())
            for name, fn in zip(results, (np.nanmean, np.nanmedian), strict=True):
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message="(All-NaN slice encountered|Mean of empty slice)"
                    )
                    exact = fn(y[local], axis=0)
                    prior = fn(y[overall], axis=0)
                results[name][keep] = np.where(
                    np.isfinite(exact), exact, np.nan_to_num(prior, nan=0.0)
                )
    return results, int(counts)


def errors(truth, z, cohorts):
    if z.shape != truth.shape or not np.isfinite(z).all():
        raise ValueError("invalid forecast")
    alternative = []
    for ix in cohorts:
        y = truth[ix]
        # Derangements by every nonzero cyclic shift visit each other donor once.
        n = len(ix)
        donors = ix[(np.arange(n)[:, None] + np.arange(1, n)) % n]
        alternative.append(np.abs(y[:, None] - z[donors]).mean(axis=1))
    take = np.concatenate(cohorts)
    y = truth[take]
    return y, np.abs(y - z[take]), np.concatenate(alternative)


def metrics(real, error, swapped):
    def means(x):
        n = np.isfinite(x).sum((0, 1))
        total = np.nansum(x, axis=(0, 1), dtype=np.float64)
        return n, total

    n, magnitude = means(np.abs(real))
    _, bias = means(real)
    _, mae = means(error)
    _, other = means(swapped)

    def row(i):
        count = int(n[i].sum())
        if not count:
            return dict(n=0)
        a = float(mae[i].sum() / count)
        b = float(other[i].sum() / count)
        return dict(
            n=count,
            signed=float(bias[i].sum() / count),
            size=float(magnitude[i].sum() / count),
            error=a,
            swapped=b,
            gap=b - a,
        )

    return dict(
        all=row(slice(None)),
        targets={name: row(i) for i, name in enumerate(t.TARGETS)},
        programs={
            name: program(real[:, j], error[:, j], swapped[:, j]) for j, name in enumerate(p.STYLES)
        },
    )


def program(y, loss, comparison):
    n = int(np.isfinite(y).sum())
    if not n:
        return dict(n=0)
    a, b = (float(np.nanmean(v)) for v in (loss, comparison))
    return dict(n=n, size=float(np.nanmean(np.abs(y))), error=a, swapped=b, gap=b - a)


def responses(values):
    """Describe support in native units separately from scored standardized differences."""

    def describe(v):
        observations = np.isfinite(v)
        return dict(
            n=int(observations.sum()),
            changed=int((observations & (np.abs(v) > 1e-8)).sum()),
            signed=scoring.mean(v[observations]),
            size=scoring.mean(np.abs(v[observations])),
        )

    return [
        {
            field: dict(
                all=describe(values[:, :, h, k]),
                programs={name: describe(values[:, j, h, k]) for j, name in enumerate(p.STYLES)},
            )
            for k, field in enumerate(t.TARGETS)
        }
        for h in range(values.shape[2])
    ]


def check(path, out, physical):
    tag = f.study(physical)
    spec = c.read(out / (tag + "-scores.json.gz"))
    train = f.Panel(out, physical, False)
    held = f.Panel(out, physical, True)
    if spec["inputs"] != [train.sha, held.sha]:
        raise ValueError("different panels")
    scale = t.standardizer(train.deltas())
    np.testing.assert_equal(scale, spec["scale"])
    i, off = offsets(out, train)
    j, values = offsets(out, held)
    keys = held.data["key"][j]
    cohorts = groups(keys, values)
    source = scoring.diff(train.deltas()[i][:, slots(train)] / scale)
    truth = scoring.diff(held.deltas()[j][:, slots(held)] / scale)
    tables, missing = fixed_tables(source, train.data["key"][i], off, keys, values)
    result = {}

    def record(name, z):
        arrays = errors(truth, z.astype(np.float64), cohorts)
        result[name] = [metrics(*(x[:, :, h] for x in arrays)) for h in range(len(held.horizons))]

    for name, z in tables.items():
        record(name, z)
    for run, z, norm in predict.results(path, held):
        if run.variant != "full":
            continue
        np.testing.assert_equal(norm, scale)
        record(run.name, scoring.diff(z[j][:, slots(held)].astype(np.float64)))
    for name in (*tables, "common-persistence-full-0"):
        if any(abs(r["all"]["gap"]) > 1e-12 for r in result[name]):
            raise ValueError("a constant prediction gained from matching")
    c.dump(
        out / (tag + "-matching.json.gz"),
        dict(
            inputs=spec["inputs"],
            strengths=d.digest(out / STRENGTHS),
            horizons=held.horizons,
            eligible=len(j),
            groups=[x.tolist() for x in cohorts],
            indices=j.tolist(),
            fallback=missing,
            responses=responses(
                scoring.diff(held.data["y"][j[np.concatenate(cohorts)]][:, slots(held)])
            ),
            results=result,
        ),
    )
    print(
        tag,
        len(result),
        "predictors",
        sum(len(x) for x in cohorts),
        "matched of",
        len(j),
        "map owners",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--calendar", action="store_true")
    selection.add_argument("--strengths", action="store_true")
    args = parser.parse_args()
    if args.strengths:
        strengths(args.path, args.out)
    else:
        check(args.path, args.out, args.calendar)
