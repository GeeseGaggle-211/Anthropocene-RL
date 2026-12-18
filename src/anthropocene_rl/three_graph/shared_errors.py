"""How much of the economic loss occurs on the same decisions in every neural fit?"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from . import conditional_report as conditional

c, m, x = conditional.c, conditional.prior, conditional.m
data = x.data
KEY = "shared-errors"
ARMS = ("graph", "flat", "combined")
SEEDS = (73, 79)
FITS = [(arm, s) for arm in ARMS for s in SEEDS]
SIMPLE = ("mean", "nearest", "ridge", "interaction", "trees")
TOL = 1e-7
CHANGES = (
    ("plain", "preview"),
    ("plain", "linked"),
    ("preview", "linked"),
    ("muted", "linked"),
    ("same/prior", "same/projected"),
    ("same/projected", "extra/projected"),
    ("same/prior", "extra/prior"),
    ("extra/prior", "extra/projected"),
    ("same/prior", "extra/projected"),
    ("pooled", "subject"),
)


def outcomes(truth, native, mask):
    """Clip the native shortfall for each order before averaging ties."""
    if (
        truth.ndim != 2
        or mask.ndim != 3
        or mask.shape[1:] != truth.shape
        or native.shape != truth.shape[1:]
        or not np.isfinite(truth).all()
        or not np.isfinite(native).all()
        or not np.isin(mask, (0, 1)).all()
    ):
        raise ValueError("misaligned labels or ties")
    best = truth.max(0)
    achieved, weight = m.selected(mask, truth)
    return dict(
        span=np.ptp(truth, 0),
        top=best - achieved,
        hit=(mask.astype(bool) & (best - truth <= TOL)).any(1),
        unavailable=np.maximum(native - best, 0),
        deficit=(weight * np.maximum(native - truth, 0)).sum(1),
    )


def overlap(loss):
    """Use the best fit per decision, then aggregate. The reverse tests a different claim."""
    if loss.ndim != 3 or loss.shape[1] != 11 or not np.isfinite(loss).all() or loss.min() < -TOL:
        raise ValueError("invalid actor or control gap")
    loss = np.maximum(loss, 0)
    actors = loss[:, :6].reshape(len(loss), 3, 2, -1)
    cross = [np.abs(actors[:, a] - actors[:, b]) for a, b in combinations(range(3), 2)]
    common = actors.min((1, 2))
    return dict(
        mean=actors.mean((1, 2)),
        common=common,
        tree=loss[:, -1],
        with_tree=np.minimum(common, loss[:, -1]),
        with_controls=loss.min(1),
        architecture=np.stack(cross, axis=1).mean((1, 2)),
        initialization=np.abs(actors[:, :, 0] - actors[:, :, 1]).mean(1),
    )


def panel(rows, ids, policies, weights, *, complete):
    """All records inside a panel use exactly the same physical units."""

    def average(y):
        return np.tensordot(weights, y, axes=1).round(9).tolist()

    def summaries(y):
        stats = overlap(y)
        return {k: average(value) for k, value in stats.items()}

    top = rows["top"][:, ids]
    expected = np.concatenate([rows["sample"][:, policies], top[:, 6:]], axis=1)
    support = rows["hit"][:, ids[:6]]
    active = rows["span"] > TOL
    result = dict(
        decisions=len(weights),
        changing=active.sum(0).tolist(),
        all_miss=(top[:, :6].min(1) > TOL).sum(0).tolist(),
        no_best=(~support.any(1)).sum(0).tolist(),
        top=summaries(top),
        sample=summaries(expected),
    )
    if complete:
        floor = rows["unavailable"]
        deficit = rows["deficit"][:, ids]
        if np.any(deficit + TOL < floor[:, None]) or np.any(deficit > top + floor[:, None] + TOL):
            raise ValueError("inconsistent physical shortfall")
        result["native"] = dict(unavailable=average(floor), **summaries(deficit))
    return result


def sections(raw, cases):
    role = np.asarray([row.task for row in cases])
    idx = np.asarray([row.opening for row in cases])
    maps = np.isin(raw["panel"][idx], data.m.ld.SHAPES)
    for task in sorted(set(role)):
        complete = task in ("original", "wide")
        cuts = dict(all=role == task)
        if complete:
            cuts.update(maps=maps, towns=~maps)
        for tag, mask in cuts.items():
            where = np.flatnonzero((role == task) & mask)
            yield f"{task}/{tag}", where, m.weights(idx[where]), complete


def transitions(group, weights, before, after):
    """A formerly shared miss can disappear while an equally large new one appears."""
    old, new = (group["hit"][:, idx[:6]].any(1) for idx in (before, after))
    prior, current = (group["top"][:, idx[:6]].min(1) for idx in (before, after))

    def amount(x):
        return np.tensordot(weights, np.maximum(0, x), axes=1).round(9).tolist()

    return dict(
        both=(~old & ~new).sum(0).tolist(),
        recovered=(~old & new).sum(0).tolist(),
        introduced=(old & ~new).sum(0).tolist(),
        reduced=amount(prior - current),
        increased=amount(current - prior),
        remainder=amount(np.minimum(prior, current)),
    )


def analyze(raw, cases, answers, names, variants):
    names = list(names)
    policies = [k for k in names if "_policy_" in k]
    rows = {k: np.stack([z[k] for z in answers]) for k in answers[0]}
    if (
        rows["sample"].shape[1] != len(policies)
        or len(answers) != len(cases)
        or len(set(names)) != len(names)
    ):
        raise ValueError("unmatched scores")
    ids = {}
    for tag, (neural, controls) in variants.items():
        ids[tag] = (
            [names.index(k) for k in (*neural, *controls)],
            [policies.index(k) for k in neural],
        )
    output = {}
    for section, where, w, complete in sections(raw, cases):
        group = {k: v[where] for k, v in rows.items()}
        output[section] = {
            tag: panel(group, j, b, w, complete=complete) for tag, (j, b) in ids.items()
        }
        output[section]["changes"] = {
            a + " to " + b: transitions(group, w, ids[a][0], ids[b][0])
            for a, b in CHANGES
            if a in ids and b in ids
        }
    return output


def original(out):
    treatments = (*c.d.REGIMES, "linked", "muted")
    variants = {}
    for mode in treatments:
        actors = [f"{a}_{mode}_policy_{s}" for a, s in FITS]
        view = mode if mode in c.d.REGIMES else "preview"
        variants[mode] = actors, [f"{k}_{view}" for k in SIMPLE]
    result = {}
    for task, key in (("original", "preview"), ("wide", "forecast-fresh")):
        saved = data.read(out, key)
        sizes = saved["sizes"] if task == "original" else saved["limits"][:, -1]
        cols = [list(saved["fields"]).index(k) for k in c.d.GOALS]
        y, base = saved["truth"][:, cols], saved["native"][:, cols]
        score = saved["score"].astype(float)
        active = np.array(["_policy_" in k for k in saved["names"]])
        cases, answers = [], []
        if (
            score.shape != (len(active), len(y), len(c.d.GOALS))
            or len(y) != sizes.sum()
            or not np.isfinite(score).all()
        ):
            raise ValueError("incomplete original comparison")
        for i, (start, n) in enumerate(zip(sizes.cumsum() - sizes, sizes, strict=True)):
            ix = np.arange(start, start + n)
            logit = score[:, ix]
            relative = logit - logit.max(1, keepdims=True)
            stats = outcomes(y[ix], base[i], relative == 0)
            prob = np.exp(relative[active])
            stats["sample"] = y[ix].max(0) - (prob * y[ix]).sum(1) / prob.sum(1)
            cases.append(x.Case(task, i, "", ix))
            answers.append(stats)
        result.update(analyze(saved, cases, answers, saved["names"], variants))
    return result


def restricted(raw, cases, bits, trace, followup):
    if followup:
        variants = {k: ([f"{k}/{a}_policy_{s}" for a, s in FITS], SIMPLE) for k in c.PATHS}
        cols, sign = c.INDEX, x.SIGN
    else:
        variants = {
            k: ([f"{k}/{a}_policy_{s}" for a, s in FITS], [f"{k}/{b}" for b in SIMPLE])
            for k in ("/".join(entry) for entry in x.p.CELLS)
        }
        cols, sign = c.d.TARGET, x.SIGN[:4]
    answers = []
    y = np.vstack([raw[k + "_truth"][:, cols] for k in x.p.SPLITS]) * sign
    native = raw["native"][:, cols] * sign
    offset = 0
    for row, expected in zip(cases, trace["expected"], strict=True):
        end = offset + len(row.rows)
        truth = y[row.rows]
        stats = outcomes(truth, native[row.opening], bits[:, offset:end, : len(cols)])
        stats["sample"] = truth.max(0) - expected * sign
        answers.append(stats)
        offset = end
    return analyze(raw, cases, answers, trace["names"], variants)


def replay(out):
    raw = data.read(out, x.KEY)
    m.anchor(raw, out)
    cases, mask = m.check(raw)
    followup = data.read(out, conditional.KEY)
    later = conditional.check(followup, cases, raw)
    files = [k + ".npz" for k in ("preview", "forecast-fresh", x.KEY, conditional.KEY)]
    hashes = {k: x.r.checksum(out / k) for k in files}
    if str(followup["source"]) != hashes[x.KEY + ".npz"]:
        raise ValueError("different outcome menus")
    return dict(
        source=hashes,
        fields=list(c.FIELDS),
        simple=list(SIMPLE),
        fits=[list(z) for z in FITS],
        visibility=original(out),
        movement=restricted(raw, cases, mask, raw, False),
        conditional=restricted(raw, cases, later, followup, True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=x.r.r.OUTPUT)
    args = parser.parse_args()
    x.r.r.write(args.out / (KEY + ".json"), replay(args.out))
