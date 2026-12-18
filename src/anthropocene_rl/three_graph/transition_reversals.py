"""Test whether the same pair of orders is ranked differently across openings and dates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_alignment as alignment

s = alignment.report
f = s.f
t = f.t
r = f.r
FIELDS = ("people", "food", "produced", "harvest", "welfare", "herd", "foodIn")


def comparable(payroll, left, right):
    """Require positive transfers of equal size out of exactly the same occupation."""

    def transfer(j, recipient):
        changes = payroll[:, j] - payroll[:, 0]
        gain = changes[:, r.ROLES.index(recipient)]
        debits = np.minimum(changes, 0)
        valid = (gain > 0) & ((changes > 0).sum(1) == 1) & ((changes < 0).sum(1) == 1)
        return valid & (gain == -debits.sum(1)), debits

    a, donor = transfer(*left)
    b, other = transfer(*right)
    return a & b & np.all(donor == other, axis=1)


def masks(panel):
    b = panel.data
    staff = np.sinh(b["request"][:, :, [r.IX[k] for k in r.ROLES], 0].astype(np.float64))
    payroll = staff.round().astype(np.int64)
    if not np.allclose(staff, payroll, rtol=1e-6, atol=1e-6):
        raise ValueError("invalid encoded payroll")
    for name, i, j in s.pair_rows(panel.names):
        eligible = b["hashes"][:, i] != b["hashes"][:, j]
        if panel.names[i] == "Farmer":
            eligible &= comparable(payroll, (i, panel.names[i]), (j, panel.names[j]))
        yield name, (i, j, eligible)


def auc(positive, negative):
    if not (len(positive) and len(negative)):
        return None
    order = np.sort(negative)
    left = np.searchsorted(order, positive, side="left")
    right = np.searchsorted(order, positive, side="right")
    return float((left + right).mean() / (2 * len(order)))


def signs(y, gap):
    return (y >= gap).astype(np.int8) - (y <= -gap).astype(np.int8)


def metrics(y, score, gap):
    """Rows are openings, columns are horizons. Use later labels only for evaluation."""
    if score.shape != y.shape or score.ndim != 2 or not np.isfinite(score).all() or gap <= 0:
        raise ValueError("expected paired estimates")
    truth = signs(y, gap)
    prediction = np.sign(score)
    correct = (truth == prediction) & (truth != 0)
    result = []
    for k in range(y.shape[1]):
        positive = truth[:, k] == 1
        negative = truth[:, k] == -1
        rank = auc(score[positive, k], score[negative, k])
        balanced = None
        if rank is not None:
            balanced = float(0.5 * (correct[positive, k].mean() + correct[negative, k].mean()))
        a = np.maximum(y[:, k], 0)
        b = np.maximum(-y[:, k], 0)
        regret = (np.abs(y[:, k]) - prediction[:, k] * y[:, k]) * 0.5
        support = np.isfinite(y[:, k])
        row = dict(
            n=int(support.sum()),
            positive=int(positive.sum()),
            negative=int(negative.sum()),
            correct=int(correct[:, k].sum()),
            ties=int(((prediction[:, k] == 0) & (truth[:, k] != 0)).sum()),
            auc=rank,
            balanced=balanced,
            regret=s.mean(regret),
            fixed=min(s.mean(a), s.mean(b)) if support.any() else None,
        )
        if k:
            product = truth[:, 0] * truth[:, k]
            for name, sign in (("reversal", -1), ("stable", 1)):
                match = product == sign
                row[name] = dict(
                    n=int(match.sum()),
                    both=int((correct[:, 0] & correct[:, k] & match).sum()),
                )
        result.append(row)
    return result


def contexts(panel, out, single):
    b = panel.data
    yield "maps", ~panel.town, b["y"][~panel.town]
    if panel.town.any():
        for name, switch in (("towns", False), ("switched", True)):
            mask = panel.town & (b["switched"] == switch)
            yield name, mask, b["y"][mask]
    if single:
        x = alignment.isolate(panel, out)
        yield "single", x["index"], x["y"]
        yield "jointMatched", x["index"], b["y"][x["index"]]


def run(path, out, physical, single):
    if single and physical:
        raise ValueError("unilateral intervention is decision-only")
    panel = f.Panel(out, physical, True)
    pairs = dict(masks(panel))
    groups = list(contexts(panel, out, single))
    results = {}
    cols = [t.INDEX[k] for k in FIELDS]
    for model, values, _ in s.predict.results(path, panel):
        n = 1 if model.variant == "next" else len(panel.horizons)
        aggregate = {}
        for cohort, ix, labels in groups:
            z = values[ix, :, :n][:, :, :, cols].astype(np.float64)
            raw = labels[:, :, :n][:, :, :, cols]
            aggregate[cohort] = {}
            for name, (i, j, valid) in pairs.items():
                keep = valid[ix]
                change = raw[keep, j] - raw[keep, i]
                diff = z[keep, j] - z[keep, i]
                aggregate[cohort][name] = {
                    k: metrics(change[..., h], diff[..., h], t.MATERIAL[k])
                    for h, k in enumerate(FIELDS)
                }
        results[model.name] = aggregate
    f.data.c.dump(
        out / (f.study(physical) + "-reversals.json.gz"),
        dict(
            inspection=panel.sha,
            horizons=panel.horizons,
            thresholds={k: t.MATERIAL[k] for k in FIELDS},
            results=results,
        ),
    )
    print(len(results), "models checked at", panel.horizons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--calendar", action="store_true")
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    run(args.path, args.out, args.calendar, args.single)
