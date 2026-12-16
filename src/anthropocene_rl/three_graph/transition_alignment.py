"""Compare correctly assigned effects with zero effects and exact within-opening shuffles."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_score as report

predict = report.predict
f = predict.f
d = f.data
t = f.t


def reassigned(response, forecast):
    """E|Y_i - f_perm(i)| over all permutations. Missing actuals never restrict predictions."""
    if response.shape != forecast.shape or response.ndim != 3 or not np.isfinite(forecast).all():
        raise ValueError("unpaired response tensor")
    # Accumulate over possible assignments without materializing all permutations.
    n = response.shape[1]
    result = np.zeros_like(response, dtype=np.float64)
    for j in range(n):
        result += np.abs(response - forecast[:, j : j + 1])
    return result / n


def errors(real, estimate):
    a = report.diff(real)
    b = report.diff(estimate).astype(np.float64)
    actual = np.abs(a - b)
    blind = np.abs(a)
    permuted = reassigned(a, b)
    active = np.isfinite(a)
    magnitudes = np.where(active, np.abs(b), np.nan)
    return dict(zero=blind, aligned=actual, shuffled=permuted, predicted=magnitudes)


def retrieval(real, forecast):
    """Match observed effects to candidate predictions with fractional tie credit."""
    n, a, _ = real.shape
    credit = np.full((n, a), np.nan)
    valid = np.isfinite(real)
    for j in range(a):
        target = real[:, j : j + 1]
        count = valid[:, j].sum(1)
        errors = np.nansum(np.abs(target - forecast), axis=-1) / np.maximum(1, count[:, None])
        tied = np.isclose(errors, np.min(errors, axis=1, keepdims=True), rtol=1e-6, atol=1e-7)
        ok = count > 0
        credit[ok, j] = tied[ok, j] / tied[ok].sum(1)
    return credit


def summarize(errors, mask, columns=slice(None)):
    return {key: report.mean(value[mask, :, columns]) for key, value in errors.items()}


def isolate(panel, out):
    summary = d.c.read(out / "unilateral.json.gz")
    file = out / "unilateral.npz"
    if summary["inspection"] != panel.sha or summary["sha256"] != d.digest(file):
        raise ValueError("changed isolated comparisons")
    with np.load(file, allow_pickle=False) as archive:
        x = dict(archive)
    i = x["index"]
    if len(np.unique(i)) != 18:
        raise ValueError("missing partner controls")
    np.testing.assert_equal(panel.data["y"][i, 0], x["y"][:, 0])
    return x


def aligned(panel, out, extra):
    raw = panel.data["y"]
    delta = panel.deltas()
    cohorts = {"maps": ~panel.town}
    if panel.town.any():
        cohorts.update(towns=panel.town & ~panel.data["switched"], switched=panel.data["switched"])
    individual = None
    if extra:
        individual = isolate(panel, out)
        i = individual["index"]
        solo = t.changes(individual["y"], panel.data["opening"][i], panel.units[i])
        all_rows = np.ones(len(i), dtype=bool)

    def summary(x, mask):
        return {
            "all": summarize(x, mask),
            **{k: summarize(x, mask, t.INDEX[k]) for k in t.MATERIAL},
        }

    def retrieve(real, forecast):
        ix = [panel.names.index(k) for k in ("cheap", "dear")]
        price = real[:, ix]
        common = np.isfinite(price).all(axis=1, keepdims=True)
        actual = np.where(common, price, np.nan)
        distinct = (np.abs(actual[:, 0] - actual[:, 1]) > 1e-7).any(axis=1)
        return retrieval(real, forecast), retrieval(actual, forecast[:, ix]), distinct

    def credit(values, indices):
        menu, price, active = (x[indices] for x in values)
        return dict(
            all=report.mean(menu),
            prices=report.mean(price),
            nChanged=int(active.sum()),
            changedPrices=report.mean(price[active]),
        )

    def score(run, z, scale):
        entries = []
        for h in range(1 if run.variant == "next" else len(panel.horizons)):
            predicted = z[:, :, h]
            true = delta[:, :, h] / scale[h]
            loss = errors(true, predicted)
            point = {name: summary(loss, mask) for name, mask in cohorts.items()}
            recovery = retrieve(true, predicted)
            for key, mask in cohorts.items():
                point[key]["retrieval"] = credit(recovery, mask)
            if individual is not None:
                y = solo[:, :, h] / scale[h]
                raw_solo = individual["y"][:, :, h]
                prediction = predicted[i]
                native = t.invert(
                    z[i, :, h : h + 1],
                    panel.data["opening"][i],
                    panel.units[i, h : h + 1],
                    scale[h : h + 1],
                )[:, :, 0]
                single = errors(y, prediction)
                point["single"] = summary(single, all_rows)
                point["jointMatched"] = summary(loss, i)
                point["single"]["retrieval"] = credit(retrieve(y, prediction), all_rows)
                point["jointMatched"]["retrieval"] = credit(recovery, i)
                point["soloState"] = report.stats(y, prediction, raw_solo, native, detail=True)
                point["matchedState"] = report.stats(
                    true[i], prediction, raw[i, :, h], native, detail=True
                )
                point["soloMenus"] = report.menu_details(
                    panel.names, raw_solo, native, y, prediction, panel.data["hashes"][i]
                )
            entries.append(point)
        return entries

    note = []
    if individual is not None:
        for h in range(len(panel.horizons)):
            note.append(
                {
                    k: report.detailed_effect(
                        report.diff(individual["y"][:, :, h, t.INDEX[k]]),
                        report.diff(raw[i, :, h, t.INDEX[k]]),
                        threshold,
                    )
                    for k, threshold in t.MATERIAL.items()
                }
            )
    return score, note


def run(path, out, physical, extra):
    if physical and extra:
        raise ValueError("isolated forks belong to the short study")
    panel = f.Panel(out, physical, True)
    metric, context = aligned(panel, out, extra)
    results = {}
    for run, z, scale in predict.results(path, panel):
        results[run.name] = metric(run, z, scale)
    d.c.dump(
        out / (f.study(physical) + "-alignment.json.gz"),
        dict(inspection=panel.sha, peerComparison=context, results=results),
    )
    print(len(results), "scored against reassignments")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--calendar", action="store_true")
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    run(args.path, args.out, args.calendar, args.single)
