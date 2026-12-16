"""Compare effects of the same civic orders with and without repeated implementation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_civic_report as civic
from . import transition_renewal_fit as study

data, t, f, c = study.data, study.t, study.f, study.c
g, score = data.g, civic.score
PRIMARY = civic.INDEX


def permutation_error(actual, estimate, worlds):
    """Exact expected absolute error within each history and background policy pair."""
    if actual.shape != estimate.shape or actual.ndim != 2 or len(worlds) != len(actual):
        raise ValueError("inconsistent ordering")
    total, n = 0.0, 0
    for world in np.unique(worlds):
        in_world = worlds == world
        for j in range(actual.shape[1]):
            eligible = in_world & np.isfinite(actual[:, j])
            if not eligible.any():
                continue
            y, z = actual[eligible, j], estimate[eligible, j]
            total += np.abs(y[:, None] - z[None, :]).sum() / len(y)
            n += len(y)
    return float(total / n) if n else None


def effects(y, worlds, forecast=None, fixed=None):
    results = civic.compare(y, forecast=forecast, constant=fixed)
    for h, row in enumerate(results):
        for i, kind in enumerate(g.POLICY):
            actual = civic.contrasts(y[:, :, h, 0], i, True)
            for paired, label in ((False, "isolated"), (True, "factorial")):
                row[kind + "/" + label]["stratification"]["sd"] = spread(
                    civic.contrasts(y[:, :, h, 0], i, paired)
                )
            if fixed is not None:
                estimate = np.broadcast_to(fixed[:, i : i + 1, h, 0], actual.shape)
            else:
                estimate = civic.contrasts(forecast[:, :, h, 0], i, True)
            row[kind + "/factorial"]["stratification"]["permuted"] = permutation_error(
                actual, estimate, worlds
            )
        # For the fitting-mean control add three isolated responses to extrapolate
        # to the two endpoints. Never fit it to a crossed inspection combination.
        actual = y[:, -1, h] - y[:, 7, h]
        estimate = (
            fixed[:, :, h].sum(1) if fixed is not None else forecast[:, -1, h] - forecast[:, 7, h]
        )
        row["all/LLL-HHH"] = {
            key: civic.native_error(actual[:, j], estimate[:, j], key)
            for j, key in enumerate(civic.TARGETS)
        }
        row["all/LLL-HHH"]["stratification"]["sd"] = spread(actual[:, 0])
    return results


def spread(values):
    observed = values[np.isfinite(values)]
    return float(np.std(observed)) if len(observed) else None


def paired(left, right):
    if left.shape != right.shape:
        raise ValueError("unmatched labels")
    ok = np.isfinite(left) & np.isfinite(right)
    return np.where(ok, left, np.nan), np.where(ok, right, np.nan)


def witnesses(out, people, labels):
    """Check frozen one-shot scores against every earlier archived physical forecast."""
    file = out / "civic-calendar-estimates.npz"
    proof = c.read(out / "civic-calendar-scores.json.gz")
    if proof["predictions"] != civic.d.digest(file):
        raise ValueError("unmatched forecast archive")
    with np.load(file, allow_pickle=False) as original:
        for name, guess in people.items():
            if name.startswith(study.ONCE + "-"):
                np.testing.assert_allclose(guess, original[name], atol=1e-6, rtol=1e-6)
        np.testing.assert_equal(labels[study.ONCE], original["fitting-mean"])


def evaluate(out):
    before = data.prior.Mixed(out, True)
    train = data.Renewed(out)
    study.verify(before, train)
    test, extra, second, meta = data.load(out, True)
    guesses, digest = study.load_forecasts(out, train, meta)
    idx = extra["index"]
    origin = test.data["opening"][idx]
    units = test.units[idx]
    worlds = test.data["key"][idx]
    once, renew = paired(extra["y"], second["y"])
    guess_all = dict(guesses, persistence=np.zeros_like(once))
    physical = {k: t.invert(z, origin, units, train.scale) for k, z in guess_all.items()}
    small = {k: v[..., PRIMARY] for k, v in physical.items()}
    means = {
        tag: civic.mean_control(
            model.data["y"][model.index][..., PRIMARY],
            civic.ages(model.data, model.index),
            civic.ages(test.data, idx),
        )
        for tag, model in zip(study.TARGETS, (before, train), strict=True)
    }
    witnesses(out, small, means)
    results = {}
    for tag, y in zip(study.TARGETS, (once, renew), strict=True):
        z = t.changes(y, origin, units) / train.scale
        performance = {
            name: civic.levels(y, physical[name], z, forecast)
            for name, forecast in guess_all.items()
        }
        target = y[..., PRIMARY]
        checks = {name: effects(target, worlds, forecast=value) for name, value in small.items()}
        for setting, baseline in means.items():
            checks[setting + "-fitting-mean"] = effects(target, worlds, fixed=baseline)
        results[tag] = dict(menus=performance, results=checks)
    delta = renew[..., PRIMARY] - once[..., PRIMARY]
    changes = {"zero-change": effects(delta, worlds, forecast=np.zeros_like(delta))}
    for name, val in small.items():
        if name.startswith(study.RENEW + "-"):
            label = name.removeprefix(study.RENEW + "-")
            other = small[study.ONCE + "-" + label]
            changes[label] = effects(delta, worlds, forecast=val - other)
    changes["fitting-mean"] = effects(delta, worlds, fixed=means[study.RENEW] - means[study.ONCE])
    summary = dict(
        predictions=digest["sha256"],
        labels=meta["sha256"],
        horizons=list(test.horizons),
        commonCells=int(np.isfinite(once).sum()),
        onceCells=int(np.isfinite(extra["y"]).sum()),
        renewedCells=int(np.isfinite(second["y"]).sum()),
        byPolicy=results,
        changes=changes,
    )
    c.dump(out / "renewal-scores.json.gz", summary)
    return summary


def csv_rows(summary):
    policies = {k: v["results"] for k, v in summary["byPolicy"].items()}
    policies["difference"] = summary["changes"]
    for tag, results in policies.items():
        for key, values in results.items():
            for year, rows in zip(summary["horizons"], values, strict=True):
                for pair, stats in rows.items():
                    if not pair.endswith(("/isolated", "/factorial", "/LLL-HHH")):
                        continue
                    shift = stats["stratification"]
                    yield dict(
                        outcome=tag,
                        model=key,
                        years=year,
                        contrast=pair,
                        observed=shift["n"],
                        effect=shift["actual"],
                        size=shift["size"],
                        sd=shift["sd"],
                        predicted=shift["estimate"],
                        mae=shift["error"],
                        shuffled=shift.get("permuted"),
                        changed=shift["active"],
                        positive=shift["positive"],
                        correct=shift["correct"],
                        people_mae=stats["people"]["error"],
                        splits_mae=stats["splits"]["error"],
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    args = parser.parse_args()
    summary = evaluate(args.out)
    civic.table(args.out / "renewal-effects.csv", list(csv_rows(summary)))
    print("observed across both continuations", summary["commonCells"])
