"""Grade one-turn staffing transfers with frozen predictors and public eligibility."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from . import transition_score as score
from . import transition_steward_data as data

work, f, t, c = data.work, data.f, data.t, data.c
TAG = data.TAG
DELTAS = {
    "people": 1.0,
    "coverage": 0.005,
    "produced": 1.0,
    "welfare": 0.005,
    "herd": 1.0,
    "pasture": 1.0,
    "traction": 1.0,
    "dairy": 1.0,
    "births": 1.0,
    "deaths": 1.0,
    "splits": 1.0,
}
PEOPLE = t.INDEX["people"]


def comparisons():
    for i, (a, b) in enumerate(work.POLICIES):
        for level in work.LEVELS:
            yield f"{a}-{b}/{level}", 4 * i + level, 0
    for j in work.LEVELS:
        yield f"same-donor/{j}", 8 + j, j
        yield f"same-recipient/{j}", 12 + j, 8 + j


def results(out, meta, bundle):
    """Score the predeclared models and deterministic equal-weight combination."""
    with np.load(out / (TAG + "-predictions.npz"), allow_pickle=False) as datafile:
        if set(datafile.files) != set(meta):
            raise ValueError("forecast keys differ")
        for group in data.GROUPS:
            for job in data.omit.jobs(group):
                key = data.name(group, job)
                z = datafile[key]
                if (
                    z.shape != bundle["y"].shape
                    or not np.isfinite(z[bundle["active"]]).all()
                    or not np.isnan(z[~bundle["active"]]).all()
                ):
                    raise ValueError("forecast masking error")
                yield key, z.astype(float)
            for seed in f.SEEDS:
                a, b = [
                    datafile[f.Run(kind, group, seed).name] for kind in ("graph", "transformer")
                ]
                yield f.Run(data.omit.predict.MEAN, group, seed).name, 0.5 * (a.astype(float) + b)
    yield "persistence", np.where(bundle["active"][..., None], np.zeros_like(bundle["y"]), np.nan)


def pair(real, pred):
    out = {}
    for name, threshold in DELTAS.items():
        k = t.INDEX[name]
        y, z = real[:, k], pred[:, k]
        q = score.detailed_effect(y, z, threshold)
        mask = np.isfinite(y) & np.isfinite(z)
        q.update(
            positive=int((y[mask] >= threshold).sum()),
            negative=int((y[mask] <= -threshold).sum()),
            actual=score.mean(y[mask]),
            estimate=score.mean(z[mask]),
        )
        out[name] = q
    return out


def choose(y, value, allowed):
    """Break ties by first public slot. Reject incomplete outcomes only after choosing."""
    if y.shape != value.shape or y.shape != allowed.shape or not allowed[:, 0].all():
        raise ValueError("invalid common menu")
    if not np.isfinite(value[allowed]).all():
        raise ValueError("invalid action score")
    chosen = np.argmax(np.where(allowed, value, -np.inf), axis=1)
    rows = np.flatnonzero((~allowed | np.isfinite(y)).all(1))
    if not len(rows):
        return dict(n=0)
    best = np.where(allowed[rows], y[rows], -np.inf).max(1)
    worst = np.where(allowed[rows], y[rows], np.inf).min(1)
    holds = y[rows, 0]
    uniform = np.where(allowed[rows], y[rows], 0).sum(1) / allowed[rows].sum(1)
    pick = chosen[rows]
    diff = y[rows, pick] - holds
    regret = best - y[rows, pick]
    return dict(
        n=len(rows),
        choice=int((best > worst).sum()),
        held=int((pick == 0).sum()),
        best=int((regret == 0).sum()),
        bestWhenActive=int(((regret == 0) & (best > worst)).sum()),
        better=int((diff > 0).sum()),
        worse=int((diff < 0).sum()),
        regret=score.mean(regret),
        uniform=score.mean(best - uniform),
        reference=score.mean(best - holds),
        gain=score.mean(diff),
        frequencies=np.bincount(pick, minlength=y.shape[1]).tolist(),
    )


def menu(active, level):
    if level == 0:
        return active.copy()
    if level not in work.LEVELS:
        raise ValueError("bad crew level")
    valid = np.zeros_like(active)
    valid[:, 0] = True
    valid[:, level::4] = True
    return valid & active


def cohorts(panel, bundle):
    idx = bundle["index"]
    prior = panel.data["opening"][idx]
    herder = bundle["active"][:, -1]
    stocked = prior[:, t.INDEX["herd"]] > 0
    empty = data.workers(bundle["request"][:, 4:5], "Steward")[:, 0] == 0
    return dict(
        all=np.ones_like(herder),
        emptied=empty,
        partial=~empty,
        herder=herder,
        stocked=stocked & herder,
        unstocked=~stocked & herder,
        unavailable=~herder,
    )


def fixed(b, groups):
    values = b["y"][..., PEOPLE]
    scores = {}
    for j in range(len(work.NAMES)):
        view = b["active"][:, j]
        level = (j - 1) % 4 + 1 if j else 0
        z = np.zeros_like(values)
        z[:, j] = 1.0
        # A fixed herd transfer has a narrower eligible set than a fixed farm transfer.
        scores[work.NAMES[j]] = {
            k: {
                str(h): choose(values[m & view], z[m & view], menu(b["active"][m & view], h))
                for h in sorted({level, 0})
            }
            for k, m in groups.items()
        }
    return scores


def grade(panel, b, scale, z, groups):
    idx = b["index"]
    opening, units = panel.data["opening"][idx], panel.units[idx, :1]
    real = b["y"]
    actual = t.changes(real[:, :, None], opening, units)[:, :, 0] / scale[0]
    forecast = t.invert(z[:, :, None], opening, units, scale[:1])[:, :, 0]
    err = np.abs(z - actual)
    effect = np.abs(score.diff(z) - score.diff(actual))
    # No outcomes in a forecast or comparator. All conditions use the same public support.
    table = {}
    for key, i, j in comparisons():
        table[key] = pair(real[:, i] - real[:, j], forecast[:, i] - forecast[:, j])
    choices = {}
    for tag, m in groups.items():
        choices[tag] = {
            str(level): choose(real[m, :, PEOPLE], z[m, :, PEOPLE], menu(b["active"][m], level))
            for level in (0, *work.LEVELS)
        }
    return dict(
        state=score.mean(err[:, 1:]), effect=score.mean(effect), comparisons=table, choices=choices
    )


def verify_sources(out, train, source, metadata):
    """The inspection panel and every fit must match the earlier published experiments."""
    archive = c.read(out / "decision-inspection.json.gz")
    prior = c.read(out / "omission-scores.json.gz")
    if archive["sha256"] != source["inspection"] or prior["inputs"] != [
        train.sha,
        source["inspection"],
    ]:
        raise ValueError("unmatched published inputs")
    by_key = {entry["key"]: entry for entry in archive["openings"]}
    for record in source["records"]:
        ref = by_key[record["key"]]
        if (
            ref["checkpoint"] != record["checkpoint"]
            or ref["config"] != record["config"]
            or ref["branches"]["hold"]["signatures"] != [record["receipts"][0]["joint"]]
        ):
            raise ValueError("different reference joint order or checkpoint")
    for group in data.GROUPS:
        _, fingerprint = data.training(train, group)
        for job in data.omit.jobs(group):
            meta = metadata[data.name(group, job)]
            if meta["data"] != fingerprint or meta["original"] != job.name:
                raise ValueError("wrong curriculum")
            trained = prior["metadata"][group][job.name]
            if (trained["data"], trained["sha256"]) != (fingerprint, meta["sha256"]):
                raise ValueError("different trained parameters")


def tally(out):
    panel = f.Panel(out, False, True)
    train = f.Panel(out, False, False)
    b, source = data.load(out, panel)
    prediction = c.read(out / (TAG + "-predictions.json.gz"))
    sha = data.d.digest(out / (TAG + "-predictions.npz"))
    if (
        prediction["source"] != source["sha256"]
        or prediction["sha256"] != sha
        or prediction["fitting"] != train.sha
        or prediction["inspection"] != panel.sha
    ):
        raise ValueError("wrong inputs")
    metadata = prediction["metadata"]
    verify_sources(out, train, source, metadata)
    scale = t.standardizer(train.deltas())
    groups = cohorts(panel, b)
    table = {k: grade(panel, b, scale, v, groups) for k, v in results(out, metadata, b)}
    return dict(
        source=source["sha256"],
        predictions=sha,
        thresholds=DELTAS,
        fixed=fixed(b, groups),
        results=table,
    )


def rows(book):
    for name, record in book["results"].items():
        for key, metrics in record["comparisons"].items():
            contrast, dose = key.split("/")
            for field in ("people", "coverage", "produced", "welfare", "herd"):
                yield dict(
                    model=name, comparison=contrast, quarters=dose, field=field, **metrics[field]
                )


def report(out):
    book = tally(out)
    c.dump(out / (TAG + "-scores.json.gz"), book)
    with (out / (TAG + "-effects.csv")).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(next(rows(book))), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows(book))
    print(len(book["results"]), "forecasts and controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    args = parser.parse_args()
    f.setup()
    report(args.out)
