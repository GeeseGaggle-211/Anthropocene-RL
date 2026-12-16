"""Check individual civic levers against crossed policies and the original economic menu."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import transition_civic_fit as trial
from . import transition_score as score
from .transition_tables import table

panel, g, f, predict, t = trial.panel, trial.g, trial.f, trial.predict, trial.t
c, d = g.c, g.d
TARGETS = ("stratification", "people", "splits")
INDEX = [t.INDEX[k] for k in TARGETS]
GROUPS = ("narrow", "varied", trial.EDIT)
LEVELS = ("isolated", "factorial")


def pairs(axis, factorial):
    labels = g.slots(True)
    if not factorial:
        return [(1 + 2 * axis, 2 + 2 * axis)]
    return [
        (labels.index(name), labels.index(name[:axis] + "H" + name[axis + 1 :]))
        for name in g.FACTORIAL
        if name[axis] == "L"
    ]


def contrasts(y, axis, factorial):
    left, right = np.array(pairs(axis, factorial)).T
    return y[:, right] - y[:, left]


def ages(b, idx):
    return np.array([int(name.split("-")[2]) + 3 for name in b["key"][idx]])


def mean_control(y, fit_age, test_age):
    # Fitting-only physical effects. No use of an inspection label or other actors' actions.
    rules = []
    for axis in range(len(g.POLICY)):
        dif = contrasts(y, axis, False)[:, 0]
        by_age = {}
        for age in np.unique(test_age):
            subset = dif[fit_age == age]
            n = np.isfinite(subset).sum(0)
            if (n == 0).any():
                raise ValueError("unobserved fitting age or effect")
            by_age[age] = np.nansum(subset, axis=0) / n
        rules.append(np.stack([by_age[k] for k in test_age]))
    return np.stack(rules, axis=1)


def native_error(real, estimated, k):
    mask = np.isfinite(real)
    if not np.isfinite(estimated).all():
        raise ValueError("missing forecast")
    metric = score.detailed_effect(real, estimated, 1e-7 if k == "stratification" else 1.0)
    metric.update(
        actual=score.mean(real),
        estimate=score.mean(estimated[mask]),
        positive=int(np.sum(real >= (1e-7 if k == "stratification" else 1.0))),
    )
    return metric


def compare(y, forecast=None, constant=None):
    if (forecast is None) == (constant is None):
        raise ValueError("exactly one type of contrast required")
    rows = []
    for h in range(y.shape[2]):
        row = {}
        for axis, policy in enumerate(g.POLICY):
            for factorial, label in enumerate(LEVELS):
                actual = contrasts(y[:, :, h], axis, factorial)
                if forecast is not None:
                    pred = contrasts(forecast[:, :, h], axis, factorial)
                else:
                    pred = np.broadcast_to(constant[:, axis : axis + 1, h], actual.shape)
                row[policy + "/" + label] = {
                    k: native_error(actual[..., j], pred[..., j], k) for j, k in enumerate(TARGETS)
                }
                if factorial:
                    labels = g.slots(True)
                    for u, (lo, hi) in enumerate(pairs(axis, True)):
                        row[policy + "/" + labels[lo] + "-" + labels[hi]] = {
                            k: native_error(actual[:, u, j], pred[:, u, j], k)
                            for j, k in enumerate(TARGETS)
                        }
        rows.append(row)
    return rows


def combinations(x):
    matrix = panel.codes(x).reshape(-1, 3)
    return {
        name: int(
            np.all(
                matrix == [g.TARGETS[j]["LH".index(v)] for j, v in enumerate(name)], axis=1
            ).sum()
        )
        for name in g.FACTORIAL
    }


def public_keys(x):
    return [hashlib.sha256(v.tobytes()).digest() for rows in x for v in rows]


def overlap(primary, changed, test, extra):
    training = {k: combinations(primary.data["request"][:, primary.slots(k)]) for k in GROUPS[:2]}
    training[trial.EDIT] = combinations(changed.data["request"])
    hashes = extra["hashes"]
    legacy = test.data["hashes"][extra["index"]]
    isolated = hashes[:, :7]
    factorial = hashes[:, 7:]
    keyset = public_keys(extra["request"][:, 7:])
    same_public = {}
    for group in GROUPS:
        inputs = (
            changed.data["request"]
            if group == trial.EDIT
            else primary.data["request"][:, primary.slots(group)]
        )
        keys = set(public_keys(inputs))
        same_public[group] = sum(q in keys for q in keyset)

    def reused(left, right):
        return int((left[:, :, None] == right[:, None]).any(2).sum())

    return dict(
        trainingPolicySlots=training,
        factorialPublicMatchesToTraining=same_public,
        owners=len(hashes),
        sameAsHold=reused(hashes[:, 1:7], isolated[:, :1]),
        sameAsEarlierInspectionMenu=reused(factorial, legacy),
        sameAsHoldOrSingle=reused(factorial, isolated),
        unique=sum(len(set(row)) for row in hashes),
    )


def files(path, train, test, source, meta):
    physical = train.physical
    folder = panel.prefix(physical)

    def read(group, job):
        name = trial.label(group, job)
        tag = folder if group == trial.EDIT else f.study(physical)
        root = path / "fits" / tag
        record = json.loads((root / (job.name + ".json")).read_text())
        if not f.complete(root, job, train.sha if group == trial.EDIT else train.primary):
            raise ValueError("missing fit")
        with np.load(path / "predictions" / folder / (name + ".npz"), allow_pickle=False) as store:
            if (
                store["fit"] != record["sha256"]
                or store["inspection"] != test.sha
                or store["source"] != source
            ):
                raise ValueError("unmatched civic forecast")
            meta[name] = record
            return store["z"], store["original"]

    for group, job in trial.scheduled(physical):
        yield trial.label(group, job), read(group, job)
    for group in GROUPS:
        for seed in f.SEEDS:
            nets = [
                read(group, f.Run(k, "varied" if group == trial.EDIT else group, seed))
                for k in ("graph", "transformer")
            ]
            yield (
                f.Run(predict.MEAN, group, seed).name,
                tuple(0.5 * (a + b) for a, b in zip(*nets, strict=True)),
            )


def levels(y, estimate, z, forecast):
    return [
        score.stats(z[:, :, j], forecast[:, :, j], y[:, :, j], estimate[:, :, j])
        for j in range(y.shape[2])
    ]


def evaluate(out, path, physical):
    test = f.Panel(out, physical, True)
    original = f.Panel(out, physical, False)
    mix = trial.Mixed(out, physical)
    extra, source = panel.load(out, test)
    idx = extra["index"]
    y = extra["y"]
    active = y[..., INDEX]
    mean = mean_control(
        mix.data["y"][mix.index][..., INDEX], ages(mix.data, mix.index), ages(test.data, idx)
    )
    tables = {"fitting-mean": compare(active, constant=mean)}
    z = t.changes(y, test.data["opening"][idx], test.units[idx]) / mix.scale
    previous = test.deltas() / mix.scale
    base = test.data["y"]
    measured = {"fitting-mean": mean}
    metadata = {}
    costs = {}
    choices = {}

    def add(name, civic, primary):
        raw = t.invert(civic, test.data["opening"][idx], test.units[idx], mix.scale)
        old = t.invert(primary, test.data["opening"], test.units, mix.scale)
        choices[name] = primary[..., t.INDEX["people"]].argmax(1).astype(np.uint8)
        measured[name] = raw[..., INDEX]
        tables[name] = compare(active, forecast=measured[name])
        costs[name] = dict(civic=levels(y, raw, z, civic))
        for key, mask in score.cohorts(test):
            if key in ("maps", "towns", "switched", "native", "visited"):
                costs[name][key] = levels(base[mask], old[mask], previous[mask], primary[mask])

    add("persistence", np.zeros_like(z), np.zeros_like(previous))
    for name, (proposals, prior) in files(path, mix, test, source, metadata):
        add(name, proposals, prior)
    prefix = panel.prefix(physical)
    archive = out / (prefix + "-estimates.npz")
    np.savez_compressed(archive, targets=TARGETS, **measured)
    decisions = out / (prefix + "-choices.npz")
    np.savez_compressed(decisions, **choices)
    result = dict(
        inputs=[mix.primary, mix.source, test.sha, source],
        predictions=d.digest(archive),
        choices=d.digest(decisions),
        targets=TARGETS,
        horizons=test.horizons,
        support=overlap(original, mix, test, extra),
        metadata=metadata,
        menus=costs,
        results=tables,
    )
    c.dump(out / (prefix + "-scores.json.gz"), result)
    print(prefix, len(tables), len(metadata), result["support"]["owners"], flush=True)
    return result


def csv_rows(results):
    for mode, report in results.items():
        for name, values in report["results"].items():
            for h, slice_ in zip(report["horizons"], values, strict=True):
                for key, metrics in slice_.items():
                    policy, group = key.split("/")
                    yield dict(
                        timing=mode,
                        horizon=h,
                        run=name,
                        policy=policy,
                        comparison=group,
                        **metrics["stratification"],
                        population_mae=metrics["people"]["error"],
                        splits_mae=metrics["splits"]["error"],
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    args = parser.parse_args()
    results = {
        f.study(physical): evaluate(args.out, args.path, physical) for physical in (False, True)
    }
    table(args.out / "civic-effects.csv", list(csv_rows(results)))
