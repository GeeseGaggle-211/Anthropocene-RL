"""Test control interactions and the held combination in common and expanded menus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import transition_craft_fit as study
from . import transition_reversals as reversals
from . import transition_score as score
from . import transition_tables as tables

f, t, d, c, crafts = study.f, study.t, study.d, study.c, study.crafts
FIELDS = ("people", "food", "housing", "welfare", "produced")
IX = [t.INDEX[k] for k in FIELDS]
MENUS = dict(
    original=list(range(study.PRIMARY)), factor=study.FACTOR, union=list(range(len(crafts.UNION)))
)


def inventories(sample):
    h = sample["hashes"]
    exact = np.array([len(np.unique(row)) == len(crafts.NAMES) for row in h])
    encoded = np.array(
        [
            len(np.unique(x.reshape(len(x), -1), axis=0)) == len(crafts.NAMES)
            for x in sample["request"]
        ]
    )
    return dict(distinct=exact, distinguishable=encoded)


def groups(b, panel):
    i = b["index"]
    keys = panel.data["key"][i]
    active = inventories(b)
    genuine = active["distinct"] & active["distinguishable"]
    seen = (panel.data["hashes"][i] == b["hashes"][:, -1:]).any(1)
    old = panel.data["request"][i]
    alias = np.array(
        [(x == q).all(axis=(-1, -2)).any() for x, q in zip(old, b["request"][:, -1], strict=True)]
    )
    return dict(
        all=np.ones(len(i), bool),
        young=np.char.find(keys, "-6-") >= 0,
        middle=np.char.find(keys, "-21-") >= 0,
        late=np.char.find(keys, "-51-") >= 0,
        full=genuine & ~seen & ~alias,
    )


def differences(v):
    if v.shape[1] != 8:
        raise ValueError("incorrect factorial order")
    return dict(
        materials=v[:, 2] - v[:, 0],
        withWork=v[:, 6] - v[:, 4],
        withStaff=v[:, 3] - v[:, 1],
        addMaterials=v[:, 7] - v[:, 5],
        addStaff=v[:, 7] - v[:, 6],
        addWork=v[:, 7] - v[:, 3],
        interaction=v[:, 6] - v[:, 4] - v[:, 2] + v[:, 0],
        staffedInteraction=v[:, 7] - v[:, 5] - v[:, 3] + v[:, 1],
        joint=v[:, 7] - v[:, 0],
    )


def details(truth, prediction):
    result = {}
    estimates = differences(prediction)
    for k, value in differences(truth).items():
        guess = estimates[k]
        fields = {}
        for name, index in zip(FIELDS, IX, strict=True):
            x = value[:, index]
            y = guess[:, index]
            fields[name] = dict(
                **score.detailed_effect(x, y, t.MATERIAL.get(name, 0.005)),
                signed=score.mean(x),
                forecast=score.mean(y[np.isfinite(x)]),
            )
        result[k] = fields
    return result


def predictions(path, train, digest, meta, folder=study.MIX):
    def load(stage, run):
        label = stage + "-" + run.name
        directory = path / "fits" / stage
        checksum = train.sha if stage == study.MIX else train.original
        if label not in meta:
            if not f.complete(directory, run, checksum):
                raise ValueError("missing forecast member")
            meta[label] = json.loads((directory / (run.name + ".json")).read_text())
        with np.load(
            path / "predictions" / folder / (label + ".npz"), allow_pickle=False
        ) as bundle:
            if bundle["source"] != digest or bundle["weights"] != meta[label]["sha256"]:
                raise ValueError("weights do not match predictions")
            return bundle["z"]

    emitted = False
    for stage, run in study.methods():
        z = load(stage, run)
        if not emitted:
            yield "common-persistence", np.zeros_like(z)
            emitted = True
        yield stage + "-" + run.name, z
    for stage in (study.PREVIOUS, study.MIX):
        for run in study.predict.paired(False):
            if stage == study.MIX and run.curriculum != "varied":
                continue
            g, x = (
                load(stage, f.Run(name, run.curriculum, run.seed))
                for name in ("graph", "transformer")
            )
            yield stage + "-" + run.name, (g + x) * 0.5


def rankings(raw, forecast):
    # Score the selector's ordering before physical clipping. Select the field
    # before the option subset to preserve the opening axis in NumPy.
    people = differences(raw[..., t.INDEX["people"]][:, study.FACTOR])
    scores = differences(forecast[..., t.INDEX["people"]][:, study.FACTOR])
    return {
        k: reversals.metrics(people[k], scores[k], t.MATERIAL["people"])
        for k in people
        if k not in ("interaction", "staffedInteraction")
    }


def quantify(groups, raw, scaled, forecast, units):
    result = {}
    for group, mask in groups.items():
        n = mask.sum()
        if not n:
            continue
        comparisons = rankings(raw[mask], forecast[mask])
        rows = []
        for j in range(len(c.HORIZONS)):
            actual = raw[mask, :, j]
            z = forecast[mask, :, j]
            entries = units[mask, :, j]
            record = {}
            for name, indices in MENUS.items():
                y = actual[:, indices]
                predicted = z[:, indices]
                goal = scaled[mask, :, j][:, indices]
                item = score.stats(goal, predicted, y, entries[:, indices])
                if name == "union":
                    winners = predicted[:, :, 0].argmax(1)
                    item["new"] = int(np.sum(winners >= study.PRIMARY))
                    item["triple"] = int(np.sum(winners == indices[-1]))
                record[name] = item
            record["terms"] = details(actual[:, study.FACTOR], entries[:, study.FACTOR])
            record["populationPairs"] = {k: v[j] for k, v in comparisons.items()}
            rows.append(record)
        result[group] = rows
    return result


def presentation(results):
    rows = []
    for name, cohorts in results.items():
        for label, horizons in cohorts.items():
            for h, item in zip(c.HORIZONS, horizons, strict=True):
                for menu in MENUS:
                    point = item[menu]
                    y = point["populationChoice"]
                    rows.append(
                        dict(
                            model=name,
                            group=label,
                            decisions=h,
                            menu=menu,
                            openings=point["owners"],
                            state=point["state"],
                            effect=point["effect"],
                            population_mae=point["people"],
                            complete_menus=y["n"],
                            regret=y.get("regret"),
                            continuity=y.get("reference"),
                            uniform=y.get("uniform"),
                            novel_choices=point.get("new"),
                            all_three_choices=point.get("triple"),
                        )
                    )
    return rows


def run(path, out):
    train = study.Panel(out)
    panel = f.Panel(out, False, True)
    b, digest = study.data.load(out, panel)
    i = b["index"]
    targets = study.union(panel, b, "y")
    scale = train.reference
    opening = panel.data["opening"][i]
    u = panel.units[i]
    standard = t.changes(targets, opening, u) / scale
    masks = groups(b, panel)
    evidence = {}
    scores = {}
    people = {}
    for label, z in predictions(path, train, digest, evidence):
        values = t.invert(z, opening, u, scale)
        people[label] = z[:, :, :, 0]
        scores[label] = quantify(masks, targets, standard, z, values)
        print(label, flush=True)
    info = out / "crafts-people.npz"
    np.savez_compressed(info, **people)
    c.dump(
        out / "crafts-scores.json.gz",
        dict(
            fit=train.sha,
            inspection=digest,
            scale=scale.tolist(),
            population=d.digest(info),
            metadata=evidence,
            slots=crafts.UNION,
            cohorts={k: int(v.sum()) for k, v in masks.items()},
            draws={seed: int((train.samples(seed)[:, :-4] % 2).sum()) for seed in f.SEEDS},
            results=scores,
        ),
    )
    tables.table(out / "crafts.csv", presentation(scores))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    args = a.parse_args()
    run(args.path, args.out)
