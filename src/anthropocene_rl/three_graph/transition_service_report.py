"""How much information about physical production is in each forecast vector?"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_craft_report as craft
from . import transition_service_readout as study
from . import transition_tables as tables

f, d, c, data = study.f, study.d, study.c, study.data
score = craft.score
SAVED = (0, 5, 7)
TRIPLE = data.crafts.NAMES.index("all-three")
PARENT = data.crafts.NAMES.index("staff-work")


def fields(y, z):
    result = {}
    for k, j in data.IX.items():
        truth = y[..., j]
        estimate = z[..., j]
        ok = np.isfinite(truth)
        step = score.detailed_effect(
            truth[..., TRIPLE] - truth[..., 0],
            estimate[..., TRIPLE] - estimate[..., 0],
            data.GAPS[k],
        )
        add = score.detailed_effect(
            truth[..., TRIPLE] - truth[..., PARENT],
            estimate[..., TRIPLE] - estimate[..., PARENT],
            data.GAPS[k],
        )
        result[k] = dict(
            observed=int(ok.sum()),
            level=score.mean(np.abs(truth - estimate)),
            tripleObserved=int(ok[:, TRIPLE].sum()),
            tripleLevel=score.mean(np.abs(truth[:, TRIPLE] - estimate[:, TRIPLE])),
            actual=score.mean(truth),
            predicted=score.mean(estimate[ok]),
            triple=step,
            addMaterials=add,
        )
    return result


def evaluate(y, z, units, keep):
    raw = study.invert(z, units)
    actual = np.arcsinh(y / units)
    pred = np.arcsinh(raw / units)
    result = []
    for h in range(len(c.HORIZONS)):
        a, b = actual[keep, :, h], pred[keep, :, h]

        def contrast(i, j, a=a, b=b):
            x = a[:, i] - a[:, j]
            e = b[:, i] - b[:, j]
            return dict(
                n=int(np.isfinite(x).sum()), error=score.mean(abs(x - e)), zero=score.mean(abs(x))
            )

        novel = [j for j, k in enumerate(data.FIELDS) if k != "housing"]
        middle = np.abs(a[:, TRIPLE] - b[:, TRIPLE])
        result.append(
            dict(
                level=score.mean(np.abs(a - b)),
                tripleObserved=int(np.isfinite(middle).sum()),
                tripleLevel=score.mean(middle),
                otherObserved=int(np.isfinite(middle[:, novel]).sum()),
                otherLevel=score.mean(middle[:, novel]),
                effect=contrast(slice(1, None), slice(0, 1)),
                triple=contrast(TRIPLE, 0),
                addMaterials=contrast(TRIPLE, PARENT),
                fields=fields(y[keep, :, h], raw[keep, :, h]),
            )
        )
    return result


def direct(panel, keep):
    status = {}
    for j, k in enumerate(data.BANDS):
        truth = panel.y[keep, :, 0, data.IX[k]]
        lo, hi = panel.bands[keep, :, j].transpose(2, 0, 1)
        ok = np.isfinite(truth) & np.isfinite(lo) & np.isfinite(hi)
        if (lo[ok] > hi[ok]).any():
            raise ValueError("inverted band")
        midpoint = (lo + hi) / 2
        paired = np.where(ok, truth, np.nan)
        status[k] = dict(
            n=int(ok.sum()),
            noBand=int((np.isfinite(truth) & ~ok).sum()),
            zeroMAE=score.mean(abs(paired)),
            midMAE=score.mean(abs(paired - midpoint)),
            containment=score.mean(((lo <= truth) & (truth <= hi))[ok]),
            offered=int((ok & (hi > 0)).sum()),
            positive=int((ok & (truth > 0)).sum()),
            missed=int((ok & (hi <= 0) & (truth > 0)).sum()),
            unused=int((ok & (hi > 0) & (truth <= 0)).sum()),
            triple=score.detailed_effect(
                paired[:, TRIPLE] - paired[:, 0], midpoint[:, TRIPLE] - midpoint[:, 0], data.GAPS[k]
            ),
            addMaterials=score.detailed_effect(
                paired[:, TRIPLE] - paired[:, PARENT],
                midpoint[:, TRIPLE] - midpoint[:, PARENT],
                data.GAPS[k],
            ),
        )
    return status


def rows(results):
    for name, records in results.items():
        for cohort, values in records.items():
            for h, item in zip(c.HORIZONS, values, strict=True):
                row = dict(
                    model=name,
                    cohort=cohort,
                    horizon=h,
                    level=item["level"],
                    tripleLevel=item["tripleLevel"],
                    tripleObserved=item["tripleObserved"],
                    otherLevel=item["otherLevel"],
                    otherObserved=item["otherObserved"],
                )
                for key in ("effect", "triple", "addMaterials"):
                    row.update({key + "_" + field: x for field, x in item[key].items()})
                for key in (
                    "Cloth",
                    "Housing",
                    "clothing",
                    "housing",
                    "exposure",
                    "extractionYears",
                    "productionYears",
                ):
                    q = item["fields"][key]
                    prefix = {"Housing": "housingOutput", "housing": "housingCoverage"}.get(
                        key, key
                    )
                    row[prefix + "_mae"] = q["level"]
                    row[prefix + "_tripleLevel"] = q["tripleLevel"]
                    row[prefix + "_triple"] = q["triple"]["error"]
                    row[prefix + "_addMaterials"] = q["addMaterials"]["error"]
                yield row


def weights(previous, stage, run):
    if stage in (study.RANDOM, study.CONTROL):
        return []
    methods = ("graph", "transformer") if run.kind == study.predict.MEAN else (run.kind,)
    return [
        previous["metadata"][stage + "-" + f.Run(name, run.curriculum, run.seed).name]["sha256"]
        for name in methods
    ]


def cloth_misses(panel, keep):
    """Post hoc association of missing cloth with a projected shortfall of plants."""
    actual = panel.y[keep, :, 0, data.IX["Cloth"]]
    upper = panel.bands[keep, :, data.BANDS.index("Cloth"), 1]
    paired = np.isfinite(actual) & np.isfinite(upper)
    missing = paired & (upper == 0) & (actual > 0)
    # asinh preserves both zero and the sign of the projected shortfall.
    plant = panel.orders[keep, :, f.r.IX["PlantFood"], f.r.ORDER :]
    gap = (plant[..., 8] > 0) & (plant[..., 5] > 0)
    nutrition = panel.payload["y"][keep, :, 0, study.t.INDEX["nutrition"]]
    total = actual[paired].sum()
    return dict(
        n=int(paired.sum()),
        missed=int(missing.sum()),
        units=float(actual[missing].sum()),
        share=float(actual[missing].sum() / total) if total else None,
        atLeastOne=int((missing & (actual >= 1)).sum()),
        projectedPlantGap=int((gap & missing).sum()),
        withNutrition=int((missing & np.isfinite(nutrition)).sum()),
        fed=int((missing & (nutrition >= 0.99)).sum()),
    )


def run(path, out):
    train = study.Panel(out, False)
    test = study.Panel(out, True)
    previous = c.read(out / "crafts-scores.json.gz")
    if previous["inspection"] != test.factors or previous["fit"] != study.factor.Panel(out).sha:
        raise ValueError("different factorial data")
    source = {study.factor.PREVIOUS: train.base.sha, study.factor.MIX: previous["fit"]}
    masks = craft.groups(test.payload, test.base)
    if previous["cohorts"] != {k: int(v.sum()) for k, v in masks.items()}:
        raise ValueError("incorrect eligibility")
    results, meta, estimates = {}, {}, {}
    for stage, method in study.specifications():
        file = study.path_for(path, stage, method)
        name = stage + "-" + method.name
        if name in results:
            raise ValueError("duplicate predictor")
        with np.load(file, allow_pickle=False) as stored:
            z = stored["z"]
            code = study.signature(train, test, source, stage, method)
            if stored["config"] != code or stored["weights"].tolist() != weights(
                previous, stage, method
            ):
                raise ValueError("different readout run")
            if not np.isfinite(z).all() or z.shape != test.y.shape:
                raise ValueError("missing predictions")
            meta[name] = dict(
                config=code, params=int(stored["params"]), weights=stored["weights"].tolist()
            )
        results[name] = {
            key: evaluate(test.y, z, test.units, keep) for key, keep in masks.items() if keep.any()
        }
        estimates[name] = z[:, SAVED]
    forecast = out / "services-readouts.npz"
    np.savez_compressed(forecast, selected=SAVED, **estimates)
    c.dump(
        out / "services-scores.json.gz",
        dict(
            inputs=[train.sha, test.sha],
            code=study.code(),
            estimates=d.digest(forecast),
            fields=data.FIELDS,
            horizons=c.HORIZONS,
            metadata=meta,
            cohorts=previous["cohorts"],
            fitSupport=np.isfinite(train.y).sum((0, 1)).tolist(),
            inspectionSupport=np.isfinite(test.y).sum((0, 1)).tolist(),
            bands={key: direct(test, keep) for key, keep in masks.items() if keep.any()},
            clothMisses={
                key: cloth_misses(test, keep) for key, keep in masks.items() if keep.any()
            },
            results=results,
        ),
    )
    tables.table(out / "services.csv", list(rows(results)))
    print(len(results), "readout checks", previous["cohorts"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    args = a.parse_args()
    run(args.path, args.out)
