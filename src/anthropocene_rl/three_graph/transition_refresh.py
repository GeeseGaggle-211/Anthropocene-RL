"""Matched resampling of initial and later trade decisions with the original fit budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import transition_alignment as audit

score = audit.report
predict = audit.predict
f = predict.f
d = f.data
t = f.t
ctl = predict.ctl


class Rolling(f.Panel):
    def __init__(self, folder, inspection):
        super().__init__(folder, False, inspection)
        self.previous = self.sha
        self.initial = self.n
        self.reference = None if inspection else t.standardizer(self.deltas())
        stem = "revisit-" + ("inspection" if inspection else "fit")
        file = folder / (stem + ".npz")
        summary = d.c.read(folder / (stem + ".json.gz"))
        if summary["sha256"] != d.digest(file):
            raise ValueError("unmatched supplier cases")
        b = self.data
        with np.load(file, allow_pickle=False) as extra:
            if (
                tuple(extra["names"]) != self.names
                or tuple(extra["targets"]) != t.TARGETS
                or bool(extra["inspection"]) != inspection
            ):
                raise ValueError("incompatible exposure")
            if not set(extra["key"]).issubset(set(b["key"][self.town])):
                raise ValueError("foreign world")
            if not inspection and extra["switched"].any():
                raise ValueError("future switch in fit")
            self.age = np.concatenate((np.zeros(self.n, dtype=int), extra["age"]))
            n = len(extra["key"])
            for key in (
                "key",
                "world",
                "switched",
                "owner",
                "opening",
                "date",
                "scheduled",
                "hashes",
                "branch",
                "state",
                "request",
                "y",
                "years",
            ):
                b[key] = np.concatenate((b[key], extra[key]))
            self.town = np.concatenate((self.town, np.ones(n, dtype=bool)))
            b["offset"] = np.concatenate((b["offset"], len(b["edges"]) + extra["offset"][1:]))
            b["edges"] = np.concatenate((b["edges"], extra["edges"]))
        self.edges = [
            f.m.local_edges(b["edges"][i:j])
            for i, j in zip(b["offset"][:-1], b["offset"][1:], strict=True)
        ]
        self.units = t.units(b["opening"], b["scheduled"], self.horizons, False)
        self.n = len(self.age)
        self.sha = d.c.w.pc.signature([self.previous, summary["sha256"], "equal-exposure-v1"])
        if not inspection and (
            self.town.sum() != 216
            or not np.array_equal(
                np.unique(self.age[self.town], return_counts=True)[1], [72, 72, 72]
            )
        ):
            raise ValueError("unmatched training counts")

    def supervision(self, curriculum):
        if self.inspection:
            raise ValueError("inspection cannot be fitted")
        return (self.deltas()[:, self.slots(curriculum)] / self.reference).astype(
            np.float32
        ), self.reference

    def pairs(self, age):
        b = self.data
        eligible = self.town & (self.age == age)
        fixed = np.flatnonzero(eligible & ~b["switched"])
        changed = np.flatnonzero(eligible & b["switched"])
        if (
            not self.inspection
            or len(fixed) != 36
            or not np.array_equal(b["key"][fixed], b["key"][changed])
        ):
            raise ValueError("unpaired histories")
        same = np.array(
            [
                np.array_equal(b["state"][i], b["state"][j])
                and np.array_equal(b["request"][i], b["request"][j])
                and np.array_equal(self.edges[i].endpoints, self.edges[j].endpoints)
                for i, j in zip(fixed, changed, strict=True)
            ]
        )
        return fixed, changed, same


def jobs():
    return [run for run in predict.runs(False) if run.variant == "full"]


def train(path, out, part, parts):
    panel = Rolling(out, False)
    runs = jobs()
    for run in runs[part::parts]:
        fit = f.fit if run.kind in f.m.ARCHES else ctl.fit
        fit(panel, path / "fits" / "revisit", run)


def forecast(panel, model):
    values = []
    b = panel.data
    for i in range(0, panel.n, 8):
        sl = slice(i, i + 8)
        x = f.m.assemble(b["state"][sl], b["request"][sl])
        values.append(model.score(x, panel.edges[sl]))
    result = np.concatenate(values)
    for age in (0, 2, 4):
        i, j, same = panel.pairs(age)
        np.testing.assert_allclose(result[i[same]], result[j[same]], rtol=1e-5, atol=1e-5)
        result[j[same]] = result[i[same]]
    return result


def evaluate(path, out, part, parts):
    inspection = Rolling(out, True)
    train = Rolling(out, False)
    directory = path / "predictions" / "revisit"
    directory.mkdir(parents=True, exist_ok=True)
    jobs_here = [(name, run) for run in jobs() for name in ("decision", "revisit")]
    for name, run in jobs_here[part::parts]:
        model = predict.Frozen(
            path / "fits" / name, run, train.previous if name == "decision" else train.sha
        )
        if not np.array_equal(model.scale, train.reference):
            raise ValueError("changed target scale")
        values = forecast(inspection, model)
        np.savez(
            directory / (name + "-" + run.name + ".npz"),
            z=values,
            inspection=inspection.sha,
            fit=model.meta["sha256"],
        )
        print(name, run.name, flush=True)


def difference(raw, estimated, baseline, changed, k, same=None):
    ix = t.INDEX[k]
    if same is None:
        same = slice(None)
    return score.detailed_effect(
        (raw[changed, :, ix] - raw[baseline, :, ix])[same],
        (estimated[changed, :, ix] - estimated[baseline, :, ix])[same],
        t.MATERIAL[k],
    )


def effects(panel, z, scaled, scale, pairs):
    b = panel.data
    result = []
    for h in range(len(panel.horizons)):
        est = t.invert(
            z[:, :, h : h + 1], b["opening"], panel.units[:, h : h + 1], scale[h : h + 1]
        )[:, :, 0]
        y = b["y"][:, :, h]
        forecast = z[:, :, h]
        origin = scaled[:, :, h]

        def subset(ix, origin=origin, forecast=forecast, y=y, est=est):
            summary = score.stats(origin[ix], forecast[ix], y[ix], est[ix], detail=True)
            summary.pop("field")
            return summary

        rows = {"maps": subset(~panel.town)}
        for age, (left, right, _) in pairs.items():
            same = b["hashes"][left] == b["hashes"][right]
            rows[str(age)] = dict(
                stable=subset(left),
                switch=subset(right),
                unchangedRequests=int(same.sum()),
                fixedRequest={
                    k: difference(y, est, left, right, k, same)
                    for k in ("foodIn", "foodOut", "food", "people", "welfare", "trades")
                },
                surprise={
                    k: difference(y, est, left, right, k)
                    for k in ("foodIn", "foodOut", "food", "people", "welfare", "trades")
                },
            )
        result.append(rows)
    return result


def summarize(path, out):
    inspection = Rolling(out, True)
    train = Rolling(out, False)
    directory = path / "predictions" / "revisit"
    pairs = {age: inspection.pairs(age) for age in (0, 2, 4)}
    repeated = {age: int(z.sum()) for age, (_, _, z) in pairs.items()}
    scaled = inspection.deltas() / train.reference
    results = {}
    metadata = {}
    for name in ("decision", "revisit"):

        def read(run, source=name):
            info = json.loads((path / "fits" / source / (run.name + ".json")).read_text())
            if source == "revisit":
                metadata[run.name] = info
            with np.load(directory / (source + "-" + run.name + ".npz"), allow_pickle=False) as row:
                if row["fit"] != info["sha256"] or row["inspection"] != inspection.sha:
                    raise ValueError("stale score")
                return row["z"]

        scores = {}
        for run in [*jobs(), *predict.paired(False)]:
            if run.kind == predict.MEAN:
                a, b = (read(f.Run(k, run.curriculum, run.seed)) for k in ("graph", "transformer"))
                z = (a + b) * 0.5
            else:
                z = read(run)
                if name == "decision":
                    with np.load(
                        path / "predictions" / "decision" / (run.name + ".npz"), allow_pickle=False
                    ) as previous:
                        np.testing.assert_allclose(
                            z[: inspection.initial], previous["z"], rtol=1e-5, atol=1e-5
                        )
            scores[run.name] = effects(inspection, z, scaled, train.reference, pairs)
        results[name] = scores
    d.c.dump(
        out / "revisit-scores.json.gz",
        dict(
            fit=train.sha,
            inspection=inspection.sha,
            sameInput=repeated,
            results=results,
            metadata=metadata,
        ),
    )
    print("same-input pairs", repeated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--mode", choices=("train", "predict", "score"), required=True)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    f.setup()
    if args.mode == "score":
        summarize(args.path, args.out)
    else:
        (train if args.mode == "train" else evaluate)(args.path, args.out, args.part, args.parts)
