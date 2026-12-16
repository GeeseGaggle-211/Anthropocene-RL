"""Separate past seller repricing, the buyer's own bid and an unannounced reversion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import transition_score as score
from . import transition_supplier_fit as study
from . import transition_tables as tables

f, d, t, c, predict = study.f, study.d, study.t, study.c, study.predict
FIXED = study.data.FIXED
BASE = study.data.BASE
IX = t.INDEX["foodIn"]
H = c.HORIZONS


def paired(condition, path, train, b, meta):
    directory = path / "fits" / study.tag(condition)

    def load(run):
        file = path / "predictions" / study.tag(condition) / (run.name + ".npz")
        spec = json.loads((directory / (run.name + ".json")).read_text())
        with np.load(file, allow_pickle=False) as bundle:
            if (
                bundle["inspection"] != b
                or bundle["fit"] != spec["sha256"]
                or not f.complete(directory, run, train.sha)
            ):
                raise ValueError("different training result")
            meta[run.name] = spec
            return bundle["towns"], bundle["maps"]

    for run in study.runs():
        yield run.name, *load(run)
    for seed in f.SEEDS:
        left = load(f.Run("graph", "varied", seed))
        right = load(f.Run("transformer", "varied", seed))
        yield (
            f.Run(predict.MEAN, "varied", seed).name,
            *(0.5 * (x + y) for x, y in zip(left, right, strict=True)),
        )


def grid_pairs(b, grid):
    def indices(a, current, back=0):
        take = np.flatnonzero((b["config"] == [grid, a, current, back]).all(1))
        if len(take) != 36:
            raise ValueError("missing opening")
        return take

    for a, label in enumerate(("rise", "fall")):
        fixed = indices(a, a)
        changed = indices(a, 1 - a)
        reverse = indices(a, 1 - a, 1)
        for j in (changed, reverse):
            np.testing.assert_equal(b["key"][fixed], b["key"][j])
        np.testing.assert_equal(b["hashes"][changed], b["hashes"][reverse])
        for key in ("state", "request", "receipts"):
            np.testing.assert_equal(b[key][changed], b[key][reverse])
        yield label, fixed, changed, reverse


def matched(b, i, j):
    same = b["hashes"][i, FIXED] == b["hashes"][j, FIXED]
    same &= same[:, :1].copy()
    return same


def change(y, z):
    keep = np.isfinite(y)
    active = keep & (abs(y) >= 1)
    up = keep & (y >= 1)
    down = keep & (y <= -1)
    return dict(
        **score.detailed_effect(y, z, 1),
        positive=int(up.sum()),
        negative=int(down.sum()),
        activeError=score.mean(abs(z - y)[active]),
        upCorrect=int((up & (z > 1e-7)).sum()),
        downCorrect=int((down & (z < -1e-7)).sum()),
    )


def price_effect(y, z):
    return change(y[:, 2] - y[:, 1], z[:, 2] - z[:, 1])


def trade(b, forecast):
    actual = b["y"][:, :, :, IX]
    result = []
    for g, _ in enumerate(study.sup.GRIDS):
        groups = {}
        for direction, i, j, k in grid_pairs(b, g):
            np.testing.assert_equal(forecast[j], forecast[k])
            same = matched(b, i, j)
            values = []
            for h in range(len(H)):
                y, z = actual[:, :, h], forecast[:, :, h]
                diff = y[j] - y[i]
                response = z[j] - z[i]
                full = y[j, FIXED]
                posted = z[j, FIXED]
                future = y[k, FIXED]
                baseline = y[i, FIXED]
                valid = np.isfinite(full) & np.isfinite(future)
                error = (np.abs(future - posted) + np.abs(full - posted)) / 2
                values.append(
                    dict(
                        towns=int(same.any(1).sum()),
                        identical=change(diff[:, FIXED][same], response[:, FIXED][same]),
                        adaptive=change(diff[:, BASE], response[:, BASE]),
                        keepLevel=score.mean(np.abs(baseline - z[i, FIXED])[same]),
                        changeLevel=score.mean(np.abs(full - posted)[same]),
                        buyer=price_effect(full, posted),
                        buyerStable=price_effect(baseline, z[i, FIXED]),
                        buyerReversal=price_effect(future, z[k, FIXED]),
                        surprise=change(future - full, z[k, FIXED] - posted),
                        surpriseLowerBound=score.mean(np.abs(future - full)[valid] * 0.5),
                        surpriseMAE=score.mean(error[valid]),
                    )
                )
            groups[direction] = values
        result.append(groups)
    return result


def combine(b, horizon_index, key):
    # The two contrasts share no initial seller price. Keep the actual order counts.
    selected = [group[horizon_index][key] for group in b.values()]
    observed = sum(v["n"] for v in selected)
    active = sum(v["active"] for v in selected)
    return dict(
        n=observed,
        active=active,
        positive=sum(v["positive"] for v in selected),
        negative=sum(v["negative"] for v in selected),
        mae=sum((v["error"] or 0) * v["n"] for v in selected) / observed if observed else None,
        size=sum((v["size"] or 0) * v["n"] for v in selected) / observed if observed else None,
        direction=sum(v["correct"] for v in selected) / active if active else None,
    )


def metrics(y, opening, units, z, scale):
    actual = t.invert(z, opening, units, scale)
    truth = t.changes(y, opening, units) / scale
    return [
        score.stats(truth[:, :, j], z[:, :, j], y[:, :, j], actual[:, :, j]) for j in range(len(H))
    ]


def rows(results):
    table = []
    for condition, scores in results.items():
        for name, metric in scores.items():
            for grid, prices in enumerate(study.sup.GRIDS):
                for h, distance in enumerate(H):
                    groups = metric["trade"][grid]
                    summary = dict(
                        condition=condition,
                        model=name,
                        price_low=prices[0],
                        price_high=prices[1],
                        horizon=distance,
                    )
                    for label in (
                        "identical",
                        "adaptive",
                        "buyer",
                        "buyerStable",
                        "buyerReversal",
                        "surprise",
                    ):
                        summary.update(
                            {label + "_" + k: v for k, v in combine(groups, h, label).items()}
                        )
                    for key, group in (
                        ("maps", metric.get("maps")),
                        ("pooled_towns", metric.get("towns")),
                        ("grid_towns", metric["byGrid"][grid] if "byGrid" in metric else None),
                    ):
                        values = group[h] if group else {}
                        for n in ("state", "effect"):
                            summary[key + "_" + n] = values.get(n)
                        summary[key + "_regret"] = values.get("populationChoice", {}).get("regret")
                    table.append(summary)
    return table


def calculate(path, out):
    maps = f.Panel(out, False, True)
    b, checksum = study.data.load(out, maps)
    i = b["map_index"]
    w = maps.data
    units = t.units(b["initial"], b["scheduled"], H, False)
    responses = {}
    results = {}
    evidence = {}
    # Assessment of ordinary town choices excludes the extra hidden-future copies.
    keep = b["config"][:, 3] == 0

    def towns(z):
        def selection(mask):
            return metrics(b["y"][mask, BASE], b["initial"][mask], units[mask], z[mask, BASE], rms)

        return dict(
            towns=selection(keep),
            byGrid=[
                selection(keep & (b["config"][:, 0] == g)) for g in range(len(study.sup.GRIDS))
            ],
        )

    for condition in study.CONDITIONS:
        training = study.Panel(out, condition)
        rms = training.reference
        meta = {}
        batch = {}
        for seed in f.SEEDS:
            draw = training.samples(seed)[:, -4:] - training.map_count
            exposure = training.schedules[draw]
            batch[seed] = dict(
                changes=int((exposure[..., 1] != exposure[..., 2]).sum()),
                currentHigh=int(exposure[..., 2].sum()),
                menus=draw.size,
            )
        evidence[condition] = dict(sha=training.sha, metadata=meta, batches=batch)
        results[condition] = {}
        for name, z, z0 in paired(condition, path, training, checksum, meta):
            forecast = t.invert(z, b["initial"], units, rms)[:, :, :, IX]
            results[condition][name] = dict(
                **towns(z),
                maps=metrics(w["y"][i], w["opening"][i], maps.units[i], z0, rms),
                trade=trade(b, forecast),
            )
            responses[condition + "/" + name] = forecast
        del training
        print(condition, len(results[condition]), flush=True)
    empty = np.zeros_like(z)
    results["common"] = {
        "persistence": dict(
            **towns(empty),
            maps=metrics(w["y"][i], w["opening"][i], maps.units[i], np.zeros_like(z0), rms),
            trade=trade(b, np.zeros_like(forecast)),
        )
    }
    lag = np.broadcast_to(
        b["receipts"][:, study.data.FOOD, 0, None, None] * np.asarray(H), forecast.shape
    )
    results["common"]["lastReceipt"] = dict(trade=trade(b, lag))
    target = out / "supplier-incoming.npz"
    np.savez_compressed(target, **responses)
    c.dump(
        out / "supplier-scores.json.gz",
        dict(
            inspection=checksum,
            scale=rms.tolist(),
            forecasts=d.digest(target),
            horizons=H,
            fit=evidence,
            results=results,
        ),
    )
    tables.table(out / "supplier.csv", rows(results))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    args = a.parse_args()
    calculate(args.path, args.out)
