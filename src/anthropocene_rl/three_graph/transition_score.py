"""Score changes, paired effects and whole-menu decisions without filtering on future success."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import transition_predict as predict

f = predict.f
t = f.t
p = f.p
d = f.data


def mean(x):
    a = np.asarray(x)
    valid = np.isfinite(a)
    return None if not valid.any() else float(a[valid].mean())


def detailed_effect(real, est, threshold):
    valid = np.isfinite(real) & np.isfinite(est)
    active = valid & (np.abs(real) >= threshold)
    ties = np.abs(est) <= 1e-7
    right = active & ~ties & (np.sign(real) == np.sign(est))
    return dict(
        n=int(valid.sum()),
        active=int(active.sum()),
        correct=int(right.sum()),
        tied=int((ties & active).sum()),
        direction=mean(right[active]),
        error=mean(np.abs(real[valid] - est[valid])),
        size=mean(np.abs(real[valid])),
        predicted=mean(np.abs(est[valid])),
        quietResponse=mean(np.abs(est[valid & ~active])),
    )


def ranking(y, estimate):
    if not np.isfinite(estimate).all():
        raise ValueError("nonfinite prediction")
    # Select first, then require a complete menu for regret. No hindsight restriction.
    chosen = np.argmax(estimate, axis=1)
    full = np.isfinite(y).all(1)
    if not full.any():
        return dict(n=0)
    rows = np.flatnonzero(full)
    optimum = y[full].max(1)
    regret = optimum - y[rows, chosen[full]]
    gap = optimum - y[full].min(1)
    ref = optimum - y[full, 0]
    random = optimum - y[full].mean(1)
    return dict(
        n=len(rows),
        choice=int((gap > 0).sum()),
        best=int((regret == 0).sum()),
        bestWhenActive=int(((regret == 0) & (gap > 0)).sum()),
        held=int((chosen[full] == 0).sum()),
        regret=mean(regret),
        reference=mean(ref),
        uniform=mean(random),
        gain=mean(ref - regret),
        better=int((ref > regret).sum()),
        worse=int((ref < regret).sum()),
        span=mean(gap),
    )


def diff(x):
    return x[:, 1:] - x[:, :1]


def stats(true, forecast, raw, estimate, *, detail=False):
    if not np.isfinite(forecast).all() or not np.isfinite(estimate).all():
        raise ValueError("nonfinite scored outcome")
    absolute = np.abs(true - forecast)
    paired = np.abs(diff(true) - diff(forecast))
    population = t.INDEX["people"]
    result = dict(
        owners=len(true),
        rows=int(np.isfinite(raw[:, :, population]).sum()),
        state=mean(absolute),
        effect=mean(paired),
        stateN=int(np.isfinite(absolute).sum()),
        effectN=int(np.isfinite(paired).sum()),
        people=mean(np.abs(raw[:, :, population] - estimate[:, :, population])),
        populationChoice=ranking(raw[:, :, population], forecast[:, :, population]),
    )
    for k in t.MATERIAL if detail else ("people",):
        j = t.INDEX[k]
        result[k + "Effect"] = detailed_effect(
            diff(raw[:, :, j]), diff(estimate[:, :, j]), t.MATERIAL[k]
        )
    if detail:
        result["field"] = {
            k: dict(
                state=mean(absolute[:, :, j]),
                effect=mean(paired[:, :, j]),
                actual=mean(np.abs(raw[:, :, j] - estimate[:, :, j])),
                n=int(np.isfinite(raw[:, :, j]).sum()),
                observed=mean(raw[:, :, j]),
            )
            for j, k in enumerate(t.TARGETS)
        }
    return result


def cohorts(panel):
    b = panel.data
    worlds = b["world"]
    maps = ~panel.town
    yield "maps", maps
    if panel.town.any():
        yield "towns", panel.town & ~b["switched"]
        yield "switched", b["switched"]
    for name in np.unique(worlds):
        yield name, (worlds == name) & ~b["switched"]
    for history in (*d.c.visits.HISTORIES, "visited"):
        previous = np.char.endswith(b["key"], "-native")
        mask = ~previous if history == "visited" else np.char.endswith(b["key"], "-" + history)
        if (maps & mask).any():
            yield history, maps & mask
    if not panel.physical:
        for date in d.c.visits.DATES:
            ix = np.char.find(b["key"], f"-{date}-") >= 0
            if (ix & maps).any():
                yield f"age{date + 3}", ix & maps


def pair_rows(names):
    for left, right in (
        ("cheap", "dear"),
        ("Farmer", "Herder"),
        ("Farmer", "Fisher"),
        ("Farmer", "Gatherer"),
        ("fields", "pastoral"),
        ("fields", "water"),
        ("capital", "commons"),
        ("hold", "suspend"),
        ("hold", "mixed"),
    ):
        yield (left + "_" + right, names.index(left), names.index(right))


def menu_details(names, raw, estimate, scaled, forecast, hashes):
    pairs = {}
    for pair, i, j in pair_rows(names):
        source = raw[:, j] - raw[:, i]
        result = estimate[:, j] - estimate[:, i]
        out = dict(distinct=int((hashes[:, j] != hashes[:, i]).sum()))
        for k in ("people", "food", "welfare", "foodIn", "foodOut", "trades", "herd", "harvest"):
            out[k] = detailed_effect(source[:, t.INDEX[k]], result[:, t.INDEX[k]], t.MATERIAL[k])
        pairs[pair] = out
    distinct = hashes[:, 1:] != hashes[:, :1]
    delta = diff(scaled) - diff(forecast)
    pairs["alias"] = dict(
        distinct=int(distinct.sum()),
        same=int((~distinct).sum()),
        distinctError=mean(np.abs(delta[distinct])),
        sameError=mean(np.abs(delta[~distinct])),
        peopleAffected=int((np.abs(diff(raw[:, :, 0])[~distinct]) >= 1).sum()),
    )
    for label, group in (
        ("bundles", p.STYLES),
        ("probes", p.PROBES),
        ("single", ("steady/2",)),
        ("crew", p.PROBES[:4]),
    ):
        slots = [0, *(names.index(a) for a in group)]
        pairs[label] = stats(
            scaled[:, slots], forecast[:, slots], raw[:, slots], estimate[:, slots]
        )
    return pairs


def end_metrics(panel, run, z, standardized, scale):
    b = panel.data
    slices = []
    count = 1 if run.variant == "next" else len(panel.horizons)
    if np.isfinite(z[:, :, count:]).any():
        raise ValueError("untrained horizon leaked")
    for j in range(count):
        forecast = z[:, :, j]
        raw = b["y"][:, :, j]
        estimate = t.invert(
            z[:, :, j : j + 1], b["opening"], panel.units[:, j : j + 1], scale[j : j + 1]
        )[:, :, 0]
        true = standardized[:, :, j]
        rows = {}
        for key, indices in cohorts(panel):
            detailed = key in ("maps", "towns", "switched")
            metric = stats(
                true[indices], forecast[indices], raw[indices], estimate[indices], detail=detailed
            )
            if detailed:
                metric["menus"] = menu_details(
                    panel.names,
                    raw[indices],
                    estimate[indices],
                    true[indices],
                    forecast[indices],
                    b["hashes"][indices],
                )
            rows[key] = metric
        slices.append(rows)
    return dict(run=run.__dict__, values=slices)


def support(panel):
    b = panel.data
    summary = {}
    candidates = np.arange(len(panel.names))[None, :]
    for key, choice in cohorts(panel):
        hashes = b["hashes"][choice]
        u = b["request"][choice]
        data = dict(
            owners=int(choice.sum()),
            coordinates=int(hashes.size),
            distinct=sum(len(np.unique(row)) for row in hashes),
            encoded=sum(len(np.unique(row.reshape(len(row), -1), axis=0)) for row in u),
            rotated=int((b["branch"][choice] != candidates).sum()),
            active={
                name: int(np.count_nonzero(hashes[:, j] != hashes[:, 0]))
                for j, name in enumerate(panel.names)
            },
            earliest=float(b["date"][choice].min()),
            latest=float(b["date"][choice].max()),
        )
        times = []
        for j in range(len(panel.horizons)):
            values = b["years"][choice, :, j]
            seen = values[np.isfinite(values)]
            if not len(seen):
                times.append(None)
            else:
                times.append(
                    dict(
                        n=len(seen),
                        minimum=float(seen.min()),
                        median=float(np.median(seen)),
                        maximum=float(seen.max()),
                    )
                )
        summary[key] = dict(**data, elapsed=times)
    return summary


def report(path, out, physical):
    study = f.study(physical)
    panel = f.Panel(out, physical, True)
    training = f.Panel(out, physical, False)
    fit_summary = d.c.read(out / (study + "-fit.json.gz"))
    inspection = d.c.read(out / (study + "-inspection.json.gz"))
    scale = t.standardizer(training.deltas())
    changes = panel.deltas() / scale
    meta = {}
    for run in predict.runs(physical):
        entry = json.loads((path / "fits" / study / (run.name + ".json")).read_text())
        if (
            entry["data"] != training.sha
            or min(np.ravel(entry["holdValid"])) < 1
            or min(np.ravel(entry["valid"])) < 1
        ):
            raise ValueError("untrained quantity")
        meta[run.name] = entry
    rows = {}
    heads = {}
    for run, z, s in predict.results(path, panel):
        if not np.array_equal(scale, s):
            raise ValueError("different scale")
        rows[run.name] = end_metrics(panel, run, z, changes, scale)
        n = len(rows[run.name]["values"])
        heads[run.name] = z[:, :, :n, t.INDEX["people"]]
    save = out / (study + "-people.npz")
    np.savez_compressed(save, **heads)
    artifact = dict(
        horizons=panel.horizons,
        units="years" if physical else "decisions",
        scale=scale.tolist(),
        inputs=[fit_summary["sha256"], inspection["sha256"]],
        population=d.digest(save),
        support=support(panel),
        metadata=meta,
        results=rows,
    )
    d.c.dump(out / (study + "-scores.json.gz"), artifact)
    print(study, len(rows), len(meta), "runs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--calendar", action="store_true")
    args = parser.parse_args()
    report(args.path, args.out, args.calendar)
