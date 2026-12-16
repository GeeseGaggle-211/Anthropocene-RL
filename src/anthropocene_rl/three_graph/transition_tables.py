"""Export per-fit comparisons and cross-check the public population and score archives."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from . import transition_live_report as live
from . import transition_score as report

f = report.f
d = f.data
read = d.c.read


def table(path, rows):
    def value(item):
        return format(item, ".10g") if isinstance(item, float) else item

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: value(v) for k, v in row.items()})


def eq(left, right):
    if left.keys() != right.keys():
        raise ValueError("different keys")
    for k, x in left.items():
        if x == right[k] or (
            isinstance(x, float) and math.isclose(x, right[k], rel_tol=1e-6, abs_tol=1e-6)
        ):
            continue
        raise ValueError(f"discrepancy at {k}: {x} / {right[k]}")


def load(out, physical):
    name = f.study(physical)
    panel = f.Panel(out, physical, True)
    results = read(out / (name + "-scores.json.gz"))
    aligned = read(out / (name + "-alignment.json.gz"))
    if (
        results["inputs"] != [read(out / (name + "-fit.json.gz"))["sha256"], panel.sha]
        or aligned["inspection"] != panel.sha
    ):
        raise ValueError("inconsistent sources")
    baseline = read(out / (name + "-fit.json.gz"))["openings"]
    if any(v["key"].startswith("83-") for v in baseline):
        raise ValueError("inspection in training")
    population = out / (name + "-people.npz")
    if d.digest(population) != results["population"] or set(aligned["results"]) != set(
        results["results"]
    ):
        raise ValueError("unpaired forecasts")
    with np.load(population, allow_pickle=False) as store:
        values = dict(store)
    return panel, results, aligned, values


def presentation(raw, alignment):
    delivery = raw["peopleEffect"]
    choice = raw["populationChoice"]
    return dict(
        owners=raw["owners"],
        observed=raw["rows"],
        state_mae=raw["state"],
        effect_mae=raw["effect"],
        zero_effect_mae=alignment["all"]["zero"],
        shuffled_effect_mae=alignment["all"]["shuffled"],
        population_mae=raw["people"],
        response_mae=delivery["error"],
        response_active=delivery["active"],
        response_correct=delivery["correct"],
        response_ties=delivery["tied"],
        direction=delivery["direction"],
        complete_menus=choice["n"],
        regret=choice.get("regret"),
        hold_regret=choice.get("reference"),
        random_regret=choice.get("uniform"),
        better_than_hold=choice.get("better"),
        worse_than_hold=choice.get("worse"),
        retrieve=alignment["retrieval"]["all"],
        distinct_price_pairs=alignment["retrieval"]["nChanged"],
        price_retrieval=alignment["retrieval"]["changedPrices"],
    )


def by_size(keys, initial, y, z):
    """Separate the value of an average opening from the value of a resident-weighted opening."""
    if not np.isfinite(z).all() or not np.isfinite(initial).all() or min(initial) <= 0:
        raise ValueError("invalid starting population or forecast")
    chosen = z.argmax(1)
    full = np.isfinite(y).all(1)
    best = y.max(1)
    loss = best - y[np.arange(len(best)), chosen]
    ref = best - y[:, 0]
    uniform = best - y.mean(1)
    for key in ["all", *np.unique(keys)]:
        eligible = full if key == "all" else full & (keys == key)
        if not eligible.any():
            continue
        sizes = initial[eligible]
        regret = loss[eligible]
        yield dict(
            origin=key,
            n=len(regret),
            opening=int(sizes.sum()),
            people_missed=report.mean(regret),
            per_100=report.mean(100 * regret / sizes),
            per_100_pooled=float(100 * regret.sum() / sizes.sum()),
            hold_per_100=report.mean(100 * ref[eligible] / sizes),
            uniform_per_100=report.mean(100 * uniform[eligible] / sizes),
        )


def verify(out, physical, sizes=None):
    panel, results, aligned, values = load(out, physical)
    if not physical:
        subset = report.d.c.read(out / "unilateral.json.gz")
        if (
            d.digest(out / "unilateral.npz") != subset["sha256"]
            or subset["inspection"] != panel.sha
        ):
            raise ValueError("different isolates")
        with np.load(out / "unilateral.npz") as archive:
            single = dict(archive)
    rows = []
    b = panel.data
    scaled = panel.deltas()[:, :, :, 0] / np.asarray(results["scale"])[:, 0]
    for tag, result in results["results"].items():
        setup = result["run"]
        if len(result["values"]) != (1 if setup["variant"] == "next" else len(panel.horizons)):
            raise ValueError("untrained horizon")
        for j, entry in enumerate(result["values"]):
            unit = panel.units[:, j, 0][:, None]
            baseline = b["opening"][:, 0][:, None]
            z = values[tag][:, :, j]
            if sizes is not None:
                ix = ~panel.town
                keys = np.array([k.rsplit("-", 1)[0] for k in b["key"][ix]])
                strata = by_size(keys, b["opening"][ix, 0], b["y"][ix, :, j, 0], z[ix])
                sizes.extend(
                    dict(**setup, horizon=panel.horizons[j], unit=results["units"], **r)
                    for r in strata
                )
            raw = unit * np.sinh(
                np.clip(
                    z * np.float64(results["scale"][j][0]) + np.arcsinh(baseline / unit),
                    -30.0,
                    30.0,
                )
            )
            raw = np.maximum(0.0, raw)
            cross = aligned["results"][tag][j]
            samples = [
                (key, mask, b["y"][mask, :, j, 0], entry[key])
                for key, mask in report.cohorts(panel)
                if key in ("maps", "towns", "switched")
            ]
            if not physical and "single" in cross:
                ix = single["index"]
                samples += [
                    ("single", ix, single["y"][:, :, j, 0], cross["soloState"]),
                    ("jointMatched", ix, b["y"][ix, :, j, 0], cross["matchedState"]),
                ]
            for key, ix, y, summary in samples:
                eq(summary["populationChoice"], report.ranking(y, z[ix]))
                eq(
                    summary["peopleEffect"],
                    report.detailed_effect(report.diff(y), report.diff(raw[ix]), 1.0),
                )
                if not math.isclose(
                    summary["effect"], cross[key]["all"]["aligned"], rel_tol=1e-5, abs_tol=1e-7
                ):
                    raise ValueError("changed contrast")
                if key != "single":
                    err = report.mean(np.abs(scaled[ix, :, j] - z[ix]))
                    if abs(err - summary["field"]["people"]["state"]) > 1e-6:
                        raise ValueError("changed normalization")
                rows.append(
                    dict(
                        **setup,
                        horizon=panel.horizons[j],
                        unit=results["units"],
                        cohort=key,
                        **presentation(summary, cross[key]),
                    )
                )
    return rows


def deployment(out):
    study = json.loads((out / "live.json").read_text())
    records = out / "live-ledgers.json.gz"
    if d.digest(records) != study["sha256"]:
        raise ValueError("deployment log checksum")
    raw = read(records)
    rows = []
    for method, worlds in study["worlds"].items():
        for key, row in worlds.items():
            if raw[key + "/" + method]["weights"] != row["weights"]:
                raise ValueError("live weights")
            compare = study["worlds"]["native"][key]
            success = compare["complete"] and row["complete"]
            rows.append(
                dict(
                    method=method,
                    start=key,
                    complete=int(success),
                    decisions=len(row["intervals"]),
                    years=row["calendar"],
                    initial=row["initial"],
                    closing=row["final"],
                    native=compare["final"],
                    ratio=row["final"] / compare["final"] if success else None,
                    welfare=row["welfare"],
                    native_welfare=compare["welfare"],
                    births=row["actual"].get("births", 0),
                    deaths=row["actual"].get("deaths", 0),
                    fissions=row["actual"].get("splits", 0),
                    trade_receipts=row["actual"].get("trades", 0),
                )
            )
        eq(study["pairs"][method]["native"], live.compare(worlds, study["worlds"]["native"]))
    return rows


def public_estimates(out):
    """Magnitude bands are decision advice. Compare them to eventual quantities separately."""
    panel = f.Panel(out, False, True)
    b = panel.data
    row = f.r.IX["Food"]
    forecast = np.sinh(b["request"][:, :, row, f.r.ORDER :].astype(np.float64))
    present = forecast[:, :, 8] > 0.5
    results = {}
    for cohort, mask in report.cohorts(panel):
        if cohort not in ("towns", "maps", "native", "visited"):
            continue
        rows = {}
        for field, j in (("produced", 0), ("food", 6)):
            actual = b["y"][mask, :, 0, f.t.INDEX[field]]
            low, high = forecast[mask, :, j], forecast[mask, :, j + 1]
            valid = present[mask] & np.isfinite(actual)
            mid = np.where(valid, (low + high) / 2, np.nan)
            covered = valid & (actual >= low * (1 - 1e-5)) & (actual <= high * (1 + 1e-5))
            rows[field] = dict(
                n=int(valid.sum()),
                inBand=int(covered.sum()),
                midpointError=report.mean(np.abs(mid - actual)),
                effects=report.detailed_effect(report.diff(actual), report.diff(mid), 1.0),
            )
        results[cohort] = rows
    (out / "public-food.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")


def hidden(left, right):
    """Equal-weight pair. One prediction and one choice must serve both futures."""
    if (
        left.shape != right.shape
        or left.ndim != 2
        or not np.isfinite(left).all()
        or not np.isfinite(right).all()
    ):
        raise ValueError("require complete paired outcomes")
    center = (left + right) * 0.5
    aware = (left.max(1) + right.max(1)) * 0.5
    regret = aware - center.max(1)
    return dict(
        changed=int((left != right).sum()),
        mae=report.mean(np.abs(left - right) * 0.5),
        effectMAE=report.mean(np.abs(report.diff(left) - report.diff(right)) * 0.5),
        regret=report.mean(regret),
        distinctOptima=int((regret > 1e-8).sum()),
    )


def limits(out):
    panel = f.Panel(out, False, True)
    b = panel.data
    a, z = panel.town & ~b["switched"], b["switched"]
    for k in ("key", "state", "request", "hashes", "scheduled", "opening"):
        np.testing.assert_equal(b[k][a], b[k][z])
    for i, j in zip(np.flatnonzero(a), np.flatnonzero(z), strict=True):
        np.testing.assert_equal(panel.edges[i].endpoints, panel.edges[j].endpoints)
    floors = {}
    for key in ("people", "food", "foodIn", "foodOut", "trades"):
        values = b["y"][:, :, :, report.t.INDEX[key]]
        floors[key] = [hidden(values[a, :, h], values[z, :, h]) for h in range(len(panel.horizons))]
    (out / "unannounced.json").write_text(
        json.dumps(
            dict(source=panel.sha, pairs=int(a.sum()), horizons=panel.horizons, limits=floors),
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )


def export(out):
    sizes = []
    scores = [row for physical in (False, True) for row in verify(out, physical, sizes)]
    deployed = deployment(out)
    table(out / "comparison.csv", scores)
    table(out / "map-origins.csv", sizes)
    table(out / "deployments.csv", deployed)
    public_estimates(out)
    limits(out)
    print(len(scores), "comparisons,", len(deployed), "deployments verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    args = parser.parse_args()
    export(args.out)
