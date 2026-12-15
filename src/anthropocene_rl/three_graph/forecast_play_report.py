"""Matched population trajectories, opening selections and delivered work in forecast play."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import economic_play_report as production
from . import forecast_openings as opening

f, wr = opening.f, opening.wr
w = f.w
CONDITIONS = opening.TREATMENTS
GROUPS = tuple(dict.fromkeys(map(wr.controller, f.POLICIES)))
KEY = "forecast-play"
ORDERS = ("sample", "max")
PAIRS = (
    ("linked", "muted"),
    ("linked", "preview"),
    ("linked", "plain"),
    ("preview", "ledger"),
    ("preview", "outlook"),
    ("preview", "plain"),
    ("ledger", "plain"),
    ("outlook", "plain"),
)
MEASURES = (
    "first_relative",
    "relative_population",
    "relative_person_years",
    "coverage",
    "welfare",
    "deaths_per_k",
    "births_per_k",
    "away",
    "trades",
    "project_turns",
    "maintenance_turns",
    "years",
)


def contrasts():
    for arm in f.p.ARMS:
        for rule in ORDERS:
            for a, b in PAIRS:
                yield f"{rule}_{arm}_{a}", f"{rule}_{arm}_{b}"
        for k in f.VARIANTS:
            yield f"max_{arm}_{k}", f"sample_{arm}_{k}"
        yield f"cost_{arm}_linked", f"max_{arm}_linked"


def metadata(row, source, *, methods=f.POLICIES):
    """Check acquisition and decision records even after the common first frame."""
    if source not in CONDITIONS or row["name"] not in methods:
        raise ValueError("unknown controller")
    who = row["name"]
    sample = who.startswith("sample_") or who == "uniform"
    counters = Counter()
    for step in row["log"]:
        for m in step["metadata"].values():
            n, j, ties = m["choices"], m["index"], m["tied"]
            prob, top = m["probability"], m["top_mass"]
            if (
                m.get("profile", f.FOLDER) != source
                or not 0 < m["original"] <= min(n, len(w.lc.PROFILES))
                or not 0 <= j < n <= f.LIMIT
                or not 0 < ties <= n
                or not 0 <= m["reference"] < n
                or m["queries"] < 0
                or m["source"] not in ("template", *f.d.SLOTS)
                or len(bytes.fromhex(m["menu"])) != 32
                or not 0 < prob <= 1
                or not 0 < top <= 1 + 1e-12
                or not isinstance(m["maximum"], bool)
                or (m["maximum"] and abs(top - ties * prob) > 1e-10)
                or (not m["maximum"] and (not sample or prob > top / ties + 1e-12))
                or (not sample and abs(top - 1) > 1e-12)
                or (who == "uniform" and (ties != n or abs(prob - 1 / n) > 1e-12))
            ):
                raise ValueError("invalid forecast choice trace")
            counters.update(
                owners=1,
                options=n,
                estimates=m["queries"],
                no_plan=int(m["queries"] == 0),
                from_original=int(j < m["original"]),
                continuation=int(j == m["reference"]),
                top=int(m["maximum"]),
                multiple=int(ties > 1),
                expected_top=top,
            )
            counters["source/" + m["source"]] += 1
    return counters


def series(row):
    # The native ledger includes births and deaths after migration and fission.
    initial = row["origin"]["initial"]["people"]
    events = row["intervals"]
    return initial + np.cumsum([q["births"] - q["deaths"] for q in events])


def outcomes(row, native):
    totals = wr.totals(row)
    actual = series(row)
    target = series(native)
    if min(target) <= 0 or not len(actual):
        raise ValueError("missing native or first result")
    if len(actual) < len(target):
        if actual[-1] != 0:
            raise ValueError("unresolved interval")
        actual = np.pad(actual, (0, len(target) - len(actual)))
    ratios = actual / target
    totals.update(
        first_relative=float(ratios[0]),
        relative_population=float(ratios[-1]),
        relative_person_years=totals["person_years"] / wr.totals(native)["person_years"],
        **production.investments(row),
        **{f"step_{i}": float(v) for i, v in enumerate(ratios, 1)},
    )
    return totals


def average(records):
    return {k: round(float(np.mean([x[k] for x in records])), 8) for k in records[0]}


def summarize(rows, source, base):
    result = wr.summary(
        [*base, *rows], methods=["native", *f.POLICIES], menus=f.POLICIES, max_choices=f.LIMIT
    )
    # Historical deployment summaries normalize by realized years. Preserve
    # the statistic under a distinct label from the cumulative paired metric.
    for section in (
        result["individual"],
        result["mean"],
        *result["age"].values(),
        *result["shape"].values(),
    ):
        for record in section.values():
            record["relative_mean_population"] = record.pop("relative_exposure")
    activity = defaultdict(Counter)
    for row in rows:
        activity[wr.controller(row["name"])].update(metadata(row, source))
    result["decisions"] = {k: dict(c) for k, c in activity.items()}
    result["activity"]["forecasts"] = sum(c["estimates"] for c in activity.values())
    return result


def paired(values, a, b, roots):
    variants = ("",) if a in f.CONTROLS else tuple(f"-{s}" for s in f.p.SEEDS)
    if (a in f.CONTROLS) != (b in f.CONTROLS):
        raise ValueError("incompatible pairing")
    left, right = values
    diffs = np.array(
        [
            [
                [
                    left[origin, a + suffix][metric] - right[origin, b + suffix][metric]
                    for metric in MEASURES
                ]
                for origin in roots
            ]
            for suffix in variants
        ]
    )
    return dict(
        mean=diffs.mean((0, 1)).round(8).tolist(),
        per_fit=diffs.mean(1).round(8).tolist(),
        per_start=diffs.mean(0).round(8).tolist(),
        gain=(diffs > 0).sum((0, 1)).tolist(),
        loss=(diffs < 0).sum((0, 1)).tolist(),
        population=diffs[..., MEASURES.index("relative_population")].round(8).tolist(),
    )


def joint(records, base, roots):
    if not roots:
        raise ValueError("no matched opening")
    ref = {production.origin(v): v for v in base}
    results = dict(native=average([outcomes(ref[k], ref[k]) for k in roots]))
    all_values = []
    for source in CONDITIONS:
        values, extra, labor = {}, defaultdict(list), defaultdict(list)
        for row in records[source]:
            origin = production.origin(row)
            if origin not in roots:
                continue
            if row["failure"] is not None:
                raise ValueError("failed branch in matched set")
            key = wr.controller(row["name"])
            value = outcomes(row, ref[origin])
            values[origin, row["name"]] = value
            extra[key].append(value)
            labor[key].append(production.a.labor(row))
        all_values.append(values)
        results[source] = dict(
            results={k: average(v) for k, v in extra.items()},
            labor={k: average(v) for k, v in labor.items()},
            changes={
                a + " minus " + b: paired((values, values), a, b, roots) for a, b in contrasts()
            },
        )
    results["anchored_minus_original"] = {k: paired(all_values[::-1], k, k, roots) for k in GROUPS}
    return results


def summary(records, earlier, table, scores):
    native = [r for r in earlier if r["name"] == "native"]
    opening.validate(table, scores)
    doc = {source: summarize(records[source], source, native) for source in CONDITIONS}
    common = [k for k in wr.ORIGINS if all(k in doc[m]["complete"] for m in CONDITIONS)]
    doc.update(matched=common, fields=list(MEASURES), paired=joint(records, native, common))
    bykey = {
        (production.origin(z), source, z["name"]): z
        for source in CONDITIONS
        for z in records[source]
    }
    for root in table:
        k, source = opening.indices(root)
        if any(
            root["origin"] != bykey[k, source, name]["origin"]
            or root["build"] != bykey[k, source, name]["build"]
            for name in f.POLICIES
        ):
            raise ValueError("frozen scores belong to a different opening")
    checked, unavailable = 0, 0
    for key, prepared in opening.emit(table, scores):
        row = bykey[key]
        if not row["log"] and not row["failure"].get("requests"):
            unavailable += 1
            continue
        opening.check(row, key[1], prepared)
        checked += 1
    doc["replayed"] = checked
    doc["unavailable"] = unavailable
    return doc


def files(out):
    return [
        out / "wego.json.gz",
        out / "preview.json",
        *[out / (k + ".json.gz") for k in CONDITIONS],
        out / (opening.KEY + ".json.gz"),
        out / (opening.KEY + ".npz"),
    ]


def replay(out):
    records = {k: wr.load(out / (k + ".json.gz")) for k in CONDITIONS}
    doc = summary(records, wr.load(out / "wego.json.gz"), *opening.read(out))
    doc["sources"] = {k.name: f.r.checksum(k) for k in files(out)}
    return doc


def publish(path, out):
    fit = path.parent / "reviewed"
    previous = json.loads((out / "preview.json").read_text())["sha256"]
    if any(f.r.checksum(fit / filename) != digest for filename, digest in previous.items()):
        raise ValueError("different frozen weights or estimates")
    for source in CONDITIONS:
        files = []
        for shape, t in wr.ORIGINS:
            for method in f.POLICIES:
                row = json.loads((path / source / f"{shape}-{t}-{method}.json").read_text())
                if (production.origin(row), row["name"]) != ((shape, t), method):
                    raise ValueError("misfiled deployment")
                files.append(row)
        summarize(
            files, source, [v for v in wr.load(out / "wego.json.gz") if v["name"] == "native"]
        )
        with (
            (out / (source + ".json.gz")).open("xb") as file,
            gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as archive,
        ):
            for row in files:
                archive.write(
                    (
                        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    ).encode()
                )
    wr.r.write(out / (KEY + ".json"), replay(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=wr.r.OUTPUT)
    args = parser.parse_args()
    publish(args.path, args.out)
