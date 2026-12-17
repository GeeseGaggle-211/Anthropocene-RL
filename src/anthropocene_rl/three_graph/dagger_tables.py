"""Flatten the evidence into per-initialization tables. Keep outcome masks and units visible."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from . import dagger_adaptation as adaptation
from . import dagger_gradients as gradients
from . import dagger_inspect as ins

d, c, g = ins.d, ins.c, ins.g
COLUMNS = (
    "n",
    "active",
    "activeHits",
    "state",
    "stateZero",
    "effect",
    "effectZero",
    "effectN",
    "signed",
    "exactDirection",
    "direction",
    "regret",
    "regret100",
    "hold100",
    "uniform100",
    "median100",
    "tail100",
    "worse",
    "better",
    "missed",
    "heldMissed",
    "residents",
)


def write(file, rows):
    it = iter(rows)
    head = next(it)
    with file.open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(head), lineterminator="\n")
        out.writeheader()
        out.writerow(head)
        out.writerows(it)


def verify_rows(file, rows):
    """Match evidence columns, order, masks and numerical values after the CSV round trip."""
    with file.open(newline="", encoding="utf-8") as stream:
        for index, (actual, expected) in enumerate(
            zip(csv.DictReader(stream), rows, strict=True), 2
        ):
            if list(actual) != list(expected):
                raise ValueError(f"different columns in {file}")
            for k, v in expected.items():
                if isinstance(v, float):
                    same = math.isclose(float(actual[k]), v, rel_tol=1e-8, abs_tol=1e-9)
                else:
                    same = actual[k] == ("" if v is None else str(v))
                if not same:
                    raise ValueError(f"different value for {file}, row {index}, {k}")


def model(run):
    arm, kind, seed, wave = run.split("-")
    return dict(training=arm, architecture=kind, initialization=seed, wave=wave)


def metric_rows(panel, name, groups, **context):
    for domain, records in groups.items():
        for horizon, row in records.items():
            weight = row.get("residents")
            yield dict(
                **model(name),
                panel=panel,
                domain=domain,
                decisions=horizon,
                **context,
                **{k: row.get(k) for k in COLUMNS},
                pooled100=100 * row["missed"] / weight if weight else None,
                pooledHold100=100 * row["heldMissed"] / weight if weight else None,
            )


def stages(out, through):
    for wave in range(through + 1):
        primary = c.read(out / f"monitor/wave-{wave}.json.gz")
        yield primary
        if primary["alarms"]:
            yield c.read(out / f"monitor/retention-{wave}.json.gz")


def development(out, through):
    for stage in stages(out, through):
        alerts = {(a["run"], a["panel"], a["domain"], a["metric"]) for a in stage["alarms"]}
        for name, info in stage["records"].items():
            for panel, groups in info["stats"].items():
                for row in metric_rows(panel, name, groups):
                    for key in g.FLOORS:
                        row["alarm_" + key] = int(
                            row["decisions"] == "1" and (name, panel, row["domain"], key) in alerts
                        )
                    yield row


def alarms(out, through):
    for stage in stages(out, through):
        if not stage["wave"]:
            continue
        for label, names in (
            ("original", (*d.ARMS, d.RETAIN)),
            ("additional", (*d.OTHER_SOURCE, d.OWN_RETAIN)),
        ):
            subset = {k for k in stage["records"] if k.split("-")[0] in names}
            if not subset:
                continue
            signals = [q for q in stage["alarms"] if q["run"] in subset]
            yield dict(
                wave=stage["wave"],
                retention=stage["retain"],
                group=label,
                models=len(subset),
                flagged=len({q["run"] for q in signals}),
                alarms=len(signals),
                **{
                    f"{p}_{s}_{k}": sum(
                        (q["panel"], q["domain"], q["metric"]) == (p, s, k) for q in signals
                    )
                    for p in g.PANELS
                    for s in g.DOMAINS
                    for k in g.FLOORS
                },
            )


def incoming(out, through):
    for wave in range(1, through + 1):
        data = c.read(out / f"monitor/visits-{wave}.json.gz")
        for source, record in data.items():
            for name, run in record["checks"].items():
                for panel, groups in run["panels"].items():
                    collector = {
                        "rotation": "rotation",
                        "visited": source,
                        "own": d.MIRROR + source,
                    }[panel]
                    yield from metric_rows(
                        panel, name, groups, pair=source, collector=collector, incoming=wave
                    )


def frozen(out):
    report = c.read(out / "inspection.json.gz")
    for name, entry in report["records"].items():
        for k in ("old", "cross", "labor"):
            yield from metric_rows(k, name, entry[k]["metrics"])
        for sub in ("core", "additional"):
            domains = {dom: {"1": entry["cross"][dom]["separate"][sub]} for dom in g.DOMAINS}
            yield from metric_rows("cross-" + sub, name, domains)


def mechanics(out):
    report = c.read(out / "inspection.json.gz")
    for name, entry in report["records"].items():
        for source, data in entry["mechanics"].items():
            for row in data["rows"]:
                yield dict(**model(name), probe=source, **row)


def feedback(out):
    for path in sorted((out / "feedback").glob("*-scores.json.gz")):
        source = path.name.removesuffix("-scores.json.gz")
        for name, record in c.read(path)["records"].items():
            yield from metric_rows("feedback", name, record["results"], collector=source)


def live(out):
    data = c.read(out / "live.json.gz")
    for series, cohort in data["comparisons"].items():
        for name, result in cohort["results"].items():
            for kind, row in result.items():
                yield dict(
                    policy=name,
                    domain=series,
                    cohort=kind,
                    starts=len(cohort["starts"]),
                    **{
                        k: row.get(k)
                        for k in (
                            "n",
                            "six",
                            "terminal",
                            "extinct",
                            "covered",
                            "start",
                            "end",
                            "relative",
                            "pooled",
                            "welfare",
                            "exposure",
                            "smallest",
                            "largest",
                            "trades",
                            "imports",
                            "exports",
                            "gross",
                            "harvest",
                            "herd",
                            "traction",
                            "delivery",
                            "splits",
                            "manual",
                            "extra",
                        )
                    },
                )


CELLS = ("dagger", "visited", "relabel", "own")


def contrasts(values):
    if set(values) != set(CELLS):
        raise ValueError("incomplete collector comparison")
    dagger, visited, relabel, own = (values[a] for a in CELLS)
    return dict(
        **values,
        labelOnDagger=dagger - visited,
        labelOnOwn=relabel - own,
        collectorWithLabel=dagger - relabel,
        collectorWithoutLabel=visited - own,
        interaction=(dagger - visited) - (relabel - own),
    )


def comparisons(split, rows):
    cohorts = defaultdict(dict)
    for z in rows:
        if (
            z["architecture"] not in d.KINDS
            or int(z["wave"]) < 2
            or z["training"] not in CELLS
            or z["decisions"] != "1"
            or z["domain"] not in g.DOMAINS
            or z["panel"] not in ("old", "cross", "feedback")
        ):
            continue
        key = (
            z["wave"],
            z["architecture"],
            z["initialization"],
            z["panel"],
            z["domain"],
            z.get("collector", ""),
        )
        cohort = cohorts[key]
        if z["training"] in cohort:
            raise ValueError("duplicate member in collector comparison")
        cohort[z["training"]] = z
    for (wave, kind, seed, panel, domain, collector), group in cohorts.items():
        if (
            set(group) != set(CELLS)
            or len({(r["n"], r["effectN"], r["residents"]) for r in group.values()}) != 1
        ):
            raise ValueError("mismatched collector comparison")
        for metric in ("state", "effect", "regret100", "pooled100"):
            stats = {k: group[k][metric] for k in CELLS}
            if all(v is not None for v in stats.values()):
                yield dict(
                    split=split,
                    wave=wave,
                    architecture=kind,
                    initialization=seed,
                    panel=panel,
                    domain=domain,
                    collector=collector,
                    metric=metric,
                    n=group["dagger"]["n"],
                    **contrasts(stats),
                )


def live_comparisons(out):
    data = c.read(out / "live.json.gz")
    for kind in d.KINDS:
        for seed in d.f.SEEDS:
            arms = {a: data["ends"][f"{a}-{kind}-{seed}-{ins.FINAL}"] for a in CELLS}
            native = data["ends"]["native"]
            for domain, cohort in data["comparisons"].items():
                starts = [
                    i
                    for i in cohort["starts"]
                    if native[i]["complete"] and all(x[i]["complete"] for x in arms.values())
                ]
                if not starts:
                    continue
                for pooled in (False, True):
                    costs = {}
                    for name, episodes in arms.items():
                        miss = [native[i]["population"] - episodes[i]["population"] for i in starts]
                        size = [native[i]["opening"] for i in starts]
                        if size != [episodes[i]["opening"] for i in starts] or min(size) <= 0:
                            raise ValueError("unmatched live starts")
                        costs[name] = 100 * (
                            sum(miss) / sum(size)
                            if pooled
                            else sum(v / n for v, n in zip(miss, size, strict=True)) / len(size)
                        )
                    yield dict(
                        split="live",
                        wave=ins.FINAL,
                        architecture=kind,
                        initialization=seed,
                        panel="native",
                        domain=domain,
                        collector="",
                        metric="nativePooled100" if pooled else "native100",
                        n=len(starts),
                        **contrasts(costs),
                    )


def factorial(out, through, final):
    yield from comparisons("dev", development(out, through))
    if final:
        yield from comparisons("inspection", frozen(out))
        yield from comparisons("feedback", feedback(out))
        yield from live_comparisons(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    p.add_argument("--through", type=int, choices=(0, *d.WAVES))
    args = p.parse_args()
    wave = ins.FINAL if args.through is None else args.through
    root = args.out
    write(root / "development.csv", development(root, wave))
    final = args.through is None
    write(root / "adaptation.csv", adaptation.adaptation_rows(root, wave, final))
    write(root / "teacher.csv", adaptation.teacher_rows(root, wave, final))
    if wave:
        write(root / "alarms.csv", alarms(root, wave))
        write(root / "transfer.csv", incoming(root, wave))
        write(root / "gradients.csv", gradients.rows(root, wave))
    if wave >= 2:
        write(root / "factorial.csv", factorial(root, wave, final))
    if args.through is None:
        write(root / "inspection.csv", frozen(root))
        write(root / "mechanics.csv", mechanics(root))
        write(root / "feedback.csv", feedback(root))
        write(root / "live.csv", live(root))


if __name__ == "__main__":
    main()
