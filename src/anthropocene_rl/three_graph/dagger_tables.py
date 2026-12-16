"""Flatten the evidence into per-initialization tables. Keep outcome masks and units visible."""

from __future__ import annotations

import argparse
import csv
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


def incoming(out, through):
    for wave in range(1, through + 1):
        data = c.read(out / f"monitor/visits-{wave}.json.gz")
        for source, record in data.items():
            for name, run in record["checks"].items():
                for panel, groups in run["panels"].items():
                    yield from metric_rows(panel, name, groups, collector=source, incoming=wave)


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
        write(root / "transfer.csv", incoming(root, wave))
        write(root / "gradients.csv", gradients.rows(root, wave))
    if args.through is None:
        write(root / "inspection.csv", frozen(root))
        write(root / "mechanics.csv", mechanics(root))
        write(root / "feedback.csv", feedback(root))
        write(root / "live.csv", live(root))


if __name__ == "__main__":
    main()
