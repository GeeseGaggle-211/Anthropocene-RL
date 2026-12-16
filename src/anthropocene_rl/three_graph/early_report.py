"""Keep early treatment, question, actor and date matched during native trajectory replay."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import early_play as e
from . import forecast_play_report as play

f, op, wr, data = e.f, e.op, e.op.wr, e.data
KEY = e.KEY
MANUAL = ("uniform", *e.METHODS)
BATCHES = [(block, kind) for block in (*e.BLOCKS, e.EXTRA) for kind in e.KINDS]


def evidence(out):
    with np.load(out / (e.c.m.KEY + ".npz"), allow_pickle=False) as original:
        fit = json.loads(str(original["manifest"]))
        source = original["source"]
    with np.load(out / (e.c.KEY + ".npz"), allow_pickle=False) as conditional:
        if str(conditional["source"]) != f.r.checksum(out / (e.c.m.KEY + ".npz")):
            raise ValueError("changed fitting comparison")
        info = json.loads(str(conditional["manifest"]))
        if info["encoders"] != source.tolist():
            raise ValueError("unmatched actor encoders")
    checked = {}
    hashes = fit["source"]
    prior = json.loads((out / "preview.json").read_text())["sha256"]["fit.npz"]
    for block, kind in BATCHES:
        key = block + "_" + kind
        if kind == "control":
            checked[key] = (
                {"old-fit": hashes["old-fit.npz"], "reviewed": prior}
                if block.startswith("same_")
                else {"fit": hashes["fit.npz"]}
            )
        elif block == e.EXTRA:
            checked[key] = {k: v["sha256"] for k, v in info["fits"].items()}
        else:
            models = fit["models"]["/".join(e.BLOCKS[block])]
            if models["encoders"] != source.tolist():
                raise ValueError("unmatched movement encoders")
            checked[key] = {block + "/" + k: v["sha256"] for k, v in models["methods"].items()}
    return source, checked


def pack(path, out):
    source, checks = evidence(out)
    columns = {}
    for block, kind in BATCHES:
        key = block + "_" + kind
        z = data.read(path / KEY, key)
        if (
            tuple(z["names"]) != e.subset(block, kind)
            or dict(zip(z["keys"], z["hashes"], strict=True)) != checks[key]
            or not np.array_equal(z["source"], source)
        ):
            raise ValueError("changed early checkpoint")
        for method, scores in zip(z["names"], z["scores"].T, strict=True):
            columns[method] = scores
    return dict(
        names=np.array(list(e.METHODS)),
        scores=np.column_stack([columns[k] for k in e.METHODS]),
        source=source,
        checks=np.array(json.dumps(checks, sort_keys=True)),
    )


def audit(out, table, trace, rows):
    source, expected = evidence(out)
    scores = trace["scores"]
    if (
        tuple(trace["names"]) != tuple(e.METHODS)
        or json.loads(str(trace["checks"])) != expected
        or not np.array_equal(trace["source"], source)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("wrong scores or training sources")
    roots = [r for r in table if op.indices(r)[0] in e.ORIGINS and r["source"] == f.ANCHORED]
    if [op.indices(r)[0] for r in roots] != e.ORIGINS:
        raise ValueError("missing repeated starts")
    by_id = {(play.production.origin(r), r["name"]): r for r in rows}
    for item in roots:
        for method in MANUAL:
            match = by_id[op.indices(item)[0], method]
            if (match["origin"], match["build"]) != (item["origin"], item["build"]):
                raise ValueError("different saved world")
    checked = missing = 0
    for key, choice in op.emit(
        roots, np.column_stack([np.zeros(len(scores)), scores]), methods=MANUAL
    ):
        origin, profile, name = key
        row = by_id[origin, name]
        if not row["log"] and not (row["failure"] or {}).get("requests"):
            missing += 1
            continue
        op.check(row, profile, choice)
        checked += 1
    if checked + missing != len(e.ORIGINS) * len(MANUAL):
        raise ValueError("bad joint replay count")
    return dict(replayed=checked, unavailable=missing, scored=int(scores.size))


def food_amounts(intervals):
    """Keep the physical components of a changing denominator, including on the first decision."""
    if not intervals:
        raise ValueError("missing food ledger")
    totals = Counter()
    for i, entry in enumerate(intervals):
        required, missing, consumed = (entry[k] for k in ("required", "missing", "consumed"))
        covered = required - missing
        if (
            not np.isfinite([required, missing, consumed]).all()
            or not 0 <= missing <= required
            or consumed < 0
            or covered - consumed > 1e-10 * max(1.0, required)
        ):
            raise ValueError("invalid food ledger")
        # Native accumulates positive shortfalls per camp. Excess consumption
        # elsewhere cannot cancel them when measuring how much demand was met.
        fields = dict(food_required=required, food_covered=covered, food_missing=missing)
        totals.update(fields)
        if i == 0:
            totals.update({"first_" + k: v for k, v in fields.items()})
    return dict(totals)


def summary(rows, native):
    base = {play.production.origin(row): row for row in native}
    reports = wr.summary(
        [*native, *rows],
        origins=e.ORIGINS,
        methods=("native", *MANUAL),
        menus=MANUAL,
        max_choices=f.LIMIT,
    )
    combined, individual, starts = defaultdict(list), defaultdict(list), defaultdict(dict)
    activity = Counter()
    per_method = defaultdict(Counter)
    for row in [*native, *rows]:
        name = row["name"]
        group = wr.controller(name)
        key = play.production.origin(row)
        if name != "native":
            counts = play.metadata(row, f.ANCHORED, methods=MANUAL)
            per_method[group].update(counts)
            if name != "uniform":
                activity.update(counts)
        if key not in reports["complete"]:
            continue
        stats = play.outcomes(row, base[key])
        stats.update(food_amounts(row["intervals"]))
        if name != "native":
            stats.update({"labor_" + k: v for k, v in play.production.a.labor(row).items()})
        individual[name].append(stats)
        combined[group].append(stats)
        starts[key[0]][name] = stats
    return dict(
        complete=reports["complete"],
        failures=reports["failures"],
        deployments=len(rows) - len(native),
        activity=dict(activity),
        decisions={k: dict(v) for k, v in per_method.items()},
        mean={k: play.average(v) for k, v in combined.items()},
        individual={k: play.average(v) for k, v in individual.items()},
        starts={k: v for k, v in starts.items()},
    )


def replay(out):
    table, _ = op.read(out)
    trace = data.read(out, KEY)
    rows = wr.load(out / (KEY + ".json.gz"))
    native = [
        r
        for r in wr.load(out / "wego.json.gz")
        if r["name"] == "native" and play.production.origin(r) in e.ORIGINS
    ]
    stats = summary(rows, native)
    files = [
        KEY + ".npz",
        KEY + ".json.gz",
        "wego.json.gz",
        "preview.json",
        op.KEY + ".json.gz",
        op.KEY + ".npz",
        e.c.KEY + ".npz",
        e.c.m.KEY + ".npz",
    ]
    return dict(
        **stats,
        **audit(out, table, trace, rows),
        sources={filename: f.r.checksum(out / filename) for filename in files},
    )


def publish(path, out):
    rows = []
    for shape, t in e.ORIGINS:
        for name in MANUAL:
            file = path / (f.ANCHORED if name == "uniform" else KEY) / f"{shape}-{t}-{name}.json"
            row = json.loads(file.read_text())
            if (play.production.origin(row), row["name"]) != ((shape, t), name):
                raise ValueError("misfiled early comparison")
            rows.append(row)
    trace = pack(path, out)
    audit(out, op.read(out)[0], trace, rows)
    data.save(out, KEY, trace)
    with (
        (out / (KEY + ".json.gz")).open("xb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as stream,
    ):
        for row in rows:
            stream.write(
                (
                    json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode()
            )
    wr.r.write(out / (KEY + ".json"), replay(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=wr.r.OUTPUT)
    args = parser.parse_args()
    publish(args.path, args.out)
