"""Separate what was offered, what was chosen and what simultaneous play changed."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import forecast_access as access
from . import forecast_unilateral as one

op, f = one.op, one.op.f
w = op.w
KEY = one.KEY
QUESTIONS = ("firstPeople", "firstFood", "people")
SOURCES = op.TREATMENTS
SAMPLE = np.array([k.startswith("sample_") or k == "uniform" for k in f.POLICIES])


def world(reference):
    events = reference["intervals"]
    n = reference["origin"]["initial"]["people"]
    return [
        n,
        n + events[0]["births"] - events[0]["deaths"],
        events[0]["received"],
        n + sum(v["births"] - v["deaths"] for v in events[:2]),
    ]


def bind(a, b, trial, facts, native):
    # Check both the public request and native response. No score in this check.
    if (
        trial["origin"] != native["origin"]
        or trial["origin"] != facts["origin"]
        or a["origin"] != trial["origin"]
        or a["origin"] != b["origin"]
    ):
        raise ValueError("different physical starting point")
    if not (a["build"] == b["build"] == facts["build"] == native["build"]):
        raise ValueError("incompatible checkpoint identity")
    if [q["owner"] for q in a["cells"]] != native["log"][0]["owners"]:
        raise ValueError("different joint population")
    benchmark = []
    for left, right, result in zip(a["cells"], b["cells"], trial["responses"], strict=True):
        q, index = one.request(left, right, trial["fingerprint"])
        actor = facts["actors"][str(q["owner"])]
        people = sum(x["linked"] for x in actor["homes"].values())
        one.verify(result, q, native, people)
        if index != result["indices"]:
            raise ValueError("different assignment to menus")
        benchmark.append([result["native"]["y"][k] for k in ("initial", *QUESTIONS)])
    # Only the first turn matches the full native path by design. The
    # second asks every eligible camp to manage the economy explicitly.
    if not np.allclose(np.sum(benchmark, 0)[:3], world(native)[:3], rtol=1e-12, atol=1e-8):
        raise ValueError("owner responses do not reproduce the native benchmark")


def publish(path, out):
    table, _ = op.read(out)
    native = one.reference(out)
    facts = json.loads((out / (access.KEY + ".json")).read_text())["evidence"]
    rows = []
    for left, right, owners in zip(table[::2], table[1::2], facts, strict=True):
        (shape, t), _ = op.indices(left)
        ref = native[shape, t]
        frame = one.state(path, left, right, ref)
        results = [one.rivals.read(one.address(path, shape, t, z["owner"])) for z in left["cells"]]
        trial = dict(origin=left["origin"], fingerprint=frame["fingerprint"], responses=results)
        for z in results:
            v = one.rivals.Observation.decode(frame["views"][str(z["owner"])])
            z["rate"] = op.d.measure(v)[0]
        bind(left, right, trial, owners, ref)
        rows.append(trial)
    with (
        (out / (KEY + ".json.gz")).open("xb") as dest,
        gzip.GzipFile(fileobj=dest, filename="", mode="wb", mtime=0) as archive,
    ):
        for r in rows:
            archive.write(
                (
                    json.dumps(r, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
                ).encode()
            )


def load(out):
    rows = op.wr.load(out / (KEY + ".json.gz"))
    table, scores = op.read(out)
    native = one.reference(out)
    facts = json.loads((out / (access.KEY + ".json")).read_text())["evidence"]
    for a, b, trial, info in zip(table[::2], table[1::2], rows, facts, strict=True):
        bind(a, b, trial, info, native[op.indices(a)[0]])
    return rows, table, scores


def probabilities(z):
    a = z.astype(float) - z.max(0)
    prob = np.where(SAMPLE[None], np.exp(a), a == 0)
    return prob / prob.sum(0)


def offered(result, j):
    choices = [result["alternatives"][idx]["y"] for idx in result["indices"][j]]
    y = np.array([[row[k] for k in QUESTIONS] for row in choices])
    base = np.array([result["native"]["y"][k] for k in QUESTIONS])
    if not np.isfinite(y).all() or not np.isfinite(base).all() or (y < 0).any() or (base < 0).any():
        raise ValueError("invalid owner result")
    return y, base


def effects(y, native):
    best = y.max(0)
    return dict(
        native=native,
        best=best,
        worst=y.min(0),
        uniform=y.mean(0),
        unavailable=np.maximum(native - best, 0),
        surplus=np.maximum(best - native, 0),
        below=(best < native - 1e-7).astype(int),
        better=(best > native + 1e-7).astype(int),
        changing=(np.ptp(y, axis=0) > 1e-7).astype(int),
    )


def answers(rows, table, scores):
    # Replay exactly the same public draws made in the simultaneous run.
    metadata = dict(op.emit(table, scores))
    cursor = 0
    for u, root in enumerate(table):
        where, source = op.indices(root)
        trial = rows[u // 2]
        current = []
        for left, result in zip(root["cells"], trial["responses"], strict=True):
            y, base = offered(result, u % 2)
            stop = cursor + len(y)
            z = scores[cursor:stop]
            picks = [
                metadata[(where, source, tag)][1][str(left["owner"])]["index"] for tag in f.POLICIES
            ]
            current.append(
                dict(
                    **effects(y, base),
                    actual=y[picks],
                    expected=probabilities(z).T @ y,
                    eligible=left["queries"] > 0,
                    initial=result["native"]["y"]["initial"],
                    count=len(y),
                )
            )
            cursor = stop
        yield where, source, current
    if cursor != len(scores):
        raise ValueError("incorrect score offsets")


def subsets(where):
    shape, t = where
    return ["all", shape, str(t), f"{shape}-{t}"]


def group(owners):
    # Within each start normalize sums by the corresponding native totals
    # for the same focal owners. Never give small owners a world-sized vote.
    absolute = {"native", "initial", "count", "below", "better", "changing"}
    denominator = np.sum([item["native"] for item in owners], 0)
    if (denominator <= 0).any():
        raise ValueError("no matched native output")
    out = dict(owners=len(owners))
    for k in owners[0]:
        if k == "eligible":
            continue
        total = np.sum([z[k] for z in owners], 0)
        out[k] = total if k in absolute else total / denominator
    return out


def average(blocks):
    counts = {"owners", "count", "below", "better", "changing"}
    out = dict(starts=len(blocks))
    for k in blocks[0]:
        if k in counts:
            out[k] = np.sum([q[k] for q in blocks], 0).tolist()
        else:
            out[k] = np.mean([q[k] for q in blocks], 0).round(9).tolist()
    return out


def aggregate(records):
    buckets = {source: {} for source in SOURCES}
    for key, source, owners in records:
        cells = buckets[source]
        block = group(owners)
        for tag in subsets(key):
            cells.setdefault(tag, []).append(block)
        if key[1] == 6:
            for enabled, tag in [(True, "early_enabled"), (False, "unserved")]:
                matched = [z for z in owners if z["eligible"] == enabled]
                if matched:
                    cells.setdefault(tag, []).append(group(matched))
    return {
        key: {tag: average(rows) for tag, rows in bins.items()} for key, bins in buckets.items()
    }


def replay(out):
    trials, table, scores = load(out)
    # Check the active rosters across all starts and the total number of
    # actual joint programs before summarizing owner-specific responses.
    owners = sum(len(t["responses"]) for t in trials)
    count = sum(len(r["alternatives"]) for z in trials for r in z["responses"])
    if (owners, count) != (193, 6057):
        raise ValueError("incomplete comparisons")
    files = [
        KEY + ".json.gz",
        op.KEY + ".npz",
        op.KEY + ".json.gz",
        access.KEY + ".json",
        "wego.json.gz",
    ]
    official = one.reference(out)
    checks = []
    for trial in trials:
        key = trial["origin"]["shape"], trial["origin"]["t"]
        checks.append(
            dict(
                shape=key[0],
                time=key[1],
                native=world(official[key])[-1],
                handback=sum(z["native"]["y"]["people"] for z in trial["responses"]),
            )
        )
    return dict(
        owners=owners,
        continuation=checks,
        count=count,
        methods=list(f.POLICIES),
        fields=list(QUESTIONS),
        panels=aggregate(answers(trials, table, scores)),
        source={q: f.r.checksum(out / q) for q in files},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=op.wr.r.OUTPUT)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if not args.replay:
        publish(args.path, args.out)
    op.wr.r.write(args.out / (KEY + ".json"), replay(args.out))
