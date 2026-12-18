"""Measure the next-state signal on states actually reached under each controller."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from . import transition_roll as replay
from . import transition_score as report

f, d, c, live = replay.f, replay.d, replay.c, replay.live
t, m = f.t, f.m
OUTCOMES = ("hold", "selected", "native")


def normalize_log(note):
    """The native worker evaluates the continuing profile last. Store it second, beside hold."""
    collected = ("hold", "native", "selected")
    for step in note["log"]:
        step.setdefault("nativeFailure", None)
        for field in ("ids", "durations", "joint"):
            values = dict(zip(collected, step[field], strict=True))
            step[field] = [values[k] for k in OUTCOMES]
    return note


def read(path, policies, runs):
    parts = []
    index = []
    links = []
    for name in policies:
        for job in live.jobs(path):
            key = job[0]
            with np.load(replay.location(path, key, name), allow_pickle=False) as bundle:
                note = json.loads(str(bundle["info"]))
                if (note["key"], note["policy"]) != (key, name):
                    raise ValueError("misfiled replay")
                if note["checkpoint"] != runs[key + "/native"]["checkpoint"]:
                    raise ValueError("different native checkpoint")
                if name not in replay.p.STYLES:
                    src = runs[key + "/" + name]
                    if (
                        note["source"] != replay.SIGN(src)
                        or note["checkpoint"] != src["checkpoint"]
                    ):
                        raise ValueError("wrong replay")
                index.append(normalize_log(note))
                offsets = bundle["offset"]
                if len(offsets) == 1:
                    continue
                row = {k: bundle[k] for k in bundle if k not in ("offset", "edges", "info")}
                n = len(row["owner"])
                if len(offsets) != n + 1 or row["y"].shape != (n, 3, t.D):
                    raise ValueError("missing transitions")
                edges = bundle["edges"]
                links.extend(m.local_edges(edges[a:b]) for a, b in itertools.pairwise(offsets))
                parts.append(dict(**row, policy=np.repeat(name, n), key=np.repeat(key, n)))
    result = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    if len(links) != len(result["owner"]):
        raise ValueError("bad alignment")
    return result, index, links


def batch(model, panel, links):
    n = len(links)
    pieces = []
    for j in range(0, n, 64):
        ix = slice(j, j + 64)
        x = m.assemble(panel["state"][ix], panel["request"][ix])
        pieces.append(model.score(x, links[ix])[:, :, 0])
    score = np.concatenate(pieces)
    if not np.isfinite(score).all():
        raise ValueError("nonfinite replay scores")
    return score


def summarize(b, z, scale):
    units = t.units(b["opening"], b["years"], (1,), False)
    y = b["y"]
    actual = t.changes(y[:, :2, None], b["opening"], units)[:, :, 0] / scale[0]
    estimate = t.invert(z[:, :, None], b["opening"], units, scale[:1])[:, :, 0]
    manual = y[:, 1, 0]
    reference = y[:, 0, 0]
    other = y[:, 2, 0]
    a = manual - reference
    e = estimate[:, 1, 0] - estimate[:, 0, 0]
    changed = b["hashes"][:, 0] != b["hashes"][:, 1]
    state = np.abs(actual[:, 1] - z[:, 1])
    effect = np.abs(report.diff(actual) - report.diff(z))
    base = np.abs(report.diff(actual))
    if not np.isfinite(y[:, :2, 0]).all():
        raise ValueError("missing population")

    def one(mask):
        people = report.detailed_effect(a[mask], e[mask], 1)
        paired = mask & np.isfinite(other)
        return dict(
            n=int(mask.sum()),
            changed=int(changed[mask].sum()),
            unchangedAffected=int(((~changed & mask) & (a != 0)).sum()),
            state=report.mean(state[mask]),
            effect=report.mean(effect[mask]),
            zero=report.mean(base[mask]),
            predictedGain=report.mean(e[mask]),
            observedGain=report.mean(a[mask]),
            selectedMAE=report.mean(np.abs(manual - estimate[:, 1, 0])[mask]),
            bias=report.mean((estimate[:, 1, 0] - manual)[mask]),
            versusNative=report.mean((manual - other)[mask]),
            nativePairs=int(paired.sum()),
            pairedTotals=y[paired, :, 0].sum(0).tolist(),
            better=int((a[mask] > 0).sum()),
            worse=int((a[mask] < 0).sum()),
            direction=people["direction"],
            ties=people["tied"],
            active=people["active"],
            correct=people["correct"],
            predictedPositive=int((e[mask] > 1e-7).sum()),
            predictedPositiveLost=int(((e > 1e-7) & (a < 0) & mask).sum()),
            opening=float(b["opening"][mask, 0].sum()),
            totals=[
                float(reference[mask].sum()),
                float(manual[mask].sum()),
                float(other[mask].sum()) if paired.sum() == mask.sum() else None,
            ],
        )

    first = b["step"] == 1
    slices = dict(
        all=np.ones(len(first), bool),
        first=first,
        later=~first,
        changed=changed,
        laterChanged=~first & changed,
        laterUnchanged=~first & ~changed,
    )
    for k in range(2, live.H + 1):
        slices[str(k)] = b["step"] == k
    for name in np.unique(b["policy"]):
        selected = b["policy"] == name
        slices[name] = selected
        slices["later/" + name] = selected & ~first
    return {k: one(mask) for k, mask in slices.items()}


def rule_models(path, results, b, edges):
    directory = path / "fits" / "decision"
    forecasts = {}
    for run in report.predict.runs(False):
        if run.variant != "full":
            continue
        model = report.predict.Frozen(directory, run, results["inputs"][0])
        if model.meta["sha256"] != results["metadata"][run.name]["sha256"]:
            raise ValueError("changed estimator")
        value = batch(model, b, edges)
        forecasts[run.name] = value
        yield run.name, value
    yield "common-persistence-full-0", np.zeros_like(value)
    for joint in report.predict.paired(False):
        pair = [
            forecasts[f.Run(k, joint.curriculum, joint.seed).name] for k in ("graph", "transformer")
        ]
        yield joint.name, (pair[0] + pair[1]) * 0.5


def export(path, out):
    results = c.read(out / "decision-scores.json.gz")
    scale = np.asarray(results["scale"])
    file = out / "live-ledgers.json.gz"
    if d.digest(file) != json.loads((out / "live.json").read_text())["sha256"]:
        raise ValueError("changed deployments")
    runs = c.read(file)
    scores, ledgers, raw = {}, [], []
    keep = ("key", "policy", "step", "owner", "order", "hashes", "years", "live")

    def record(b, logs):
        raw.append(
            dict(**{k: b[k] for k in keep}, population=b["y"][:, :, 0], initial=b["opening"][:, 0])
        )
        ledgers.extend(logs)

    b, index, edges = read(path, replay.SCRIPTS, runs)
    record(b, index)
    people = {}
    for tag, z in rule_models(path, results, b, edges):
        scores[tag] = summarize(b, z, scale)
        people[tag] = z[:, :, 0]
        print("scripts", tag, flush=True)
    gap = {}
    deployed = {}
    for policy in replay.SELECTORS:
        b, index, edges = read(path, (policy,), runs)
        record(b, index)
        members = live.load_models(path, out, policy)
        if any(
            runs[item["key"] + "/" + policy]["weights"] != [m.meta["sha256"] for m in members]
            for item in index
        ):
            raise ValueError("changed model")
        z = np.mean([batch(model, b, edges) for model in members], axis=0)
        np.testing.assert_allclose(z[:, :, 0], b["live"], rtol=1e-4, atol=2e-5)
        gap[policy] = float(np.max(np.abs(z[:, :, 0] - b["live"])))
        z[:, :, 0] = b["live"]
        deployed[policy] = summarize(b, z, scale)
        print("replay", policy, len(z), gap[policy], flush=True)
    table = out / "repeated-people.npz"
    rows = {k: np.concatenate([q[k] for q in raw]) for k in raw[0]}
    scripted = np.isin(rows["policy"], replay.SCRIPTS)
    if (
        not np.array_equal(np.flatnonzero(scripted), np.arange(len(raw[0]["owner"])))
        or any(v.shape != (scripted.sum(), 2) for v in people.values())
        or not np.isnan(rows["live"][scripted]).all()
        or not np.isfinite(rows["live"][~scripted]).all()
    ):
        raise ValueError("repeated forecast row alignment")
    np.savez_compressed(
        table,
        **rows,
        **people,
        outcomes=OUTCOMES,
        script_index=np.flatnonzero(scripted),
        selector_index=np.flatnonzero(~scripted),
    )
    c.dump(
        out / "repeated-scores.json.gz",
        dict(
            people=d.digest(table),
            outcomes=OUTCOMES,
            source=d.digest(file),
            fit=results["inputs"][0],
            scripts=scores,
            own=deployed,
            replay=ledgers,
            maxDifference=gap,
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    args = a.parse_args()
    f.setup()
    export(args.path, args.out)
