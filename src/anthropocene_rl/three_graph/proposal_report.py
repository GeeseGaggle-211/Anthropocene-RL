"""Evaluate one fresh draw, then rank exactly the same proposals for every predictor."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import landscape_data as data
from . import landscape_probe as net
from . import landscape_report as report
from . import opportunity_data as d
from . import proposal_collect as collection
from .landscape_controls import Controls
from .opportunity_report import chance_gap, pool_seeds, summarize, write

ACTORS = tuple(f"{a}_{s}" for a in collection.METHODS for s in d.TRAINING)
EPS = report.EPS


def merge(old, new):
    if (
        new["view_hash"] != collection.signature(old["view"])
        or new["owner"] != old["owner"]
        or new["t"] != old["t"]
        or set(new["traces"]) != set(ACTORS)
    ):
        raise ValueError("wrong opening or policy")
    union = {**old, "requests": list(old["requests"]), "labels": list(old["labels"])}
    positions = {collection.signature(x): i for i, x in enumerate(old["requests"])}
    if len(positions) != len(old["labels"]) or len(positions) != len(old["requests"]):
        raise ValueError("invalid original slate")
    index, audit = [], Counter()
    for x, y, events in zip(new["requests"], new["labels"], new["execution"], strict=True):
        key = collection.signature(x)
        j = positions.setdefault(key, len(positions))
        if j == len(union["requests"]):
            union["requests"].append(x)
            union["labels"].append(y)
        elif union["labels"][j] != y:
            raise ValueError("mismatched duplicate outcome")
        index.append(j)
        audit.update(events)
    if len(positions) - len(old["requests"]) != new["novel"] or len(set(index)) != len(index):
        raise ValueError("invalid new slate")
    if set(x[0] for x in new["traces"].values()) != set(range(len(index))):
        raise ValueError("missing draw")
    traces = []
    for name in ACTORS:
        j, logp, n = new["traces"][name]
        if not np.isfinite(logp) or n < 0:
            raise ValueError("invalid likelihood")
        traces.append((index[j], logp, n))
    return union, index, audit, traces


def staff(x):
    return Counter(
        {
            (plan["Camp"], a["Role"]): a["Population"]
            for plan in x["plans"]
            for a in plan["Intent"]["Assignments"]
        }
    )


def moved(x, y):
    # Per-camp minima cancel. A move or dispatch in place of economic
    # assignments counts the full affected assignment as changed.
    return max((x - y).total(), (y - x).total())


def prepare(path):
    rows, shape, memberships, samples, changes, owners = [], [], [], [], [], []
    events = Counter()
    for seed, name in data.HELD:
        with gzip.open(path / f"direct-{name}.gz", "rt") as f:
            for old, line in zip(data.read(path, seed, name), f, strict=True):
                joint, index, audit, trace = merge(old, json.loads(line))
                events.update(audit)
                rows.append(data.decode(joint))
                shape.append(name)
                owners.append(old["owner"])
                both = np.zeros(len(joint["requests"]), dtype=np.uint8)
                both[: len(old["requests"])] |= 1
                both[index] |= 2
                memberships.append(both)
                samples.append(trace)
                crews = [staff(x) for x in joint["requests"]]
                origin = old["native"]["initial"]
                changes.append(
                    [
                        moved(
                            crews[j], crews[trace[ACTORS.index("prior_" + name.split("_")[-1])][0]]
                        )
                        / origin
                        for name, (j, _, _) in zip(ACTORS, trace, strict=True)
                    ]
                )
    return (
        rows,
        shape,
        dict(sorted(events.items())),
        dict(
            membership=np.concatenate(memberships),
            actors=np.array(ACTORS),
            samples=np.array(samples).transpose(1, 0, 2),
            shift=np.array(changes).T,
            owner=np.array(owners),
        ),
    )


def segments(raw):
    t = raw["index"]
    return {
        **{s: raw["panel"] == s for s in data.SHAPES},
        "early": t < 7,
        "middle": (t >= 7) & (t < 28),
        "late": t >= 28,
    }


def extract(raw, source):
    mask = (raw["membership"] & source) != 0
    sizes = raw["sizes"]
    start = sizes.cumsum() - sizes
    n = np.add.reduceat(mask.astype(int), start)
    if n.min() < 1:
        raise ValueError("empty submenu")
    return n, raw["truth"][mask].astype(float), raw["primary"][:, mask].astype(float)


def rank(raw, source):
    n, y, p = extract(raw, source)
    start = n.cumsum() - n
    best = np.maximum.reduceat(y[:, 0], start)
    menus = np.split(y[:, 0], start[1:])
    uniform = np.array([a.mean() for a in menus])
    random = np.array([chance_gap(a, min(len(a), 3)) for a in menus])
    names = raw["policies"].tolist()
    top = np.concatenate(
        [
            j
            + np.resize(np.argsort(-a, kind="stable", axis=1).T[:3], (3, len(names))).T[:, None, :]
            for j, a in zip(start, np.split(p, start[1:], axis=1), strict=True)
        ],
        axis=1,
    )
    first = y[top[:, :, 0]]
    highest = y[top, 0].max(2)
    native = raw["native"][:, 0]
    all_metrics = dict(
        food=first[:, :, 0],
        regret=best - first[:, :, 0],
        top3=best - highest,
        above_native=(first[:, :, 0] > native + EPS).astype(float),
        top3_above_native=(highest > native + EPS).astype(float),
    )
    for key in ("people", "shortfall", "first_food", "non_slaughter", "innovation", "trades"):
        all_metrics[key] = first[:, :, raw["fields"].tolist().index(key)]
    result = pool_seeds(dict(zip(names, np.stack(list(all_metrics.values()), -1), strict=True)))
    return dict(
        actions=len(y),
        min_size=int(n.min()),
        max_size=int(n.max()),
        ceiling=summarize(best),
        uniform=summarize(uniform),
        native_above=int((native > best + EPS).sum()),
        native_below=int((native < best - EPS).sum()),
        random3_regret=summarize(random),
        mean={
            k: {m: summarize(u) for m, u in zip(all_metrics, v.T, strict=True)}
            for k, v in result.items()
        },
        strata={
            s: dict(
                ceiling=summarize(best[mask]),
                native=summarize(native[mask]),
                uniform=summarize(uniform[mask]),
                random3=summarize(random[mask]),
                food={k: summarize(v[mask, 0]) for k, v in result.items()},
            )
            for s, mask in segments(raw).items()
        },
    )


def single(raw):
    n = raw["sizes"]
    start = n.cumsum() - n
    best = np.maximum.reduceat(raw["truth"][:, 0], start)
    old_n, old, _ = extract(raw, 1)
    original = np.maximum.reduceat(old[:, 0], old_n.cumsum() - old_n)
    j = raw["samples"][:, :, 0].astype(int)
    if not ((j >= 0) & (j < n)).all():
        raise ValueError("sample out of range")
    pos = start + j
    if not np.all(raw["membership"][pos] & 2):
        raise ValueError("unseen policy action")
    a = raw["truth"][pos].astype(float)
    f = a[:, :, 0]
    native = raw["native"].astype(float)
    metrics = {
        **dict(zip(raw["fields"], a.transpose(2, 0, 1), strict=True)),
        "regret": best - f,
        "beats_native": (f > native[:, 0] + EPS).astype(float),
        "below_native": (f < native[:, 0] - EPS).astype(float),
        "beats_original": (f > original + EPS).astype(float),
        "novel": (raw["membership"][pos] == 2).astype(float),
        "staff_changed": (raw["shift"] > 0).astype(float),
        "fraction_reassigned": raw["shift"],
        "draws": raw["samples"][:, :, 2],
    }
    rows = dict(zip(raw["actors"], np.stack(list(metrics.values()), -1), strict=True))
    mean = pool_seeds(rows)

    def stats(u):
        return {k: summarize(x) for k, x in zip(metrics, u.T, strict=True)}

    differences = {}
    for arm in net.base.ARMS:
        for key in ("detached", "prior", "trees"):
            a1 = arm + "_joint"
            b = arm + "_detached" if key == "detached" else key
            delta = mean[a1][:, 0] - mean[b][:, 0]
            differences[a1 + " minus " + b] = dict(
                mean=summarize(delta),
                better=int((delta > EPS).sum()),
                worse=int((delta < -EPS).sum()),
                by_group={s: summarize(delta[mask]) for s, mask in segments(raw).items()},
            )
    return dict(
        native={k: summarize(x) for k, x in zip(raw["fields"], native.T, strict=True)},
        mean={k: stats(v) for k, v in mean.items()},
        per_fit={k: stats(v) for k, v in rows.items()},
        paired=differences,
        strata={
            s: {k: summarize(v[mask, 0]) for k, v in mean.items()}
            for s, mask in segments(raw).items()
        },
        beyond_original=int((best > original + EPS).sum()),
        close_native_gap=int(
            ((original + EPS < native[:, 0]) & (best + EPS >= native[:, 0])).sum()
        ),
        novel=int((raw["membership"] == 2).sum()),
    )


def evaluate(path, out, reference):
    train = net.panel(path, data.FIT)
    fit, spec, _ = net.specification(train)
    ctrl = Controls(fit, spec)
    rows, shapes, events, meta = prepare(path)
    batches = [
        b for b, _ in data.batches(rows, d.Registry(spec["names"]), spec["columns"], spec["acts"])
    ]
    predictions = ctrl.predict(batches)
    predictions.update(report.neural(path, "world", net.fits(), spec, batches)[0])
    raw = report.pack(rows, spec["fields"], predictions, shapes, shapes)
    raw.update(meta)
    original = rank(raw, 1)
    with np.load(reference / "world.npz", allow_pickle=False) as old:
        n, y, p = extract(raw, 1)
        for name, v in (
            ("truth", y),
            ("sizes", n),
            ("native", raw["native"]),
            ("policies", raw["policies"]),
        ):
            if not np.array_equal(v, old[name]):
                raise ValueError(f"changed original {name}")
        delta = np.abs(p - old["primary"])
        if not np.allclose(p, old["primary"], atol=1e-5, rtol=1e-5):
            raise ValueError(f"changed scores {delta.max()}")
    with (reference / "world.json").open() as f:
        baseline = json.load(f)
    for k, v in original["mean"].items():
        if abs(v["regret"] - baseline["means"][k]["regret"]) > 1e-5:
            raise ValueError(f"changed recommendation {k}")
    files = [
        path / f"{stem}-{shape}.gz" for _, shape in data.HELD for stem in ("83", "direct", "drafts")
    ]
    summary = dict(
        engine=baseline["engine"],
        roots=len(rows),
        original_score_drift=float(delta.max()),
        original=original,
        fresh=rank(raw, 2),
        union=rank(raw, 3),
        direct=single(raw),
        execution=events,
        training=json.loads((path / "actor-training.json").read_text()),
        sha256={f.name: report.checksum(f) for f in files},
    )
    out.mkdir(exist_ok=True, parents=True)
    with (out / "proposals.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    write(out / "proposals.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--reference", type=Path, default=report.OUTPUT)
    parser.add_argument("--out", type=Path, default=report.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    evaluate(args.path, args.out, args.reference)
