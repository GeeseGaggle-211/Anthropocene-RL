"""Reconcile one-order and six-order native accounts using the same first joint request."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import one_order as trial

play = trial.early.play
op, wr = trial.op, trial.wr
KEY = trial.KEY
SOURCES = (*op.TREATMENTS, trial.early.KEY)
FIELDS = (
    *(f"step_{i + 1}" for i in range(trial.w.STEPS)),
    "relative_person_years",
    "years",
    "coverage",
    "births",
    "deaths",
    "trades",
    "survival",
    "away",
    "camps",
)


def match(first, repeat, source, submission):
    if (
        repeat["failure"]
        or not repeat["log"]
        or repeat["origin"] != first["origin"]
        or repeat["build"] != first["build"]
    ):
        raise ValueError("incomplete or mismatched original play")
    op.check(repeat, trial.f.ANCHORED if source == trial.early.KEY else source, submission)
    # The branch has the same order but does not replay neural inference.
    # Verify even the sampling metadata against the frozen public scores above.
    step = {k: v for k, v in repeat["log"][0].items() if k != "metadata"}
    if first["log"][0] != step or first["intervals"][0] != repeat["intervals"][0]:
        raise ValueError("continuation changed the first response")


def metrics(branch, native):
    if branch.get("failure") is not None:
        raise ValueError("incomplete resolution")
    series = play.series(branch)
    if not len(series) or (len(series) < trial.w.STEPS and series[-1] != 0):
        raise ValueError("incomplete resolution")
    series = np.pad(series, (0, trial.w.STEPS - len(series)))

    def total(k, row=branch):
        return sum(v[k] for v in row["intervals"])

    founders = set(branch["log"][0]["owners"])
    closing = branch["closing"]
    result = np.array(
        [
            *(series / play.series(native)),
            total("exposure") / total("exposure", native),
            total("Duration") / branch["origin"]["DaysPerYear"],
            1 - total("missing") / total("required"),
            total("births"),
            total("deaths"),
            total("trades"),
            len(founders.intersection(branch["log"][-1]["after"])) / len(founders),
            closing["parties"] / max(1, closing["people"]),
            closing["camps"],
        ]
    )
    if result.shape != (len(FIELDS),) or not np.isfinite(result).all():
        raise ValueError("missing physical response")
    return result


def partition(handback, repeated):
    if not np.array_equal(handback[..., 0], repeated[..., 0]):
        raise ValueError("unpaired population")
    idx = FIELDS.index("step_6")
    return np.stack(
        [1 - handback[..., idx], handback[..., idx] - repeated[..., idx], 1 - repeated[..., idx]],
        axis=-1,
    )


def paired_paths(handed, repeated, nstarts, nmethods):
    """Keep every repeated result. Missing native continuations have no terminal metrics."""
    shape = nstarts, nmethods
    valid = np.array([r is not None for r in handed], dtype=bool)
    p = np.stack(repeated)
    if p.shape != (nstarts * nmethods, len(FIELDS)) or valid.shape != (len(p),):
        raise ValueError("incorrect path count")
    r = np.full(p.shape, None, dtype=object)
    gaps = np.full((len(p), 3), None, dtype=object)
    if valid.any():
        measured = np.stack([x for x in handed if x is not None])
        gaps[valid] = partition(measured, p[valid]).round(9)
        r[valid] = measured.round(9)
    valid = valid.reshape(shape)
    return dict(
        available=valid.tolist(),
        complete_starts=valid.all(axis=1).tolist(),
        handback=r.reshape(*shape, len(FIELDS)).tolist(),
        repeated=p.round(9).reshape(*shape, len(FIELDS)).tolist(),
        gaps=gaps.reshape(*shape, 3).tolist(),
    )


def intersection(left, right):
    if left["starts"] != right["starts"] or left["methods"] != right["methods"]:
        raise ValueError("different proposal panels")
    return [
        start
        for start, a, b in zip(
            left["starts"], left["complete_starts"], right["complete_starts"], strict=True
        )
        if a and b
    ]


def report(links, reference, branches, runs):
    seen = set()
    failures = []
    panels = {}
    for source in SOURCES:
        early = source == trial.early.KEY
        methods = list(trial.early.e.METHODS) if early else list(trial.f.POLICIES)
        starts = trial.early.e.ORIGINS if early else wr.ORIGINS
        by = {}
        for row in runs[source]:
            if early and row["name"] == "uniform":
                continue
            key = play.production.origin(row), row["name"]
            if key in by:
                raise ValueError("repeated joint path")
            by[key] = row
        handed = []
        repeated = []
        for origin in starts:
            for name in methods:
                link = links[origin, source, name]
                address = origin, link[0]
                item = branches[address]
                seen.add(address)
                row = by.pop((origin, name))
                match(item, row, source, link)
                if item.get("failure") is None:
                    handed.append(metrics(item, reference[origin]))
                else:
                    failures.append(
                        dict(
                            source=source,
                            start=list(origin),
                            method=name,
                            requests=link[0],
                            **item["failure"],
                        )
                    )
                    handed.append(None)
                repeated.append(metrics(row, reference[origin]))
        if by:
            raise ValueError("unmatched controllers")
        panels[source] = dict(
            starts=[list(k) for k in starts],
            methods=methods,
            native=np.stack([metrics(reference[k], reference[k]) for k in starts])
            .round(9)
            .tolist(),
            **paired_paths(handed, repeated, len(starts), len(methods)),
        )
    if set(branches) != seen or len(links) != 1920:
        raise ValueError("unused order or missing intervention")
    return dict(
        fields=list(FIELDS),
        components=["native_minus_handback", "handback_minus_repeated", "native_minus_repeated"],
        comparisons=len(links),
        distinct=len(seen),
        distinct_failed=sum(branch.get("failure") is not None for branch in branches.values()),
        complete_general=intersection(*(panels[s] for s in op.TREATMENTS)),
        failures=failures,
        panels=panels,
    )


def publish(path, out):
    orders, _ = trial.catalogue(out, True)
    reference = trial.solo.reference(out)
    raw = []
    for key, group in orders.items():
        for digest in sorted(group):
            item = json.loads(trial.address(path, key, digest).read_text())
            trial.check(item, reference[key], digest)
            raw.append(item)
    with (
        (out / (KEY + ".json.gz")).open("xb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as stream,
    ):
        for item in raw:
            stream.write(
                (
                    json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode()
            )


def replay(out):
    _, links = trial.catalogue(out, True)
    ref = trial.solo.reference(out)
    runs = {s: wr.load(out / (s + ".json.gz")) for s in SOURCES}
    branches = {}
    for item in wr.load(out / (KEY + ".json.gz")):
        origin = play.production.origin(item)
        digest = item["log"][0]["requests"]
        trial.check(item, ref[origin], digest)
        if (origin, digest) in branches:
            raise ValueError("repeated native intervention")
        branches[origin, digest] = item
    keys = [s + ".json.gz" for s in ("wego", KEY, op.KEY, *SOURCES)]
    keys.extend([op.KEY + ".npz", trial.early.KEY + ".npz"])
    return dict(
        **report(links, ref, branches, runs), source={k: trial.f.r.checksum(out / k) for k in keys}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=wr.r.OUTPUT)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if not args.replay:
        publish(args.path, args.out)
    wr.r.write(args.out / (KEY + ".json"), replay(args.out))
