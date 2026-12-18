"""Paired labels for one-shot and renewed commitments, preserving the original inputs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import transition_civic_fit as prior
from . import transition_renewal as run

panel, g, f, t = prior.panel, prior.g, prior.f, prior.t
c, d = g.c, g.d
TAG = "renewal"


def files(out, inspection):
    stem = TAG + ("-inspection" if inspection else "-fit")
    return out / (stem + ".npz"), out / (stem + ".json.gz")


def source(out, inspection):
    if inspection:
        test = f.Panel(out, True, True)
        extra, digest = panel.load(out, test)
        return test, extra, g.signature([test.sha, digest])
    train = prior.Mixed(out, True)
    return train, train.data, train.sha


def indices(batch, extra):
    return extra["index"] if batch.inspection else np.arange(batch.n)


def local(labels, names, wanted):
    answer = {str(labels[name]): j for j, name in enumerate(names)}
    if len(names) != len(wanted) or len(answer) != len(names) or set(wanted) != set(answer):
        raise ValueError("non-bijective local profile permutation")
    return [answer[name] for name in wanted]


def receipt(branch, year):
    totals = Counter()
    for row in branch["renewal"]:
        totals.update(row)
    # Reissues above count settled decisions. Include the unaccepted final
    # joint submission in attempts only, with the last verified roster.
    totals["attempted"] = totals["reissued"] + (
        len(branch["log"][-1]["after"]) if branch["error"] is not None else 0
    )
    return dict(**d.trace(branch, year), first=g.signature(branch["log"][0]), renewal=totals)


def pack(path, job, batch, extra, idx):
    base, profiles, folder = run.sources(path, job)
    names = tuple(profiles)
    wanted = g.slots(batch.inspection) if job[3] == "native" else d.TREATMENTS["varied"]
    trials = [run.checked(path, base, folder, name, profiles[name]) for name in names]
    b = batch.data
    locations = np.flatnonzero(b["key"][idx] == job[0])
    if set(b["owner"][idx[locations]]) != set(next(iter(profiles.values()))):
        raise ValueError("unmatched owners")
    rows = []
    for row in locations:
        owner = int(b["owner"][idx[row]])
        permutation = local(base["labels"][str(owner)], names, wanted)
        orders = [profiles[names[j]][owner] for j in permutation]
        hashes = np.asarray([bytes.fromhex(g.signature(order)) for order in orders], dtype="S32")
        np.testing.assert_equal(hashes, extra["hashes"][row])
        np.testing.assert_equal(
            panel.codes(extra["request"][row]), np.array([run.triple(o) for o in orders])
        )
        y, years = (
            np.stack(items)
            for items in zip(
                *(t.future(trials[j]["log"], owner, base["year"], True) for j in permutation),
                strict=True,
            )
        )
        rows.append(dict(row=row, y=y, years=years, branch=permutation))
    audit = dict(
        key=base["key"],
        config=base["config"],
        checkpoint=base["checkpoint"],
        branches={k: receipt(v, base["year"]) for k, v in zip(names, trials, strict=True)},
    )
    return rows, audit


def materialize(path, out, inspection):
    batch, extra, digest = source(out, inspection)
    idx = indices(batch, extra)
    rows, audit = [], []
    for job in run.jobs(path):
        if (job[1]["seed"] == c.visits.HELD) != inspection:
            continue
        values, meta = pack(path, job, batch, extra, idx)
        rows.extend(values)
        audit.append(meta)
    rows.sort(key=lambda x: x["row"])
    np.testing.assert_equal([q["row"] for q in rows], np.arange(len(idx)))
    bundle = {k: np.stack([x[k] for x in rows]) for k in ("y", "years", "branch")}
    file, summary = files(out, inspection)
    np.savez_compressed(file, index=idx, **bundle)
    c.dump(summary, dict(source=digest, sha256=d.digest(file), openings=audit, version=run.VERSION))
    print(file.name, bundle["y"].shape, len(audit), flush=True)


def load(out, inspection):
    batch, extra, digest = source(out, inspection)
    data, meta = read(out, batch, extra, digest)
    return batch, extra, data, meta


def read(out, batch, extra, digest):
    inspection = batch.inspection
    file, summary = files(out, inspection)
    meta = c.read(summary)
    if (
        meta["version"] != run.VERSION
        or meta["source"] != digest
        or meta["sha256"] != d.digest(file)
    ):
        raise ValueError("changed commitment labels")
    with np.load(file, allow_pickle=False) as raw:
        data = dict(raw)
    idx = indices(batch, extra)
    np.testing.assert_equal(data["index"], idx)
    n, width, length, count = extra["y"].shape
    if data["y"].shape != (n, width, length, count) or data["years"].shape != (n, width, length):
        raise ValueError("wrong label shape")
    np.testing.assert_equal(np.sort(data["branch"], axis=1), np.tile(np.arange(width), (n, 1)))
    valid = np.isfinite(data["years"])
    np.testing.assert_equal(np.isfinite(data["y"][..., t.INDEX["people"]]), valid)
    if (np.diff(valid.astype(int), axis=-1) > 0).any() or (
        data["years"] < np.array(batch.horizons)
    ).any():
        raise ValueError("inconsistent crossing")
    return data, meta


class Renewed(prior.Mixed):
    def __init__(self, out):
        super().__init__(out, True)
        data, meta = read(out, self, self.data, self.sha)
        self.original = self.sha
        self.sha = g.signature([self.original, meta["sha256"], run.VERSION])
        self.data = dict(self.data, y=data["y"], years=data["years"])

    def supervision(self, curriculum):
        if curriculum != "varied":
            raise ValueError("unexpected renewal schedule")
        raw = self.deltas()
        if not np.isfinite(raw[:, 0]).any(0).all():
            raise ValueError("unsupported renewal outcome")
        # Freeze scales from the single-intervention fit for paired measurement.
        return (raw[:, self.slots(curriculum)] / self.scale).astype(np.float32), self.scale


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--inspection", action="store_true")
    args = parser.parse_args()
    materialize(args.path, args.out, args.inspection)
    load(args.out, args.inspection)
