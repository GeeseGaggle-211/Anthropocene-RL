"""Bind civic forks to their primary panel without admitting any outcomes into features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_civic as g
from . import transition_fit as f

d, c, r, t = g.d, g.c, f.r, f.t
CIVIC = r.IX["civic"]
DIM = len(g.POLICY)


def prefix(physical):
    return "civic-" + f.study(physical)


def name(panel):
    return prefix(panel.physical) + ("-inspection" if panel.inspection else "-fit")


def native(b):
    return np.flatnonzero(np.char.endswith(b["key"], "-native"))


def codes(request):
    # Actor encodings are ordered by the actual movement policy tuple.
    k = request[..., CIVIC, : DIM * 3].reshape((*request.shape[:-2], DIM, 3))
    if not np.all((k > 0).sum(-1) == 1) or not np.all(k >= 0):
        raise ValueError("civic instruction missing or ambiguous")
    return np.take(k.argmax(-1), [g.p.mv.POLICIES.index(x) for x in g.POLICY], axis=-1)


def validate(b, extra, names):
    idx = extra["index"]
    np.testing.assert_equal(idx, native(b))
    for key in ("request", "years", "y", "hashes"):
        np.testing.assert_equal(extra[key][:, 0], b[key][idx, 0])
    requests = extra["request"]
    if tuple(extra["names"]) != names or requests.shape[1] != len(names):
        raise ValueError("different policy menu")
    # Reconstruct the full expected action from the old encoding and only the new targets.
    expected = np.repeat(b["request"][idx, :1], len(names), axis=1)
    for j, slot in enumerate(names[1:], 1):
        for k, level in enumerate(slot):
            if level == "0":
                continue
            start = 3 * g.p.mv.POLICIES.index(g.POLICY[k])
            part = expected[:, j, CIVIC, start : start + 3]
            part[:] = 0
            part[:, g.TARGETS[k]["LH".index(level)]] = np.arcsinh(1.0)
    np.testing.assert_equal(expected, requests)
    settings = codes(requests)
    for i, digests in enumerate(extra["hashes"]):
        if len(set(digests)) != len(np.unique(settings[i], axis=0)):
            raise ValueError("mismatched request identity")


def pack(path, job, panel):
    original, base, views, orders, signatures = g.opening(path, job)
    b = panel.data
    key = job[0]
    idx = np.flatnonzero(b["key"] == key)
    if set(b["owner"][idx]) != set(views) or not len(idx):
        raise ValueError("unmatched owners")
    trials = {s: g.checked(path, base, s, q, panel.physical) for s, q in signatures.items()}
    rows = []
    for i in idx:
        owner = int(b["owner"][i])
        choices = list(orders[owner].values())
        outlook = original["public"][str(owner)]["outlook"]["hold"]
        x, edges = r.Public(views[owner]).encode(choices, [outlook] * len(choices))
        a, z = b["offset"][i : i + 2]
        np.testing.assert_equal(edges, b["edges"][a:z])
        np.testing.assert_equal(
            x[:, :, : r.STATIC], np.broadcast_to(b["state"][i], x[:, :, : r.STATIC].shape)
        )
        hashes = np.array([bytes.fromhex(g.signature(q)) for q in choices], dtype="S32")
        y, years = (
            np.stack(column)
            for column in zip(
                *(t.future(v["log"], owner, base["year"], panel.physical) for v in trials.values()),
                strict=True,
            )
        )
        rows.append(dict(index=i, hashes=hashes, request=x[:, :, r.STATIC :], y=y, years=years))
    audit = dict(
        key=key,
        checkpoint=base["checkpoint"],
        config=base["config"],
        branches={k: d.trace(v, base["year"]) for k, v in trials.items()},
    )
    return rows, audit


def materialize(path, out, inspection, physical):
    panel = f.Panel(out, physical, inspection)
    audit, rows = [], []
    for job in g.jobs(path):
        if (job[1]["seed"] == c.visits.HELD) != inspection or (physical and job[1]["index"] != 6):
            continue
        profiles, info = pack(path, job, panel)
        rows.extend(profiles)
        audit.append(info)
    extra = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    extra["names"] = np.array(g.slots(inspection))
    validate(panel.data, extra, g.slots(inspection))
    file = out / (name(panel) + ".npz")
    np.savez_compressed(file, **extra)
    c.dump(
        out / (name(panel) + ".json.gz"),
        dict(source=panel.sha, sha256=d.digest(file), openings=audit),
    )
    print(name(panel), extra["y"].shape, flush=True)


def load(out, panel):
    file = out / (name(panel) + ".npz")
    meta = c.read(out / (name(panel) + ".json.gz"))
    if meta["source"] != panel.sha or meta["sha256"] != d.digest(file):
        raise ValueError("unmatched policy panel")
    with np.load(file, allow_pickle=False) as archive:
        extra = dict(archive)
    validate(panel.data, extra, g.slots(panel.inspection))
    return extra, meta["sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--inspection", action="store_true")
    args = parser.parse_args()
    for mode in (False, True):
        materialize(args.path, args.out, args.inspection, mode)
