"""All six action blocks competing on the original scripted development histories."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import dagger_audit as audit

b, c, d, a, v = audit.b, audit.c, audit.d, audit.a, audit.v
VERSION = "joint-menu-dev-v1"
WIDTHS = (len(a.CORE), a.M, 25, 37, 49)
STYLES = ("core", a.CROSS, *a.BLOCKS)
ADDITIONS = (
    *(f"{a0}-{a1}" for a0, a1 in a.MOVES),
    *(k for k, _, _ in a.BIDS["prices"]),
    *(k for k in a.crafts.NAMES if k not in ("hold", "staff-work")),
    *(
        f"{prefix}-{flavor}"
        for flavor in ("water", "pastoral", "fields")
        for prefix in ("rights", "food")
    ),
    *(
        f"{prefix}-{flavor}"
        for flavor in ("commons", "capital")
        for prefix in ("rules", "staff", "fund")
    ),
    *(
        f"{name}{suffix}"
        for name in ("CanalConstruction", "KilnConstruction", "Housing")
        for suffix in ("", "-bundle")
    ),
)
SLOTS = ("request", "names", "hashes", "labels", "length", "y", "years")


def extend(client, root, owner, view, choice):
    """Add public alternatives after the original joint is frozen. Never resample a peer."""
    offers = dict(zip(choice.names, choice.programs, strict=True))
    for block in a.BLOCKS:
        options = a.menu(view, block)
        if [b.SIGN(options[k]) for k in a.CORE] != choice.hashes[: len(a.CORE)]:
            raise ValueError("different shared strategy")
        offers.update(options)
    full = b.encode(client, root, owner, view, offers)
    if len(full.names) != WIDTHS[-1] or full.hashes[: a.M] != choice.hashes:
        raise ValueError("changed order on expansion")
    full.selected = choice.selected
    return full


def recipe(job, origin):
    config = v.describe(b.SCRIPTS, 0, "dev", None, d.BUILD)
    return b.SIGN([VERSION, origin, v.identity(job, config)])


def previous(out):
    panel = d.visits(out, b.SCRIPTS, 0, "dev")
    records = c.read(out / "visits/dev/rotation-0.json.gz")["entries"]
    return panel, records


def replay(entry):
    # Censor only extra alternatives in this comparison with the 13 original slots.
    log = [
        dict(row, events=[e for e in row["events"] if e["slot"] is None or e["slot"] < a.M])
        for row in entry["log"]
    ]
    return entry["key"], entry["initial"], entry["rows"], log


def collisions(panel):
    """Group distinct requests with exactly equal visible features within the same opening."""
    queries = panel.b["request"]
    truth = panel.b["y"]
    valid = panel.valid()
    grouped = []
    for row in range(panel.rows):
        keys = {}
        for j in np.flatnonzero(valid[row]):
            q = queries[row, j]
            signature = np.where(q == 0, 0, q).tobytes()
            keys.setdefault(signature, []).append(int(j))
        for ids in keys.values():
            if len(ids) < 2:
                continue
            y = truth[row, ids, :2]
            seen = np.isfinite(y)
            masked = np.any(seen, axis=0) != np.all(seen, axis=0)
            low = np.min(np.where(seen, y, np.inf), axis=0)
            high = np.max(np.where(seen, y, -np.inf), axis=0)
            different = high > low
            grouped.append(
                dict(
                    row=row,
                    slots=ids,
                    people=different[:, 0].tolist(),
                    masks=masked.sum(axis=1).tolist(),
                    different=[
                        [k for k, flag in zip(d.t.TARGETS, bits, strict=True) if flag]
                        for bits in different
                    ],
                )
            )
    return grouped


def check(panel, entries, original, history):
    if panel.arms != WIDTHS[-1] or panel.rows != 72 or panel.town.sum() != 24:
        raise ValueError("different opportunity cohort")
    if list(map(replay, entries)) != list(map(replay, history)):
        raise ValueError("changed committed history")
    for key, x in original.b.items():
        if key != "queries":
            observed = panel.b[key][:, : a.M] if key in SLOTS else panel.b[key]
            np.testing.assert_equal(observed, x, err_msg=key)
    if (
        not (panel.b["names"] == panel.b["names"][:1]).all()
        or len(set(panel.b["names"][0])) != panel.arms
        or tuple(panel.b["names"][0, a.M :]) != ADDITIONS
    ):
        raise ValueError("different policy names")
    report = audit.trajectory(panel, entries, "dev", b.SCRIPTS, 0)
    audit.verify(panel, b.SCRIPTS, None, width=WIDTHS[-1])
    counts, conflicts = audit.aliases(panel)
    return dict(
        logs=report, conflicts=conflicts, aliases=counts.tolist(), collisions=collisions(panel)
    )


def collect(client, root, path, out, part, parts):
    if client.build != d.BUILD:
        raise ValueError("different host")
    original, history = previous(out)
    jobs = list(b.jobs(root, "dev"))
    for job, ref in list(zip(jobs, history, strict=True))[part::parts]:
        key = job[0]
        file = path / "union" / (key + ".npz")
        signature = recipe(job, original.origin)
        if not file.with_suffix(".json.gz").exists():
            start = time.monotonic()
            print("start", key, flush=True)
            log, visits = b.collect(client, job, 0, None, extend=extend)
            v.write(file, dict(**log, split="dev", config=signature), visits)
            print("done", key, len(visits), round(time.monotonic() - start, 1), flush=True)
        row = v.check(file, signature)
        if replay(row) != replay(ref):
            raise ValueError("different trajectory " + key)


def publish(root, path, out):
    original, history = previous(out)
    arrays, entries = [], []
    for job in b.jobs(root, "dev"):
        file = path / "union" / (job[0] + ".npz")
        entries.append(v.check(file, recipe(job, original.origin)))
        arrays.append(d.read_array(file))
    data = v.concatenate(arrays)
    panel = d.decode(data, "", "dev")
    report = check(panel, entries, original, history)
    file = out / "union/dev.npz"
    d.save_array(file, **data)
    c.dump(
        file.with_suffix(".json.gz"),
        dict(
            original=original.origin,
            sha256=d.f.data.digest(file),
            build=d.BUILD,
            version=VERSION,
            entries=entries,
            report=report,
        ),
    )
    print(report["logs"], panel.valid().sum(), len(report["conflicts"]))


def load(out):
    original, history = previous(out)
    file = out / "union/dev.npz"
    index = c.read(file.with_suffix(".json.gz"))
    digest = d.f.data.digest(file)
    if (index["sha256"], index["original"], index["build"], index["version"]) != (
        digest,
        original.origin,
        d.BUILD,
        VERSION,
    ):
        raise ValueError("changed union panel")
    panel = d.decode(d.read_array(file), digest, "dev")
    report = check(panel, index["entries"], original, history)
    if b.SIGN(report) != b.SIGN(index["report"]):
        raise ValueError("different union audit")
    return panel, original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--probe", type=Path)
    args = p.parse_args()
    if not 0 <= args.part < args.parts or (args.publish and args.parts != 1):
        p.error("bad shard")
    d.f.setup()
    d.f.data.calendar.check_code()
    if args.publish:
        publish(args.root, args.path, args.out)
    else:
        with c.w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as host:
            collect(host, args.root, args.path, args.out, args.part, args.parts)


if __name__ == "__main__":
    main()
