"""Verify the craft factorial and pair its interventions with the original history panel."""

from __future__ import annotations

import argparse
import copy
from collections import Counter
from pathlib import Path

import numpy as np

from . import transition_crafts as crafts
from . import transition_fit as f

c, p, d, t, w, r = crafts.c, crafts.p, crafts.d, crafts.t, crafts.w, crafts.r


def name(inspection):
    return "crafts-" + ("inspection" if inspection else "fit")


def compose(choices, n):
    item = copy.deepcopy(choices["hold"])
    for i, plan in enumerate(item["plans"]):
        if n & crafts.STAFF:
            q = choices["staff"]["plans"][i]
            plan["Intent"]["Assignments"] = q["Intent"]["Assignments"]
        if n & crafts.MATERIALS:
            q = choices["materials"]["plans"][i]
            plan["Intent"]["Labor"] = q["Intent"]["Labor"]
            plan["Extraction"] = q["Extraction"]
        if n & crafts.WORK:
            plan["Work"] = choices["work"]["plans"][i]["Work"]
    return item


def facts(entry):
    plans = entry["plans"]
    material = sum(q["Intent"]["Labor"].get("MaterialGatherers", 0) for q in plans)
    jobs = Counter()
    for plan in plans:
        jobs.update({x["Role"]: x["Population"] for x in plan["Intent"]["Assignments"]})
    return [
        sum(jobs.values()),
        jobs["Gatherer"],
        material,
        jobs["Craftsperson"],
        jobs["Builder"],
        jobs["Weaver"],
        sum(len(q["Work"]) for q in plans),
        sum(len(q["Extraction"]) for q in plans),
    ]


FEATURES = (
    "residents",
    "gatherers",
    "materials",
    "general",
    "builder",
    "weaver",
    "orders",
    "sources",
)


def pack(path, job, panel):
    key = job[0]
    base = c.read(path / "matched" / key / "base.json.gz")
    folder = path / "crafts" / key
    setup = c.read(folder / "metadata.json.gz")
    digest = setup.pop("digest")
    names = crafts.schedule(panel.inspection)
    if (
        digest != w.pc.signature(setup)
        or setup["base"] != base["config"]
        or tuple(setup["names"]) != names
    ):
        raise ValueError("unknown factorial")
    entries = setup["actors"]
    trials = []
    metadata = []
    for label in names:
        row = c.read(folder / c.file_name(label))
        sig = w.pc.signature({int(k): v["orders"][label] for k, v in entries.items()})
        if row["menu"] != digest or row["arm"] != label or row["swap"]:
            raise ValueError("incorrect intervention")
        d.confirm(base, row, sig)
        trials.append(row["log"])
        metadata.append(
            dict(
                name=label,
                request=sig,
                steps=len(row["log"]),
                error=row["error"],
                first=row["log"][0]["audit"] if row["log"] else {},
            )
        )
    data = panel.data
    indices = np.flatnonzero(data["key"] == key)
    if set(map(int, entries)) != set(data["owner"][indices]):
        raise ValueError("missing actors")
    rows = []
    for i in indices:
        owner = str(data["owner"][i])
        view = c.Observation.decode(base["public"][owner]["observation"])
        info = entries[owner]
        choices = info["orders"]
        if tuple(choices) != names:
            raise ValueError("different factor order")
        requests = [choices[k] for k in names]
        for j, action in enumerate(requests):
            if compose(choices, j) != action:
                raise ValueError("another component of the order changed")
        x, edges = r.Public(view).encode(requests, [info["outlook"][k] for k in names])
        start, end = data["offset"][i : i + 2]
        np.testing.assert_equal(edges, data["edges"][start:end])
        np.testing.assert_equal(x[0, :, : r.STATIC], data["state"][i])
        np.testing.assert_equal(x[0, :, r.STATIC :], data["request"][i, 0])
        hashes = np.array([bytes.fromhex(w.pc.signature(q)) for q in requests], dtype="S32")
        np.testing.assert_equal(hashes[:1], data["hashes"][i, :1])
        y, years = (
            np.stack(v)
            for v in zip(
                *(t.future(log, owner, base["year"], False) for log in trials), strict=True
            )
        )
        np.testing.assert_equal(y[0], data["y"][i, 0])
        np.testing.assert_equal(years[0], data["years"][i, 0])
        rows.append(
            dict(
                index=i,
                hashes=hashes,
                request=x[:, :, r.STATIC :],
                labor=np.array([facts(x) for x in requests]),
                y=y,
                years=years,
            )
        )
    return rows, dict(key=key, source=digest, trials=metadata)


def run(path, out, inspection):
    panel = f.Panel(out, False, inspection)
    records = []
    audit = []
    for j, job in enumerate(crafts.jobs(path, inspection)):
        rows, stats = pack(path, job, panel)
        records.extend(rows)
        audit.append(stats)
        if j % 8 == 0:
            print(job[0], len(records), flush=True)
    file = out / (name(inspection) + ".npz")
    group = {k: np.stack([item[k] for item in records]) for k in records[0]}
    np.testing.assert_equal(group["index"], np.flatnonzero(~panel.town))
    np.savez_compressed(file, names=crafts.schedule(inspection), features=FEATURES, **group)
    c.dump(
        out / (name(inspection) + ".json.gz"),
        dict(source=panel.sha, sha256=d.digest(file), openings=audit),
    )


def load(out, panel):
    key = name(panel.inspection)
    meta = c.read(out / (key + ".json.gz"))
    file = out / (key + ".npz")
    if meta["source"] != panel.sha or meta["sha256"] != d.digest(file):
        raise ValueError("unmatched factorial inputs")
    with np.load(file, allow_pickle=False) as archive:
        b = dict(archive)
    np.testing.assert_equal(b["index"], np.flatnonzero(~panel.town))
    np.testing.assert_equal(b["features"], FEATURES)
    np.testing.assert_equal(b["names"], crafts.schedule(panel.inspection))
    for k in ("request", "hashes", "y", "years"):
        np.testing.assert_equal(b[k][:, 0], panel.data[k][b["index"], 0])
    return b, meta["sha256"]


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--inspection", action="store_true")
    args = a.parse_args()
    run(args.path, args.out, args.inspection)
