"""Single-village forks in the same generated worlds and same local action support."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import transition_live as live

c = live.c
d = live.d
p = live.p
w = live.w


def select(base):
    def rank(pair):
        owner, public = pair
        digests = {k: w.pc.signature(q) for k, q in public["orders"].items()}
        edits = {digests[k] for k in p.PROBES} - {digests["hold"]}
        return -len(edits), -len(set(digests.values())), int(owner)

    rows = sorted(base["public"].items(), key=rank)
    if len(rows) < 2:
        raise ValueError("a map requires peers")
    return [int(rows[pos][0]) for pos in (0, len(rows) // 2)]


def local(orders, owner, base, slot):
    mapped = d.source_order(base["labels"][str(owner)], p.HELD)
    branch = mapped[p.HELD.index(slot)]
    return {i: {"single": menu[branch if i == owner else "hold"]} for i, menu in orders.items()}


def destination(path, key, owner):
    return path / "single" / key / f"{owner}.json.gz"


def collect(path, client, job):
    key, initial, addr, history = job
    directory = path / "matched" / key
    base = c.read(directory / "base.json.gz")
    root, signature = c.load_save(client, initial, addr, history)
    if signature != base["checkpoint"] or base["focal"] is not None:
        raise ValueError("wrong map")
    snap = client.capture(root)
    views = {i: client.observe(root, i) for i in root.players}
    orders = {i: {} for i in root.players}
    for b in p.HELD:
        for i, req in d.calendar.committed(base, b).items():
            orders[i][b] = req
    reference = c.read(directory / c.file_name("hold"))
    if w.pc.signature({i: q["hold"] for i, q in orders.items()}) != reference["log"][0]["requests"]:
        raise ValueError("different comparison")
    for owner in select(base):
        file = destination(path, key, owner)
        started = time.monotonic()
        if not file.exists():
            trials = {}
            caches = {}
            for name in p.HELD:
                request = local(orders, owner, base, name)
                signature = w.pc.signature({i: q["single"] for i, q in request.items()})
                if signature not in caches:
                    trial = c.rollout(
                        client,
                        client.restore(snap),
                        views,
                        request,
                        key + f"/single/{owner}/{name}",
                        "single",
                        None,
                        False,
                    )
                    trial["config"] = base["config"]
                    if trial["log"] and trial["log"][0]["requests"] != signature:
                        raise ValueError("misapplied edit")
                    caches[signature] = trial
                trials[name] = caches[signature]
            c.dump(file, dict(key=key, owner=owner, config=base["config"], trials=trials))
        record = c.read(file)
        if record["config"] != base["config"] or record["owner"] != owner or record["key"] != key:
            raise ValueError("stale single-village experiment")
        trials = record["trials"]
        if (
            trials["hold"]["log"] != reference["log"]
            or trials["hold"]["error"] != reference["error"]
        ):
            raise ValueError("failed to recover reference trajectory")
        for name, trial in trials.items():
            req = local(orders, owner, base, name)
            actual = base["public"][str(owner)]["orders"][name]
            if w.pc.signature(actual) != w.pc.signature(req[owner]["single"]):
                raise ValueError("not the indicated local edit")
            d.confirm(base, trial, w.pc.signature({i: q["single"] for i, q in req.items()}))
        fails = [name for name, z in trials.items() if z["error"]]
        print(key, owner, fails, round(time.monotonic() - started, 1), flush=True)
    client.drop(snap)


def materialize(path, out):
    panel = live.f.Panel(out, False, True)
    b = panel.data
    columns = []
    snapshots = []
    for key, *_ in live.jobs(path):
        base = c.read(path / "matched" / key / "base.json.gz")
        for pos, owner in enumerate(select(base)):
            indices = np.flatnonzero((b["key"] == key) & (b["owner"] == owner))
            if len(indices) != 1:
                raise ValueError("unmatched panel member")
            index = int(indices[0])
            trials = c.read(destination(path, key, owner))["trials"]
            future = [
                d.targets.future(trials[name]["log"], owner, base["year"], False) for name in p.HELD
            ]
            state, years = (np.stack(z) for z in zip(*future, strict=True))
            np.testing.assert_equal(b["y"][index, 0], state[0])
            for name in ("cheap", "dear"):
                x = trials[name]["log"]
                if x and d.trade(x[0], owner) != d.trade(trials["hold"]["log"][0], owner):
                    raise ValueError("immediate price response")
            columns.append(dict(index=index, rank=pos, y=state, years=years))
            snapshots.append(
                dict(
                    key=key,
                    owner=owner,
                    rank=pos,
                    signatures={k: d.trace(x, base["year"]) for k, x in trials.items()},
                )
            )
    file = out / "unilateral.npz"
    np.savez_compressed(file, **{k: np.stack([x[k] for x in columns]) for k in columns[0]})
    c.dump(
        out / "unilateral.json.gz",
        dict(sha256=d.digest(file), inspection=panel.sha, members=snapshots),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=live.f.DEFAULT_OUT)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--materialize", action="store_true")
    args = parser.parse_args()
    d.calendar.check_code()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    if args.materialize:
        materialize(args.path, args.out)
    else:
        with w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as cli:
            for job in live.jobs(args.path)[args.part :: args.parts]:
                collect(args.path, cli, job)
