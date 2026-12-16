"""Isolate the staffing change in the fields program on original inspection saves only."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import transition_fit as f
from .transition_roll import canonical

d, r, t = f.data, f.r, f.t
c, p, cal = d.c, d.p, d.calendar
signature = d.w.pc.signature
crew = p.q.crews
POLICIES = (
    ("Steward", "Farmer"),
    ("Farmer", "Steward"),
    ("Steward", "Herder"),
    ("Farmer", "Herder"),
)
LEVELS = range(1, 5)
NAMES = ("hold", *(f"{a}-{b}/{level}" for a, b in POLICIES for level in LEVELS))
TAG = "steward"


def counts(order):
    (plan,) = order["plans"]
    return Counter({a["Role"]: a["Population"] for a in plan["Intent"]["Assignments"]})


def positions(b):
    # Actor-visible requests alone define the cohort. No labels or predictions.
    columns = [list(b["names"]).index(k) for k in ("hold", "fields")]
    levels = b["request"][:, columns][:, :, r.IX["Steward"], 0]
    return np.flatnonzero((np.char.find(b["key"], "-Towns-") < 0) & (levels[:, 0] > levels[:, 1]))


def portions(n):
    if n < 4:
        raise ValueError("need four distinct crew sizes")
    return tuple(n * j // 4 for j in LEVELS)


def programs(view, opening, full):
    if len(opening["plans"]) != 1:
        raise ValueError("need one local plan")
    plan = opening["plans"][0]
    old = counts(opening)
    new = counts(full)
    size = old["Steward"] - new["Steward"]
    if new != old + Counter(Farmer=size) - Counter(Steward=size):
        raise ValueError("unexpected fields transfer")
    roles = crew.roles(view, plan["Camp"])
    if not {"Farmer", "Steward"} <= set(roles):
        raise ValueError("missing required role")
    result = [opening]
    for a, b in POLICIES:
        if b not in roles:
            continue
        for n in portions(size):
            proposal = crew.intervention(opening, 0, a, b, n, False)
            after = counts(proposal)
            if after != old + Counter({b: n}) - Counter({a: n}) or sum(after.values()) != sum(
                old.values()
            ):
                raise ValueError("not an isolated transfer")
            result.append(proposal)
    if len(result) not in (9, 17) or len(set(map(signature, result))) != len(result):
        raise ValueError("ambiguous occupational transfer")
    return result, size


def step(client, frozen, base, orders, nonce):
    state = {int(k): v for k, v in base["state"].items()}
    parents = {int(k): v for k, v in base["founders"].items()}
    row, *_ = c.step(client, client.restore(frozen), orders, nonce, state, parents)
    return canonical(row)


def entry(path, key, owner):
    return path / TAG / key / (str(owner) + ".npz")


def visit(client, snap, path, base, common, prior, idx, panel):
    key = base["key"]
    b = panel.data
    owner = int(b["owner"][idx])
    info = base["public"][str(owner)]
    root = client.restore(snap)
    raw, view = c.fetch(client, root, owner)
    if raw != info["observation"] or b["key"][idx] != key:
        raise ValueError("different public opening")
    plans, size = programs(view, common[owner], info["orders"]["fields"])
    digests = list(map(signature, plans))
    bands, queries = c.f.estimates(plans, lambda q: client.project(root, owner, q))
    if queries != len(plans) or bands[0] != info["outlook"]["hold"]:
        raise ValueError("wrong economic forecast")
    x, links = r.Public(view).encode(plans, bands)
    left, right = b["offset"][idx : idx + 2]
    np.testing.assert_equal(links, b["edges"][left:right])
    np.testing.assert_equal(
        x[:, :, : r.STATIC], np.broadcast_to(b["state"][idx], x[:, :, : r.STATIC].shape)
    )
    np.testing.assert_equal(x[0, :, r.STATIC :], b["request"][idx, 0])
    scope = signature([TAG, panel.sha, base["config"], owner, size, digests])
    dest = entry(path, key, owner)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as data:
            if json.loads(str(data["info"]))["scope"] != scope:
                raise ValueError("stale intervention")
        return
    y = np.full((len(NAMES), t.D), np.nan)
    years = np.full(len(NAMES), np.nan)
    request = np.zeros((len(NAMES), *x.shape[1:-1], x.shape[-1] - r.STATIC), dtype=x.dtype)
    request[: len(plans)] = x[:, :, r.STATIC :]
    active = np.arange(len(NAMES)) < len(plans)
    receipts = []
    for j, plan in enumerate(plans):
        joint = common | {owner: plan}
        digest = signature(joint)
        record = dict(local=digests[j], joint=digest, error=None)
        try:
            result = prior if not j else step(client, snap, base, joint, f"{TAG}/{key}/{owner}/{j}")
        except c.DecisionError as exc:
            record["error"] = str(exc)
        else:
            if (
                result["requests"] != digest
                or result["start"] != prior["start"]
                or result["duration"] != prior["duration"]
            ):
                raise ValueError("different request or settlement interval")
            values, elapsed = t.future([result], owner, base["year"], False)
            y[j] = values[0]
            years[j] = elapsed[0]
            record.update(identity=signature(result), children=len(result["children"]))
        receipts.append(record)
    np.testing.assert_equal(y[0], b["y"][idx, 0, 0])
    summary = dict(
        key=key,
        owner=owner,
        scope=scope,
        config=base["config"],
        checkpoint=base["checkpoint"],
        queries=queries,
        receipts=receipts,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            index=idx,
            request=request,
            y=y,
            years=years,
            active=active,
            size=size,
            info=json.dumps(summary, allow_nan=False),
        )
    tmp.replace(dest)


def jobs(path, b):
    chosen = positions(b)
    keys = b["key"][chosen]
    for job in c.starts(path, "maps"):
        ix = chosen[keys == job[0]]
        if len(ix):
            if job[1]["seed"] != c.visits.HELD:
                raise ValueError("inspection only")
            yield job, ix


def collect(client, path, panel, job, indices):
    key, initial, addr, controller = job
    root, checkpoint = c.load_save(client, initial, addr, controller)
    folder = path / "matched" / key
    base = c.read(folder / "base.json.gz")
    if checkpoint != base["checkpoint"] or set(root.players) != set(map(int, base["public"])):
        raise ValueError("different starting position")
    common = cal.committed(base, "hold")
    snap = client.capture(root)
    try:
        reference = step(client, snap, base, common, f"{TAG}/{key}/hold")
        if reference != c.read(folder / c.file_name("hold"))["log"][0]:
            raise ValueError("continuity did not replay")
        for idx in indices:
            visit(client, snap, path, base, common, reference, idx, panel)
    finally:
        client.drop(snap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("bad shard")
    cal.check_code()
    inspection = f.Panel(args.out, False, True)
    schedule = list(jobs(args.path, inspection.data))
    with d.w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as cli:
        for j, ix in schedule[args.part :: args.parts]:
            start = time.monotonic()
            collect(cli, args.path, inspection, j, ix)
            print(j[0], len(ix), round(time.monotonic() - start, 1), flush=True)
