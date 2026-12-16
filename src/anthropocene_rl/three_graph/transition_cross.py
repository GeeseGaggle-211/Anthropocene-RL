"""Verify what a strategy predicts when its trade schedule comes from another strategy."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np

from . import transition_data as d

c, t, r, w = d.c, d.targets, d.records, d.w
PROGRAMS = d.TREATMENTS["varied"]
N = len(PROGRAMS)
SLOTS = np.arange(N)
CONTROL = SLOTS * (N + 1)
H = 2


def combine(plan, prices):
    """Use enacted public inputs only. Do not import the donor's work or other terms."""
    order = copy.deepcopy(plan)
    for a, b in zip(order["plans"], prices["plans"], strict=True):
        if a["Camp"] != b["Camp"]:
            raise ValueError("different owner for price schedule")
        a["Intent"]["Labor"]["TradeValues"] = copy.deepcopy(b["Intent"]["Labor"]["TradeValues"])
    return order


def index(row, shift):
    return row * N + (row + shift) % N


def menu(client, root, who, view, entry):
    # JSON object keys in archived hunt modes are strings. Submit fresh typed orders.
    local = c.p.menu(view, c.p.HELD)
    original = [local[name] for name in PROGRAMS]
    options = [combine(a, b) for a in original for b in original]
    advice, count = c.f.estimates(options, lambda req: client.project(root, who, req))
    signatures = [w.pc.signature(a) for a in options]
    for label, q in zip(PROGRAMS, CONTROL, strict=True):
        if (
            signatures[q] != w.pc.signature(entry["orders"][label])
            or advice[q] != entry["outlook"][label]
        ):
            raise ValueError("different diagonal order or public projection")
    facts, links = r.Public(view).encode(options, advice)
    np.testing.assert_equal(
        facts[:, :, : r.STATIC],
        np.broadcast_to(facts[:1, :, : r.STATIC], facts[:, :, : r.STATIC].shape),
    )
    return options, dict(
        request=facts[:, :, r.STATIC :],
        state=facts[0, :, : r.STATIC],
        edges=links,
        hashes=np.array([bytes.fromhex(q) for q in signatures], dtype="S32"),
        queries=count,
    )


def execute(client, frozen, key, actors, orders, focal, program, shift):
    lineage = c.book.founders(actors)
    before = c.book.state(actors, lineage)
    root = client.restore(frozen)
    log = []
    for k in range(H):
        if not root.players:
            break
        try:
            row, root, views, before, lineage = c.step(
                client, root, orders, f"{key}/cross/{program}/{shift}/{k}", before, lineage
            )
        except c.DecisionError as exc:
            return dict(
                log=log, error=dict(at=k + 1, message=str(exc), requests=w.pc.signature(orders))
            )
        log.append(row)
        if k + 1 < H:
            orders = {
                i: c.p.continue_policy(
                    v, peer=focal is not None and lineage[c.book.camp_id(v)] != focal
                )
                for i, v in views.items()
            }
    return dict(log=log, error=None)


def collect(path, client, job):
    key, initial, addr, arm = job
    if initial["seed"] != c.visits.HELD:
        raise ValueError("inspection only")
    source = path / "matched" / key
    base = c.read(source / "base.json.gz")
    folder = path / "cross" / key
    root, checksum = c.load_save(client, initial, addr, arm)
    if base["checkpoint"] != checksum or base["key"] != key:
        raise ValueError("different source")
    views = {}
    peer = {}
    panels = {}
    offers = {}
    for i in root.players:
        raw, v = c.fetch(client, root, i)
        views[i] = v
        if str(i) not in base["public"]:
            peer[i] = c.p.continue_policy(v, peer=True)
            continue
        entry = base["public"][str(i)]
        if raw != entry["observation"]:
            raise ValueError("different public frame")
        offers[i], panels[i] = menu(client, root, i, v, entry)
    prior, checks = d.fields(base, c.p.HELD, peer)
    expected = {int(o): [PROGRAMS.index(base["labels"][o][p]) for p in PROGRAMS] for o in prior}
    if set(expected) != set(offers):
        raise ValueError("missing owner")
    future = {i: [[None] * N for _ in PROGRAMS] for i in offers}
    audit = []
    snap = client.capture(root)
    try:
        for k, label in enumerate(PROGRAMS):
            earlier = c.read(source / c.file_name(label))
            d.confirm(base, earlier, checks[label])
            for shift in range(N):
                controls = {i: index(rows[k], shift) for i, rows in expected.items()}
                joint = {i: offers[i][slot] for i, slot in controls.items()} | peer
                sig = w.pc.signature(joint)
                target = folder / f"{label}-{shift}.json.gz"
                if not target.exists():
                    result = execute(client, snap, key, views, joint, base["focal"], label, shift)
                    c.dump(target, dict(config=base["config"], **result))
                actual = c.read(target)
                d.confirm(base, actual, sig)
                if not shift and (
                    checks[label] != sig or actual["log"] != earlier["log"][:H] or actual["error"]
                ):
                    raise ValueError("different diagonal trace")
                for i, slot in controls.items():
                    z = t.future(actual["log"], i, base["year"], False)[0][:H]
                    a, b = divmod(slot, N)
                    if future[i][a][b] is not None:
                        raise ValueError("duplicate assignment")
                    future[i][a][b] = z
                audit.append(
                    dict(
                        label=label,
                        shift=shift,
                        digest=sig,
                        steps=len(actual["log"]),
                        error=actual["error"],
                    )
                )
    finally:
        client.drop(snap)
    target = folder / "panel.npz"
    y = np.asarray(list(future.values()), dtype=np.float64)
    if y.shape != (len(offers), N, N, H, t.D):
        raise ValueError("incomplete owner assignment")
    for i in offers:
        np.testing.assert_equal(prior[str(i)]["edge"], panels[i]["edges"])
    np.savez_compressed(
        target,
        owner=list(offers),
        y=y,
        **{
            field: np.stack([v[field] for v in panels.values()])
            for field in ("request", "state", "hashes")
        },
        position=np.array(list(expected.values())),
    )
    c.dump(
        folder / "audit.json.gz",
        dict(
            key=key,
            sha256=d.digest(target),
            config=base["config"],
            traces=audit,
            queries=sum(v["queries"] for v in panels.values()),
        ),
    )
    return len(offers), sum(x["error"] is not None for x in audit)


def jobs(path):
    entries = [x for x in c.starts(path) if x[1]["seed"] == c.visits.HELD]
    if len(entries) != 72:
        raise ValueError("expected all inspection starts")
    return entries


def run(path, probe, part, parts):
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for entry in jobs(path)[part::parts]:
            if (path / "cross" / entry[0] / "audit.json.gz").exists():
                continue
            start = time.monotonic()
            n, errors = collect(path, client, entry)
            print(entry[0], n, errors, round(time.monotonic() - start, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid split")
    d.calendar.check_code()
    run(args.path, args.probe, args.part, args.parts)


if __name__ == "__main__":
    main()
