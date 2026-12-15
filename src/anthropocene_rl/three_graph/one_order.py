"""Dispatch one frozen joint order, then return every player to ordinary native control."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from . import early_report as early
from . import forecast_unilateral as solo

f, op, wr = early.f, early.op, early.wr
w = op.w
KEY = "one-order"


def submissions(out, include_early=False):
    table, scores = op.read(out)
    for (origin, source, name), choice in op.emit(table, scores):
        yield table, origin, source, name, choice
    if include_early:
        subset = [
            v for v in table if op.indices(v)[0] in early.e.ORIGINS and v["source"] == f.ANCHORED
        ]
        extra = early.data.read(out, early.KEY)
        if tuple(extra["names"]) != tuple(early.e.METHODS):
            raise ValueError("changed early questions")
        for (origin, _, name), choice in op.emit(
            subset, extra["scores"], methods=tuple(early.e.METHODS)
        ):
            yield subset, origin, early.KEY, name, choice


def request_for_client(body):
    # JSON keys arrive as strings. DecisionClient checks integer IDs before
    # encoding the exact same dictionary for native play.
    hunts = body["hunts"]
    if any(not k.isascii() or not k.isdecimal() or str(int(k)) != k for k in hunts):
        raise ValueError("noncanonical party key")
    return dict(body, hunts={int(k): v for k, v in hunts.items()})


def catalogue(out, include_early=False):
    orders = defaultdict(dict)
    assignments = {}
    for table, key, source, name, (digest, metadata) in submissions(out, include_early):
        profile = f.ANCHORED if source == early.KEY else source
        root = next(z for z in table if op.indices(z) == (key, profile))
        requests = {
            v["owner"]: request_for_client(v["orders"][metadata[str(v["owner"])]["index"]])
            for v in root["cells"]
        }
        tag = (key, source, name)
        if (
            w.pc.signature(requests) != digest
            or tag in assignments
            or orders[key].setdefault(digest, requests) != requests
        ):
            raise ValueError("incorrect authority or request identifier")
        assignments[tag] = (digest, metadata)
    if len(assignments) != 1512 + 408 * int(include_early) or set(orders) != set(wr.ORIGINS):
        raise ValueError("incomplete intervention sample")
    return orders, assignments


def resolve(client, snap, calc, origin, digest, request):
    if w.pc.signature(request) != digest:
        raise ValueError("different opening order")
    root = client.restore(snap)
    log = []
    failure = None
    for i in range(w.STEPS):
        if not root.players:
            break
        nonce = f"{origin['sha']}/{digest}/{i}"
        stamp = dict(t=root.turn, days=root.days, owners=list(root.players))
        if i == 0:
            step = w.dispatch(client, root, nonce, request)
            stamp.update(requests=digest, audit=w.audit(request, step))
        else:
            try:
                step = client.step(root, nonce, native=root.players)
            except w.DecisionError as exc:
                # The original request was accepted. Preserve the last good
                # state when the host refuses a later, fully native decision.
                if str(exc) != "rejected":
                    raise
                failure = dict(**stamp, reason=str(exc), decision=i + 1)
                break
            stamp.update(native=list(root.players))
        log.append(dict(**stamp, after=list(step.after.players), duration=step.duration))
        root = step.after
    checkpoint = client.save(root).native
    scores = calc(len(log), checkpoint)
    if (scores["closing"]["Turn"], scores["closing"]["Days"]) != (root.turn, root.days):
        raise ValueError("incorrect final boundary")
    if failure is not None:
        scores["failure"] = failure
    return dict(
        origin=origin, build=client.build, terminal=checkpoint.split(":")[2], log=log, **scores
    )


def check(branch, reference, digest):
    if (
        branch["origin"] != reference["origin"]
        or branch["build"] != reference["build"]
        or len(bytes.fromhex(branch["terminal"])) != 32
        or not branch["log"]
    ):
        raise ValueError("wrong starting snapshot or missing resolution")
    people = reference["origin"]["initial"]["people"]
    step = reference["log"][0]
    t, days, owners = step["t"], step["days"], step["owners"]
    for i, (event, ledger) in enumerate(zip(branch["log"], branch["intervals"], strict=True)):
        if (
            event["t"] != t
            or event["days"] != days
            or event["owners"] != owners
            or not owners
            or len(set(owners)) != len(owners)
            or ledger["StartDays"] != days
            or ledger["Duration"] != event["duration"]
            or event["duration"] <= 0
        ):
            raise ValueError("calendar or roster mismatch")
        if i == 0:
            if (
                event.get("requests") != digest
                or "native" in event
                or any(v < 0 for v in event["audit"].values())
            ):
                raise ValueError("missing or modified opening")
        elif event.get("native") != owners or "requests" in event or "audit" in event:
            raise ValueError("native continuation required")
        people += ledger["births"] - ledger["deaths"]
        t += 1
        days += ledger["Duration"]
        owners = event["after"]
        if bool(people) != bool(owners) or people < 0 or len(set(owners)) != len(owners):
            raise ValueError("invalid survival account")
    end = branch["closing"]
    failure = branch.get("failure")
    if failure is not None and (
        not people
        or len(branch["log"]) >= w.STEPS
        or failure
        != dict(reason="rejected", t=t, days=days, owners=owners, decision=len(branch["log"]) + 1)
    ):
        raise ValueError("unmatched rejected continuation")
    if (
        (end["Turn"], end["Days"], end["people"]) != (t, days, people)
        or len(branch["log"]) > w.STEPS
        or (failure is None and people and len(branch["log"]) != w.STEPS)
    ):
        raise ValueError("incorrect horizon or terminal population")


def address(path, key, digest):
    return path / KEY / f"{key[0]}-{key[1]}-{digest}.json"


def run(path, probe, out, part, total, include_early, trace=None):
    if not 0 <= part < total:
        raise ValueError("invalid partition")
    outdir = path / KEY
    outdir.mkdir(exist_ok=True)
    ref = solo.reference(out)
    orders, links = catalogue(out, include_early)
    print("jobs", len(links), {str(k): len(v) for k, v in orders.items()}, flush=True)
    with (
        w.DecisionClient(["dotnet", str(trace or probe)], privileged=True) as client,
        w.accountant(probe) as calc,
    ):
        for shape in w.ld.SHAPES:
            for origin, checkpoint in w.roots(path, shape):
                key = shape, origin["t"]
                baseline = ref[key]
                if origin != baseline["origin"] or baseline["build"] != client.build:
                    raise ValueError("different starting save")
                jobs = [(h, r) for h, r in orders[key].items() if int(h, 16) % total == part]
                frame = client.load(w.Checkpoint(client.build, checkpoint, ()))
                snap = client.capture(frame)
                try:
                    if part == 0 and trace is None:
                        native = w.play(client, snap, calc, None, *key, "native")
                        if any(value != baseline[k] for k, value in native.items()):
                            raise ValueError("native reference differs")
                        print("native", *key, len(jobs), flush=True)
                    for h, request in jobs:
                        dest = address(path, key, h)
                        if trace is not None or dest.exists():
                            prior = json.loads(dest.read_text())
                            check(prior, baseline, h)
                            if trace is not None and prior.get("failure") is not None:
                                replayed = resolve(client, snap, calc, origin, h, request)
                                if replayed != prior:
                                    raise ValueError("failed continuation did not reproduce")
                                print("verified rejection", *key, h, flush=True)
                            continue
                        now = time.monotonic()
                        branch = resolve(client, snap, calc, origin, h, request)
                        check(branch, baseline, h)
                        with dest.open("x") as stream:
                            json.dump(branch, stream, separators=(",", ":"), allow_nan=False)
                        print(
                            "native-rejection" if branch.get("failure") else "ok",
                            *key,
                            h[:10],
                            branch["closing"]["people"],
                            round(time.monotonic() - now, 2),
                            flush=True,
                        )
                finally:
                    client.drop(snap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=wr.r.OUTPUT)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--early", action="store_true")
    parser.add_argument(
        "--trace-rejections",
        type=Path,
        help="Offline ContinuationTrace DLL. Requires completed collection. No writes.",
    )
    args = parser.parse_args()
    run(args.path, args.probe, args.out, args.part, args.parts, args.early, args.trace_rejections)
