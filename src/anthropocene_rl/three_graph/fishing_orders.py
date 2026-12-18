"""Hold the same decision and cross intact instructions from different public requests."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import priority_paths as audit

q, g = audit.q, audit.g
play = q.play
mix = g.mix
OTHERS = tuple(k for k in g.d.TASKS if k != "fishing")
FIELDS = ("t", "owner", "view_hash")
COUNTS = (len(play.ASKED), len(play.STARTS), len(OTHERS), 8)


def group(view, order):
    if order["Kind"] in ("FissionPolicy", "ImmigrationPolicy", "CivicFocus"):
        return 2
    return 0 if f"settlement:{order['Entity']}" in view.entities else 1


def assemble(view, settlement, party, policy):
    """Use settlement order positions as a template. Replace each other order in place."""
    parties = [k for k in party["orders"] if group(view, k) == 1]
    policies = [k for k in policy["orders"] if group(view, k) == 2]
    queues = ([], parties, policies)
    orders = []
    for old in settlement["orders"]:
        part = group(view, old)
        if not part:
            orders.append(old)
            continue
        if not queues[part]:
            raise ValueError("missing subject")
        new = queues[part].pop(0)
        if new["Entity"] != old["Entity"] or (part == 2 and new["Kind"] != old["Kind"]):
            raise ValueError("changed subject or policy")
        orders.append(new)
    if parties or policies:
        raise ValueError("extra subject")
    return dict(orders=orders, plans=settlement["plans"], hunts=party["hunts"])


def catalog(view, original):
    if set(original["traces"]) != set(play.METHODS):
        raise ValueError("unmatched policies")
    ids = {}

    def blocks(body):
        codes = audit.split(view, body, ids)
        return tuple(codes[audit.J[k]] for k in audit.BLOCKS)

    # Each block has its own position. No numeric code is an actor feature.
    programs = original["requests"]
    codes = [blocks(o) for o in programs]
    if len(set(codes)) != len(codes):
        raise ValueError("ambiguous crossover")
    for body in programs:
        if assemble(view, body, body, body) != body:
            raise ValueError("incomplete action partition")
    by_code = {k: i for i, k in enumerate(codes)}
    replay = programs[0]
    requests = [replay]
    roles = np.empty(COUNTS, dtype=np.int32)
    for i, name in enumerate(play.ASKED):
        for j, seed in enumerate(play.STARTS):

            def ref(task, name=name, seed=seed):
                return original["traces"][f"{name}_{task}_{seed}"]["index"]

            right = ref("fishing")
            for k, task in enumerate(OTHERS):
                left = ref(task)
                for slot in range(8):
                    key = tuple(
                        codes[right if slot & mask else left][t] for t, mask in enumerate((1, 2, 4))
                    )
                    if key not in by_code:
                        donors = [programs[right if slot & mask else left] for mask in (1, 2, 4)]
                        body = assemble(view, *donors)
                        if blocks(body) != key:
                            raise ValueError("mixed order changed a donor")
                        by_code[key] = len(by_code)
                        requests.append(body)
                    roles[i, j, k, slot] = by_code[key]
                if roles[i, j, k, 0] != left or roles[i, j, k, 7] != right:
                    raise ValueError("incorrect endpoints")
    return dict(**{k: original[k] for k in FIELDS}, requests=requests), roles


def issue(path, shape):
    queries = mix.public(path.parent / "common", shape)
    source = path.parent / "priorities" / f"drafts-{shape}.gz"
    n = 0
    with (
        gzip.open(source, "rt") as previous,
        gzip.open(path / f"drafts-{shape}.gz", "xt", compresslevel=2) as dest,
    ):
        for i, (raw, trial) in enumerate(zip(queries, map(json.loads, previous), strict=True)):
            if set(raw) != {"owner", "t", "view"} or set(trial) != {*FIELDS, "traces", "requests"}:
                raise ValueError("expected only public inputs")
            if (raw["owner"], raw["t"], play.pc.signature(raw["view"])) != (
                trial["owner"],
                trial["t"],
                trial["view_hash"],
            ):
                raise ValueError("unmatched decision")
            view = g.p.ld.Observation.decode(raw["view"])
            payload, _ = catalog(view, trial)
            check = g.p.ld.Catalog(view)
            for order in payload["requests"]:
                check.program(order, Counter())
            dest.write(json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n")
            n += len(payload["requests"])
            if (i + 1) % 10 == 0 or i + 1 == len(queries):
                print(shape, i + 1, n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--shapes", nargs="+", choices=mix.INSPECT, default=mix.INSPECT)
    args = parser.parse_args()
    args.path.mkdir(exist_ok=True)
    for shape in args.shapes:
        issue(args.path, shape)
