"""Replay fixed renewal paths with native diagnostics sent only to the offline audit log."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import transition_renewal as renewal

g, c = renewal.g, renewal.c
SLOTS = (*g.FACTORIAL, "00L", "00H")


def jobs(path):
    for job in renewal.jobs(path):
        if job[1]["seed"] == c.visits.HELD:
            if job[3] != "native":
                raise ValueError("wrong civic start")
            yield job


def replay(path, trace, part, parts):
    renewal.cal.check_code()
    with c.w.DecisionClient(["dotnet", str(trace)], privileged=True) as client:
        for job in jobs(path):
            base, profiles, folder = renewal.sources(path, job)
            root, checkpoint = c.load_save(client, *job[1:])
            if checkpoint != base["checkpoint"]:
                raise ValueError("wrong history")
            views = {i: client.observe(root, i) for i in root.players}
            snap = client.capture(root)
            try:
                for slot in SLOTS[part::parts]:
                    first = profiles[slot]
                    old = renewal.checked(path, base, folder, slot, first)
                    case = renewal.advance(client, client.restore(snap), views, base, slot, first)
                    if renewal.canonical(case) != old:
                        raise ValueError("changed renewal trajectory")
                    print(job[0], slot, len(case["log"]), flush=True)
            finally:
                client.drop(snap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    replay(args.path, args.trace, args.part, args.parts)
