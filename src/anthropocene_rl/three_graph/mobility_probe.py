"""Causal diagnostic on party return and the settlement's choice to stay."""

from __future__ import annotations

import argparse
import heapq
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Relation

from . import wego_probe as w
from .decode import ORDINARY
from .opportunity_data import measures

CELLS = ("stay", "recall", "return", "stay-recall", "stay-return")


def distances(reverse, goal):
    """Visible directed travel cost to the source. No hidden terrain or world coordinates."""
    best = {goal: 0.0}
    queue = [(0.0, goal)]
    while queue:
        cost, v = heapq.heappop(queue)
        if cost != best[v]:
            continue
        for u, weight in reverse[v]:
            if cost + weight < best.get(u, math.inf):
                best[u] = cost + weight
                heapq.heappush(queue, (cost + weight, u))
    return best


def preferred(options, home, origin, distance):
    available = [c for c in options if c.family == "Reintegrate" and c.target == home]
    if available:
        return set(available)
    # Without a connected visible origin and destination the graph
    # cannot establish positive progress toward the source.
    if origin not in distance:
        return set()
    toward = [
        c
        for c in options
        if c.family == "Move" and distance.get(c.target, math.inf) < distance[origin]
    ]
    if not toward:
        return set()
    least = min(distance[c.target] for c in toward)
    return {c for c in toward if distance[c.target] == least}


class Intervention:
    """A different pre-sampling policy. Never consumes a submitted or realized action."""

    def __init__(self, cell):
        if cell not in CELLS:
            raise ValueError("unknown movement intervention")
        self.cell = cell

    def __call__(self, v, logits):
        if len(v.candidates) != len(logits) or not logits.isfinite().all():
            raise ValueError("incompatible distribution")
        by_owner = defaultdict(list)
        for j, c in enumerate(v.candidates):
            if c.family in ORDINARY:
                by_owner[c.subject].append((j, c))
        at = {}
        source = {}
        reverse = defaultdict(list)
        for e in v.edges:
            if e.kind == Relation.RESIDES:
                source[e.source] = e.target
            if e.kind == Relation.AT:
                at[e.source] = e.target
            if e.kind == Relation.NEIGHBORS:
                weight = measures(e)["hunterCost"]
                if weight <= 0:
                    raise ValueError("nonpositive visible movement cost")
                reverse[e.target].append((e.source, weight))
        audit = Counter()
        routes = {}
        for who, rows in by_owner.items():
            entity = v.entities[who]
            if entity.kind == K.SETTLEMENT:
                if not any(c.family == "Economy" for _, c in rows):
                    continue
                audit["economic"] += 1
                if self.cell.startswith("stay"):
                    for i, c in rows:
                        if c.family in ("Dispatch", "Move"):
                            logits[i, 0] = -1.0e6
                continue
            if entity.kind != K.PARTY or entity.provenance != "owned":
                raise ValueError("foreign order")
            recall = bool(measures(entity)["recall"])
            audit["parties"] += 1
            audit["flagged"] += int(recall)
            home = source[who]
            if home not in at or who not in at:
                audit["unlocated"] += 1
                continue
            if home not in routes:
                routes[home] = distances(reverse, at[home])
            keep = preferred([c for _, c in rows], home, at[who], routes[home])
            if not keep:
                audit["unrouted"] += 1
                continue
            if self.cell.endswith("return") or (recall and self.cell.endswith("recall")):
                for i, c in rows:
                    if c not in keep:
                        logits[i, 0] = -1.0e6
                audit["directed"] += 1
                audit["rejoin"] += int(any(c.family == "Reintegrate" for c in keep))
        return dict(intervention=self.cell, opportunities=dict(audit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", choices=w.ld.SHAPES, default=w.ld.SHAPES)
    parser.add_argument("--cells", nargs="+", choices=CELLS, default=CELLS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for cell in args.cells:
        print("policy", cell, flush=True)
        w.run(
            args.path,
            args.probe,
            args.shapes,
            [6],
            w.DIRECT,
            w.STEPS,
            "movement-" + cell,
            intervention=Intervention(cell),
        )
