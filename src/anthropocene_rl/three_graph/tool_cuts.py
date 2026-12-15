"""Observe before settlement and measure paired tool cuts with unchanged crew and prices."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from . import textile_forecasts as public

t, c = public.t, public.c
QUARTER = 0.25


def reduce_order(body, plan):
    changed = copy.deepcopy(body)
    matches = [w for w in changed["plans"][plan]["Work"] if w["Good"] == t.TOOLS]
    if len(matches) != 1 or matches[0]["Quantity"] <= 0:
        raise ValueError("expected one active hand-tool request")
    matches[0]["Quantity"] *= QUARTER
    return changed


def trial(base, inspection):
    roles, full = t.planned(base)
    if not roles:
        return t.trial(base)
    index = base["plan"]
    # Only the announced inspection edit keeps the position in the list.
    changed = [reduce_order(b, index) if inspection else t.cut(b, index, t.TOOLS) for b in full]
    requests = [full[0], *changed]
    if len(set(map(c.p.signature, requests))) != len(requests):
        raise ValueError("repeated tool trial")
    return dict(
        source=base["source"],
        camp=base["camp"],
        plan=index,
        roles=roles,
        requests=requests,
        shift=base["shift"],
    )


def menu(view, ref, raw, seed, shape):
    if (seed, shape) not in (*c.FIT, *c.HELD):
        raise ValueError("unregistered intervention panel")
    return trial(c.propose(view, ref, raw, seed, shape), (seed, shape) in c.HELD)


def predict(view, base, held, proc):
    edits = trial(base, held)
    bodies = edits["requests"]
    forecasts = public.w.old.query(proc, bodies)
    if len(forecasts) != len(bodies):
        raise ValueError("unmatched projection")
    values = (
        [public.summarize(view, b, base["plan"], f) for b, f in zip(bodies, forecasts, strict=True)]
        if edits["roles"]
        else []
    )
    return dict(roles=edits["roles"], orders=[c.p.signature(b) for b in bodies], values=values)


def run(path, probe, seed, shape):
    if (seed, shape) not in (*c.FIT, *c.HELD):
        raise ValueError("invalid tool practice")
    path.mkdir(parents=True, exist_ok=True)
    if not public.filename(path, seed, shape).exists():
        public.project(path, probe, seed, shape, predictor=predict)
    if not c.filename(path, seed, shape).exists():
        c.collect(path, probe, seed, shape, proposer=menu, validator=t.verify, supplies=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(73, 79, 83), required=True)
    parser.add_argument("--shapes", nargs="+", choices=c.PANEL)
    a = parser.parse_args()
    for shape in a.shapes or [m for s, m in (*c.FIT, *c.HELD) if s == a.seed]:
        run(a.path, a.probe, a.seed, shape)
