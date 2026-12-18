"""Expose the true coefficient on the upper-level settlement choice and its conditional labels."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from . import goal_probe as goals
from . import preview_data as prev
from .decode import ORDINARY

m = prev.mix
p = prev.p
c = p.c
MODES = ("Dispatch", "Economy", "Move")
QUESTIONS = ("first_people", "first_food", "people", "trades", "sites")
FIELDS = tuple(p.ld.FIELDS.index(k) for k in QUESTIONS)


def offered(v):
    eligible = sorted({a.subject for a in v.candidates if a.family == "Economy"})
    for subject in eligible:
        rows = tuple(
            tuple(
                i for i, a in enumerate(v.candidates) if a.subject == subject and a.family == mode
            )
            for mode in MODES
        )
        support = tuple(k for k, g in zip(MODES, rows, strict=True) if g)
        if {a.family for a in v.candidates if a.subject == subject and a.family in ORDINARY} - {
            "NoOp",
            *support,
        }:
            raise ValueError("unknown ordinary mode")
        if len(support) > 1:
            yield subject, rows, support


def selection(home, request):
    who = int(home.split(":")[1])
    matches = [o["Kind"] for o in request["orders"] if o["Entity"] == who and o["Kind"] in MODES]
    matches.extend("Economy" for z in request["plans"] if z["Camp"] == who)
    if len(matches) != 1:
        raise ValueError("not one active settlement mode")
    return MODES.index(matches[0])


def labels(v, raw, seed, shape):
    # The historical drawing key uses zero for a constructed market.
    truth = dict(raw, owner=0) if shape == m.u.TOWN else raw
    teach = p.teacher(v, seed, shape, truth)
    n = len(teach.raw) + len(teach.extra)
    by_name = {a.slot: a for a in teach.raw}
    y = torch.tensor([p.ld.target(q, v) for q in raw["labels"]], dtype=torch.float64)[:, FIELDS]
    for home, _, support in offered(v):
        a = by_name[home + "/ordinary"]
        active = selection(home, raw["requests"][raw["index"][teach.profile]])
        if a.support != support or a.support[int(a.sample[0])] != MODES[active] or n <= 0:
            raise ValueError("label and conditional draw differ")
        modes = torch.tensor([selection(home, q) for q in raw["requests"]])
        group = torch.tensor(raw["index"])
        count = torch.bincount(modes[group], minlength=len(MODES))
        sums = y.new_zeros(len(MODES), len(FIELDS)).index_add_(0, modes[group], y[group])
        yield dict(
            choice=active,
            draws=n,
            frequency=count.numpy(),
            outcomes=(sums / count[:, None].clamp_min(1)).numpy(),
            residents=int(p.d.measures(v.entities[home])["population"]),
            panel=raw.get("panel", shape),
            stream=seed,
            t=raw["t"],
            owner=raw["owner"],
        )


def groups(graph):
    for i, v in enumerate(graph.views):
        for home, rows, _ in offered(v):
            yield i, home, tuple([k + graph.action_offsets[i] for k in loc] for loc in rows)


def locations(scores, layout):
    return torch.stack(
        [
            torch.stack(
                [
                    torch.logsumexp(scores[g, 0], dim=0) - math.log(len(g))
                    if g
                    else scores.new_zeros(())
                    for g in rows
                ]
            )
            for _, _, rows in layout
        ]
    )


@torch.no_grad()
def features(b, actors):
    # This function cannot see a teacher, a competing proposal or its settlement.
    layout = list(groups(b.graph))
    if not layout:
        return {}, layout
    offset = torch.cat([c.logits(v) for v in b.graph.views])
    ledgers = {
        i: prev.Ledger(b.graph.views[i]).opening() for i in sorted({a for a, _, _ in layout})
    }
    mask = torch.tensor([[bool(g) for g in rows] for _, _, rows in layout])
    parts = dict(ledger=np.stack([ledgers[i] for i, _, _ in layout]), mask=mask.numpy())
    for k, model in actors.items():
        x = goals.frozen(model, b, offset, plans=False)
        shifts = locations(x.original, layout)
        state = torch.stack([x.state[i] for i, _, _ in layout])
        camp = torch.stack([x.candidate[rows[1][0]] for _, _, rows in layout])
        parts[k] = torch.cat([state, camp, shifts, mask.float()], 1).numpy()
        parts[k + "_mode"] = shifts.numpy()
    return parts, layout


def concatenate(blocks):
    if not blocks or any(set(x) != set(blocks[0]) for x in blocks):
        raise ValueError("empty or unmatched panels")
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def build(path, held):
    actors, spec = prev.controllers(path)
    registry = p.d.Registry(spec["names"])
    blocks = []
    total = 0
    for seed, shape in prev.q.crews.HELD if held else prev.q.crews.FIT:
        base = prev.q.crews.original(path, seed, shape)
        views = None if shape == m.u.TOWN else p.ld.read(path.parent / "live", seed, shape)
        group = []
        for i, row in enumerate(base):
            q = row if views is None else views[i]
            if (q["t"], q["owner"], m.play.pc.signature(q["view"])) != (
                row["t"],
                row["owner"],
                row["view_hash"],
            ):
                raise ValueError("changed opening")
            group.append((m.play.pc.observation(q["view"]), row))
            total += 1
            if len(group) < 8:
                continue
            b = p.d.compile_batch([v for v, _ in group], registry, spec["columns"])
            data, layout = features(b, actors)
            if layout:
                target = [z for v, r in group for z in labels(v.view, r, seed, shape)]
                if len(layout) != len(target):
                    raise ValueError("missing settlement label")
                blocks.append(
                    dict(**data, **{k: np.stack([t[k] for t in target]) for k in target[0]})
                )
            group = []
        if group:
            raise ValueError("unmatched panel size")
        print("processed", seed, shape, total, flush=True)
    if total != (384 if held else 640):
        raise ValueError("wrong public opening count")
    rows = concatenate(blocks)
    validate(rows, held)
    with (path / ("held.npz" if held else "fit.npz")).open("xb") as f:
        np.savez_compressed(
            f, **rows, source=prev.source(path), modes=np.array(MODES), fields=np.array(QUESTIONS)
        )
    for area in np.unique(rows["panel"]):
        take = rows["panel"] == area
        print(area, distribution(rows, take), flush=True)
    print("overall", distribution(rows, np.ones(len(rows["choice"]), dtype=bool)), flush=True)


def distribution(data, take):
    n = data["draws"][take]
    chosen = data["choice"][take]
    votes = np.eye(len(MODES))[chosen]
    counts = votes.sum(0)
    return dict(
        count=counts.astype(int).tolist(),
        relative=np.mean(votes, 0).tolist(),
        effective=np.average(votes, axis=0, weights=1 / n).tolist(),
        mean_draws=((votes * n[:, None]).sum(0) / np.maximum(1, counts)).tolist(),
    )


def validate(data, held):
    ix = np.arange(len(data["choice"]))
    if (
        not len(ix)
        or set(data["stream"]) != ({83} if held else set(p.d.TRAINING))
        or (data["draws"] <= 0).any()
        or not data["mask"][ix, data["choice"]].all()
        or (data["frequency"][~data["mask"]] != 0).any()
        or not (data["frequency"].sum(1) == len(c.PROFILES)).all()
        or not np.isfinite(data["outcomes"]).all()
    ):
        raise ValueError("inconsistent gate observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--held", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    build(args.path, args.held)
