"""Public economic goals, resolved food accounts and matched training teachers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from . import union_probe as mix

p = mix.p
c = p.c
TASKS = ("residents", "crop", "terrestrial", "lake", "marine", "fishing", "products", "exchange")
EXTRA = {
    "all_gathering": ("terrestrial", "lake", "marine"),
    "fish_products": ("fishing", "products"),
}
QUERIES = (*TASKS, *EXTRA)
PARTS = c.FOOD
FIT = (*p.ld.FIT, *((s, mix.u.TOWN) for s in p.d.TRAINING))


def goal(name):
    axes = EXTRA.get(name, (name,))
    if not axes or not set(axes) <= set(TASKS):
        raise ValueError("unknown goal")
    return torch.tensor([float(k in axes) / len(axes) for k in TASKS])


def outcomes(view, raw):
    rate = next(
        p.d.measures(e)["consumption"] for e in view.entities.values() if e.kind == p.ld.K.SOCIETY
    )
    labels = []
    sources = []
    for record, y in zip(raw["sources"], (raw["native"], *raw["labels"]), strict=True):
        amount = c.audit_food(y, record)
        exposure = rate * y["initial"] * y["years"] * view.days_per_year / view.scheduled_days
        if not math.isfinite(exposure) or exposure <= 0:
            raise ValueError("no exposure")
        labels.append(
            [
                y["firstPeople"] / y["initial"],
                *(amount[k] / exposure for k in TASKS[1:-1]),
                y["deliveries"],
            ]
        )
        sources.append(
            [[t.get(k, 0) for k in PARTS] for t in (*record, *([{}] * (2 - len(record))))]
        )
    return np.asarray(labels), np.asarray(sources)


def original(path, seed, shape, collection="priorities", direct=False):
    folder = path.parent / collection
    if shape == mix.u.TOWN:
        return mix.u.towns(folder, seed, direct=direct)
    return p.panel(folder, seed, shape, direct=direct)


def menu(path, seed, shape):
    old = "common" if shape == mix.u.TOWN else "anchor"
    prior = original(path, seed, shape, old)
    for (row, raw), (earlier, prototype) in zip(
        original(path, seed, shape, path.name), prior, strict=True
    ):
        if (
            row.view != earlier.view
            or {k: v for k, v in raw.items() if k != "sources"} != prototype
        ):
            raise ValueError("different priorities replay")
        yield row, raw


@dataclass
class Label:
    start: int
    targets: tuple
    y: torch.Tensor
    profiles: torch.Tensor

    def target(self, epoch):
        choice = (self.start + epoch) % len(TASKS)
        return choice, self.targets[choice]


def winners(raw, values, seed, shape):
    tie = [
        c.stream(seed, shape, raw["t"], raw["owner"], f"tie/{j}") for j in range(len(raw["index"]))
    ]

    def select(i):
        def key(j):
            index = raw["index"][j]
            y = raw["labels"][index]
            return values[index, i], y["firstPeople"], y["firstFood"], tie[j]

        return max(range(len(tie)), key=key)

    return tuple(select(i) for i in range(len(TASKS)))


def teacher(row, raw, seed, shape, *, replay=True):
    if seed not in p.d.TRAINING:
        raise ValueError("teachers are for fitting only")
    if shape == mix.u.TOWN:
        raw = dict(raw, owner=0)
    values = outcomes(row.view, raw)[0][1:]
    best = winners(raw, values, seed, shape)
    if best[0] != p.winner(raw, seed, shape):
        raise ValueError("different resident goal")
    v = row.view
    winners_by_profile = {}
    if replay:
        g = c.lc.pack([v], c.lc.Registry.fit([v]))
        offset = c.logits(v)
        for j in sorted(set(best)):
            request, label = c.draw(v, g, seed, shape, raw, j)
            copy, score, _ = p.a.sample(v, g, 0, offset, b"", label)
            wanted = p.a.canonical(raw["requests"][raw["index"][j]])
            if (
                p.a.canonical(copy) != wanted
                or p.a.canonical(request) != wanted
                or not torch.isfinite(score)
            ):
                raise ValueError("incorrect priority teacher")
            winners_by_profile[j] = label
    draw = c.stream(seed, shape, raw["t"], raw["owner"], "priority")[0]
    return Label(
        draw % len(TASKS),
        tuple(winners_by_profile[k] for k in best) if replay else (),
        torch.tensor(values, dtype=torch.float32),
        torch.tensor(best),
    )


def setup(path, *, replay=True):
    rows = []
    labels = {}
    for seed, shape in FIT:
        start = len(rows)
        for row, raw in menu(path, seed, shape):
            labels[id(row.view)] = teacher(row, raw, seed, shape, replay=replay)
            rows.append(row)
        print(seed, shape, len(rows) - start, flush=True)
    if len(rows) != 640 or len(labels) != 640:
        raise ValueError("incomplete training")
    return prepare(rows, labels, replay=replay)


def prepare(rows, labels, *, replay=True):
    batches, spec, order = p.net.specification(rows)
    samples = []
    for b, _ in batches:
        tasks = [labels[id(v)] for v in b.graph.views]
        y = torch.cat([t.y for t in tasks])
        if len(y) != len(b.owner):
            raise ValueError("missing program")
        offset = torch.cat([c.logits(v) for v in b.graph.views]) if replay else None
        samples.append((b, y, offset, tasks))
    return samples, spec, order
