"""Role, production and competing input features drawn from public data and the submitted plan."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Relation as R

from . import crew_score as core
from . import landscape_controls as linear
from . import work_order_collect as orders

d = core.d
c = d.c
mix = d.mix
p = d.p
RELATIONS = ("own", "input", "customer", "competing")
QUANTITIES = ("count", "volume", "priority", "early_volume", "supply_before", "competition_before")


def vocabulary(spec):
    return tuple(sorted({k.split("/")[1] for k in spec["acts"] if k.startswith("assign/")}))


def staff(plan, cell, names):
    """Use the same crew sizes and starting plan for every alternative."""
    counts = {q["Role"]: q["Population"] for q in plan["Intent"]["Assignments"]}
    donor = cell["donor"]
    pop = cell["population"]
    size = cell["shift"]
    if not 0 < size <= counts[donor] or sum(counts.values()) != pop:
        raise ValueError("invalid published change")

    def normalized(q):
        return [q.get(k, 0) / pop for k in names]

    rows = []
    for k in cell["roles"]:
        q = counts.copy()
        q[donor] -= size
        q[k] = q.get(k, 0) + size
        rows.append(
            [
                float(k == donor),
                math.log1p(pop),
                size / pop,
                math.log1p(size),
                counts[donor] / pop,
                counts.get(k, 0) / pop,
                q[k] / pop,
                *[float(x == k) for x in names],
                *[float(x == donor) for x in names],
                *normalized(counts),
                *normalized(q),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


class PublicLinks:
    def __init__(self, view, home):
        neighbors = defaultdict(set)
        for edge in view.edges:
            neighbors[edge.source, edge.kind].add(edge.target)
        self.workers = defaultdict(set)
        self.inputs = defaultdict(set)
        self.outputs = defaultdict(set)
        self.eligible = defaultdict(set)
        self.activities = set()
        for option in view.candidates:
            if option.subject != home or option.family != "assign":
                continue
            role = view.entities[option.target].concept
            for task in neighbors[option.target, R.ELIGIBLE]:
                entity = view.entities[task]
                if entity.kind not in (K.ACTIVITY, K.SOURCE):
                    continue
                good = entity.concept
                if entity.kind == K.ACTIVITY:
                    self.activities.add(good)
                self.eligible[role].add(good)
                self.workers[good].add(role)
                self.inputs[good].update(neighbors[task, R.CONSUMES], neighbors[task, R.USES])
                self.outputs[good].update(neighbors[task, R.YIELDS])

    def features(self, work, roles):
        """No forecast, recipe coefficients, task outcomes or game planner in these links."""
        out = np.zeros((len(roles), len(RELATIONS), len(QUANTITIES)), np.float32)
        earlier = []
        for i, order in enumerate(work):
            name = order["Good"]
            volume = math.log1p(order["Quantity"])
            priority = 1 / (1 + i)
            supplies = sum(
                amount for prev, amount in earlier if self.outputs[prev] & self.inputs[name]
            )
            conflicts = sum(
                amount for prev, amount in earlier if self.inputs[prev] & self.inputs[name]
            )
            x = np.array([1, volume, priority, volume * priority, supplies, conflicts])
            for j, k in enumerate(roles):
                eligible = self.eligible[k]
                linked = np.array(
                    [
                        name in eligible,
                        any(self.inputs[g] & self.outputs[name] for g in eligible),
                        any(self.outputs[g] & self.inputs[name] for g in eligible),
                        any(self.inputs[g] & self.inputs[name] for g in eligible if g != name),
                    ]
                )
                out[j, linked] += x
            earlier.append((name, volume))
        return out.reshape(len(roles), -1)


def panel(path, seed, shape, held):
    if held:
        items = mix.panel(path.parent / "common", shape)
        records = orders.records(path, shape)
    else:
        if shape == mix.u.TOWN:
            items = mix.u.towns(path.parent / "common", seed)
        else:
            items = p.panel(path.parent / "anchor", seed, shape)

        def fitting():
            with gzip.open(c.filename(path.parent / "crew", seed, shape), "rt") as f:
                yield from map(json.loads, f)

        records = fitting()
    for (row, raw), cell in zip(items, records, strict=True):
        if not held:
            d.check(row, raw, cell, seed, shape)
        else:
            proposal = orders.propose(row.view, raw, raw, seed, shape)
            if any(cell[k] != v for k, v in proposal.items()):
                raise ValueError("different role or nonstaff decisions")
            orders.verify(proposal, raw, cell)
        if any(cell[k] != raw[k] for k in ("view_hash", "owner", "t", "native")):
            raise ValueError("work orders mismatched")
        if cell["shift"]:
            yield (
                core.restricted(row, cell),
                cell,
                (shape, raw.get("panel", shape), raw["t"], raw["owner"], seed),
            )


def common(cell, view, roles):
    home = "settlement:" + str(cell["camp"])
    public = PublicLinks(view, home)
    j = cell["plan"]
    donor = cell["roles"].index(cell["donor"])
    plans = [cell["requests"][ix[donor]]["plans"][j] for ix in cell["index"]]
    values = [public.features(plan["Work"], cell["roles"]) for plan in plans]
    workload = np.stack(values, 1)
    pop = cell["population"]
    played = staff(plans[0], cell, roles)
    # Effort requested per incumbent worker, with a one-person denominator
    # for a job not yet staffed. Just a public, myopic ranking.
    rule = workload[:, :, QUANTITIES.index("early_volume")] / (1 + played[:, 5:6] * pop)
    named = [[work["Good"] for work in plan["Work"]] for plan in plans]
    unlinked = sum(k not in public.activities for k in named[0])
    return workload, played, rule, unlinked


@torch.inference_mode()
def encode(items, spec, actors, controls, held):
    rows = [x for x, _, _ in items]
    names = vocabulary(spec)
    [(b, _)] = p.ld.batches(rows, p.d.Registry(spec["names"]), spec["columns"], spec["acts"])
    s = torch.cat([b.state, b.common], 1)
    counts = [len(cell["roles"]) for _, cell, _ in items]
    classes = [common(cell, row.view, names) for row, cell, _ in items]
    links, people, rule, missing = zip(*classes, strict=True)
    offsets = np.cumsum([0, *[len(row.y) for row in rows]])
    ix = np.concatenate(
        [
            np.asarray(cell["index"]).T + offset
            for (_, cell, _), offset in zip(items, offsets[:-1], strict=True)
        ]
    )
    owner = np.repeat(np.arange(len(rows)), counts)
    if not np.all(b.owner[ix].numpy() == owner[:, None]):
        raise ValueError("alternative crosses observations")
    ids = ("panel", "regime", "time", "owner", "stream")
    meta = {
        k: np.asarray(a)
        for k, a in zip(ids, zip(*(meta for _, _, meta in items), strict=True), strict=True)
    }
    arrays = dict(
        **meta,
        sizes=np.array(counts),
        work=np.asarray([cell["work"] for _, cell, _ in items]),
        roles=np.array([k for _, cell, _ in items for k in cell["roles"]]),
        absent=np.asarray(missing),
        links=np.concatenate(links),
        people=np.concatenate(people),
        rule=np.concatenate(rule),
        truth=torch.cat([r.y for r in rows])[ix].numpy(),
        local=linear.choose(s, spec["columns"], linear.QUANTITIES)[owner].numpy(),
        action=b.x[ix].numpy(),
    )
    for tag, model in actors.items():
        obs = model.observe(b)
        state, act = model.encode(b, obs)
        arrays["state_" + tag] = state[owner].numpy()
        arrays["order_" + tag] = act[ix].numpy()
        if held:
            for head, z in zip(("absolute", "cost"), model.predict(b), strict=True):
                arrays["prior_" + tag.replace("joint", head)] = z[ix].numpy()
    if held:
        for key, z in controls.predict([b]).items():
            arrays["prior_" + key] = z[ix].numpy()
    return arrays


def inputs(path, held):
    common = path.parent / "common"
    if held:
        samples, spec, _ = mix.setup(common, "pooled")
        controls = linear.Controls([(b, y) for b, y, *_ in samples], spec)
        del samples
    else:
        _, record = p.restore(common / "pooled", mix.LEARNED[0])
        spec = record["spec"]
        controls = None
    actors = mix.load_models(common, "pooled", spec)
    blocks = []
    for seed, shape in c.HELD if held else c.FIT:
        source = panel(path, seed, shape, held)
        n = 0
        while batch := list(islice(source, 8)):
            blocks.append(encode(batch, spec, actors, controls, held))
            n += len(batch)
        print(seed, shape, n, flush=True)
    out = {k: np.concatenate([a[k] for a in blocks]) for k in blocks[0]}
    out["names"] = np.array(vocabulary(spec))
    out["fields"] = np.array(d.FIELDS)
    out["conditions"] = np.array(orders.LISTS[: None if held else 2])
    out["links_schema"] = np.array([f"{k}/{j}" for k in RELATIONS for j in QUANTITIES])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--held", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = inputs(args.path, args.held)
    filename = "held.npz" if args.held else "fit.npz"
    with (args.path / filename).open("xb") as f:
        np.savez_compressed(f, **data)
