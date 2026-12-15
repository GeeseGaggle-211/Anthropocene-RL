"""Public job neighborhoods and paired native effects. Only labels see the intervention."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from dataclasses import dataclass

import torch

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Relation as R

from . import crew_collect as c
from . import node_readout as nr
from . import union_probe as mix
from .model import total

p = mix.p
FIELDS = p.ld.FIELDS
GROUPS = ("home", "job", "activity", "inputs", "outputs", "skills", "equipment", "land")


@dataclass(frozen=True)
class Layout:
    keys: tuple
    action: torch.Tensor
    owner: torch.Tensor
    camp: torch.Tensor
    reference: torch.Tensor
    size: int
    index: torch.Tensor
    group: torch.Tensor
    count: torch.Tensor
    flat: torch.Tensor

    def pool(self, nodes):
        return pool(self.index, self.group, self.count, nodes)

    def average(self, x):
        count = torch.bincount(self.camp, minlength=self.size)
        return (total(x, self.camp, self.size) / count[:, None])[self.camp]

    def contrast(self, x):
        return x - self.average(x)


def pool(index, group, count, nodes):
    values = total(nodes[index], group, count.numel())
    return values.reshape(*count.shape, nodes.size(1)) / count.clamp_min(1).unsqueeze(2)


def fields(registry):
    return tuple(i for i, k in enumerate(registry.names, 1) if k.startswith("field/"))


def neighborhoods(v):
    out = defaultdict(set)
    extra = defaultdict(set)
    for e in v.edges:
        out[e.source, e.kind].add(e.target)
    # All visible terrain and known techniques can be read across an owner's view.
    # Holdings are specific to each home. No address substring enters the features.
    for key, node in v.entities.items():
        tag = nr.node_slot(node)
        if tag is not None:
            extra[tag].add(key)
    homes = defaultdict(set)
    for action in v.candidates:
        homes[action.subject].add(action.target)
    for j, action in enumerate(v.candidates):
        if action.family != "assign":
            continue
        home, job = action.subject, action.target
        role = v.entities[job].concept
        active = out[job, R.ELIGIBLE]
        known = out[home, R.OWNS] | out[home, R.OPERATES] | homes[home]
        inputs, outputs = set(), set()
        skills = set(out[job, R.REQUIRES])
        for x in active:
            inputs.update(out[x, R.CONSUMES], out[x, R.USES], out[x, R.DRAWS])
            outputs.update(out[x, R.YIELDS], out[x, R.TARGETS])
            skills.update(out[x, R.REQUIRES])
        equipment, terrain = set(), set()
        for tag in nr.BY_ROLE.get(role, ()):
            if tag in nr.MASTERY:
                skills.update(extra[tag])
            elif tag in nr.SITES:
                terrain.update(extra[tag])
            else:
                equipment.update(extra[tag] & known)
        if role == "Farmer":
            terrain.update(k for k in known if v.entities[k].kind == K.FIELD)
        for x in active:
            if v.entities[x].kind == K.SOURCE:
                terrain.update(out[x, R.AT])
        yield j, home, role, ({home}, {job}, active, inputs, outputs, skills, equipment, terrain)


def locate(g):
    """Compile once per public batch. This function has no proposal or outcome inputs."""
    keys, actions, camps = [], [], {}
    index, group = [], []
    memberships = []
    for i, (v, addr) in enumerate(zip(g.views, g.addresses, strict=True)):
        for j, home, role, local in neighborhoods(v):
            actions.append(g.action_offsets[i] + j)
            camp = camps.setdefault((i, home), len(camps))
            memberships.append(camp)
            if len(local) != len(GROUPS):
                raise ValueError("unrecognized role measurements")
            for k, neighbors in enumerate(local):
                node_ids = sorted(addr[x] for x in neighbors)
                index.extend(node_ids)
                group.extend([len(keys) * len(GROUPS) + k] * len(node_ids))
            keys.append((i, home, role))
    position = {key: j for j, key in enumerate(keys)}
    if len(position) != len(keys):
        raise ValueError("duplicate assignment")

    def ids(x):
        return torch.tensor(x, dtype=torch.long)

    reference = ids([position[i, home, "Gatherer"] for i, home, _ in keys])
    camp, action, index, group = map(ids, (memberships, actions, index, group))
    count = (
        torch.bincount(group, minlength=len(keys) * len(GROUPS))
        .float()
        .reshape(len(keys), len(GROUPS))
    )
    if not (g.owner[index] == g.action_owner[action][group // len(GROUPS)]).all():
        raise ValueError("foreign job dependency")
    names = fields(g.registry)
    reverse = torch.full((len(g.registry),), -1, dtype=torch.long)
    reverse[ids(names)] = torch.arange(len(names))
    rows, columns, values = g.fields
    cols = reverse[columns]
    valid = cols >= 0
    table = values.new_zeros((len(g.kind), len(names)))
    table.index_put_((rows[valid], cols[valid]), values[valid], accumulate=True)
    pooled = pool(index, group, count, table)
    return Layout(
        tuple(keys),
        action,
        g.action_owner[action],
        camp,
        reference,
        len(camps),
        index,
        group,
        count,
        pooled,
    )


@dataclass(frozen=True)
class Effect:
    home: str
    roles: tuple
    effect: torch.Tensor


def check(row, raw, cell, seed, shape):
    if any(raw[k] != cell[k] for k in ("t", "owner", "view_hash")):
        raise ValueError("mismatched job target")
    menu = c.propose(row.view, raw, raw, seed, shape)
    if any(cell[k] != v for k, v in menu.items()):
        raise ValueError("different intervention")
    c.verify(menu, raw, cell)
    if shape == c.u.TOWN:
        # Crew files use their own two-way index, not the twelve-profile one.
        c.u.check({k: v for k, v in cell.items() if k != "index"})
    if not menu["shift"]:
        return None
    values = torch.tensor([p.ld.target(q, row.view) for q in cell["labels"]], dtype=torch.float64)
    y = values[torch.tensor(menu["index"])]
    if y.shape != (2, len(menu["roles"]), len(FIELDS)) or not torch.isfinite(y).all():
        raise ValueError("invalid transfer outputs")
    effect = (y - y.mean(1, keepdim=True)).mean(0)
    return Effect("settlement:" + str(menu["camp"]), tuple(menu["roles"]), effect.float())


def cells(path, seed, shape, rows):
    with gzip.open(c.filename(path, seed, shape), "rt") as f:
        for (row, raw), cell in zip(rows, map(json.loads, f), strict=True):
            yield row, raw, cell, check(row, raw, cell, seed, shape)


@dataclass(frozen=True)
class Targets:
    selected: torch.Tensor
    value: torch.Tensor
    weight: torch.Tensor


def targets(layout, examples):
    indices, values, weights = [], [], []
    keys = {k: j for j, k in enumerate(layout.keys)}
    for i, sample in enumerate(examples):
        if sample is None:
            continue
        idx = [keys[i, sample.home, k] for k in sample.roles]
        if len(idx) != int((layout.camp == layout.camp[idx[0]]).sum()):
            raise ValueError("incomplete transfer menu")
        indices.extend(idx)
        values.append(sample.effect)
        weights.extend([1 / len(idx)] * len(idx))
    value = torch.cat(values) if values else torch.empty((0, len(FIELDS)))
    # One vote per eligible opening. An ineligible one contributes zero,
    # independent of how many other cases in its minibatch are eligible.
    return Targets(
        torch.tensor(indices, dtype=torch.long), value, torch.tensor(weights) / len(examples)
    )


def prepare(rows, teachers, effects):
    batches, spec, order = p.batches_for(rows, teachers)
    samples = []
    for b, y, offset, label in batches:
        layout = locate(b.graph)
        truth = targets(layout, [effects[id(v)] for v in b.graph.views])
        samples.append((b, y, offset[1], label, layout, truth))
    local = torch.cat([q[-2].flat for q in samples])
    effects = torch.cat([q[-1].value for q in samples])
    if not len(effects) or not torch.isfinite(effects).all():
        raise ValueError("absent or nonfinite crew targets")
    spec["crew"] = dict(
        groups=GROUPS,
        fields=fields(p.d.Registry(spec["names"])),
        avg=local.mean(0),
        sd=local.std(0, correction=0).clamp_min(0.05),
        scale=effects.std(0, correction=0).clamp_min(0.005),
    )
    return samples, spec, order


def setup(path):
    rows, teachers, effects = [], {}, {}
    for seed, shape, items in mix.fitting(path.parent / "common", "pooled"):
        n = 0
        for row, raw, cell, effect in cells(path, seed, shape, items):
            rows.append(row)
            v = row.view
            q = dict(raw, owner=0) if shape == c.u.TOWN else raw
            teachers[id(v)] = p.teacher(v, seed, shape, q)
            effects[id(v)] = effect
            n += bool(cell["shift"])
        print(seed, shape, len(items), n, flush=True)
    if len(rows) != 640:
        raise ValueError("different pooled fitting budget")
    return prepare(rows, teachers, effects)
