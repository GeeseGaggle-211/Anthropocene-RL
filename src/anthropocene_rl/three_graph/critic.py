"""Training-only recurrent component critics. No private field enters the actor module."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn

from anthropocene_rl.decision_interface import (
    Edge,
    Entity,
    EntityKind,
    Field,
    Observation,
    Relation,
)

from .decode import Request
from .graph import Batch

COMPONENTS = ("qol_years", "population_years", "feasibility", "settlement_guard")


def private_features(frame: dict, g: Batch, owners: tuple[int, ...]) -> Tensor:
    """Project a strict predecision whitelist. IDs serve only as membership keys."""
    if len(owners) != g.size:
        raise ValueError("owner coverage")
    keys = (
        "Population",
        "PlantFood",
        "AnimalFood",
        "AquaticFood",
        "CivicCapital",
        "CivicStratification",
        "QoL",
    )
    by_owner = {}
    totals = [0.0] * (1 + len(keys))
    for camp in frame["Settlements"]:
        bucket = by_owner.setdefault(camp["Player"], [0.0] * len(totals))
        for i, value in enumerate((1, *(camp[k] for k in keys))):
            bucket[i] += value
            totals[i] += value
    rows = []
    for owner, v in zip(owners, g.views, strict=True):
        if (frame["Turn"], frame["Days"]) != (v.turn, v.start_days):
            raise ValueError("wrong critic boundary")
        own = by_owner.get(owner, [0.0] * len(totals))
        rows.append(
            own
            + [max(0.0, all_value - local) for all_value, local in zip(totals, own, strict=True)]
        )
    return torch.as_tensor(rows, dtype=torch.float32, device=g.kind.device).log1p()


@dataclass(frozen=True)
class Values:
    memory: Tensor
    baseline: Tensor


class Critics(nn.Module):
    """Independent private recurrent pathways. A request overlay never advances memory."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.hidden = hidden
        self.input = nn.ModuleList(
            nn.Sequential(nn.Linear(23, hidden), nn.LayerNorm(hidden), nn.GELU())
            for _ in COMPONENTS
        )
        self.cells = nn.ModuleList(nn.GRUCell(hidden, hidden) for _ in COMPONENTS)
        self.v = nn.ModuleList(nn.Linear(hidden, 1) for _ in COMPONENTS)
        self.q = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, 1))
            for _ in COMPONENTS
        )

    def observe(
        self, private: Tensor, calendar: Tensor, preferences: Tensor, previous: Tensor | None = None
    ) -> Values:
        inputs = torch.cat([private, calendar, preferences], 1)
        memory = torch.stack(
            [
                cell(project(inputs), None if previous is None else previous[i])
                for i, (cell, project) in enumerate(zip(self.cells, self.input, strict=True))
            ]
        )
        baseline = torch.cat([head(memory[i]) for i, head in enumerate(self.v)], 1)
        return Values(memory, baseline)

    def query(self, values: Values, overlay: Tensor) -> Tensor:
        if overlay.shape != values.memory.shape[1:]:
            raise ValueError("expected one encoded focal request per cached state")
        return torch.cat(
            [head(torch.cat([values.memory[i], overlay], 1)) for i, head in enumerate(self.q)], 1
        )


def matched_loss(q: Tensor, returns: Tensor) -> Tensor:
    """[roots, alternatives, components]. No selected alternatives enter V regression."""
    if q.ndim != 3 or q.shape != returns.shape or q.shape[1] < 2:
        raise ValueError("paired returns required")
    residual = q - returns.detach()
    difference = residual[:, 1:] - residual[:, :1]
    return nn.functional.smooth_l1_loss(q, returns.detach()) + nn.functional.smooth_l1_loss(
        difference, torch.zeros_like(difference)
    )


def requested_view(view: Observation, request: Request) -> Observation:
    """Represent a focal proposal *before* validation. Never include draws or actual grants.

    Reuse public node handles for actors, locations and resources. Encode tagged values
    on the request and positions on ranked work and canal steps. No raw IDs in features.
    """
    entities = dict(view.entities)
    edges = list(view.edges)

    def bind(key: str, home: str, row: dict, kind: str, rank: int | None = None):
        fields = []
        if rank is not None:
            fields.append(Field("rank", "priority", rank))

        def link(target, position=0):
            if target not in view.entities:
                raise ValueError("request points outside public frame")
            edges.append(Edge(Relation.TARGETS, key, target, (Field("step", "ordinal", position),)))

        for name, value in sorted(row.items()):
            if name in {"Entity", "Camp", "Kind"}:
                continue
            if isinstance(value, list):
                if name == "Route":
                    for step, tile in enumerate(value, 1):
                        link(f"tile:{tile}", step)
                else:
                    fields.append(Field(name, "length", len(value)))
                    for i, child in enumerate(value):
                        bind(f"{key}/{name}/{i}", key, child, name, i if name == "Work" else None)
            elif isinstance(value, dict):
                bind(key + "/" + name, key, value, name)
            elif name in {"Tile", "TargetTile", "Destination", "Focus"} and value >= 0:
                link(f"tile:{value}")
            elif name == "Source" and isinstance(value, str):
                link(f"pool:{value}")
            elif name == "Source":
                link(f"tile:{value}", -1)
            elif name == "Target" and kind in {"Hunt", "Fish", "Reintegrate", "Work"}:
                prefix = {"Hunt": "herd", "Reintegrate": "settlement"}.get(kind, "tile")
                link(f"{prefix}:{value}")
            elif isinstance(value, str):
                fields.append(Field(f"{name}.{value}", "category", 1))
            elif value is not None:
                fields.append(Field(name, "control." + kind, float(value)))
        entities[key] = Entity(EntityKind.PROJECT, kind, "requested", tuple(fields))
        edges.append(Edge(Relation.USES, home, key, ()))

    subjects = {
        int(k.split(":")[1]): k
        for k, n in view.entities.items()
        if n.kind in {EntityKind.SETTLEMENT, EntityKind.PARTY} and n.provenance == "owned"
    }
    for i, row in enumerate(request.orders + request.plans):
        subject = subjects[row["Entity"] if "Entity" in row else row["Camp"]]
        bind(f"request:{i}", subject, row, row.get("Kind", "plan"))
    return replace(view, entities=entities, edges=tuple(edges))
