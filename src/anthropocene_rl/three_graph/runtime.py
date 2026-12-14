"""Trusted coordinator. Persist only the selected path's state after native commit."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from anthropocene_rl.decision_interface import (
    Boundary,
    DecisionClient,
    Edge,
    Entity,
    EntityKind,
    Field,
    Memory,
    Observation,
    Relation,
    Transition,
    encode,
)

from .decode import Request, decode
from .graph import pack
from .model import Context, Elder


def feedback(view: Observation, receipts: list[dict]) -> Observation:
    """Join only the owner's previous paid-versus-requested caps, once, before encoding."""
    entities = dict(view.entities)
    edges = list(view.edges)
    for receipt in receipts:
        home = f"settlement:{receipt['Camp']}"
        if home not in entities:
            continue
        for rank, work in enumerate(receipt["Work"]):
            key = f"{home}/attempt/{rank}"
            good = work["Good"]
            fields = tuple(
                Field(k, "output." + good, work[k]) for k in ("Requested", "Ceiling", "Output")
            )
            entities[key] = Entity(
                EntityKind.FLOW,
                "attempt." + good,
                "receipt",
                (*fields, Field("rank", "priority", rank)),
            )
            edges.append(Edge(Relation.REALIZES, home, key, ()))
    return replace(view, entities=entities, edges=tuple(edges))


@dataclass(frozen=True)
class Frozen:
    frame: str
    owners: tuple[int, ...]
    model: str
    context: Context
    scores: Tensor

    def propose(self, key: bytes) -> dict[int, Request]:
        batch = self.context.batch
        return {
            p: decode(
                batch.views[i],
                batch,
                i,
                self.scores,
                hashlib.sha256(key + encode([p, batch.views[i].turn])).digest(),
            )
            for i, p in enumerate(self.owners)
        }


@torch.no_grad()
def freeze(
    client: DecisionClient,
    root: Boundary,
    actor: Elder,
    version: str,
    preferences: dict[int, tuple[float, float]],
) -> Frozen:
    owners = tuple(sorted(preferences))
    if not owners or not set(owners) <= set(root.players):
        raise ValueError("invalid controller roster")
    device = next(actor.parameters()).device
    previous = torch.zeros(len(owners), actor.gru.hidden_size, device=device)
    views = []
    streams = {(m.owner, m.stream): m for m in root.memory}
    for i, p in enumerate(owners):
        view = client.observe(root, p)
        saved = streams.get((p, "three-graph"))
        if saved:
            if saved.model != version:
                raise ValueError("replay history before changing actor weights")
            state = json.loads(saved.state)
            if state["turn"] >= root.turn:
                raise ValueError("memory already consumed the observation")
            previous[i] = torch.tensor(state["memory"], device=device)
            if state["turn"] + 1 == root.turn:
                view = feedback(view, state["receipts"])
        views.append(view)
    batch = pack(views, actor.registry, device)
    ctx = actor.observe(batch, previous)
    prefs = torch.tensor([preferences[p] for p in owners], device=device, dtype=previous.dtype)
    return Frozen(root.frame, owners, version, ctx, actor.scores(batch, ctx, prefs))


def commit(
    client: DecisionClient, root: Boundary, frozen: Frozen, key: bytes, nonce: str
) -> tuple[Transition, dict[int, Request]]:
    if frozen.frame != root.frame:
        raise ValueError("stale proposal")
    requests = frozen.propose(key)
    joint = client.step(
        root,
        nonce,
        orders={p: r.orders for p, r in requests.items()},
        plans={p: r.plans for p, r in requests.items() if r.plans},
        native=[p for p in root.players if p not in requests],
    )
    streams = {(m.owner, m.stream): m for m in joint.after.memory}
    for i, p in enumerate(frozen.owners):
        if p not in joint.after.players:
            continue
        state = encode(
            {
                "turn": root.turn,
                "memory": frozen.context.memory[i].tolist(),
                "receipts": [{"Camp": r["Camp"], "Work": r["Work"]} for r in joint.receipts[p]],
            }
        )
        streams[p, "three-graph"] = Memory(p, "three-graph", frozen.model, state)
    after = replace(joint.after, memory=tuple(streams[k] for k in sorted(streams)))
    return replace(joint, after=after), requests
