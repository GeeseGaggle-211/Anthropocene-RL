"""Sparse recurrent actor. Context creation is the only recurrent operation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Relation

from .graph import Batch, Links, Measurements, Registry

# Conditional controls on a single token need independently trainable parameters.
CONTROLS = (
    "keep-staff",
    "idle",
    "idle-share",
    "work",
    "extract",
    "fish",
    "harvest",
    "fish-home",
    "pasture-home",
    "overfish",
    "overgraze",
    "send",
    "crew-share",
    "scout",
    "breeding",
    "cull",
    "herd-target",
    "buy",
    "sell",
    "traction",
    "animal-target",
    "away",
    "away-share",
    "paid",
    "sale-limit",
    "ask",
    "bid",
    "forage-bid",
    "floor",
    "quantity-scale",
)


def total(x: Tensor, index: Tensor, n: int) -> Tensor:
    return x.new_zeros((n, *x.shape[1:])).index_add_(0, index, x)


def normalize(scores: Tensor, index: Tensor, n: int) -> Tensor:
    """Stable softmax within each observed (target, directed relation), per head."""
    maxima = scores.new_full((n, scores.size(1)), -torch.inf)
    maxima.scatter_reduce_(0, index[:, None].expand_as(scores), scores.detach(), "amax")
    weights = (scores - maxima[index]).exp()
    return weights / total(weights, index, n)[index]


class Features(nn.Module):
    def __init__(self, vocab: int, d: int):
        super().__init__()
        self.present = nn.Embedding(vocab, d)
        self.scale = nn.Embedding(vocab, d)

    def forward(self, m: Measurements, n: int) -> Tensor:
        return total(self.present(m.name) + self.scale(m.name) * m.value[:, None], m.row, n)


class Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, d * 3)
        self.relation = nn.Embedding(2 * len(Relation) + 1, d)
        self.edge = nn.Linear(d, 2 * d + heads)
        self.gate = nn.Linear(d + 1, d)
        self.mix = nn.Linear(d + 1, d)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.out = nn.LayerNorm(d)

    def forward(
        self, x: Tensor, edges: Links, attributes: Tensor, indices: Tensor | None = None
    ) -> Tensor:
        # Projection work follows nodes. Endpoint gathers follow stored edges only.
        n, d = x.shape
        h = self.heads
        i, j, r, group, targets, _ = edges
        count = targets.numel()
        nodes = x if indices is None else x[indices]
        if not nodes.numel():
            return nodes
        qkv = self.qkv(nodes)
        if indices is not None:
            qkv = x.new_zeros(n, 3 * d).index_copy_(0, indices, qkv)
        q, k, v = qkv.chunk(3, dim=-1)
        key, value, bias = self.edge(attributes + self.relation(r)).split((d, d, h), dim=-1)
        scores = (q[j] * (k[i] + key)).reshape(-1, h, d // h).sum(-1) / (d // h) ** 0.5 + bias
        weights = normalize(scores, group, count)
        msg = total(
            ((v[i] + value).reshape(-1, h, d // h) * weights[:, :, None]).reshape(-1, d),
            group,
            count,
        )
        degree = total(msg.new_ones(len(group), 1), group, count)
        gate = self.gate(torch.cat([msg, degree.log1p()], -1)).sigmoid()
        incoming = total(gate * msg, targets, n)
        degree = total(degree, targets, n)
        merged = torch.cat([incoming, degree.log1p()], -1)
        if indices is not None:
            merged = merged[indices]
        y = self.norm(nodes + self.mix(merged))
        return self.out(y + self.ff(y))


class Pool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.query = nn.Linear(d, 2)
        self.mix = nn.Sequential(nn.Linear(3 * d + 1, d), nn.LayerNorm(d), nn.GELU())
        self.empty = nn.Parameter(torch.zeros(d))

    def forward(self, x: Tensor, owner: Tensor, n: int) -> Tensor:
        weights = normalize(self.query(x), owner, n)
        pooled = total(x[:, None, :] * weights[:, :, None], owner, n).flatten(1)
        size = total(x.new_ones(len(x), 1), owner, n)
        mean = total(x, owner, n) / size.clamp_min(1)
        result = self.mix(torch.cat((mean, pooled, size.log1p()), 1))
        return torch.where(size > 0, result, self.empty)


@dataclass(frozen=True)
class Context:
    batch: Batch
    memory: Tensor
    nodes: Tensor
    candidates: Tensor


class Elder(nn.Module):
    def __init__(
        self,
        registry: Registry,
        d: int = 128,
        hidden: int = 256,
        heads: int = 4,
        *,
        bridges: bool = True,
    ):
        super().__init__()
        if d % heads:
            raise ValueError("width must divide into heads")
        self.registry = registry
        self.d = d
        self.bridges = bridges
        self.kind = nn.Embedding(len(K) + 1, d)
        self.semantic = nn.Embedding(len(registry), d)
        self.numeric = Features(len(registry), d)
        self.input_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList(
            nn.ModuleList(Attention(d, heads) for _ in range(3)) for _ in range(3)
        )
        self.cross = nn.ModuleList([Attention(d, heads), Attention(d, heads)])
        self.pools = nn.ModuleList(Pool(d) for _ in range(6))
        self.no_market = nn.Parameter(torch.zeros(d))
        self.input = nn.Sequential(nn.Linear(6 * d + 5, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.gru = nn.GRUCell(hidden, hidden)
        self.broadcast = nn.Linear(hidden, d)
        self.route = nn.Sequential(nn.Linear(d + 1, d), nn.GELU(), nn.Linear(d, d))
        self.overlay = nn.Sequential(nn.Linear(4 * d, d), nn.LayerNorm(d), nn.GELU())
        self.film = nn.Sequential(nn.Linear(hidden + 2 + d, d), nn.GELU(), nn.Linear(d, 2 * d))
        nn.init.normal_(self.film[-1].weight, std=0.001)
        nn.init.zeros_(self.film[-1].bias)
        self.control_offsets = nn.Parameter(torch.zeros(d, 3 * len(CONTROLS)))
        self.policy = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))

    def observe(self, g: Batch, previous: Tensor | None = None) -> Context:
        if type(g) is not Batch:
            raise TypeError("public batch required")
        if g.registry != self.registry:
            raise ValueError("graph registry mismatch")
        x = self.input_norm(
            self.kind(g.kind)
            + self.semantic(g.semantic).sum(1)
            + self.numeric(g.fields, len(g.kind))
        )
        ids = [torch.where(g.domain == i)[0] for i in range(3)]
        attrs = [self.numeric(e.attrs, len(e.source)) for e in (*g.local, g.bridges)]

        def local(x, level):
            out = torch.empty_like(x)
            for i, idx in enumerate(ids):
                out.index_copy_(0, idx, self.blocks[i][level](x, g.local[i], attrs[i], idx))
            return out

        x = local(local(x, 0), 1)
        if self.bridges:
            x = self.cross[0](x, g.bridges, attrs[3])
        selections = [
            *ids,
            torch.where((g.kind == K.SETTLEMENT) | (g.kind == K.COHORT))[0],
            torch.where(g.kind == K.INSTITUTION)[0],
            torch.where(g.kind == K.FLOW)[0],
        ]
        summaries = [
            pool(x[idx], g.owner[idx], g.size)
            for pool, idx in zip(self.pools, selections, strict=True)
        ]
        summaries[2] = summaries[2] + (~g.market)[:, None] * self.no_market
        h = self.gru(self.input(torch.cat([*summaries, g.calendar], -1)), previous)
        y = x + self.broadcast(h)[g.owner]
        if self.bridges:
            y = self.cross[1](y, g.bridges, attrs[3])
        y = local(y, 2)
        route = self.route(torch.cat([y[g.route_tile], g.route_step[:, None]], 1))
        conditions = self.semantic(g.family) + self.numeric(g.constraints, len(g.family))
        choices = self.overlay(
            torch.cat(
                [
                    y[g.subjects],
                    y[g.targets],
                    conditions,
                    total(route, g.route_action, len(g.family)),
                ],
                1,
            )
        )
        return Context(g, h, y, choices)

    def scores(self, g: Batch, context: Context, preferences: Tensor) -> Tensor:
        """Return categorical scores, latent locations and log scales on legal rows."""
        if context.batch is not g:
            raise ValueError("context belongs to a different observation")
        if (
            preferences.shape != (g.size, 2)
            or not torch.isfinite(preferences).all()
            or (preferences < 0).any()
            or not torch.allclose(preferences.sum(1), preferences.new_ones(g.size))
        ):
            raise ValueError("expected [QoL, population] simplexes")
        identity = self.semantic(g.family)
        condition = torch.cat([context.memory, preferences], 1)[g.action_owner]
        scale, offset = self.film(torch.cat([condition, identity], 1)).chunk(2, 1)
        x = context.candidates * (1 + scale) + offset
        return torch.cat([self.policy(x), x @ self.control_offsets], 1)

    def export(self) -> dict:
        return {
            "version": 1,
            "controls": CONTROLS,
            "names": self.registry.names,
            "width": self.d,
            "hidden": self.gru.hidden_size,
            "heads": self.cross[0].heads,
            "bridges": self.bridges,
            "actor": self.state_dict(),
        }

    @classmethod
    def restore(cls, artifact: dict) -> Elder:
        if artifact["version"] != 1 or artifact["controls"] != CONTROLS:
            raise ValueError("unsupported actor")
        model = cls(
            Registry(tuple(artifact["names"])),
            artifact["width"],
            artifact["hidden"],
            artifact["heads"],
            bridges=artifact["bridges"],
        )
        model.load_state_dict(artifact["actor"], strict=True)
        return model.eval()
