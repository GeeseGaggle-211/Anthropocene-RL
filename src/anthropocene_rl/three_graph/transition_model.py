"""Matched semantic attention, sparse relation attention and flat transition predictors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import transition_records as r
from . import transition_targets as t
from .graph import Links, Measurements
from .model import Attention

ARCHES = ("flat", "graph", "combined", "transformer")
W = 32
CHANNELS = r.INPUT + r.ORDER + r.BANDS


@dataclass(frozen=True)
class LocalEdges:
    endpoints: np.ndarray
    recipients: np.ndarray


def local_edges(array):
    # A softmax group consists of one receiving record and one relation.
    edges = np.asarray(array, dtype=np.int64)
    if (
        edges.ndim != 2
        or edges.shape[1] != 3
        or edges[:, :2].min() < 0
        or edges[:, :2].max() >= r.N
        or not (edges[:, 2].min() >= 1 and edges[:, 2].max() <= 2 * len(r.R))
    ):
        raise ValueError("invalid semantic edge")
    code = edges[:, 1] * (2 * len(r.R) + 1) + edges[:, 2]
    keys, inverse = np.unique(code, return_inverse=True)
    return LocalEdges(np.column_stack((edges, inverse)), keys // (2 * len(r.R) + 1))


def batch_edges(groups, alternatives):
    """Batch disconnected observer-by-action graphs, without a dense incidence matrix."""
    endpoints = []
    recipients = []
    n = 0
    g = 0
    for edges in groups:
        a = np.arange(alternatives)
        sizes = np.column_stack((n + a * r.N, n + a * r.N, 0 * a, g + a * len(edges.recipients)))
        endpoints.append((edges.endpoints[None] + sizes[:, None, :]).reshape(-1, 4))
        recipients.append((edges.recipients[None] + sizes[:, 0:1]).reshape(-1))
        n += r.N * alternatives
        g += len(edges.recipients) * alternatives
    src, dst, rel, index = torch.from_numpy(np.vstack(endpoints).T.copy())
    empty = torch.empty(0, dtype=torch.long)
    attrs = Measurements(empty, empty, torch.empty(0))
    return Links(src, dst, rel, index, torch.from_numpy(np.concatenate(recipients)), attrs)


def assemble(state, options, *, outlook=True, blind=False):
    """All designs receive the same actor inputs. No other action is needed besides hold."""
    if blind:
        options = np.zeros_like(options)
    elif not outlook:
        options = options.copy()
        options[..., r.ORDER :] = 0
    fixed = np.broadcast_to(state[:, None], (*options.shape[:2], r.N, r.STATIC))
    return np.concatenate([fixed, options, options - options[:, :1]], axis=-1)


class Network(nn.Module):
    def __init__(self, kind, horizons):
        super().__init__()
        if kind not in ARCHES:
            raise ValueError("unknown encoder")
        self.kind = kind
        self.h = horizons
        self.graph = kind in ("graph", "combined")
        self.sequence = kind == "transformer"
        self.flat = kind in ("flat", "combined")
        self.register_buffer("semantic", torch.arange(r.N))
        self.register_buffer("targets", torch.as_tensor(t.TOKENS))
        if self.graph or self.sequence:
            self.id = nn.Embedding(r.N, W)
            self.input = nn.Linear(CHANNELS, W)
            self.norm = nn.LayerNorm(W)
            self.scores = nn.Linear(W, 2)
            self.output = nn.Linear(3 * W, 96)
            self.local = nn.Linear(W, W)
        if self.graph:
            # Reuse the Elder's directed typed attention, including the count gate.
            self.layers = nn.ModuleList(Attention(W, 4) for _ in range(2))
        if self.sequence:
            self.layers = nn.ModuleList(
                nn.TransformerEncoderLayer(
                    W, 4, 2 * W, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            )
        if self.flat:
            self.mlp = nn.Sequential(
                nn.Linear(r.N * CHANNELS, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 96)
            )
        hidden = 192 if kind == "combined" else 96
        self.context = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 128), nn.GELU())
        self.global_regions = nn.Linear(128, t.D * horizons)
        if self.kind != "flat":
            self.from_context = nn.Linear(128, W)
            self.identities = nn.Parameter(torch.zeros(t.D, W))
            nn.init.normal_(self.identities, std=0.15)
            self.responses = nn.Sequential(
                nn.LayerNorm(W), nn.Linear(W, W), nn.GELU(), nn.Linear(W, horizons)
            )

    def forward(self, x, edges=None, ids=None):
        # No option-wise attention or sample statistics. Never observe another
        # village, another proposal or another complete future when scoring a plan.
        b, a, n, f = x.shape
        if (n, f) != (r.N, CHANNELS):
            raise ValueError("unexpected public input")
        if ids is None:
            ids = self.semantic
            inverse = ids
        else:
            inverse = ids.argsort()
            if not torch.equal(ids[inverse], self.semantic):
                raise ValueError("not an economic permutation")
        x = x.reshape(b * a, n, f)
        blocks = []
        if self.flat:
            blocks.append(self.mlp(x[:, inverse].flatten(1)))
        if self.graph or self.sequence:
            z = self.norm(self.input(x) + 0.25 * self.id(ids))
            if self.graph:
                if edges is None:
                    raise ValueError("sparse topology required")
                z = z.flatten(0, 1)
                empty = z.new_zeros((len(edges.source), W))
                for layer in self.layers:
                    z = layer(z, edges, empty)
                z = z.view(-1, n, W)
            else:
                for layer in self.layers:
                    z = layer(z)
            weights = self.scores(z).softmax(dim=1)
            pools = weights.transpose(1, 2) @ z
            blocks.append(self.output(torch.cat([pools.flatten(1), z.mean(1)], -1)))
            selected = self.local(z[:, inverse[self.targets]])
        ctx = self.context(torch.cat(blocks, -1))
        y = self.global_regions(ctx).view(-1, t.D, self.h)
        if self.kind != "flat":
            local = selected + self.from_context(ctx)[:, None] + self.identities[None]
            y = y + self.responses(local)
        return y.transpose(1, 2).reshape(b, a, self.h, t.D)


def loss(prediction, goal, variant="full"):
    if variant not in ("full", "state", "next", "no-preview"):
        raise ValueError("unknown target")
    if variant == "next":
        prediction, goal = prediction[:, :, :1], goal[:, :, :1]
    valid = torch.isfinite(goal)
    target = torch.nan_to_num(goal)

    def average(x, y, mask):
        return (F.smooth_l1_loss(x, y, reduction="none") * mask).sum() / mask.sum().clamp_min(1)

    state = average(prediction, target, valid)
    if variant == "state":
        return state

    def diff(array):
        return array[:, 1:] - array[:, :1]

    return state + average(diff(prediction), diff(target), valid[:, 1:] & valid[:, :1])
