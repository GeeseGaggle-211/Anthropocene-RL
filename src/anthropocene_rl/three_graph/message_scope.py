"""Test the destination of typed messages at fixed weights and the effect of MLP capacity."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import EntityKind

from . import union_probe as mix
from .model import total

p = mix.p
SCOPES = ("kind", "domain")
WIDTHS = ("wide_graph", "wide_combined")
GRAPH = ("graph", "combined")
MODES = tuple((arm, key) for key in SCOPES for arm in GRAPH) + tuple(("flat", v) for v in WIDTHS)
MODELS = {f"{arm}_{key}_{s}": (arm, key, s) for arm, key in MODES for s in p.d.TRAINING}
FROZEN = {
    name.replace("_", "_frozen_", 1): choice
    for name, choice in MODELS.items()
    if choice[0] in GRAPH
}


def delivery(owners, domain, kind, mode):
    # Compute a separate partition for every public view. Never pool across owners,
    # even for global information. No role or world ID enters the numerical vector.
    key = owners * 3 + domain
    if mode == "kind":
        key = key * (len(EntityKind) + 1) + kind
    elif mode != "domain":
        raise ValueError("unknown delivery")
    _, ids, n = torch.unique(key, return_inverse=True, return_counts=True)

    def hook(module, items):
        (vectors,) = items
        if len(vectors) != len(ids):
            raise ValueError("wrong domain slice")
        return ((total(vectors, ids, len(n)) / n[:, None])[ids],)

    return hook


@contextmanager
def scope(encoder, g, mode):
    # The input to mix is the reduced typed message plus log(1+degree).
    # This hook intercepts delivery only. It is local to one synchronous
    # forward pass. Removing the hook does not detach the autograd path.
    with ExitStack() as stack:
        for k, blocks in enumerate(encoder.blocks):
            rows = g.domain == k
            rule = delivery(g.owner[rows], g.domain[rows], g.kind[rows], mode)
            for layer in blocks:
                stack.enter_context(layer.mix.register_forward_pre_hook(rule))
        rule = delivery(g.owner, g.domain, g.kind, mode)
        for layer in encoder.cross:
            stack.enter_context(layer.mix.register_forward_pre_hook(rule))
        yield


class Scoped(p.a.Actor):
    def __init__(self, arm, mode, spec):
        if mode not in SCOPES or arm not in GRAPH:
            raise ValueError("not a scoped graph")
        super().__init__(arm, "joint", spec)
        self.scope = mode

    def observe(self, b):
        with scope(self.graph, b.graph, self.scope):
            return super().observe(b)


def counts(actor):
    paths = ("graph.",)
    if actor.flat:
        paths += ("state.", "names.", "physical.", "apply_row.")
    active = sum(w.numel() for k, w in actor.named_parameters() if k.startswith(paths))
    return active, sum(w.numel() for w in actor.parameters()) - active


def resize(linear, width):
    return p.a.base.layer(linear[0].in_features, width, linear[-1].out_features)


def cost(linear):
    # One input column, its bias, two layer-normalization parameters and
    # one output row per unit of intermediate width.
    return linear[0].in_features + 3 + linear[-1].out_features


def match_width(mode, spec):
    if mode not in WIDTHS:
        raise ValueError("unknown width")
    with torch.random.fork_rng(devices=[]):
        target = counts(p.actor(mode.removeprefix("wide_"), "joint", spec))
    actor = p.actor("flat", "joint", spec)
    a, b = counts(actor)
    if actor.state[0].out_features != actor.apply_row[0].out_features:
        raise ValueError("state and candidate widths differ")
    w = max(
        1,
        round(
            actor.state[0].out_features
            + (target[0] - a) / (cost(actor.state) + cost(actor.apply_row))
        ),
    )
    u = max(1, round(actor.plan[0].out_features + (target[1] - b) / cost(actor.plan)))
    actor.state = resize(actor.state, w)
    actor.apply_row = resize(actor.apply_row, w)
    actor.plan = resize(actor.plan, u)
    return actor


def create(arm, mode, spec):
    if arm == "flat":
        return match_width(mode, spec)
    return Scoped(arm, mode, spec)


def restore(path, tag):
    if tag in FROZEN:
        arm, mode, seed = FROZEN[tag]
        file = path.parent / "common" / "pooled" / f"{arm}_joint_{seed}.pt"
    else:
        arm, mode, seed = MODELS[tag]
        file = path / f"{tag}.pt"
    state = torch.load(file, weights_only=True)
    if state["tag"] != file.stem:
        raise ValueError("mismatched parameters")
    actor = create(arm, mode, state["spec"])
    actor.load_state_dict(state["weights"], strict=True)
    return actor.eval(), state


def train(path, seed, prepared, *, repeats=None):
    for arms, variants in ((GRAPH, SCOPES), (("flat",), WIDTHS)):
        p.fit(path, seed, prepared, repeats=repeats, arms=arms, variants=variants, factory=create)


def draft(path, shapes):
    mix.paired_actors(path, shapes, MODELS, restore)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("stage", choices=("fit", "draft"))
    cli.add_argument("--seed", type=int, choices=p.d.TRAINING)
    cli.add_argument("--shapes", nargs="+", choices=mix.INSPECT, default=mix.INSPECT)
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == "fit" and args.seed:
        train(args.path, args.seed, mix.setup(args.path.parent / "common", "pooled"))
    elif args.stage == "draft":
        draft(args.path, args.shapes)
    else:
        cli.error("provide --seed for fitting")
