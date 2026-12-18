"""Can the shared conditional decoder use the same representation as cost prediction?"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from anthropocene_rl.decision_interface import Draw
from anthropocene_rl.decision_interface import EntityKind as K

from . import landscape_collect as collect
from . import landscape_data as d
from . import landscape_probe as net
from . import opportunity_probe as base
from .decode import POLICIES, decode
from .graph import Registry, pack
from .model import CONTROLS, Features
from .sampling import Path as Trace

VARIANTS = ("detached", "joint")
LOSS_CONTROLS = ("imitate", "contrast")
WIDTH = 3 * (1 + len(CONTROLS))


def prior(v):
    """Neutral job preference. Public units put positive quantities in range."""
    start = collect.profile_logits(v, v.candidates, collect.PROFILES.index("open"))
    for i, c in enumerate(v.candidates):
        if c.family in POLICIES or v.entities[c.subject].kind == K.PARTY:
            start[i, 0] = 0
        if c.family == "Economy":
            # Retain the original absolute gates while reducing the mode bias.
            start[i, 3::3] += start[i, 0] - 1.0
            start[i, 0] = 1.0
    return start


@dataclass
class Target:
    profile: int
    raw: tuple
    extra: tuple


def party_order(v, orders):
    for order in orders:
        if order["Kind"] not in ("Move", "NoOp"):
            continue
        who = f"party:{order['Entity']}"
        if who not in v.entities:
            continue
        target = order.get("Destination")
        (j,) = (
            k
            for k, c in enumerate(v.candidates)
            if c.subject == who
            and c.family == order["Kind"]
            and (target is None or c.target == f"tile:{target}")
        )
        yield who, j, order["Entity"]


def sample(v, g, i, scores, key, label=None, *, capture=None, decoder=decode):
    # Exact initially drawn latents determine staffing and conditional support.
    # Never assign a rounded workforce the probability density of one preimage.
    q = decoder(v, g, i, scores, key, None if label is None else label.raw)
    hunts = {x["Entity"]: "NamedOnly" for x in q.orders if x["Kind"] == "Hunt"}
    side = Trace(key, None if label is None else label.extra)
    for who, j, party in party_order(v, q.orders):
        # A NoOp/Move row has no ordinary quantity. The location coordinate
        # therefore supplies the binary incidental hunt decision in this probe.
        logit = scores[g.action_offsets[i] + j, 1]
        k = side.choose(
            who + "/incidental", ("Abstain", "Opportunistic"), torch.stack([0.0 * logit, logit])
        )
        hunts[party] = ("Abstain", "Opportunistic")[k]
    extra, _ = side.finish(scores)
    if capture is not None:
        capture(Target(-1, tuple(q.draws), tuple(side.draws)))
    n = len(q.draws) + len(side.draws)
    return dict(orders=q.orders, plans=q.plans, hunts=hunts), q.log_prob + extra, n


def canonical(body):
    return json.dumps(json.loads(json.dumps(body, allow_nan=False)), sort_keys=True)


def teacher(view, seed, row, best):
    """Reconstruct the first occurrence, accounting for exact deduplication."""
    g = pack([view], Registry.fit([view]))
    lookup = canonical(row["requests"][best])
    profiles = (
        range(len(collect.PROFILES)) if len(row["requests"]) != len(collect.PROFILES) else [best]
    )
    for i in profiles:
        a, draws = collect.draw(view, g, seed, row["t"], row["owner"], i)
        if canonical(a) != lookup:
            continue
        more = []
        for who, _, party in party_order(view, a["orders"]):
            observed = float(a["hunts"][party] == "Opportunistic")
            more.append(Draw(who + "/incidental", ("Abstain", "Opportunistic"), (observed,), 0.0))
        label = Target(i, draws, tuple(more))
        body, _, _ = sample(view, g, 0, prior(view), b"", label)
        if canonical(body) != lookup:
            raise ValueError("teacher likelihood uses different program")
        return label
    raise ValueError("could not reproduce the original request")


def setup(path):
    rows = []
    choices = {}
    for seed, shape in d.FIT:
        for raw in d.read(path, seed, shape):
            r = d.decode(raw)
            choices[id(r.view)] = teacher(r.view, seed, raw, int(r.y[:, 0].argmax()))
            rows.append(r)
        print("Replayed", seed, shape, flush=True)
    batches, spec, order = net.specification(rows)
    examples = [
        (
            b,
            y,
            torch.cat([prior(v) for v in b.graph.views]),
            [choices[id(v)] for v in b.graph.views],
        )
        for b, y in batches
    ]
    return examples, spec, order


class Actor(net.Network):
    """Same conditional decoder, with an MLP per public candidate for the flat path."""

    def __init__(self, arm, variant, spec):
        super().__init__(arm, variant, spec)
        if variant not in VARIANTS or tuple(spec["fields"]) != d.FIELDS:
            raise ValueError("unknown direct actor")
        if self.flat:
            n = len(spec["names"]) + 1
            self.names = nn.Embedding(n, 16)
            self.physical = Features(n, 16)
            self.apply_row = base.layer(64 + 16 * 5 + 1, 128, WIDTH)

    def logits(self, b, obs, offset):
        g = b.graph
        h, _, scores = obs
        if self.flat:
            # Row-local information and the aggregate state. No messages,
            # contact keys, categorical slot numbers or candidate indices.
            f = self.physical(g.fields, len(g.kind))
            x = torch.cat(
                [
                    h[g.action_owner],
                    self.names(g.family),
                    self.names(g.semantic[g.targets]).sum(1),
                    f[g.targets],
                    f[g.subjects],
                    self.physical(g.constraints, len(g.family)),
                    torch.bincount(g.route_action, minlength=len(g.family))[:, None]
                    .float()
                    .log1p(),
                ],
                1,
            )
            extra = self.apply_row(x)
            scores = extra if scores is None else scores + extra
        return scores + offset

    def losses(self, b, y, offset, labels):
        obs = self.observe(b)
        output = self.logits(b, obs, offset)
        a, m = self.objective(b, y, obs)
        active = []
        for i, (v, t) in enumerate(zip(b.graph.views, labels, strict=True)):
            _, logp, n = sample(v, b.graph, i, output, b"", t)
            active.append(-logp / max(1, n))
        return a, m, torch.stack(active).mean()


def actor_for(arm, variant, spec):
    mode = "joint" if variant in LOSS_CONTROLS else variant
    return Actor(arm, mode, spec)


def objective(variant, level, contrast, imitation):
    if variant == "imitate":
        return imitation
    if variant == "contrast":
        return contrast + imitation
    if variant in VARIANTS:
        return level + contrast + imitation
    raise ValueError("unknown supervision")


def train(path, seed, variants=VARIANTS):
    batches, spec, order = setup(path)
    for variant in variants:
        for arm in base.ARMS:
            start = time.time()
            tag = f"actor-{arm}-{variant}-{seed}"
            torch.manual_seed(seed)
            model = actor_for(arm, variant, spec)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            shared = [z for k, z in model.named_parameters() if not k.startswith("heads.")]
            history = []
            for epoch, indices in enumerate(order):
                trace = []
                for i in indices:
                    a, b, c = model.losses(*batches[i])
                    opt.zero_grad(set_to_none=True)
                    objective(variant, a, b, c).backward()
                    for group in [shared, model.heads.parameters()]:
                        nn.utils.clip_grad_norm_(group, 1, error_if_nonfinite=True)
                    opt.step()
                    trace.append(torch.stack((a, b, c)).detach())
                history.append(torch.stack(trace).mean(0).tolist())
                print(tag, epoch + 1, round(time.time() - start, 1), history[-1], flush=True)
            with (path / f"{tag}.pt").open("xb") as f:
                torch.save(dict(tag=tag, weights=model.state_dict(), history=history, spec=spec), f)


def restore(path, arm, variant, seed):
    tag = f"actor-{arm}-{variant}-{seed}"
    saved = torch.load(path / f"{tag}.pt", weights_only=True)
    if saved["tag"] != tag:
        raise ValueError("unexpected policy")
    m = actor_for(arm, variant, saved["spec"])
    m.load_state_dict(saved["weights"])
    return m.eval(), saved


def key(shape, t, owner, seed):
    return hashlib.sha256(f"proposal-v1/{shape}/{t}/{owner}/{seed}".encode()).digest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", choices=base.SEEDS, type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(args.path, args.seed)
