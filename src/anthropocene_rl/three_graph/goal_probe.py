"""One public economic request, the usual action grammar and two source forecasts."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from . import goal_data as d
from .landscape_report import checksum

p = d.p
base = p.a.base
GOALS = len(d.TASKS)
VARIANTS = ("blind", "separate", "conditional")
MODELS = {f"{k}_{v}_{s}": (k, v, s) for k in base.ARMS for v in VARIANTS for s in p.d.TRAINING}


@dataclass
class Input:
    state: torch.Tensor
    candidate: torch.Tensor
    original: torch.Tensor
    order: torch.Tensor | None


@torch.no_grad()
def frozen(actor, b, offset, *, plans):
    obs = actor.observe(b)
    state, ctx, _ = obs
    parts = []
    if actor.graph:
        parts.append(ctx.candidates)
    if actor.flat:

        def flat_input(module, items):
            parts.append(items[0])

        # Capture the same row-specific feature that the fitted flat
        # actor uses at its last projection, before adding the prior.
        with actor.apply_row[-1].register_forward_pre_hook(flat_input):
            original = actor.logits(b, obs, offset)
    else:
        original = actor.logits(b, obs, offset)
    if len(parts) != int(actor.graph is not None) + int(actor.flat):
        raise ValueError("missing candidate branch")
    order = actor.encode(b, obs)[1] if plans else None
    return Input(state, torch.cat(parts, 1), original, order)


def normalization(samples):
    y = torch.cat([label for _, label, _, _ in samples])
    relative = torch.cat(
        [base.center(target, b.owner, b.graph.size) for b, target, _, _ in samples]
    )
    return dict(avg=y.mean(0), sd=y.std(0).clamp_min(0.005), scale=relative.std(0).clamp_min(0.005))


class Adapter(nn.Module):
    def __init__(self, variant, width, norm):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("unknown training path")
        self.variant = variant
        for k, x in norm.items():
            self.register_buffer(k, x)
        self.state = base.layer(64, 64, 64)
        self.recipient = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.GELU())
        self.request = nn.Linear(GOALS, 64, bias=False)
        self.shift = nn.Linear(64, p.a.WIDTH)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)
        self.absolute = base.layer(128, 64, GOALS)
        self.contrast = base.layer(128, 64, GOALS)

    def logits(self, x, g, code):
        if (
            code.shape != (g.size, GOALS)
            or not torch.isfinite(code).all()
            or (code < 0).any()
            or not torch.allclose(code.sum(1), code.new_ones(g.size))
        ):
            raise ValueError("invalid public task vector")
        if self.variant == "blind":
            code = torch.full_like(code, 1 / GOALS)
        context = (1 + self.state(x.state)) * (1 + self.request(code))
        return x.original + self.shift(self.recipient(x.candidate) * context[g.action_owner])

    def heads(self, x, b):
        if x.order is None:
            raise ValueError("forecast requires a proposed order")
        z = torch.cat([self.state(x.state)[b.owner], x.order], 1)
        return self.absolute(z), self.contrast(z.detach() if self.variant == "separate" else z)

    def predict(self, x, b):
        ordinary, difference = self.heads(x, b)
        return self.avg + self.sd * ordinary, self.scale * difference

    def losses(self, x, b, y, labels, epoch):
        a, m = self.heads(x, b)

        def centered(v):
            return base.center(v, b.owner, b.graph.size)

        w = base.loss_weight(b.owner, b.graph.size)

        def mse(v):
            return (w * v.square().mean(1)).sum()

        error = a - (y - self.avg) / self.sd
        level = mse(error) + mse(centered(error))
        contrast = mse(centered(m - y / self.scale))
        goals, targets = zip(*(t.target(epoch) for t in labels), strict=True)
        code = torch.eye(GOALS)[list(goals)]
        scores = self.logits(x, b.graph, code)
        active = []
        for i, (view, label) in enumerate(zip(b.graph.views, targets, strict=True)):
            _, logp, n = p.a.sample(view, b.graph, i, scores, b"", label)
            active.append(-logp / max(n, 1))
        return torch.stack(active).mean(), level, contrast


def controller(path, arm, seed):
    root = path.parent / "common" / "pooled"
    tag = f"{arm}_joint_{seed}"
    actor, saved = p.restore(root, tag)
    actor.requires_grad_(False)
    return actor, saved["spec"], checksum(root / f"{tag}.pt")


def restore(path, key, prior=None):
    arm, variant, seed = MODELS[key]
    act, spec, digest = prior or controller(path, arm, seed)
    obj = torch.load(path / (key + ".pt"), weights_only=True)
    if obj["tag"] != key or obj["source"] != digest or tuple(obj["tasks"]) != d.TASKS:
        raise ValueError("different frozen actor or priorities")
    adapter = Adapter(variant, obj["width"], obj["norm"])
    adapter.load_state_dict(obj["parameters"], strict=True)
    return act, spec, adapter.eval(), obj


def train(path, seed, prepared, *, epochs=None):
    samples, spec, order = prepared
    if epochs is None and len(order) != GOALS:
        raise ValueError("training requires one cycle")
    norm = normalization(samples)
    start = time.monotonic()
    for arm in base.ARMS:
        actor, prior, digest = controller(path, arm, seed)
        if not d.mix.matches(prior, spec):
            raise ValueError("different pooled observations or actions")
        inputs = [frozen(actor, b, offset, plans=True) for b, _, offset, _ in samples]
        width = inputs[0].candidate.size(1)
        for variant in VARIANTS:
            tag = f"{arm}_{variant}_{seed}"
            torch.manual_seed(seed)
            model = Adapter(variant, width, norm)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            shared = [v for k, v in model.named_parameters() if not k.startswith("contrast.")]
            curve = []
            for epoch, indices in enumerate(order[:epochs]):
                trace = []
                for j in indices:
                    b, y, _, labels = samples[j]
                    losses = model.losses(inputs[j], b, y, labels, epoch)
                    opt.zero_grad(set_to_none=True)
                    sum(losses).backward()
                    for group in (shared, model.contrast.parameters()):
                        nn.utils.clip_grad_norm_(group, 1, error_if_nonfinite=True)
                    opt.step()
                    trace.append(torch.stack(losses).detach())
                curve.append(torch.stack(trace).mean(0).tolist())
                print(tag, epoch + 1, round(time.monotonic() - start, 1), curve[-1], flush=True)
            with (path / f"{tag}.pt").open("xb") as f:
                torch.save(
                    dict(
                        parameters=model.state_dict(),
                        history=curve,
                        source=digest,
                        width=width,
                        norm=norm,
                        tag=tag,
                        tasks=d.TASKS,
                    ),
                    f,
                )
        del inputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=p.d.TRAINING)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(args.path, args.seed, d.setup(args.path))
