"""Predict job effects and test whether an explicit, detached link can guide staffing."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn

from . import crew_data as d

p = d.p
VARIANTS = ("separate", "linked", "averaged")
MODELS = {
    f"{arm}_{variant}_{s}": (arm, variant, s)
    for variant in VARIANTS
    for arm in p.a.base.ARMS
    for s in p.d.TRAINING
}
MUTED = {k.replace("linked", "muted"): k for k, (_, v, _) in MODELS.items() if v == "linked"}
METHODS = (*MODELS, *MUTED)


class Actor(p.a.Actor):
    def __init__(self, arm, variant, spec):
        super().__init__(arm, "joint", spec)
        if variant not in VARIANTS or spec["crew"]["groups"] != d.GROUPS:
            raise ValueError("unknown readout")
        self.variant = variant
        self.active = variant != "separate"
        self.register_buffer("scale", spec["crew"]["scale"])
        n = len(spec["crew"]["fields"])
        self.register_buffer("typical", spec["crew"]["avg"])
        self.register_buffer("spread", spec["crew"]["sd"])
        # Include counts so absence is distinct from zero measurements.
        width = len(d.GROUPS) * (1 + 32 * int(bool(self.graph)) + n * int(self.flat))
        shared = 64 + 32 * int(bool(self.graph)) + 16 * int(self.flat)
        self.job = nn.Sequential(nn.Linear(width, 64), nn.GELU())
        self.value = p.a.base.layer(64 + shared, 96, len(d.FIELDS))
        self.correction = nn.Linear(len(d.FIELDS), 1, bias=False)
        nn.init.zeros_(self.correction.weight)

    def effects(self, b, obs, layout):
        state, ctx, _ = obs
        g = b.graph
        local = [layout.count.log1p().unsqueeze(-1)]
        common = [state[layout.owner]]
        if self.graph:
            # Read measurements before graph compression. The candidate and
            # the state still see the normal message passing path.
            x = self.graph.input_norm(
                self.graph.kind(g.kind)
                + self.graph.semantic(g.semantic).sum(1)
                + self.graph.numeric(g.fields, len(g.kind))
            )
            local.append(layout.pool(x))
            common.append(ctx.candidates[layout.action])
        if self.flat:
            local.append(((layout.flat - self.typical) / self.spread).clamp(-8, 8))
            common.append(self.names(g.semantic[g.targets[layout.action]]).sum(1))
        local = torch.cat(local, 2).flatten(1)
        if self.variant == "averaged":
            local = layout.average(local)
        z = self.value(torch.cat([*common, self.job(local)], 1))
        return layout.contrast(z)

    def shift_staff(self, logits, layout, prediction):
        if not self.active:
            return logits
        contrast = prediction - prediction[layout.reference]
        extra = self.correction(contrast.detach()).flatten()
        # Only shift the Gaussian location of assignment rows. The learned
        # hold gate, scale, all other outputs and the sampler are untouched.
        change = torch.zeros_like(logits)
        change[layout.action, 1] = extra
        return logits + change

    def logits(self, b, obs, offset):
        original = super().logits(b, obs, offset)
        layout = d.locate(b.graph)
        return self.shift_staff(original, layout, self.effects(b, obs, layout))

    def losses(self, b, y, offset, teachers, layout, truth):
        obs = self.observe(b)
        base = super().logits(b, obs, offset)
        z = self.effects(b, obs, layout)
        scores = self.shift_staff(base, layout, z)
        a, m = self.objective(b, y, obs)
        imitation = []
        for i, (view, target) in enumerate(zip(b.graph.views, teachers, strict=True)):
            _, logp, n = p.a.sample(view, b.graph, i, scores, b"", target)
            imitation.append(-logp / max(1, n))
        error = z[truth.selected] - truth.value / self.scale
        loss = (error.square().mean(1) * truth.weight).sum()
        return a, m, torch.stack(imitation).mean(), loss


def train(path, seed, setup, *, repeats=None, arms=p.a.base.ARMS, variants=VARIANTS):
    batches, spec, order = setup
    for v in variants:
        for arm in arms:
            tag = f"{arm}_{v}_{seed}"
            start = time.monotonic()
            torch.manual_seed(seed)
            model = Actor(arm, v, spec)
            optim = torch.optim.AdamW(model.parameters(), lr=0.003)
            # Preserve the existing joint clipping. Clip the added head separately.
            groups = [[], [], []]
            for k, param in model.named_parameters():
                group = (
                    1 if k.startswith("heads.") else 2 if k.startswith(("job.", "value.")) else 0
                )
                groups[group].append(param)
            history = []
            for epoch, indices in enumerate(order[:repeats], 1):
                trace = []
                for i in indices:
                    values = model.losses(*batches[i])
                    optim.zero_grad(set_to_none=True)
                    sum(values).backward()
                    for group in groups:
                        nn.utils.clip_grad_norm_(group, 1, error_if_nonfinite=True)
                    optim.step()
                    trace.append(torch.stack(values).detach())
                history.append(torch.stack(trace).mean(0).tolist())
                print(tag, epoch, round(time.monotonic() - start, 2), history[-1], flush=True)
            with (path / f"{tag}.pt").open("xb") as f:
                torch.save(dict(tag=tag, weights=model.state_dict(), history=history, spec=spec), f)


def load(path, method):
    key = MUTED.get(method, method)
    arm, variant, _ = MODELS[key]
    saved = torch.load(path / f"{key}.pt", weights_only=True)
    if key != saved["tag"]:
        raise ValueError("wrong transfer checkpoint")
    m = Actor(arm, variant, saved["spec"])
    m.load_state_dict(saved["weights"])
    if method in MUTED:
        m.active = False
    return m.eval(), saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=p.d.TRAINING, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(args.path, args.seed, d.setup(args.path))
