"""Supervised whole-worker orders with a public log-ratio offset and paired forecasts."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import torch
from torch import nn

from . import anchored_collect as c
from . import landscape_data as ld
from . import landscape_probe as net
from . import opportunity_data as d
from . import proposal_probe as a

VARIANTS = ("neutral", "detached", "joint")
MODELS = {
    f"{arm}_{variant}_{seed}": (arm, variant, seed)
    for arm in a.base.ARMS
    for variant in VARIANTS
    for seed in d.TRAINING
}
SIMPLE = {f"{k}_{s}": (k, s) for k in (*c.pc.SIMPLE, "previous", "equal") for s in d.TRAINING}
METHODS = (*SIMPLE, *MODELS)


def panel(path, seed, shape, direct=False):
    refs = ld.read(path.parent / "live", seed, shape)
    tag = c.stem(seed, shape, direct)
    with gzip.open(path / f"{tag}.gz", "rt") as f:
        for ref, raw in zip(refs, map(json.loads, f), strict=True):
            if (
                ref["t"] != raw["t"]
                or ref["owner"] != raw["owner"]
                or c.pc.signature(ref["view"]) != raw["view_hash"]
                or ref["native"] != raw["native"]
            ):
                raise ValueError("proposal archive and opening differ")
            if not direct and (
                len(raw["index"]) != len(c.PROFILES)
                or set(raw["index"]) != set(range(len(raw["requests"])))
            ):
                raise ValueError("invalid exploration index")
            yield ld.decode(dict(raw, view=ref["view"])), raw


def winner(raw, seed, shape):
    def key(j):
        label = raw["labels"][raw["index"][j]]
        order = c.stream(seed, shape, raw["t"], raw["owner"], f"tie/{j}")
        return label["firstPeople"], label["firstFood"], order

    return max(range(len(raw["index"])), key=key)


def teacher(v, seed, shape, raw):
    g = c.lc.pack([v], c.lc.Registry.fit([v]))
    j = winner(raw, seed, shape)
    body, target = c.draw(v, g, seed, shape, raw, j)
    expected = a.canonical(raw["requests"][raw["index"][j]])
    selected, score, _ = a.sample(v, g, 0, c.logits(v), b"", target)
    if (
        a.canonical(body) != expected
        or a.canonical(selected) != expected
        or not torch.isfinite(score)
    ):
        raise ValueError("inconsistent pre-rounding action")
    return target


def setup(path):
    rows, by_view = [], {}
    for seed, shape in ld.FIT:
        for row, raw in panel(path, seed, shape):
            rows.append(row)
            by_view[id(row.view)] = teacher(row.view, seed, shape, raw)
        print("replayed", seed, shape, flush=True)
    return batches_for(rows, by_view)


def batches_for(rows, by_view):
    batches, spec, order = net.specification(rows)
    samples = [
        (
            b,
            y,
            tuple(
                torch.cat([c.logits(v, anchored=k) for v in b.graph.views]) for k in (False, True)
            ),
            [by_view[id(v)] for v in b.graph.views],
        )
        for b, y in batches
    ]
    return samples, spec, order


def actor(arm, variant, spec):
    if variant not in VARIANTS:
        raise ValueError("unknown workforce model")
    return a.Actor(arm, "detached" if variant == "detached" else "joint", spec)


def fit(path, seed, prepared, *, repeats=None, variants=VARIANTS, arms=a.base.ARMS, factory=actor):
    samples, spec, order = prepared
    for variant in variants:
        for arm in arms:
            tag = f"{arm}_{variant}_{seed}"
            start = time.monotonic()
            torch.manual_seed(seed)
            model = factory(arm, variant, spec)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
            shared = [p for k, p in model.named_parameters() if not k.startswith("heads.")]
            history = []
            for epoch, indices in enumerate(order[:repeats]):
                trace = []
                for i in indices:
                    b, y, offsets, labels = samples[i]
                    losses = model.losses(b, y, offsets[int(variant != "neutral")], labels)
                    opt.zero_grad(set_to_none=True)
                    sum(losses).backward()
                    for group in (shared, model.heads.parameters()):
                        nn.utils.clip_grad_norm_(group, 1, error_if_nonfinite=True)
                    opt.step()
                    trace.append(torch.stack(losses).detach())
                history.append(torch.stack(trace).mean(0).tolist())
                print(tag, epoch + 1, round(time.monotonic() - start, 2), history[-1], flush=True)
            with (path / f"{tag}.pt").open("xb") as f:
                torch.save(dict(tag=tag, spec=spec, weights=model.state_dict(), history=history), f)


def restore(path, tag):
    arm, variant, _ = MODELS[tag]
    saved = torch.load(path / f"{tag}.pt", weights_only=True)
    if tag != saved["tag"]:
        raise ValueError("different workforce model")
    model = actor(arm, variant, saved["spec"])
    model.load_state_dict(saved["weights"])
    return model.eval(), saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=d.TRAINING, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit(args.path, args.seed, setup(args.path))
