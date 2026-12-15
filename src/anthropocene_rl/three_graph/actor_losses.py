"""Pair action imitation with or without level and relative forecasting gradients."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import opportunity_report as r
from . import proposal_collect as pc
from . import proposal_probe as a

MODES = ("imitate", "detached", "contrast", "joint")
KEYS = {f"{k}_{v}_{s}": (k, v, s) for k in a.base.ARMS for v in MODES for s in a.base.SEEDS}
EXTRA = tuple(k for k, (_, v, _) in KEYS.items() if v in a.LOSS_CONTROLS)
KNOWN = tuple(k for k in KEYS if k not in EXTRA)


def models(path):
    nets, logs = {}, {}
    spec = None
    for key, (arm, variant, seed) in KEYS.items():
        model, save = a.restore(path, arm, variant, seed)
        if spec is not None and not pc.matches(spec, save["spec"]):
            raise ValueError("inconsistent actors")
        spec = save["spec"]
        nets[key] = model
        logs[key] = dict(
            parameters=sum(q.numel() for q in model.parameters()), history=save["history"]
        )
    return nets, spec, logs


@torch.inference_mode()
def produce(path, work):
    nets, spec, logs = models(path)
    registry = pc.d.Registry(spec["names"])
    work.mkdir(exist_ok=True)
    for _, shape in pc.data.HELD:
        inputs = pc.read_public(path, shape)
        with (
            gzip.open(path / f"direct-{shape}.gz", "rt") as reference,
            gzip.open(work / f"drafts-{shape}.gz", "xt", compresslevel=2) as f,
        ):
            for offset in range(0, len(inputs), 8):
                selected = inputs[offset : offset + 8]
                rows = [pc.observation(q["view"]) for q in selected]
                group = pc.d.compile_batch(rows, registry, spec["columns"])
                start = torch.cat([a.prior(v) for v in group.graph.views])
                scores = {k: m.logits(group, m.observe(group), start) for k, m in nets.items()}
                for i, (view, q) in enumerate(zip(group.graph.views, selected, strict=True)):
                    plans, memo, traces = [], {}, {}
                    # Construct the fresh requests before checking the archived ones.
                    published = {}
                    for name, (_, _, seed) in KEYS.items():
                        key = a.key(shape, q["t"], q["owner"], seed)
                        req, logp, n = a.sample(view, group.graph, i, scores[name], key)
                        if not torch.isfinite(logp):
                            raise ValueError("nonfinite density")
                        digest = pc.signature(req)
                        if name in KNOWN:
                            published[name] = (digest, float(logp), n)
                        else:
                            j = memo.setdefault(digest, len(plans))
                            if j == len(plans):
                                plans.append(req)
                            traces[name] = [j, float(logp), n]
                    old = json.loads(next(reference))
                    for k, (digest, logp, n) in published.items():
                        j, actual, count = old["traces"][k]
                        if (
                            digest != pc.signature(old["requests"][j])
                            or n != count
                            or not np.isclose(logp, actual, rtol=1e-6, atol=1e-6)
                        ):
                            raise ValueError("different reference trace")
                    table = pc.data.Catalog(view)
                    for request in plans:
                        table.program(request, Counter())
                    record = dict(
                        t=q["t"],
                        owner=q["owner"],
                        view_hash=pc.signature(q["view"]),
                        traces=traces,
                        requests=plans,
                    )
                    f.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            if reference.read():
                raise ValueError("additional archived decision")
        print(shape, len(inputs), flush=True)
    r.write(work / "training.json", logs)


@torch.inference_mode()
def likelihoods(path):
    """Separate, retrospective inspection of the best original sampled trace."""
    nets, spec, _ = models(path)
    values = []
    for seed, shape in pc.data.HELD:
        roots = pc.data.read(path, seed, shape)
        for j in range(0, len(roots), 8):
            records = roots[j : j + 8]
            rows = [pc.observation(x["view"]) for x in records]
            group = pc.d.compile_batch(rows, pc.d.Registry(spec["names"]), spec["columns"])
            start = torch.cat([a.prior(v) for v in group.graph.views])
            scores = {k: m.logits(group, m.observe(group), start) for k, m in nets.items()}
            for i, (v, raw) in enumerate(zip(group.graph.views, records, strict=True)):
                slot = int(pc.data.decode(raw).y[:, 0].argmax())
                target = a.teacher(v, seed, raw, slot)
                n = len(target.raw) + len(target.extra)
                result = []
                for score in (start, *scores.values()):
                    order, logp, count = a.sample(v, group.graph, i, score, b"", target)
                    if (
                        a.canonical(order) != a.canonical(raw["requests"][slot])
                        or count != n
                        or not torch.isfinite(logp)
                    ):
                        raise ValueError("teacher replay mismatch")
                    result.append(-float(logp) / max(1, n))
                values.append([slot, n, *result])
    return np.asarray(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("stage", choices=("fit", "draft", "play"))
    parser.add_argument("--seed", type=int, choices=a.base.SEEDS)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--shape", choices=pc.data.SHAPES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = args.path / "losses"
    if args.stage == "fit" and args.seed:
        a.train(args.path, args.seed, variants=a.LOSS_CONTROLS)
    elif args.stage == "draft":
        produce(args.path, folder)
    elif args.stage == "play" and args.probe and args.shape:
        pc.evaluate(args.path, args.probe, args.shape, work=folder)
    else:
        parser.error("fit needs seed, play needs probe and map")
