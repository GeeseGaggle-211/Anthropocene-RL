"""Replay the full refits at the same ordinary decisions and audit native receipt differences."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import gate_report as g
from . import likelihood_probe as l
from .landscape_report import checksum, matches


@torch.inference_mode()
def predictions(path, rows, gates):
    actors, spec = l.d.prev.controllers(path)
    registry = l.p.d.Registry(spec["names"])
    nets = {}
    curves = {}
    for tag in l.METHODS:
        model, saved = l.restore(path, tag)
        if not matches(spec, saved["spec"]):
            raise ValueError("different observation schema")
        nets[tag] = model
        curves[tag] = saved["history"]
    for tag, model in actors.items():
        nets[tag.replace("joint", "base")] = model
    blocks = []
    gate_rows = []
    for i in range(0, len(rows), 8):
        samples = rows[i : i + 8]
        visible = [l.m.play.w.example(r.view, [], spec) for r in samples]
        b = l.p.d.compile_batch(visible, registry, spec["columns"])
        layout = list(l.d.groups(b.graph))
        if not layout:
            continue
        mask = torch.tensor([[bool(z) for z in r] for _, _, r in layout])
        offset = torch.cat([l.d.c.logits(v) for v in b.graph.views])
        shifts = []
        for net in nets.values():
            z = net.logits(b, net.observe(b), offset)
            shifts.append(l.d.locations(z, layout))
        scores = torch.stack(shifts, 0).double().masked_fill(~mask, -torch.inf)
        blocks.append(scores.log_softmax(-1).masked_fill(~mask, 0))
        for j, home, _ in layout:
            gate_rows.append(
                (samples[j].t, l.p.d.measures(b.graph.views[j].entities[home])["population"])
            )
    likelihood = torch.cat(blocks, dim=1).numpy()
    if not np.array_equal(np.array(gate_rows), np.column_stack([gates["t"], gates["residents"]])):
        raise ValueError("changed mode alignment")
    for i, tag in enumerate(nets):
        if tag in l.METHODS:
            continue
        old = gates["logp"][gates["names"].tolist().index(tag)]
        if not np.allclose(likelihood[i], old, rtol=1.0e-5, atol=1.0e-5):
            raise ValueError("mismatched original actor")
    return likelihood[: len(l.METHODS)], curves


def report(data, prior, gates):
    direct = g.combined(data, prior, l.METHODS)
    extended = dict(
        gates,
        names=np.concatenate([gates["names"], data["methods"]]),
        logp=np.concatenate([gates["logp"], data["upper"]]),
    )
    return dict(**direct, choices=g.summary(extended)["inspection"])


def run(path, out):
    sources = [out / "union.npz", out / "gate-weight.npz"]
    prior, gates = (g.r.arrays(f) for f in sources)
    rows, data, coverage = g.u.inspect(path, tuple(l.METHODS), path.parent / "common")
    data["upper"], history = predictions(path, rows, gates)
    summary = report(data, prior, gates)
    hashes = {f.name: checksum(f) for f in [*sources, *sorted(path.glob("*.pt"))]}
    with (out / "likelihood.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    g.r.write(
        out / "likelihood.json", dict(**summary, coverage=coverage, history=history, sha256=hashes)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=g.r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
