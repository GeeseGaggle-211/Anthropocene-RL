"""Separate the response of a settlement's mode from the scale used for a food bid."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import food_risk_report as f
from . import gate_play as actor
from . import opportunity_report as r

q = f.q
METHODS = tuple(actor.p.METHODS)
ITEMS = ("imports", "paid", "consumed", "people", "starvation", "deliveries", "closingFood")


def combined(raw, prior):
    f.validate(raw)
    f.validate(prior)
    for field in ("panel", "species", "native", "stock", "ask", "modes", "fields"):
        if not np.array_equal(raw[field], prior[field]):
            raise ValueError("changed price intervention")
    if tuple(raw["proposers"]) != METHODS or tuple(prior["proposers"]) != q.mix.METHODS:
        raise ValueError("missing policy")
    names = [*raw["proposers"], *prior["proposers"]]
    if len(set(names)) != len(names):
        raise ValueError("duplicate policy")
    counts = np.concatenate([raw["gates"], prior["gates"]], axis=2)
    y = np.concatenate([raw["truth"], prior["truth"]], axis=2)
    output = {}

    def switches(z):
        change = z[:, 0].astype(int) - z[:, -1].astype(int)
        return dict(
            only_low=int((change > 0).sum()),
            only_ample=int((change < 0).sum()),
            totals=z.sum(axis=(0, 2)).tolist(),
            per_seed=z.sum(axis=0).tolist(),
        )

    for name in sorted({k[:-3] for k in names}):
        idx = [names.index(name + "_" + str(seed)) for seed in actor.p.a.SEEDS]
        managed, food, wood = np.moveaxis(counts[:, :, idx], -1, 0)
        policies = {}
        for mode, j in f.MODE_ID.items():
            chosen = y[:, :, idx, j][..., [f.J[k] for k in ITEMS]]
            # Root x reserve x model seed x seller x quantity.
            effect = chosen - y[:, :, idx, f.MODE_ID["closed"]][..., [f.J[k] for k in ITEMS]]
            policies[mode] = dict(
                mean=chosen.mean(axis=(0, 2, 3)).tolist(),
                by_ask=chosen.mean(axis=(0, 2)).tolist(),
                by_seed=chosen.mean(axis=(0, 3)).tolist(),
                vs_closed=effect.mean(axis=(0, 2, 3)).tolist(),
                consumed_more=(effect[..., 2] > 1).sum(axis=(0, 2, 3)).tolist(),
                consumed_less=(effect[..., 2] < -1).sum(axis=(0, 2, 3)).tolist(),
                deliveries=(chosen[..., 5] > 0).sum(axis=(0, 2, 3)).tolist(),
            )
        output[name] = dict(
            managed=switches(managed), both=switches(food & wood), policies=policies
        )
    return dict(bands=list(f.BANDS), asks=list(q.ASK), fields=list(ITEMS), actors=output)


def run(path, stage, probe, out):
    if stage == "draft":
        actor.draft(
            path.parent / "gate", [q.SHAPE], supplied={q.SHAPE: q.openings(probe)}, destination=path
        )
    elif stage == "settle":
        q.collect(path, probe, 0, q.ROOTS, True, methods=METHODS)
    else:
        reference = out / "risk-fresh.npz"
        data, _, hashes = f.pack(path, True, methods=METHODS)
        summary = combined(data, r.arrays(reference))
        hashes[reference.name] = f.r.checksum(reference)
        with (out / "gate-pressure.npz").open("xb") as stream:
            np.savez_compressed(stream, **data)
        r.write(out / "gate-pressure.json", dict(**summary, sha256=hashes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("stage", choices=("draft", "settle", "report"))
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    if args.stage != "report" and not args.probe:
        parser.error("this stage requires the paired probe")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.stage, args.probe, args.out)
