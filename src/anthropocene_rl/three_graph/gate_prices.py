"""Price effects conditional on changing the first settlement decision."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import gate_probe as gates
from . import inventory_report as inv
from . import opportunity_report as r
from .landscape_report import checksum

FIELDS = ("received_Food", "paid", "consumed", "people", "trades", "innovation")
Y = [inv.Y[k] for k in FIELDS]
MODES = inv.MODES
SEEDS = gates.a.SEEDS


def combined(raw, prior):
    # This control contains the actual outcomes of the old sampler and the simple policies.
    for key in ("native", "goods", "panels", "species"):
        if not np.array_equal(raw[key], prior[key]):
            raise ValueError("unmatched town")
    if tuple(raw["drafts"]) != tuple(gates.METHODS):
        raise ValueError("unmatched gate identities")
    names = np.concatenate([raw["drafts"], prior["drafts"]])
    if len(np.unique(names)) != len(names):
        raise ValueError("duplicate actor")
    y = np.concatenate([raw["truth"], prior["truth"]], 1).astype(float)[..., Y]
    d = np.concatenate([raw["details"], prior["details"]], 1)
    if len(y) != 144 or not np.isfinite(y).all() or not np.isfinite(d).all():
        raise ValueError("incomplete price intervention")
    keys = list(names)
    panels = {}
    for name, rows in {"all": np.ones(len(y), bool), "food": raw["goods"] == "Food"}.items():
        amounts = {}
        for actor in sorted({k[:-3] for k in names}):
            idx = [keys.index(actor + "_" + str(s)) for s in SEEDS]
            z = d[rows][:, idx]
            values = y[rows][:, idx]
            total = values.sum((0, 1))
            entry = dict(
                both=int(((z[..., 3] > 0) & (z[..., 4] > 0)).sum()),
                any=int((z[..., 0] > 0).sum()),
                trading=(values[..., 4] > 0).sum((0, 1)).tolist(),
                totals=total.tolist(),
                per_seed=values.sum(0).tolist(),
            )
            if actor + "_" + str(SEEDS[0]) in gates.METHODS:
                a = actor.split("_")[0]
                control = [keys.index(f"pooled_{a}_joint_{s}") for s in SEEDS]
                base = y[rows][:, control]
                # All four branches for each identity. The price effect after
                # substituting a gate less the price effect on the original policy.
                delta = values - base
                interaction = delta - delta[:, :, :1]
                entry.update(
                    difference=delta.sum((0, 1)).tolist(),
                    interaction=interaction.sum((0, 1)).tolist(),
                    increased=(delta > inv.EPS).sum((0, 1)).tolist(),
                    decreased=(delta < -inv.EPS).sum((0, 1)).tolist(),
                )
            amounts[actor] = entry
        panels[name] = dict(count=int(rows.sum()), methods=amounts)
    return dict(fields=list(FIELDS), prices=list(MODES), panels=panels)


@torch.inference_mode()
def run(path, out):
    original = out / "inventory-fresh.npz"
    draft = inv.p.c.u.filename(path, 83, True)
    methods = tuple(gates.METHODS)
    rows = inv.p.read(path, 83, direct=True, methods=methods, drafts=draft)
    raw = inv.cases(rows, True, methods)
    with np.load(original, allow_pickle=False) as f:
        summary = combined(raw, dict(f))
    hashes = {f.name: checksum(f) for f in (draft, inv.p.c.file(path, 83, True), original)}
    audit = inv.opening(raw)
    with (out / "gate-prices.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "gate-prices.json", dict(**summary, audit=audit, sha256=hashes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.path, args.out)
