"""Shared action choice and two physical estimates under graded herd preservation charges."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import preview_probe as p
from . import preview_report as r
from . import relief_data as d

GOALS = tuple(f"retention/{k:g}" for k in d.CHARGES)


def values(y):
    return -y[:, 0:1] + y[:, 1:2] * y.new_tensor(d.CHARGES)


def extra(rows, variant):
    if variant not in p.MODES:
        raise ValueError("unknown treatment")
    for key in ("ledger", "cells", "preview", "hints"):
        x = rows[key]
        active = True
        if key == "preview":
            active = variant not in ("plain", "ledger")
        elif key == "hints":
            active = variant in ("preview", "choice", "linked", "muted")
        elif key == "cells":
            x = x[:, :-4]  # public food bands belong only to the outlook treatment
            active = variant != "plain"
        else:
            active = variant != "plain"
        yield x if active else np.zeros_like(x)


def encode(rows, actor, variant):
    sizes = torch.as_tensor(rows["sizes"])
    owner = torch.as_tensor(d.owner(rows))
    if "off" in rows:
        ref = torch.as_tensor(rows["off"])
        if (
            ref.shape != owner.shape
            or (ref < 0).any()
            or (ref >= len(owner)).any()
            or not torch.equal(owner[ref], owner)
            or not torch.equal(ref[ref], ref)
        ):
            raise ValueError("different opening or reference")
    else:
        ref = torch.as_tensor(d.lookup(rows)[:, d.REFERENCE])[owner]
    x = torch.tensor(rows[actor], dtype=torch.float32)
    a = torch.cat(
        [x[:, 64:], *(torch.tensor(z, dtype=torch.float32) for z in extra(rows, variant))], 1
    )
    if "continuation" in rows:
        reference = rows["continuation"]
        rec = torch.tensor(reference[actor], dtype=torch.float32)
        if len(rec) != len(sizes) or not torch.allclose(
            rec[owner, :64], x[:, :64], rtol=2e-4, atol=2e-5
        ):
            raise ValueError("continuation represents a different actor state")
        baseline = torch.cat(
            [
                rec[:, 64:],
                *(torch.tensor(z, dtype=torch.float32) for z in extra(reference, variant)),
            ],
            1,
        )[owner]
    else:
        baseline = a[ref]
    public = torch.cat([x[:, :64], a, a - baseline], 1)
    if not torch.isfinite(public).all():
        raise ValueError("nonfinite public features")
    return public, sizes, owner


def train(path, seed, fit, **opts):
    p.train(path, seed, fit, encode=encode, targets=values, fields=d.FIELDS, goals=GOALS, **opts)


def restore(path, name, source):
    return p.restore(path, name, source, fields=d.FIELDS, goals=GOALS, targets=values)


def controls(fit, held, spec, variant):
    def adapt(rows):
        # Use the same explicit columns including zeros on ablated paths.
        ledger, c, b, z = extra(rows, variant)
        return dict(rows, ledger=ledger, preview=np.column_stack([c, b, z]))

    result = r.controls(adapt(fit), adapt(held), spec, "preview", tuple(range(len(d.FIELDS))))
    return {k.removesuffix("_preview") + "_" + variant: v for k, v in result.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=p.SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(args.path, args.seed, d.load(args.path, False))
