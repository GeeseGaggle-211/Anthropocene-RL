"""Reconstruct the public, target-unset reference before training or scoring either comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import target_report as transfer

t = transfer.d
r = t.r
d = t.d
p = r.p
OUT = r.r.OUTPUT
KEYS = (*d.d.ACTORS, "ledger", "cells", "hints", "preview", "sizes", "off", "source")
MODES = ("whole", "conditional", "calculated", "residual")


def reference(data):
    """Partition the fit catalog by exact program with no herd target."""
    lookup = d.lookup(data)
    roles = len(d.c.ROLES)
    n = roles * len(d.c.TARGETS)
    groups = lookup[:, :n].reshape(-1, len(d.c.TARGETS))
    more = lookup[:, n:].reshape(-1, 2)
    off = np.full(len(data["truth"]), -1, dtype=int)
    for batch in (groups, more):
        for row in batch:
            if np.any((off[row] != -1) & (off[row] != row[0])):
                raise ValueError("ambiguous no-target alternative")
            off[row] = row[0]
    if (
        (off < 0).any()
        or not np.array_equal(off[off], off)
        or not np.array_equal(d.owner(data)[off], d.owner(data))
    ):
        raise ValueError("unmatched reference")
    return off


def public(raw):
    out = {k: raw[k] for k in KEYS}
    n = int(sum(out["sizes"]))
    off = out["off"]
    if (
        off.shape != (n,)
        or off.min() < 0
        or off.max() >= n
        or not np.array_equal(off[off], off)
        or not np.array_equal(d.owner(out)[off], d.owner(out))
        or np.any(out["hints"][off])
    ):
        raise ValueError("invalid public target reference")
    if out["cells"].shape != (n, 17) or np.any(out["cells"][off, 7]):
        raise ValueError("reference targeted")
    return out


def prior(raw):
    gain, loss = raw["hints"].T
    gap = raw["cells"][:, -2]
    result = np.column_stack([np.maximum(0, gap - gain), np.maximum(0, 1 + loss)])
    if not np.isfinite(result).all():
        raise ValueError("nonfinite rough forecast")
    return result


def fit(path):
    source = path.parent / "returns"
    a = d.load(source, False)
    if set(a["stream"]) != {73, 79} or len(a["truth"]) != 6912:
        raise ValueError("incorrect fitting inputs")
    for seed in (73, 79):
        estimates = d.project(a, d.fit_proxy(a, a["stream"] != seed))
        mask = a["stream"][d.owner(a)] == seed
        np.testing.assert_array_equal(a["hints"][mask], estimates[mask])
    x = public(dict(a, off=reference(a)))
    np.testing.assert_array_equal(r.score(prior(x)), r.rules(x)["rough"])
    return dict(**x, truth=a["truth"][:, :2], stream=a["stream"])


def extract(path, out):
    source = path.parent / "targets"
    a = r.r.arrays(out / "target-transfer.npz")
    transfer.validate(a)
    for i, digest in enumerate(a["inputs"]):
        if digest != t.checksum(t.c.file(source, i)):
            raise ValueError("different physical comparison")
    x, raw, _ = t.build(source)
    for k, values in raw.items():
        np.testing.assert_array_equal(values, a[k])
    training = d.load(path.parent / "returns", False)
    beta = d.fit_proxy(training, np.ones(len(training["stream"]), bool))
    np.testing.assert_array_equal(beta, training["weights"][-1])
    x = public(dict(x, hints=d.project(x, beta)))
    np.testing.assert_array_equal(x["source"], training["source"])
    flags = raw["taken"]
    active = raw["slots"][flags[raw["slots"][..., 0]]]
    idx = flags.cumsum() - 1
    if not flags[active].all() or not np.all(x["off"][idx[active]] == idx[active[:, 1, None]]):
        raise ValueError("target edit changed the other decisions")
    np.testing.assert_array_equal(r.score(prior(x)), r.rules(x)["rough"])
    with (path / "transfer.npz").open("xb") as f:
        np.savez_compressed(f, **x, digest=t.checksum(out / "target-transfer.npz"))
    print(len(x["sizes"]), len(x["off"]), len(np.unique(x["off"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    extract(args.path, args.out)
