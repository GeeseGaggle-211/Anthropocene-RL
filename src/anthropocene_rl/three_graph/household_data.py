"""Reuse the original transforms, actors, targets, charges and estimators on fresh starts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import herd_prior_report as h
from . import household_collect as c

r = h.r.r
d = h.d
s = h.s
t = h.t
OUT = d.OUT
PRIMARY = "fresh-households.npz"
EXTRA = "fresh-corrections.npz"


def signatures(path):
    return dict(
        inputs=np.array([s.checksum(c.c.file(path, i)) for i in range(c.N)]),
        drafts=np.array([s.checksum(c.drafts(path, k)) for k in c.c.SOURCES]),
        queries=np.array([z["risk"]["view_hash"] for z in c.proposals(path)]),
    )


def archive(path, out):
    source = path.parent / "returns"
    models = json.loads((out / "relief.json").read_text())
    for key, digest in models["sha256"].items():
        if s.checksum(source / key) != digest:
            raise ValueError("changed original inputs")
    benchmark = json.loads((out / "herd-prior.json").read_text())
    if benchmark["fit"] != s.checksum(source / "fit.npz"):
        raise ValueError("changed treatment")
    x, a, spec = s.build(path, c.ROOTS, records=c.read(path))
    if len(x["sizes"]) != c.N:
        raise ValueError("short exposure")
    prior = d.d.load(source, False)
    if not np.array_equal(prior["source"], x["source"]):
        raise ValueError("encoder mismatch")
    beta = d.d.fit_proxy(prior, np.ones(len(prior["stream"]), bool))
    np.testing.assert_array_equal(beta, prior["weights"][-1])
    u = d.public(dict(x, hints=d.d.project(x, beta)))
    pre, history = s.forecast(path, x, spec)
    if history != models["history"] or pre["names"].tolist() != models["methods"]:
        raise ValueError("different original forecasters")
    scores, physical, trace = h.predict(path.parent / "herd-prior", u)
    if trace != benchmark["history"]:
        raise ValueError("different intervention fits")
    raw = s.pack(a, pre)
    raw.update(signatures(path))
    extra = h.compress(raw, u, scores, physical)
    h.combined(raw, extra, c.ROOTS)
    h.calibration(raw, extra)
    with (path / "orders.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    with (path / "choices.npz").open("xb") as f:
        np.savez_compressed(f, **extra)
    print("measured", len(a["sizes"]), sum(a["sizes"]), a["taken"].sum(), flush=True)


def arrays(path):
    a = r.arrays(path / "orders.npz")
    for k, z in signatures(path).items():
        np.testing.assert_array_equal(a[k], z)
    return a, r.arrays(path / "choices.npz")


def report(a, z):
    if len(set(a["queries"])) != c.N or len(a["inputs"]) != c.N:
        raise ValueError("missing fresh exposures")
    old = t.report(a, n=c.ROOTS)
    return dict(
        quantities=old["quantities"],
        openings=old["openings"],
        unique_work=len(np.unique(z["off"])),
        public=c.signature(a["queries"].tolist()),
        fixed={
            k: {n: v for n, v in g.items() if n != "selected"} for k, g in old["groups"].items()
        },
        original={k: g["selected"] for k, g in old["groups"].items() if k in ("low", "all")},
        **h.report(a, z, n=c.ROOTS),
    )


def publish(path, out):
    a, z = arrays(path)
    reference = {
        name: s.checksum(out / name)
        for name in ("relief.json", "herd-prior.json", "target-transfer.npz")
    }
    result = report(a, z)
    for name, x in ((PRIMARY, a), (EXTRA, z)):
        with (out / name).open("xb") as f:
            np.savez_compressed(f, **x)
    r.write(out / "fresh-households.json", dict(**result, reference=reference))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("stage", choices=("archive", "publish"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    (archive if args.stage == "archive" else publish)(args.path, args.out)
