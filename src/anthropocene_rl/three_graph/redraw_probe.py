"""Four draws per pooled proposer from the identical decision state."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from . import union_probe as u

p = u.p
COUNT = 4
SEEDS = p.d.TRAINING
KINDS = (*u.play.pc.SIMPLE, "previous", "equal", *(a + "_joint" for a in p.a.base.ARMS))
METHODS = tuple(f"{k}_{s}" for k in KINDS for s in SEEDS)
PANELS = {
    "diverse": ("graph_joint", "flat_joint", "combined_joint", "trees"),
    "simple": ("previous", "trees", "interaction", "nearest"),
}


def source(method):
    return method if method in u.FIXED else "pooled_" + method


def key(shape, t, owner, seed, draw):
    if not 0 <= draw < COUNT:
        raise ValueError("unknown sample")
    origin = p.a.key(shape, t, owner, seed)
    if not draw:
        return origin
    return hashlib.sha256(b"redraw1" + origin + bytes([draw])).digest()


def records(group, shape, models, spec):
    batch = p.d.compile_batch(
        [u.play.pc.observation(v["view"]) for v in group],
        p.d.Registry(spec["names"]),
        spec["columns"],
    )
    rows = [
        dict(
            t=x["t"],
            owner=x["owner"],
            view_hash=u.play.pc.signature(x["view"]),
            requests=[],
            traces={},
        )
        for x in group
    ]
    lookup = [{} for _ in rows]
    for method, model in models.items():
        seed = int(method[-2:])
        for j in range(COUNT):
            streams = [key(shape, x["t"], x["owner"], seed, j) for x in group]
            result = u.play.draw(batch, method, model, streams)
            for v, entry, seen, (body, trace) in zip(
                batch.graph.views, rows, lookup, result, strict=True
            ):
                p.ld.Catalog(v).program(body, Counter())
                ix = p.c.store(body, seen, entry["requests"])
                entry["traces"].setdefault(method, []).append(dict(index=ix, **trace))
    return rows


@torch.inference_mode()
def emit(path, shapes):
    common = path.parent / "common"
    fit, spec, _ = u.setup(common, "pooled")
    controls = u.play.pc.ProposalControls(fit, spec)
    del fit
    actors = u.load_models(common, "pooled", spec)
    actors.update(dict.fromkeys(u.BASE, controls))
    actors.update(dict.fromkeys(u.FIXED))
    if set(actors) != set(METHODS):
        raise ValueError("incomplete proposer set")
    for shape in shapes:
        data = u.public(common, shape)
        with gzip.open(path / f"drafts-{shape}.gz", "xt", compresslevel=2) as f:
            for i in range(0, len(data), 8):
                group = records(data[i : i + 8], shape, actors, spec)
                for row in group:
                    f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                print(shape, i + len(group), sum(len(x["requests"]) for x in group), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--shapes", choices=u.INSPECT, nargs="+", default=u.INSPECT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    emit(args.path, args.shapes)
