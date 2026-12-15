"""Paired fresh action draws with the same keyed sampling stream as the pooled actors."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import torch

from . import crew_probe as q

mix = q.d.mix
p = q.p


def draw(b, actor, streams):
    offset = torch.cat([p.c.logits(v) for v in b.graph.views])
    obs = actor.observe(b)
    original = p.a.Actor.logits(actor, b, obs, offset)
    layout = q.d.locate(b.graph)
    scores = actor.shift_staff(original, layout, actor.effects(b, obs, layout))
    for i, (v, key) in enumerate(zip(b.graph.views, streams, strict=True)):
        body, logp, n = p.a.sample(v, b.graph, i, scores, key)
        # Audit a literal replay of the sampled request including the exact
        # active staffing draws. An unchanged workforce might be from rounding
        # a new draw or an explicit hold.
        replay = p.a.decode(v, b.graph, i, scores, key)
        if (
            not torch.isfinite(logp)
            or replay.plans != body["plans"]
            or replay.orders != body["orders"]
        ):
            raise ValueError("mismatched staffing draw")
        used = {x.slot for x in replay.draws}
        rows = [
            layout.action[j].item()
            for j, (who, home, k) in enumerate(layout.keys)
            if who == i and f"{home}/worker/{k}" in used
        ]
        shift = float((scores[rows, 1] - original[rows, 1]).abs().sum())
        yield body, dict(logp=float(logp), draws=n, workers=len(rows), shift=shift)


@torch.no_grad()
def emit(path, shapes):
    models = {}
    spec = None
    for tag in q.METHODS:
        model, record = q.load(path, tag)
        if spec is not None and not mix.matches(spec, record["spec"]):
            raise ValueError("different public data")
        spec = record["spec"]
        models[tag] = model
    source = path.parent / "common"
    for shape in shapes:
        rows = mix.public(source, shape)
        with gzip.open(path / f"drafts-{shape}.gz", "xt", compresslevel=2) as f:
            for i in range(0, len(rows), 8):
                group = rows[i : i + 8]
                b = p.d.compile_batch(
                    [mix.play.pc.observation(v["view"]) for v in group],
                    p.d.Registry(spec["names"]),
                    spec["columns"],
                )
                table = [
                    dict(
                        t=x["t"],
                        owner=x["owner"],
                        view_hash=mix.play.pc.signature(x["view"]),
                        requests=[],
                        traces={},
                    )
                    for x in group
                ]
                keys = [{} for _ in group]
                for name, actor in models.items():
                    _, _, seed = q.MODELS[q.MUTED.get(name, name)]
                    streams = [p.a.key(shape, v["t"], v["owner"], seed) for v in group]
                    result = draw(b, actor, streams)
                    for entry, lookup, v, (body, trace) in zip(
                        table, keys, b.graph.views, result, strict=True
                    ):
                        p.ld.Catalog(v).program(body, Counter())
                        index = p.c.store(body, lookup, entry["requests"])
                        entry["traces"][name] = dict(index=index, **trace)
                for item in table:
                    if set(item["traces"]) != set(q.METHODS):
                        raise ValueError("missing actor")
                    f.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
        print("generated", shape, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--shapes", nargs="+", choices=mix.INSPECT, default=mix.INSPECT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    emit(args.path, args.shapes)
