"""One frozen direct decision per owner on held maps and repeated joint deployments."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import torch

from . import anchored_collect as c
from . import anchored_probe as p
from . import proposal_collect as pc
from . import wego_probe as w

NAMES = {"direct-" + k[:-3] + "-" + k[-2:]: k for k in p.METHODS}


def draw(b, tag, network, keys):
    if tag in p.SIMPLE:
        method, _ = p.SIMPLE[tag]
        if method in pc.SIMPLE:
            prediction = network.predict(torch.cat([b.state, b.common], 1))[method]
            for i, v in enumerate(b.graph.views):
                index = int(prediction[i])
                g = c.lc.pack([v], c.lc.Registry.fit([v]))
                z = c.logits(v, profile=index)
                sample = c.lc.decode(v, g, 0, z, keys[i])
                yield (
                    c.lc.body(v, sample, index),
                    dict(profile=index, logp=float(sample.log_prob), draws=len(sample.draws)),
                )
            return
        anchored = method == "previous"
    else:
        anchored = p.MODELS[tag][1] != "neutral"
    offset = torch.cat([c.logits(v, anchored=anchored) for v in b.graph.views])
    scores = offset if tag in p.SIMPLE else network.logits(b, network.observe(b), offset)
    for i, v in enumerate(b.graph.views):
        body, logp, count = p.a.sample(v, b.graph, i, scores, keys[i])
        if not torch.isfinite(logp):
            raise ValueError("invalid conditional probability")
        yield body, dict(logp=float(logp.detach()), draws=count)


class Frozen:
    def __init__(self, path, methods, intervention=None):
        if intervention is not None:
            raise ValueError("no modifications to sampled orders")
        path = path.parent / "anchor"
        tags = [NAMES[n] for n in methods]
        self.models = {}
        self.spec = None
        simple = [k for k in tags if k in p.SIMPLE and p.SIMPLE[k][0] in pc.SIMPLE]
        if simple:
            batch, self.spec, _ = p.setup(path)
            control = pc.ProposalControls(batch, self.spec)
            del batch
            self.models.update(dict.fromkeys(simple, control))
        for name in tags:
            if name in p.SIMPLE:
                self.models.setdefault(name, None)
                continue
            model, saved = p.restore(path, name)
            if self.spec is None:
                self.spec = saved["spec"]
            elif not w.matches(self.spec, saved["spec"]):
                raise ValueError("different public strategy")
            self.models[name] = model
        if self.spec is None:
            # Only fixed distributions. Use a registry fitted on this input,
            # since neither the graph nor the feature vectors will be read.
            self.registry = None
        else:
            self.registry = p.d.Registry(self.spec["names"])

    def batch(self, views):
        rows = [w.example(v, [], self.spec) for v in views]
        if self.registry is None:
            return p.d.compile_batch(rows, p.d.Registry.fit(views), ())
        return p.d.compile_batch(rows, self.registry, self.spec["columns"])

    @torch.no_grad()
    def decide(self, name, views, shape, t):
        tag = NAMES[name]
        seed = int(tag[-2:])
        requests, trace = {}, {}
        owners = list(views)
        for i in range(0, len(views), 8):
            group = owners[i : i + 8]
            b = self.batch([views[j] for j in group])
            keys = [p.a.key(shape, t, j, seed) for j in group]
            for j, (body, record) in zip(group, draw(b, tag, self.models[tag], keys), strict=True):
                p.ld.Catalog(views[j]).program(body, Counter())
                requests[j] = body
                trace[j] = record
        return requests, trace


@torch.no_grad()
def emit(path, shapes):
    policy = Frozen(path.parent / "live", NAMES)
    for shape in shapes:
        views = pc.read_public(path.parent / "live", shape)
        with gzip.open(path / f"drafts-{shape}.gz", "xt", compresslevel=2) as f:
            for start in range(0, len(views), 8):
                group = views[start : start + 8]
                obs = [c.Observation.decode(r["view"]) for r in group]
                b = policy.batch(obs)
                sets = [
                    dict(
                        t=q["t"],
                        owner=q["owner"],
                        view_hash=pc.signature(q["view"]),
                        traces={},
                        requests=[],
                    )
                    for q in group
                ]
                lookup = [{} for _ in group]
                for tag in p.METHODS:
                    keys = [p.a.key(shape, v["t"], v["owner"], int(tag[-2:])) for v in group]
                    result = draw(b, tag, policy.models[tag], keys)
                    for j, (item, trace) in enumerate(result):
                        p.ld.Catalog(obs[j]).program(item, Counter())
                        pos = c.store(item, lookup[j], sets[j]["requests"])
                        sets[j]["traces"][tag] = dict(index=pos, **trace)
                for row in sets:
                    if len(row["traces"]) != len(p.METHODS):
                        raise ValueError("incomplete draws")
                    f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        print("proposals", shape, len(views), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--shapes", nargs="+", choices=p.ld.SHAPES, default=p.ld.SHAPES)
    parser.add_argument("--stage", choices=("simple", "models", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.probe is None:
        emit(args.path, args.shapes)
    else:
        selected = dict(simple=p.SIMPLE, models=p.MODELS, all=p.METHODS)[args.stage]
        w.run(
            args.path,
            args.probe,
            args.shapes,
            w.AGES,
            [k for k in NAMES if NAMES[k] in selected],
            w.STEPS,
            "anchor",
            factory=Frozen,
        )
