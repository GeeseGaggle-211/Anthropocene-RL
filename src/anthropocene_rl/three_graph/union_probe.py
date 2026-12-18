"""A single direct policy across population, production and trade environments."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from . import anchored_play as play
from . import anchored_probe as p
from . import union_collect as u
from .landscape_report import matches

CURRICULA = ("maps", "towns", "balanced", "pooled")
LEARNED = tuple(k for k, (_, variant, _) in p.MODELS.items() if variant == "joint")
FIXED = tuple(k for k, (name, _) in p.SIMPLE.items() if name not in play.pc.SIMPLE)
BASE = tuple(k for k in p.SIMPLE if k not in FIXED)
INSPECT = (u.TOWN, *p.ld.SHAPES)
METHODS = (*FIXED, *(f"{course}_{tag}" for course in CURRICULA for tag in (*BASE, *LEARNED)))


def folder(path, course):
    return path.parent / "anchor" if course == "maps" else path / course


def half(samples, seed, shape):
    # A fixed subsample of half the learners' public decisions in each
    # map/age. The choice never consults outcomes or teacher quality.
    buckets = defaultdict(list)
    for i, (_, raw) in enumerate(samples):
        group = 0 if shape == u.TOWN else raw["t"]
        random = p.c.stream(seed, shape, raw["t"], raw["owner"], "balanced")
        buckets[group].append((random, i))
    select = set()
    for group in buckets.values():
        if len(group) % 2:
            raise ValueError("unbalanced public sample")
        select.update(i for _, i in sorted(group)[: len(group) // 2])
    return [row for i, row in enumerate(samples) if i in select]


def fitting(path, course):
    if course not in CURRICULA:
        raise ValueError("unknown source")
    if course != "towns":
        for seed, shape in p.ld.FIT:
            samples = list(p.panel(folder(path, "maps"), seed, shape))
            if course == "balanced":
                samples = half(samples, seed, shape)
            yield seed, shape, samples
    if course != "maps":
        for seed in p.d.TRAINING:
            samples = list(u.towns(path, seed))
            if course == "balanced":
                samples = half(samples, seed, u.TOWN)
            yield seed, u.TOWN, samples


def setup(path, course):
    if course == "maps":
        return p.setup(folder(path, course))
    rows, labels = [], {}
    for seed, shape, samples in fitting(path, course):
        for row, raw in samples:
            rows.append(row)
            # Use exactly the same logical village key as the exploration draw.
            request = dict(raw, owner=0) if shape == u.TOWN else raw
            labels[id(row.view)] = p.teacher(row.view, seed, shape, request)
        print(course, seed, shape, len(samples), flush=True)
    if len(rows) != (640 if course == "pooled" else 320):
        raise ValueError("different curriculum budget")
    return p.batches_for(rows, labels)


def panel(path, shape, direct=False):
    if shape == u.TOWN:
        return u.towns(path, 83, direct=direct)
    return p.panel(path if direct else folder(path, "maps"), 83, shape, direct=direct)


def public(path, shape):
    if shape == u.TOWN:
        with gzip.open(u.filename(path, 83), "rt") as f:
            return [{k: x[k] for k in ("t", "owner", "view")} for x in map(json.loads, f)]
    return play.pc.read_public(path.parent / "live", shape)


def load_models(path, course, spec):
    models = {}
    for tag in LEARNED:
        actor, record = p.restore(folder(path, course), tag)
        if not matches(record["spec"], spec):
            raise ValueError("different training vocabulary or scaling")
        models[tag] = actor
    return models


def publish(group, table, shape, course, spec, models):
    examples = [play.pc.observation(q["view"]) for q in group]
    b = p.d.compile_batch(examples, p.d.Registry(spec["names"]), spec["columns"])
    for tag, network in models.items():
        keys = [p.a.key(shape, v["t"], v["owner"], int(tag[-2:])) for v in group]
        method = tag if tag in FIXED else course + "_" + tag
        for row, item, view in zip(
            table, play.draw(b, tag, network, keys), b.graph.views, strict=True
        ):
            body, trace = item
            p.ld.Catalog(view).program(body, Counter())
            i = p.c.store(body, row["lookup"], row["requests"])
            if method in row["traces"]:
                raise ValueError("duplicate actor")
            row["traces"][method] = dict(index=i, **trace)


@torch.no_grad()
def generate(path, shapes):
    return generate_for(path, {s: public(path, s) for s in shapes}, path)


@torch.no_grad()
def generate_for(path, views, destination):
    # A given method uses only its fitted spec. Do not create a test-world
    # vocabulary or include the labels when scoring the fresh requests.
    # Build the estimators first. Keep at most eight complete menus
    # live alongside them, including for the large cross-curriculum run.
    fitted = {}
    for course in CURRICULA:
        train, spec, _ = setup(path, course)
        baseline = play.pc.ProposalControls(train, spec)
        del train
        models = load_models(path, course, spec)
        models.update(dict.fromkeys(BASE, baseline))
        if course == "maps":
            models.update(dict.fromkeys(FIXED))
        fitted[course] = (spec, models)
    for shape, group in views.items():
        with gzip.open(destination / f"drafts-{shape}.gz", "xt", compresslevel=2) as f:
            for i in range(0, len(group), 8):
                batch = group[i : i + 8]
                pending = [
                    dict(
                        t=v["t"],
                        owner=v["owner"],
                        view_hash=play.pc.signature(v["view"]),
                        lookup={},
                        requests=[],
                        traces={},
                    )
                    for v in batch
                ]
                for course, (spec, models) in fitted.items():
                    publish(batch, pending, shape, course, spec, models)
                for v in pending:
                    del v["lookup"]
                    if set(v["traces"]) != set(METHODS):
                        raise ValueError("missing mixed policy")
                    f.write(json.dumps(v, separators=(",", ":"), allow_nan=False) + "\n")
        print("drafted", shape, len(group), flush=True)


@torch.no_grad()
def paired_actors(path, shapes, methods, load, sampler=None):
    models = {}
    spec = None
    for tag in methods:
        model, record = load(path, tag)
        if spec is not None and not matches(spec, record["spec"]):
            raise ValueError("different public data")
        spec = record["spec"]
        models[tag] = model
    source = path.parent / "common"
    for shape in shapes:
        rows = public(source, shape)
        with gzip.open(path / f"drafts-{shape}.gz", "xt", compresslevel=2) as f:
            for i in range(0, len(rows), 8):
                group = rows[i : i + 8]
                b = p.d.compile_batch(
                    [play.pc.observation(v["view"]) for v in group],
                    p.d.Registry(spec["names"]),
                    spec["columns"],
                )
                table = [
                    dict(
                        t=x["t"],
                        owner=x["owner"],
                        view_hash=play.pc.signature(x["view"]),
                        requests=[],
                        traces={},
                    )
                    for x in group
                ]
                keys = [{} for _ in group]
                for name, actor in models.items():
                    arm, _, seed = methods[name]
                    streams = [p.a.key(shape, v["t"], v["owner"], seed) for v in group]
                    result = (
                        sampler(b, actor, streams)
                        if sampler is not None
                        else play.draw(b, f"{arm}_joint_{seed}", actor, streams)
                    )
                    for entry, lookup, v, (body, trace) in zip(
                        table, keys, b.graph.views, result, strict=True
                    ):
                        p.ld.Catalog(v).program(body, Counter())
                        index = p.c.store(body, lookup, entry["requests"])
                        entry["traces"][name] = dict(index=index, **trace)
                for item in table:
                    if set(item["traces"]) != set(methods):
                        raise ValueError("missing actor")
                    f.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
        print("generated", shape, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("stage", choices=("fit", "draft"))
    parser.add_argument("--seed", type=int, choices=p.d.TRAINING)
    parser.add_argument("--courses", nargs="+", choices=CURRICULA[1:], default=CURRICULA[1:])
    parser.add_argument("--shapes", nargs="+", choices=INSPECT, default=INSPECT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == "fit" and args.seed:
        for course in args.courses:
            loc = folder(args.path, course)
            loc.mkdir(exist_ok=True)
            p.fit(loc, args.seed, setup(args.path, course), variants=("joint",))
    elif args.stage == "draft":
        generate(args.path, args.shapes)
    else:
        parser.error("fit requires a seed")
