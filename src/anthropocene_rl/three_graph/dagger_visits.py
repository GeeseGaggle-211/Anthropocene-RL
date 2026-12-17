"""Run and publish the matched native DAgger collection with exact parent checkpoints."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import dagger_collect as b
from . import dagger_fit as fit

c, d = b.c, b.d


def work(path, split, wave, sources):
    jobs = list(b.jobs(path, split))
    # Shard by source and root. All jobs start from immutable saves.
    return [(source, job) for source in sources for job in jobs]


def load_policy(path, source, wave):
    run = fit.generator(source, wave)
    if run is None:
        return None, None
    model, _, info = fit.restore(path, run)

    def predict(x, links):
        return b.score(model, x, links)[:, :, 0, 0]

    return predict, info["sha256"]


def balanced(key, source):
    return "-Towns-" in key and source == b.SCRIPTS


def shard(path, split, source, wave, key):
    if balanced(key, source):
        path = path / "balanced"
    return path / "shards" / split / f"{source}-{wave}" / (key + ".npz")


def identity(job, config):
    key, info, addr, _ = job
    initial = d.f.data.digest(addr) if addr else b.SIGN(info)
    schedule = "balanced-towns-v2" if balanced(key, config["source"]) else b.VERSION
    return b.SIGN([schedule, key, initial, config])


def write(file, info, rows):
    arrays = {}
    if rows:
        for k in rows[0]:
            if k != "edge":
                arrays[k] = np.asarray([q[k] for q in rows])
        arrays["edges"] = np.vstack([q["edge"] for q in rows])
        arrays["offset"] = np.cumsum([0] + [len(q["edge"]) for q in rows])
        d.decode(arrays, "", info["split"])
    d.save_array(file, **arrays)
    c.dump(file.with_suffix(".json.gz"), dict(**info, sha256=d.f.data.digest(file)))


def check(file, expected):
    info = c.read(file.with_suffix(".json.gz"))
    if info["config"] != expected or info["sha256"] != d.f.data.digest(file):
        raise ValueError("stale shard " + str(file))
    return info


def describe(source, wave, split, weights, build):
    b.validate(source, wave, split)
    if build != d.BUILD:
        raise ValueError("changed host")
    return dict(
        source=source, wave=wave, split=split, weights=weights, build=build, version=b.VERSION
    )


def run(client, root, path, split, wave, sources, part, parts, towns=False):
    policy = {}
    for source, job in work(root, split, wave, sources)[part::parts]:
        if towns and "-Towns-" not in job[0]:
            continue
        b.validate(source, wave, split)
        if source not in policy:
            policy[source] = load_policy(path, source, wave)
        predict, weight = policy[source]
        config = describe(source, wave, split, weight, client.build)
        key = job[0]
        file = shard(path, split, source, wave, key)
        signature = identity(job, config)
        if file.with_suffix(".json.gz").exists():
            check(file, signature)
            continue
        begin = time.monotonic()
        print("start", source, key, flush=True)
        info, rows = b.collect(client, job, wave, predict)
        write(file, dict(**info, **config, config=signature), rows)
        summary = [len(z["events"]) + int(z["error"] is not None) for z in info["log"]]
        print(
            "done",
            source,
            key,
            info["rows"],
            sum(summary),
            round(time.monotonic() - begin, 2),
            flush=True,
        )


def concatenate(blocks):
    others = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0] if k != "offset"}
    others["offset"] = np.cumsum(np.concatenate([[0]] + [np.diff(q["offset"]) for q in blocks]))
    return others


def publish(root, path, out, split, source, wave):
    b.validate(source, wave, split)
    weight = load_policy(path, source, wave)[1]
    entries = []
    blocks = []
    config = None
    for job in b.jobs(root, split):
        file = shard(path, split, source, wave, job[0])
        if config is None:
            config = describe(
                source, wave, split, weight, c.read(file.with_suffix(".json.gz"))["build"]
            )
        record = check(file, identity(job, config))
        if record["key"] != job[0] or any(record[k] != v for k, v in config.items()):
            raise ValueError("misfiled trace")
        entries.append(record)
        if record["rows"]:
            block = d.read_array(file)
            if len(block["key"]) != record["rows"] or not (block["key"] == job[0]).all():
                raise ValueError("mismatched row count")
            blocks.append(block)
    arrays = concatenate(blocks)
    panel = d.decode(arrays, "", split)
    file = out / "visits" / split / f"{source}-{wave}.npz"
    d.save_array(file, **arrays)
    c.dump(
        file.with_suffix(".json.gz"), dict(**config, sha256=d.f.data.digest(file), entries=entries)
    )
    print(source, wave, panel.rows, panel.town.sum(), panel.valid().sum(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("wave", type=int, choices=(0, *d.WAVES))
    parser.add_argument("--split", choices=d.SPLITS, default="fit")
    parser.add_argument("--source", nargs="+", choices=b.sources(max(d.WAVES)))
    parser.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--towns", action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if (
        not 0 <= args.part < args.parts
        or (not args.publish and not args.probe)
        or (args.publish and args.parts != 1)
    ):
        parser.error("invalid job")
    d.f.setup()
    d.f.data.calendar.check_code()
    sources = args.source or (b.sources(args.wave) if args.split == "fit" else [b.SCRIPTS])
    if args.publish:
        for source in sources:
            publish(args.root, args.path, args.out, args.split, source, args.wave)
    else:
        with c.w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as cli:
            run(
                cli,
                args.root,
                args.path,
                args.split,
                args.wave,
                sources,
                args.part,
                args.parts,
                args.towns,
            )


if __name__ == "__main__":
    main()
