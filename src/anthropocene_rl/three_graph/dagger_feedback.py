"""Requery held-out learned histories. No labels from this module are eligible for fitting."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import dagger_audit as audit
from . import dagger_live as live

b, c, d, v, ins = live.b, live.c, live.d, live.v, live.ins
SPLIT = "inspection"
TAG = "closed-loop-v1"


def config(job, anchor, weights):
    return b.SIGN(
        [TAG, live.bind(job, dict(source=anchor.name, weights=weights, split=SPLIT), False)]
    )


def path_for(path, anchor, key):
    return path / "feedback" / anchor.name / (key + ".npz")


def agree(record, episode):
    if (record["initial"], record["key"]) != (episode["checkpoint"], episode["key"]) or episode[
        "fixed"
    ]:
        raise ValueError("different physical opening")
    n = 4 if "-Towns-" in episode["key"] else 5
    expected_steps = min(n, len(episode["log"]) + int(episode["error"] is not None))
    if (
        record["source"] != episode["name"]
        or record["weights"] != episode["weights"]
        or not record["log"]
        or len(record["log"]) != expected_steps
    ):
        raise ValueError("incomplete trajectory or different policy")
    for j, step in enumerate(record["log"]):
        if step["error"]:
            failure = episode["error"]
            if (
                not failure
                or failure["at"] != j + 1
                or step["error"] != failure["why"]
                or failure["picks"] != step["actors"]
            ):
                raise ValueError("different refusal")
            break
        if j >= len(episode["log"]):
            raise ValueError("failed to reproduce refusal")
        expected = episode["log"][j]
        if (
            step["joint"] != expected["firstOrder"]
            or step["actors"] != expected["picks"]
            or step["duration"] != expected["duration"]
            or step["checkpoint"] != expected["checkpoint"]
        ):
            raise ValueError("different joint or physical state after requery")


def run(client, root, path, part, parts):
    if client.build != d.BUILD:
        raise ValueError("different host")
    rms = d.scale(d.old("fit"))
    for anchor in live.anchors()[part::parts]:
        score, weights = live.learner(path, anchor, rms)
        for job in b.jobs(root, SPLIT):
            begin = time.monotonic()
            key = job[0]
            file = path_for(path, anchor, key)
            digest = config(job, anchor, weights)
            if not file.with_suffix(".json.gz").exists():
                info, rows = b.collect(client, job, 0, score, feedback=True)
                v.write(
                    file,
                    dict(**info, config=digest, split=SPLIT, source=anchor.name, weights=weights),
                    rows,
                )
            saved = v.check(file, digest)
            agree(saved, c.read(live.filename(path, anchor.name, key, False)))
            print(anchor.name, key, saved["rows"], round(time.monotonic() - begin, 2), flush=True)


def materialize(root, path, out, anchor, scale):
    score, weights = live.learner(path, anchor, scale)
    blocks, records = [], []
    for job in b.jobs(root, SPLIT):
        key = job[0]
        file = path_for(path, anchor, key)
        info = v.check(file, config(job, anchor, weights))
        agree(info, c.read(live.filename(path, anchor.name, key, False)))
        records.append(info)
        if info["rows"]:
            blocks.append(d.read_array(file))
    x = v.concatenate(blocks)
    q = d.decode(x, "", SPLIT)
    stats = audit.trajectory(q, records, SPLIT, anchor.name, 0, feedback=True)
    match = audit.verify(q, anchor.name, score)
    alias, conflicts = audit.aliases(q)
    support = {
        k: audit.coverage(q, mask, alias) for k, mask in (("maps", ~q.town), ("towns", q.town))
    }
    target = out / "feedback" / (anchor.name + ".npz")
    d.save_array(target, **x)
    c.dump(
        target.with_suffix(".json.gz"),
        dict(
            sha256=d.f.data.digest(target),
            source=anchor.name,
            entries=records,
            logs=stats,
            model=match,
            conflicts=conflicts,
            **support,
        ),
    )
    print(
        anchor.name, stats["completed"], stats["queries"], len(stats["errors"]), match, flush=True
    )


def panel(out, anchor, weights):
    path = out / "feedback" / (anchor.name + ".npz")
    meta = c.read(path.with_suffix(".json.gz"))
    if (
        meta["sha256"] != d.f.data.digest(path)
        or meta["source"] != anchor.name
        or any((q["weights"], q["source"]) != (weights, anchor.name) for q in meta["entries"])
    ):
        raise ValueError("changed feedback distribution")
    return d.decode(d.read_array(path), meta["sha256"], SPLIT)


def evaluate(path, out, retain, part, parts):
    scale = d.scale(d.old("fit"))
    for anchor in live.anchors()[part::parts]:
        q = panel(out, anchor, live.learner(path, anchor, scale)[1])
        stats = {}
        people = []
        for job in ins.tickets(retain):
            if job.kind in (*d.KINDS, ins.MEAN) and job.seed != anchor.seed:
                continue
            predict, weights = ins.frozen(path, job, scale)
            z = ins.g.predict(predict, q)
            people.append(z[:, :, 0, 0])
            stats[job.name] = dict(
                weights=weights, results=ins.m.summarize(q, scale, z, horizons=(1, 2))
            )
        directory = out / "feedback"
        d.save_array(
            directory / (anchor.name + "-choices.npz"), runs=list(stats), score=np.stack(people)
        )
        c.dump(
            directory / (anchor.name + "-scores.json.gz"),
            dict(
                source=q.origin,
                records=stats,
                sha256=d.f.data.digest(directory / (anchor.name + "-choices.npz")),
            ),
        )
        print(anchor.name, q.rows, len(stats), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--no-retain", action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.part < args.parts or sum([args.publish, args.evaluate, bool(args.probe)]) != 1:
        parser.error("specify one phase")
    d.f.setup()
    if args.publish:
        scales = d.scale(d.old("fit"))
        for ticket in live.anchors()[args.part :: args.parts]:
            materialize(args.root, args.path, args.out, ticket, scales)
    elif args.evaluate:
        evaluate(args.path, args.out, not args.no_retain, args.part, args.parts)
    else:
        with c.w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as host:
            run(host, args.root, args.path, args.part, args.parts)


if __name__ == "__main__":
    main()
