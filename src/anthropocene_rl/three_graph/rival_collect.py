"""Hold every other submitted WEGO program fixed while changing a single owner."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import Checkpoint, DecisionClient, Observation
from anthropocene_rl.decision_interface import EntityKind as K

from . import proposal_collect as pc
from . import wego_probe as w


def focus(views, shape, age):
    def ranking(i):
        v = views[i]
        count = sum(
            e.kind == K.CONTACT or (e.kind == K.SETTLEMENT and e.provenance == "visible")
            for e in v.entities.values()
        )
        tie = hashlib.sha256(f"rivals/{shape}/{age}/{i}".encode()).hexdigest()
        return count, tie

    eligible = [i for i, v in views.items() if any(c.family == "Economy" for c in v.candidates)]
    if len(eligible) < 2:
        raise ValueError("need two economic owners")
    choices = sorted(eligible, key=ranking)
    return [(i, ranking(i)[0]) for i in (choices[0], choices[-1])]


def file(path, shape, age, role):
    return path / f"{shape}-{age}-{role}.gz"


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def compare_origins(path, probe):
    # Independent cross-generation check. Do not pass a client, a
    # fingerprint or any critic field to the proposing policies.
    ids = {}
    with DecisionClient(["dotnet", str(probe)], privileged=True) as c:
        for shape in w.ld.SHAPES:
            for root, checkpoint in w.roots(path.parent / "wego", shape):
                q = c.load(Checkpoint(c.build, checkpoint, ()))
                ids[root["sha"]] = c.critic(q)["WorldFingerprint"]
    dest = path / "fingerprints.json"
    if dest.exists():
        if ids != json.loads(dest.read_text()):
            raise ValueError("decision roots changed")
    else:
        with dest.open("x") as f:
            json.dump(ids, f)


def snapshot(path, shape, age):
    source = read(file(path, shape, age, "visible"))
    if source["shape"] != shape or source["t"] != age:
        raise ValueError("different map")
    origin = next(x for x, _ in w.roots(path.parent / "wego", shape) if x["t"] == age)
    ids = json.loads((path / "fingerprints.json").read_text())
    if ids[origin["sha"]] != source["fingerprint"]:
        raise ValueError("different WEGO origin")
    source["sha"] = origin["sha"]
    return source


def propose(policy, source):
    shape, age = source["shape"], source["t"]
    views = {int(i): Observation.decode(raw) for i, raw in source["views"].items()}
    if list(views) != sorted(views):
        raise ValueError("owner order does not match host")
    joint = {key: policy.decide(key, views, shape, age)[0] for key in w.METHODS if key != "native"}
    cases = []
    for i, degree in focus(views, shape, age):
        menu = w.lc.proposals(views[i], 83, age, i)
        original = len(menu)
        lookup = {pc.signature(q): j for j, q in enumerate(menu)}
        chosen = {}
        for key, panel in joint.items():
            q = panel[i]
            sha = pc.signature(q)
            if sha not in lookup:
                if key not in w.DIRECT:
                    raise ValueError("unrecognized template")
                lookup[sha] = len(menu)
                menu.append(q)
            chosen[key] = lookup[sha]
        cases.append(dict(owner=i, degree=degree, menu=menu, original=original, chosen=chosen))
    return dict(sha=source["sha"], fingerprint=source["fingerprint"], cases=cases, joint=joint)


def prepare(path, shapes, ages):
    policy = w.Frozen(path.parent / "live", w.METHODS)
    for shape in shapes:
        for age in ages:
            source = snapshot(path, shape, age)
            drafts = propose(policy, source)
            result = file(path, shape, age, "drafts")
            if result.exists():
                if pc.signature(drafts) != pc.signature(read(result)):
                    raise ValueError("deployment draft drift")
            else:
                with gzip.open(result, "xt", compresslevel=2) as f:
                    json.dump(drafts, f, allow_nan=False, separators=(",", ":"))
            print(
                shape,
                age,
                [(q["owner"], q["degree"], len(q["menu"])) for q in drafts["cases"]],
                flush=True,
            )


def verify(path, shape, age, drafts, case, rival, result, *, required=True):
    base = path.parent / "wego" / "runs" / f"{shape}-{age}-{rival}.json"
    if not required and not base.exists():
        return
    row = json.loads(base.read_text())
    if row["origin"]["sha"] != drafts["sha"] or not row["log"]:
        raise ValueError("unmatched initial WEGO deployment")
    if rival == "native":
        same = result["native"]
    else:
        if row["log"][0]["requests"] != pc.signature(drafts["joint"][rival]):
            raise ValueError("changed opening orders")
        same = result["alternatives"][case["chosen"][rival]]
    first = row["intervals"][0]
    if any(first[k] != v for k, v in same["first"].items() if k != "localTrades"):
        raise ValueError(f"changed outcome on {shape} {age} {rival}")


def settle(path, probe, shape, age):
    drafts = read(file(path, shape, age, "drafts"))
    filename = file(path, shape, age, "outcomes")
    start = time.monotonic()
    existing = []
    # Keep independent completed cells on disk to allow recovery without
    # conditioning on any economic outcome.
    folder = path / f"{shape}-{age}-cells"
    folder.mkdir(exist_ok=True)
    with subprocess.Popen(
        ["dotnet", str(probe), "--rivals", shape, str(age), "settle"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            for case in drafts["cases"]:
                owner = case["owner"]
                for name in w.METHODS:
                    cell = folder / f"{owner}-{name}.gz"
                    rivals = None
                    if name != "native":
                        rivals = {i: p for i, p in drafts["joint"][name].items() if int(i) != owner}
                    q = dict(
                        owner=owner,
                        menu=case["menu"],
                        fingerprint=drafts["fingerprint"],
                        rivals=rivals,
                    )
                    key = pc.signature(q)
                    if cell.exists():
                        record = read(cell)
                        if record["key"] != key:
                            raise ValueError("cannot resume with changed interventions")
                    else:
                        print(json.dumps(q, allow_nan=False), file=proc.stdin, flush=True)
                        result = proc.stdout.readline()
                        if not result:
                            raise RuntimeError(f"no outcomes for {owner} {name}")
                        record = dict(owner=owner, key=key, rival=name, **json.loads(result))
                        if len(record["alternatives"]) != len(q["menu"]):
                            raise ValueError("missing response")
                        with gzip.open(cell, "xt") as f:
                            json.dump(record, f, allow_nan=False, separators=(",", ":"))
                    verify(path, shape, age, drafts, case, name, record, required=False)
                    existing.append(record)
                    print(
                        shape,
                        age,
                        owner,
                        name,
                        len(q["menu"]),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("native resolver failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    if filename.exists():
        if existing != read(filename):
            raise ValueError("changed response table")
    else:
        with gzip.open(filename, "xt") as f:
            json.dump(existing, f, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "settle"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--ages", type=int, nargs="+", choices=w.AGES, default=w.AGES)
    parser.add_argument("--shapes", nargs="+", choices=w.ld.SHAPES, default=w.ld.SHAPES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == "prepare":
        if args.probe is None:
            parser.error("preparation requires the WEGO root executable")
        compare_origins(args.path, args.probe)
        prepare(args.path, args.shapes, args.ages)
    else:
        if args.probe is None:
            parser.error("settlement requires a native executable")
        for shape in args.shapes:
            for age in args.ages:
                settle(args.path, args.probe, shape, age)
