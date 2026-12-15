"""Every offered canal route on the original four natural intervention decisions."""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from anthropocene_rl.decision_interface import Observation

from . import landscape_data as ld
from . import landscape_report as lr
from . import opportunity_data as d
from . import opportunity_report as r
from . import supply_probe as p
from .landscape_controls import Controls

CONDITIONS = ("occupied", "conflict", "noFlow", "wet", "fallow")
MAP = "Pangaea"
FOCUS = "CanalConstruction"


def menu(v, supply):
    camp = supply["camp"]
    home = f"settlement:{camp}"
    original = supply["requests"][supply["slots"]["cell7"]]
    sig = p.signature(original)
    offers = [c for c in v.candidates if c.subject == home and c.family == FOCUS]
    generated = []
    visible = []
    matches = []
    for i, c in enumerate(offers):
        q = copy.deepcopy(original)
        (plan,) = q["plans"]
        if plan["Camp"] != camp:
            raise ValueError("wrong target")
        (item,) = [x for x in plan["Work"] if x["Good"] == FOCUS]
        source, *hops = [int(k.split(":")[1]) for k in c.route]
        if not hops or f"tile:{hops[-1]}" != c.target:
            raise ValueError("invalid canal support")
        item.update(Source=source, Route=hops, Target=hops[-1])
        if p.signature(q) == sig:
            matches.append(i)
        a, b = [d.measures(v.entities[k]) for k in (c.route[0], c.target)]
        visible.append((float(b["cultivation"] > 0), -b["moisture"], a["water"], -len(hops)))
        generated.append(q)
    if len(set(map(p.signature, generated))) != len(offers) or len(matches) != 1:
        raise ValueError("incomplete route menu")
    return generated, visible, matches[0]


def cases(path):
    targets = {}
    for _, shape in ld.HELD:
        with gzip.open(path / f"supplies-83-{shape}.gz", "rt") as f:
            for row in map(json.loads, f):
                if row["focus"] == FOCUS:
                    if shape != MAP:
                        raise ValueError("new map with irrigation")
                    targets[row["t"], row["owner"]] = row
    refs = ld.read(path, 83, MAP)
    if not targets or len(targets) != sum(
        any(c["Family"] == FOCUS for c in r["view"]["Candidates"]) for r in refs
    ):
        raise ValueError("missing canal owner")
    ages = sorted({i for i, _ in targets})
    return ages, [r for r in refs if r["t"] in ages], targets


def collect(path, probe):
    ages, refs, targets = cases(path)
    start = time.monotonic()
    command = [
        "dotnet",
        str(probe),
        "--landscape-routes",
        "83",
        MAP,
        ",".join(map(str, ages)),
        "10",
    ]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            for row in refs:
                origin = json.loads(proc.stdout.readline())
                if any(origin[k] != row[k] for k in ("t", "owner", "view")):
                    raise ValueError("mismatched owner")
                key = row["t"], row["owner"]
                supply = targets.get(key)
                orders = []
                if supply:
                    v = Observation.decode(row["view"])
                    orders, _, original = menu(v, supply)
                    print(*key, len(orders), "orders", flush=True)
                print(json.dumps(orders, allow_nan=False), file=proc.stdin, flush=True)
                out = json.loads(proc.stdout.readline())
                if out["native"] != row["native"] or len(out["labels"]) != len(orders):
                    raise ValueError("changed native response")
                if supply:
                    for k in ("labels", "funding", "execution"):
                        if out[k][original] != supply[k][supply["slots"]["cell7"]]:
                            raise ValueError("changed initial comparison")
                    dest = path / f"routes-{key[0]}-{key[1]}.gz"
                    if dest.exists():
                        with gzip.open(dest, "rt") as f:
                            if json.load(f) != out:
                                raise ValueError("different route responses")
                    else:
                        with gzip.open(dest, "xt", compresslevel=2) as f:
                            json.dump(out, f, allow_nan=False, separators=(",", ":"))
                    print(*key, round(time.monotonic() - start, 1), flush=True)
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("native probe failed")
        finally:
            if proc.poll() is None:
                proc.terminate()


def evaluate(raw):
    sizes = raw["sizes"]
    n = len(raw["fill"])
    if (
        len(sizes) != len(raw["time"])
        or sizes.sum() != n
        or np.any(sizes <= 0)
        or list(raw["conditions"]) != list(CONDITIONS)
        or raw["limits"].shape != (n, len(CONDITIONS))
        or raw["scores"].shape != (len(raw["policies"]), n)
        or raw["ceiling"].shape != (n,)
        or raw["endpoints"].shape != (n, 2)
        or not all(np.isfinite(raw[k]).all() for k in ("scores", "ceiling", "fill"))
        or any(np.any((raw[k] < 0) | (raw[k] > 1)) for k in ("ceiling", "fill"))
    ):
        raise ValueError("incomplete census")
    blocked = raw["limits"].any(1)
    if np.any((raw["ceiling"] > 0) & blocked) or np.any(raw["fill"] > raw["ceiling"] + 1e-5):
        raise ValueError("recorded output exceeded physical admission")
    rules = raw["policies"].tolist()
    counts = raw["limits"].sum(0)
    groups = []
    metrics = []
    for i, start in enumerate(sizes.cumsum() - sizes):
        n = sizes[i]
        z = slice(start, start + n)
        y = raw["fill"][z]
        admitted = raw["ceiling"][z] > 0
        coordinates = np.unique(raw["endpoints"][z], axis=0)
        original = raw["original"][i]
        if not 0 <= original < n:
            raise ValueError("missing observed route")
        result = dict(
            time=int(raw["time"][i]),
            owner=int(raw["owner"][i]),
            routes=int(n),
            intake_target_pairs=len(coordinates),
            targets=len(np.unique(coordinates[:, 1])),
            admitted=int(admitted.sum()),
            positive=int((y > p.EPS).sum()),
            full=int((y >= 1 - p.EPS).sum()),
            original=r.summarize(y[original : original + 1]),
            maximum=r.summarize(np.asarray(y.max())),
            ceilings=r.summarize(raw["ceiling"][z]),
            uniform=r.summarize(y),
            reasons={k: int(v) for k, v in zip(CONDITIONS, raw["limits"][z].sum(0), strict=True)},
        )
        groups.append(result)
        guesses = []
        for values in raw["scores"][:, z]:
            winners = values == values.max()
            order = np.argsort(-values, kind="stable")
            guesses.append(
                [
                    y[winners].mean(),
                    admitted[winners].mean(),
                    winners.sum(),
                    y[order[:3]].max(),
                    y[order[0]],
                    np.unique(values).size,
                ]
            )
        metrics.append(guesses)
    scores = np.asarray(metrics)
    individual = dict(zip(rules, scores.transpose(1, 0, 2), strict=True))
    keys = ("fill", "admission", "ties", "top3", "first", "scores")

    def mean(arms):
        return {
            k: dict(zip(keys, np.round(v.mean(0), 7).tolist(), strict=True))
            for k, v in arms.items()
        }

    return dict(
        cases=groups,
        conditions=dict(zip(CONDITIONS, counts.tolist(), strict=True)),
        unblocked=int((~blocked).sum()),
        routes=int(sizes.sum()),
        admission=int((raw["ceiling"] > 0).sum()),
        positive=int((raw["fill"] > p.EPS).sum()),
        full=int((raw["fill"] >= 1 - p.EPS).sum()),
        mean=mean(r.pool_seeds(individual)),
        individual=mean(individual),
    )


def report(path, out):
    _, refs, targets = cases(path)
    trials = []
    visible = []
    physical = []
    coordinates = []
    ceiling = []
    original = []
    hashes = {}
    for row in refs:
        key = row["t"], row["owner"]
        if key not in targets:
            continue
        supply = targets[key]
        v = Observation.decode(row["view"])
        orders, values, choice = menu(v, supply)
        src = path / f"routes-{key[0]}-{key[1]}.gz"
        with gzip.open(src, "rt") as f:
            result = json.load(f)
        hashes[src.name] = lr.checksum(src)
        t = p.bind(row, dict(supply, **result, requests=orders, slots={}), MAP)
        trials.append(t)
        original.append(choice)
        ranks = {x: i for i, x in enumerate(sorted(set(values)))}
        visible.extend(ranks[x] for x in values)
        for action, events, flags in zip(orders, result["funding"], result["limits"], strict=True):
            (item,) = [x for x in action["plans"][0]["Work"] if x["Good"] == FOCUS]
            coordinates.append((item["Source"], item["Target"]))
            (a,) = [x for x in events if x["Good"] == FOCUS and x["Camp"] == supply["camp"]]
            ceiling.append(min(a["Ceiling"] / supply["quantity"], 1.0))
            physical.append([flags[k] for k in CONDITIONS])
    train = p.panel(path, ld.FIT)
    fit, spec, _ = p.setup(train)
    batch = [
        b
        for b, _ in ld.batches(
            [t.row for t in trials],
            d.Registry(spec["names"]),
            spec["columns"],
            spec["acts"],
            size=1,
        )
    ]
    models = Controls(fit, spec).predict(batch)
    other, _ = lr.neural(path, "supplies", p.VARIANTS, spec, batch)
    models.update(other)
    scores = dict(uniform=np.zeros(len(visible)), visible=np.array(visible))
    scores.update({key: tensor[:, 0].numpy() for key, tensor in models.items()})
    raw = dict(
        policies=np.array(list(scores)),
        scores=np.stack(list(scores.values())),
        time=np.array([t.row.t for t in trials]),
        owner=np.array([t.owner for t in trials]),
        sizes=np.array([len(t.row.y) for t in trials]),
        fill=torch.cat([t.row.y[:, 0] for t in trials]).numpy(),
        ceiling=np.array(ceiling),
        original=np.array(original),
        limits=np.array(physical, dtype=bool),
        endpoints=np.array(coordinates),
        conditions=np.array(CONDITIONS),
    )
    result = evaluate(raw)
    result["sha256"] = hashes
    with (out / "routes.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "routes.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.probe:
        collect(args.path, args.probe)
    else:
        report(args.path, args.out)
