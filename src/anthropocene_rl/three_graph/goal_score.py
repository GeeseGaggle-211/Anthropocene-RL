"""Freeze public forecasts separately from direct draws and native resolutions."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from . import goal_play as play
from . import landscape_report as lr
from . import redraw_report as redraw

model = play.model
d = play.d
p = d.p
mix = d.mix
SIMPLE = tuple(play.SIMPLE)
KINDS = (*SIMPLE, *(f"{k}_{h}" for k in play.FORECASTERS for h in ("level", "cost")))
RANKERS = tuple(SIMPLE) + tuple(f"{k}_{s}" for k in KINDS if k not in SIMPLE for s in play.STARTS)
SIDE = ("first_food", "people", "food", "slaughter", "innovation", "imports", "shortfall")
ROLES = ("Farmer", "Gatherer", "Fisher", "Herder", "Steward")
LABOR = ("managed", *ROLES, "prices", "work")
FIXED = {redraw.q.source(k): k for k in redraw.q.METHODS}
DIRECT = (*play.METHODS, *FIXED)
OUTPUT = lr.OUTPUT


def opening(shape, raw):
    return dict(
        panel=shape,
        regime=raw.get("panel", shape),
        time=raw["t"],
        owner=raw["owner"],
        population=raw["native"]["initial"],
        view=raw["view_hash"],
    )


def stack(metadata):
    return {k: np.array([m[k] for m in metadata]) for k in metadata[0]}


def fit_summary(samples):
    labels = [label for *_, group in samples for label in group]
    y = [label.y.numpy() for label in labels]
    choices = torch.stack([q.profiles for q in labels]).numpy()
    coverage = {}
    for j, key in enumerate(d.TASKS):
        coverage[key] = dict(
            positive=sum(int(v[:, j].max() > 0) for v in y),
            different=sum(int(np.ptp(v[:, j]) > 1e-7) for v in y),
            different_teacher=int((choices[:, j] != choices[:, 0]).sum()),
            profile=dict(Counter(d.c.PROFILES[i] for i in choices[:, j])),
        )
    return dict(openings=len(labels), programs=sum(map(len, y)), coverage=coverage)


def evaluation(path, mode):
    rows, meta, native, values, sources, choices = [], [], [], [], [], []
    for shape in mix.INSPECT:
        if mode == "menu":
            panel = d.menu(path, 83, shape)
        elif mode == "fresh":
            panel = d.original(path, 83, shape, "redraw", direct=True)
        else:
            raise ValueError("unknown inspection")
        for row, raw in panel:
            y, ledger = d.outcomes(row.view, raw)
            rows.append(row)
            meta.append(opening(shape, raw))
            native.append(y[0])
            values.append(y[1:])
            sources.append(ledger)
            if mode == "menu":
                choices.append(raw["index"])
            else:
                choices.append([[v["index"] for v in raw["traces"][k]] for k in redraw.q.METHODS])
        print(mode, shape, len(rows), flush=True)
    data = dict(
        **stack(meta),
        tasks=np.array(d.TASKS),
        parts=np.array(d.PARTS),
        counts=np.array([len(x) for x in values]),
        native=np.stack(native),
        truth=np.concatenate(values),
        ledger=np.concatenate(sources),
        indices=np.array(choices, dtype=np.int16).swapaxes(0, 1),
    )
    return rows, data


@torch.no_grad()
def score(path, mode, out):
    samples, spec, _ = d.setup(path, replay=False)
    meta = fit_summary(samples)
    meta["training"] = {}
    controls = lr.Controls([(b, y) for b, y, _, _ in samples], spec)
    del samples
    rows, raw = evaluation(path, mode)
    batches = [
        b for b, _ in p.ld.batches(rows, p.d.Registry(spec["names"]), spec["columns"], spec["acts"])
    ]
    del rows
    forecasts = controls.predict(batches)
    del controls
    offsets = [torch.cat([p.c.logits(v) for v in b.graph.views]) for b in batches]
    for arm in play.ARMS:
        for seed in play.STARTS:
            prior = model.controller(path, arm, seed)
            if not mix.matches(prior[1], spec):
                raise ValueError("different exposure to the training set")
            nets = {}
            for v in model.VARIANTS:
                k = f"{arm}_{v}_{seed}"
                _, _, nets[v], record = model.restore(path, k, prior)
                meta["training"][k] = dict(
                    history=record["history"],
                    source=record["source"],
                    trainable=sum(x.numel() for x in nets[v].parameters()),
                    frozen=sum(x.numel() for x in prior[0].parameters()),
                )
            parts = defaultdict(list)
            for b, offset in zip(batches, offsets, strict=True):
                x = model.frozen(prior[0], b, offset, plans=True)
                for v, net in nets.items():
                    a, z = net.predict(x, b)
                    parts[f"{arm}_{v}_level_{seed}"].append(a)
                    parts[f"{arm}_{v}_cost_{seed}"].append(z)
            forecasts.update({k: torch.cat(a) for k, a in parts.items()})
            print("scored", mode, arm, seed, flush=True)
    if set(forecasts) != set(RANKERS):
        raise ValueError("incomplete predictions")
    raw["forecasts"] = torch.stack([forecasts[k] for k in RANKERS]).numpy()
    raw["scorers"] = np.array(RANKERS)
    raw["training"] = np.array(json.dumps(meta, sort_keys=True, allow_nan=False))
    save(out, mode, raw)


def labor(request):
    n = Counter()
    pattern = []
    for plan in request["plans"]:
        intent = plan["Intent"]
        n["prices"] += len(intent["Labor"].get("TradeValues", []))
        n["work"] += len(plan["Work"])
        for assignment in intent["Assignments"]:
            role = assignment["Role"]
            qty = assignment["Population"]
            n["managed"] += qty
            n[role] += qty
            if qty > 0:
                pattern.append((plan["Camp"], role, qty))
    return tuple(sorted(pattern)), [n[k] for k in LABOR]


def rollout(name, shape, path):
    with gzip.open(path.parent / name / f"direct-83-{shape}.gz", "rt") as f:
        yield from map(json.loads, f)


def combine(view, raw, old, earlier):
    for item in (raw, old):
        if any(item[k] != earlier[k] for k in ("view_hash", "owner", "t", "native")):
            raise ValueError("different opening for matched public requests")
        if item["sources"][0] != earlier["sources"][0]:
            raise ValueError("different planner results")
    if set(raw["traces"]) != set(play.METHODS):
        raise ValueError("missing direct method")
    if {t["index"] for t in raw["traces"].values()} != set(range(len(raw["requests"]))):
        raise ValueError("extra direct plan")
    if set(old["traces"]) != set(mix.METHODS):
        raise ValueError("missing mixed controls")

    def resolved(row, j):
        return row["labels"][j], row["execution"][j], row["sources"][j + 1]

    for tag in SIMPLE:
        for s in play.STARTS:
            full = old["traces"][f"pooled_{tag}_{s}"]
            same = raw["traces"][f"{tag}_residents_{s}"]
            if (
                dict(full, index=same["index"]) != same
                or old["requests"][full["index"]] != raw["requests"][same["index"]]
                or resolved(old, full["index"]) != resolved(raw, same["index"])
            ):
                raise ValueError("resident profile does not reproduce the pooled control")

    index, seen, staff = {}, {}, {}
    programs, choices, traces, ledger = [], [], [], []
    for table, methods in ((raw, play.METHODS), (old, FIXED)):
        y, sources = d.outcomes(view, table)
        for key in methods:
            trace = table["traces"][key]
            j = trace["index"]
            body = table["requests"][j]
            digest = play.pc.signature(body)
            if digest not in index:
                index[digest] = len(index)
                seen[digest] = resolved(table, j)
                pattern, jobs = labor(body)
                field = dict(zip(p.ld.FIELDS, p.ld.target(table["labels"][j], view), strict=True))
                programs.append(
                    [
                        *y[j + 1],
                        *(field[k] for k in SIDE),
                        *jobs,
                        staff.setdefault(pattern, len(staff)),
                    ]
                )
                ledger.append(sources[j + 1])
            elif resolved(table, j) != seen[digest]:
                raise ValueError("changed execution of matching order")
            choices.append(index[digest])
            traces.append([trace["logp"], trace["draws"]])
    native = dict(zip(p.ld.FIELDS, p.ld.target(raw["native"], view), strict=True))
    return (programs, choices, traces, ledger, [*y[0], *(native[k] for k in SIDE)])


def deployment(path, out):
    records, meta = [], []
    for shape in mix.INSPECT:
        aligned = zip(
            d.menu(path, 83, shape),
            rollout(path.name, shape, path),
            rollout("common", shape, path),
            strict=True,
        )
        for (row, earlier), raw, old in aligned:
            records.append(combine(row.view, raw, old, earlier))
            meta.append(opening(shape, earlier))
        print("resolved", shape, len(meta), flush=True)
    programs, choices, traces, ledger, native = zip(*records, strict=True)
    save(
        out,
        "direct",
        dict(
            **stack(meta),
            methods=np.array(DIRECT),
            fields=np.array((*d.TASKS, *SIDE, *LABOR, "staff_id")),
            parts=np.array(d.PARTS),
            counts=np.array(list(map(len, programs))),
            indices=np.array(choices, dtype=np.int16).T,
            outputs=np.concatenate(programs),
            ledger=np.concatenate(ledger),
            native=np.array(native),
            traces=np.array(traces),
        ),
    )


def save(out, mode, raw):
    if not all(np.isfinite(a).all() for a in raw.values() if a.dtype.kind in "fiu"):
        raise ValueError("nonfinite settlement")
    with (out / f"priorities-{mode}.npz").open("xb") as f:
        np.savez_compressed(f, **raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("mode", choices=("menu", "fresh", "direct"))
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == "direct":
        deployment(args.path, args.out)
    else:
        score(args.path, args.mode, args.out)
