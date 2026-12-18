"""Reconstruct opening decisions independently from archived plans and frozen public scores."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import forecast_play as f
from . import wego_report as wr

w, d, p = f.w, f.d, f.p
TREATMENTS = (f.FOLDER, f.ANCHORED)
KEY = "forecast-openings"


@torch.no_grad()
def evaluate(policy, examples, slots):
    """Evaluate all policies before any owner submits an order."""
    raw = d.public(examples, policy.actors, policy.spec)
    raw["slots"] = np.asarray(slots)
    values = policy.simple.predict([f.r.covariates(raw, "preview")])
    controls = {k: z[:, 0].numpy() for k, z in values.items()}
    controls["uniform"] = np.zeros(len(raw["x"]))
    answers = []
    for name in f.POLICIES:
        if name in controls:
            answers.append(controls[name])
            continue
        rule, arm, variant, seed = f.NEURAL[name]
        tag = f"{arm}_{variant}_{seed}"
        x, *_ = p.representations(raw, p.key(arm, seed), variant)
        _, margins, logits = policy.adapters[tag].predict(x)
        answers.append(
            (margins[:, d.FIELDS.index("first_people")] if rule == "cost" else logits[:, 0]).numpy()
        )
    table = np.stack(answers, 1).astype(np.float32)
    if not np.isfinite(table).all():
        raise ValueError("nonfinite replay scores")
    return table


def prepare(view, shape, t, player, source, query):
    orders, slots, n = f.menu(view, shape, t, player, anchored=source == f.ANCHORED)
    forecasts, count = f.estimates(orders, query)
    if tuple(slots) != d.SLOTS:
        raise ValueError("changed edit vocabulary")
    return dict(
        owner=player,
        orders=orders,
        staff=d.q.c.staff(view),
        slots=list(slots.values()),
        forecasts=forecasts,
        original=n,
        queries=count,
    )


def collect(path, probe):
    model = f.Frozen(path.parent / "live", f.POLICIES)
    table, scores = [], []
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for shape in w.ld.SHAPES:
            for origin, save in w.roots(path, shape):
                t = origin["t"]
                root = client.load(w.Checkpoint(client.build, save, ()))
                views = {i: client.observe(root, i) for i in root.players}
                for source in TREATMENTS:
                    cells = []
                    for i in root.players:

                        def query(plan, i=i, root=root):
                            return client.project(root, i, plan)

                        cells.append(prepare(views[i], shape, t, i, source, query))
                    if client.save(root).native != save or any(
                        client.observe(root, i) != v for i, v in views.items()
                    ):
                        raise ValueError("projection changed world or observation")
                    for k in range(0, len(cells), p.BATCH):
                        batch = cells[k : k + p.BATCH]
                        examples = [(views[q["owner"]], q["orders"], q["forecasts"]) for q in batch]
                        scores.append(evaluate(model, examples, [q["slots"] for q in batch]))
                    table.append(
                        dict(origin=origin, build=client.build, source=source, cells=cells)
                    )
                    print(
                        shape, t, source, len(cells), sum(c["queries"] for c in cells), flush=True
                    )
    return table, np.concatenate(scores)


def cell_check(row):
    orders, estimates = row["orders"], row["forecasts"]
    n = len(orders)
    if not (
        0 < row["original"] <= min(len(w.lc.PROFILES), n)
        and n <= f.LIMIT
        and len(row["slots"]) == len(d.SLOTS)
        and set(range(row["original"], n)) <= set(row["slots"]) <= set(range(n))
        and len({w.pc.signature(q) for q in orders}) == n
    ):
        raise ValueError("incorrect initial options")
    unique = {}
    for q, readings in zip(orders, estimates, strict=True):
        for plan, result in zip(q["plans"], readings, strict=True):
            k = w.pc.signature(plan)
            if unique.setdefault(k, result) != result:
                raise ValueError("different public result on repeated plan")
    if row["queries"] != len(unique):
        raise ValueError("unbound estimate")
    # The absolute scale is irrelevant for checking whether two bands differ.
    d.estimates(orders, estimates, SimpleNamespace(units=1.0))
    return n


def indices(root):
    return (root["origin"]["shape"], root["origin"]["t"]), root["source"]


def validate(table, scores, origins=wr.ORIGINS):
    expected = [(origin, source) for origin in origins for source in TREATMENTS]
    if [indices(root) for root in table] != expected:
        raise ValueError("missing or repeated opening")
    count = 0
    for one, other in zip(table[::2], table[1::2], strict=True):
        if one["origin"] != other["origin"] or one["build"] != other["build"]:
            raise ValueError("different opening")
        for a, b in zip(one["cells"], other["cells"], strict=True):
            count += cell_check(a) + cell_check(b)
            if a["owner"] != b["owner"] or a["staff"] != b["staff"]:
                raise ValueError("different owner or crew")
            for i, j in zip(a["slots"], b["slots"], strict=True):
                if any(a[k][i] != b[k][j] for k in ("orders", "forecasts")):
                    raise ValueError("proposal prior changed a common edit")
    if scores.shape != (count, len(f.POLICIES)) or not np.isfinite(scores).all():
        raise ValueError("missing opening scores")


def emit(table, scores, *, methods=f.POLICIES):
    """Replay the keyed choices without a model, world or fitting data."""
    if scores.ndim != 2 or scores.shape[1] != len(methods) or len(set(methods)) != len(methods):
        raise ValueError("unmatched opening controllers")
    cursor = 0
    for root in table:
        (shape, t), source = indices(root)
        submitted = {name: {} for name in methods}
        meta = {name: {} for name in methods}
        for cell in root["cells"]:
            i = cell["owner"]
            orders = cell["orders"]
            slot = dict(zip(d.SLOTS, cell["slots"], strict=True))
            last = cursor + len(orders)
            keys = [w.pc.signature(k) for k in orders]
            for j, name in enumerate(methods):
                sampled = name == "uniform" or name.startswith("sample_")
                selected = f.select(scores[cursor:last, j], keys, shape, t, i, sampled)
                index = selected["index"]
                submitted[name][i] = orders[index]
                entry = dict(
                    **selected,
                    source=next((k for k, v in slot.items() if v == index), "template"),
                    reference=slot[d.q.REFERENCE],
                    original=cell["original"],
                    queries=cell["queries"],
                )
                if source == f.ANCHORED:
                    entry["profile"] = source
                meta[name][str(i)] = entry
            cursor = last
        for name in methods:
            yield ((shape, t), source, name), (w.pc.signature(submitted[name]), meta[name])
    if cursor != len(scores):
        raise ValueError("extra opening scores")


def check(row, source, expected):
    start = row["log"][0] if row["log"] else row["failure"]
    requests, meta = expected
    if start.get("requests") != requests or start.get("metadata") != meta:
        raise ValueError(f"first decision differs for {row['name']} on {source}")


def save(table, scores, out):
    validate(table, scores)
    with (
        (out / (KEY + ".json.gz")).open("xb") as dest,
        gzip.GzipFile(filename="", mode="wb", fileobj=dest, mtime=0) as file,
    ):
        for row in table:
            file.write(
                (
                    json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode()
            )
    with (out / (KEY + ".npz")).open("xb") as file:
        np.savez_compressed(file, methods=np.array(f.POLICIES), scores=scores)


def read(out):
    table = wr.load(out / (KEY + ".json.gz"))
    raw = f.r.r.arrays(out / (KEY + ".npz"))
    if tuple(raw["methods"]) != f.POLICIES:
        raise ValueError("changed method order")
    validate(table, raw["scores"])
    return table, raw["scores"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=wr.r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    save(*collect(args.path, args.probe), args.out)
    cells, values = read(args.out)
    checked = 0
    for ((shape, age), kind, name), answer in emit(cells, values):
        record = args.path / kind / f"{shape}-{age}-{name}.json"
        if record.is_file():
            check(json.loads(record.read_text()), kind, answer)
            checked += 1
    print("verified opening submissions", checked)
