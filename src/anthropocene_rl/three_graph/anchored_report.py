"""Evaluate direct order samples, public forecasts and unrestricted native outcomes separately."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import anchored_probe as p
from . import landscape_report as lr
from . import opportunity_report as r
from .landscape_controls import Controls

J = {k: j for j, k in enumerate(p.ld.FIELDS)}
PRIMARY = ["first_people", "first_food"]
SIDE = ["managed", "changed", "stewards", "farmers", "prices", "move", "dispatch", "orders"]


def behavior(v, old, request, n):
    """Charge moves to their own category instead of treating missing plans as zero jobs."""
    measured = Counter()
    for plan in request["plans"]:
        camp = "settlement:" + str(plan["Camp"])
        before = old[camp]
        intent = plan["Intent"]
        assigned = {q["Role"]: q["Population"] for q in intent["Assignments"]}
        count = sum(assigned.values())
        if sum(before.values()) != count:
            raise ValueError("lost labor")
        measured["managed"] += count
        measured["changed"] += sum(max(0, i - assigned.get(k, 0)) for k, i in before.items())
        for role, memo in (("Steward", "stewards"), ("Farmer", "farmers")):
            measured[memo] += assigned.get(role, 0)
        measured["prices"] += len(intent["Labor"].get("TradeValues", []))
        measured["orders"] += len(plan["Work"])
    for order in request["orders"]:
        if order["Kind"] in {"Move", "Dispatch"} and f"settlement:{order['Entity']}" in v.entities:
            measured[order["Kind"].lower()] += 1
    return [measured[k] / (n if k in SIDE[:4] else 1) for k in SIDE]


def read(path):
    rows, indexing, policies, outputs, stats = [], [], [], [], []
    executed = Counter()
    for seed, shape in p.ld.HELD:
        menus = p.panel(path, seed, shape)
        direct = p.panel(path, seed, shape, direct=True)
        for (q, menu), (x, record) in zip(menus, direct, strict=True):
            n = record["native"]["initial"]
            old = p.c.staff(q.view)
            labels = record["traces"]
            indices = [labels[k]["index"] for k in p.METHODS]
            if (
                q.view != x.view
                or set(labels) != set(p.METHODS)
                or set(indices) != set(range(len(x.y)))
                or len(record["execution"]) != len(x.y)
                or any(z["draws"] < 0 or not np.isfinite(z["logp"]) for z in labels.values())
            ):
                raise ValueError("missing direct choices")
            known = {
                p.c.pc.signature(a): y
                for a, y in zip(menu["requests"], menu["labels"], strict=True)
            }
            measurements = []
            for action, label, extra in zip(
                record["requests"], record["labels"], record["execution"], strict=True
            ):
                h = p.c.pc.signature(action)
                if h in known and label != known[h]:
                    raise ValueError("duplicate request changed outcome")
                executed.update(extra)
                measurements.append(behavior(q.view, old, action, n))
            rows.append(q)
            indexing.append((shape, q.t, menu["owner"], n, len(x.y)))
            policies.append(indices)
            outputs.append(x.y.numpy())
            stats.extend(measurements)
    shapes, turns, owners, population, direct = map(np.array, zip(*indexing, strict=True))
    return (
        rows,
        dict(
            panel=shapes,
            time=turns,
            owner=owners,
            n=population,
            counts=direct,
            methods=np.array(p.METHODS),
            indices=np.array(policies, dtype=np.int16).T,
            outputs=np.concatenate(outputs),
            side=np.array(SIDE),
            behavior=np.array(stats),
            fields=np.array(p.ld.FIELDS),
            truth=torch.cat([q.y for q in rows]).numpy(),
            sizes=np.array([len(q.y) for q in rows]),
            native=torch.stack([q.native for q in rows]).numpy(),
        ),
        dict(executed),
    )


@torch.inference_mode()
def score(path, rows):
    samples, spec, _ = p.setup(path)
    fit = [(b, y) for b, y, _, _ in samples]
    batch = [
        b for b, _ in p.ld.batches(rows, p.d.Registry(spec["names"]), spec["columns"], spec["acts"])
    ]
    scores = Controls(fit, spec).predict(batch)
    log = {}
    for name, (arm, v, seed) in p.MODELS.items():
        model, saved = p.restore(path, name)
        if not lr.matches(saved["spec"], spec):
            raise ValueError("changed policy normalization")
        results = [model.predict(b) for b in batch]
        for i, key in enumerate(("absolute", "cost")):
            scores[f"{arm}_{v}_{key}_{seed}"] = torch.cat([z[i] for z in results])
        log[name] = dict(
            history=saved["history"], parameters=sum(z.numel() for z in model.parameters())
        )
    count = Counter(p.c.PROFILES[label.profile] for _, _, _, labels in samples for label in labels)
    return dict(
        scorers=np.array(list(scores)),
        forecast=torch.stack(list(scores.values()))[:, :, [J[k] for k in PRIMARY]].numpy(),
    ), dict(training=log, teachers=dict(count), programs=sum(len(y) for _, y in fit))


def audit(raw, old, service):
    n = raw["n"]
    if (
        tuple(raw["side"]) != tuple(SIDE)
        or tuple(raw["fields"]) != p.ld.FIELDS
        or tuple(old["fields"]) != p.ld.FIELDS
        or tuple(raw["methods"]) != p.METHODS
        or len(set(raw["scorers"])) != len(raw["scorers"])
        or (n <= 0).any()
        or (raw["sizes"] < 1).any()
        or (raw["counts"] < 1).any()
        or (raw["indices"] < 0).any()
        or (raw["indices"] >= raw["counts"]).any()
    ):
        raise ValueError("wrong decision experiment")
    for k, shape in (
        ("indices", (len(p.METHODS), len(n))),
        ("outputs", (raw["counts"].sum(), len(J))),
        ("behavior", (raw["counts"].sum(), len(SIDE))),
        ("truth", (raw["sizes"].sum(), len(J))),
        ("forecast", (len(raw["scorers"]), raw["sizes"].sum(), len(PRIMARY))),
    ):
        if raw[k].shape != shape or not np.isfinite(raw[k]).all():
            raise ValueError(f"invalid {k}")
    if (raw["behavior"][:, 1:4] > raw["behavior"][:, :1] + 1e-6).any():
        raise ValueError("workforce outside plan")
    for k in ("panel", "time", "owner"):
        np.testing.assert_array_equal(raw[k], old[k if k != "time" else "index"])
        np.testing.assert_array_equal(raw[k], service[k])
    np.testing.assert_array_equal(n, service["n"])
    np.testing.assert_array_equal(raw["native"], old["native"])
    np.testing.assert_array_equal(
        raw["native"][:, [J[k] for k in PRIMARY]], service["native"][:, :2]
    )


def select(y, scores, sizes):
    """Food resolves exact population ties. Average remaining ties over distinct orders."""
    starts = sizes.cumsum() - sizes
    subsets = np.split(scores.astype(float), starts[1:], axis=1)
    picks = []
    for values, z in zip(np.split(y, starts[1:]), subsets, strict=True):
        tie = z[..., 0] == z[..., 0].max(1, keepdims=True)
        food = np.where(tie, z[..., 1], -np.inf)
        selected = food == food.max(1, keepdims=True)
        picks.append((selected / selected.sum(1, keepdims=True)) @ values)
    return np.stack(picks, 1)


def summarize(data, weights, columns, *, paired=True):
    if paired:
        data = r.pool_seeds(data)
    return {
        key: dict(
            zip(columns, np.average(x, axis=0, weights=weights).round(7).tolist(), strict=True)
        )
        for key, x in data.items()
    }


def report(raw, old, service):
    audit(raw, old, service)
    y = raw["outputs"].astype(float)
    samples = raw["indices"] + (raw["counts"].cumsum() - raw["counts"])
    behavior = dict(zip(raw["methods"], raw["behavior"][samples], strict=True))
    current = dict(zip(raw["methods"], y[samples], strict=True))
    before = old["samples"][..., 0].astype(int) + (old["sizes"].cumsum() - old["sizes"])
    original = dict(zip(old["actors"], old["truth"].astype(float)[before], strict=True))
    menus = raw["truth"].astype(float)
    goals = [J[k] for k in PRIMARY]
    forecast = select(menus, raw["forecast"], raw["sizes"])
    scores = dict(zip(raw["scorers"], forecast, strict=True))
    native = raw["native"].astype(float)
    held = service["scripts"][:, list(service["slots"]).index("keep-3")]
    held = held + (service["sizes"].cumsum() - service["sizes"])
    script = service["truth"][held].astype(float)
    limits = dict(
        native=native,
        available=select(menus, menus[None, :, goals], raw["sizes"])[0],
        direct=select(y, y[None, :, goals], raw["counts"])[0],
    )
    n = raw["n"]
    groups = {}
    for key, mask in {
        "all": np.ones(len(n), bool),
        "islands": raw["panel"] == "Archipelagos",
        "late": raw["time"] >= 42,
        "earlier": raw["time"] < 42,
    }.items():
        if not mask.any():
            continue
        result = dict(openings=int(mask.sum()), population=int(n[mask].sum()))
        for mode, w in (("decision", mask.astype(float)), ("person", n * mask)):
            x = summarize(limits, w, J)
            x["carry"] = summarize({"carry": script}, w, service["fields"])["carry"]
            result[mode] = dict(
                references=x,
                direct=summarize(current, w, J),
                previous=summarize(original, w, J),
                choices=summarize(scores, w, J),
                behavior=summarize(behavior, w, SIDE),
                individual=summarize(current, w, J, paired=False) if key == "all" else {},
            )
        groups[key] = result
    return dict(
        groups=groups,
        total_actions=len(y),
        total_proposals=len(menus),
        beyond=int(
            (native[:, J["first_people"]] > limits["available"][:, J["first_people"]] + 1e-6).sum()
        ),
        changed=dict(
            zip(raw["methods"], (raw["behavior"][samples, 1] > 0).sum(1).tolist(), strict=True)
        ),
    )


def run(path, out):
    rows, raw, events = read(path)
    scores, details = score(path, rows)
    raw.update(scores)
    sources = {k: out / (k + ".npz") for k in ("proposals", "services")}
    result = report(raw, *[r.arrays(q) for q in sources.values()])
    result.update(
        details,
        events=events,
        sources={k: lr.checksum(q) for k, q in sources.items()},
        files={
            q.name: lr.checksum(q)
            for q in sorted(path.glob("*.gz"))
            if not q.name.startswith("drafts")
        },
    )
    with (out / "anchored.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "anchored.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
