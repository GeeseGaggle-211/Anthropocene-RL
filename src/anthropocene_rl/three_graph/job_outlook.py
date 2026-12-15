"""Query the existing public outlook on the original order books without settlement."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import order_forecast_probe as p

d = p.d
b = d.b
supply = b.c.c.supply
TERMS = ("job", "account", "made_low", "made_high", "gap_low", "gap_high")
POTS = {"Pots", "KilnPots"}


def account(work, items, good):
    key = "Pots" if good in POTS else good
    quantity = work[good]
    total = sum(work.get(k, 0) for k in ("Pots", "KilnPots")) if key == "Pots" else quantity
    made, high, _, _, gap, upper, _, _ = items[key]
    return quantity, total, made, high, gap, upper


def packed(raw, outlook):
    b.check(raw)
    if not outlook or len(outlook) != len(raw["requests"]):
        raise ValueError("missing job projections")
    sheet = []
    for order, estimates in zip(raw["requests"], outlook, strict=True):
        if [x["Camp"] for x in order["plans"]] != [x["Camp"] for x in estimates]:
            raise ValueError("foreign plans")
        body = b.c.owner_plan(order, raw["camp"])
        work = {x["Good"]: x["Quantity"] for x in body["Work"]}
        if len(work) != len(body["Work"]):
            raise ValueError("duplicate job")
        (forecast,) = [q["items"] for q in estimates if q["Camp"] == raw["camp"]]
        sheet.append((work, forecast))
    for entry in raw["slots"]:
        for sizes in entry["order"]:
            for pair in sizes:
                yield (
                    pair,
                    [[account(*sheet[i], k) for k in (raw["focus"], entry["rival"])] for i in pair],
                )


def query(proc, orders):
    # Repeating one order in the same request checks that the preceding
    # counterfactuals leave no effects behind. Empty owners keep their slot.
    body = [*orders, *orders[:1]]
    print(json.dumps(body, allow_nan=False), file=proc.stdin, flush=True)
    result = json.loads(proc.stdout.readline())
    if set(result) != {"outlook"} or len(result["outlook"]) != len(body):
        raise ValueError("outlook includes a response or missing proposal")
    views = result["outlook"]
    if orders and views.pop() != views[0]:
        raise ValueError("projection depends on previous order")
    return views


def panel(path, probe, seed, shape, digest):
    source = path.parent / "live"
    archive = source / f"order-book-{seed}-{shape}.gz"
    if (seed, shape) not in d.p.ld.FIT + d.p.ld.HELD or d.book.checksum(archive) != digest:
        raise ValueError("foreign public comparison")
    with gzip.open(archive, "rt") as stream:
        records = iter([json.loads(line) for line in stream])
    raw = next(records)
    args = [
        "dotnet",
        str(probe),
        "--landscape-outlook",
        str(seed),
        shape,
        ",".join(map(str, supply.lc.AGES)),
        "10",
    ]
    started = time.monotonic()
    pos, inputs, owner = [], [], []
    offset = groups = 0
    with subprocess.Popen(args, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for i, ref in enumerate(d.p.ld.read(source, seed, shape)):
                view = json.loads(proc.stdout.readline())
                if set(view) != {"t", "owner", "view"} or any(view[k] != ref[k] for k in view):
                    raise ValueError("different public opening")
                same = raw and all(raw[k] == ref[k] for k in ("t", "owner"))
                if same and supply.signature(ref["view"]) != raw["view_hash"]:
                    raise ValueError("unknown job opening")
                orders = raw["requests"] if same else []
                result = query(proc, orders)
                if same:
                    for pair, rows in packed(raw, result):
                        pos.append(np.asarray(pair) + offset)
                        inputs.append(rows)
                        owner.append(groups)
                    offset += len(orders)
                    groups += 1
                    raw = next(records, None)
                if (i + 1) % 20 == 0:
                    print(
                        seed,
                        shape,
                        i + 1,
                        groups,
                        len(pos),
                        round(time.monotonic() - started, 1),
                        flush=True,
                    )
            if raw is not None or proc.stdout.readline() or proc.wait() != 0:
                raise ValueError("incomplete order book")
        finally:
            if proc.poll() is None:
                proc.terminate()
    return dict(owner=owner, position=pos, public=inputs, digest=digest)


def inputs(path, split):
    root = path.parent / "order-forecast"
    source = p.arrays(root, split)
    parts, start, order = [], 0, 0
    for (seed, shape), digest in zip(
        d.p.ld.FIT if split == "fit" else d.p.ld.HELD,
        source["keys"],
        strict=True,
    ):
        x = d.book.r.arrays(path / f"{seed}-{shape}.npz")
        if str(x["digest"]) != digest:
            raise ValueError("different book")
        end = start + len(x["owner"])
        case = slice(start, end)
        np.testing.assert_array_equal(source["owner"][case], x["owner"] + source["owner"][start])
        np.testing.assert_array_equal(source["position"][case], x["position"] + order)
        np.testing.assert_allclose(
            np.log1p(x["public"][..., 0]), source["ledger"][case, :, :2], atol=1e-6, rtol=1e-6
        )
        parts.append(x["public"])
        order += 2 * (end - start)
        start = end
    if start != len(source["owner"]):
        raise ValueError("unmatched programs")
    source["public"] = np.concatenate(parts)
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--split", choices=("fit", "held", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for stage, pairs in (("fit", d.p.ld.FIT), ("held", d.p.ld.HELD)):
        if args.split not in (stage, "all"):
            continue
        with np.load(args.path.parent / "order-forecast" / f"{stage}.npz") as prev:
            for (stream, land), key in zip(pairs, prev["keys"], strict=True):
                data = panel(args.path, args.probe, stream, land, key)
                with (args.path / f"{stream}-{land}.npz").open("xb") as out:
                    np.savez_compressed(out, **data)
        print("aligned", stage, inputs(args.path, stage)["public"].shape, flush=True)
