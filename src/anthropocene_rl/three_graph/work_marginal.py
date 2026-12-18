"""Compare visibility of a crew's prospective delivery and exposure to shuffled jobs."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import work_bands as b
from . import work_order_controls as control

q, d, r = b.q, b.d, b.r
SEEN = ("none", "request", "bands", "correction")
KINDS = ("fit", "expanded")


def load(path, kind):
    if kind not in (*KINDS, "held"):
        raise ValueError("unknown work archive")
    raw = r.arrays(path / f"{kind}.npz")
    n = int(raw["sizes"].sum())
    lists = (
        b.w.PRACTICE if kind == "expanded" else b.w.orders.LISTS[: None if kind == "held" else 2]
    )
    if (
        tuple(raw["conditions"]) != lists
        or tuple(raw["fields"]) != d.FIELDS
        or set(raw["stream"]) != ({83} if kind == "held" else set(q.SEEDS))
        or raw["public"].shape != (n, len(lists), len(d.GOODS), len(b.old.TERMS))
        or raw["truth"].shape != (n, len(lists), len(d.FIELDS))
        or any(not np.isfinite(x).all() for x in raw.values() if x.dtype.kind == "f")
    ):
        raise ValueError("bad workforce archive")
    x, rule = b.bands(raw["public"])
    np.testing.assert_array_equal(x, raw["bands"])
    np.testing.assert_array_equal(rule, raw["rule_mid"])
    return raw


def additional(raw, condition):
    if condition not in SEEN:
        raise ValueError("unknown outlook treatment")
    x = torch.from_numpy(raw["bands"])
    mid = torch.from_numpy(raw["rule_mid"])
    if condition == "none":
        x = torch.zeros_like(x)
    elif condition == "request":
        # Activate the request and shared-account columns in exactly the
        # same places as the bands model. Mask all projected quantities.
        keep = torch.zeros_like(x)
        k = len(b.CHANNELS)
        for i in range(3):
            keep[..., i : k * len(d.GOODS) : k] = x[..., i : k * len(d.GOODS) : k]
        x = keep
    if condition != "correction":
        mid = torch.zeros_like(mid)
    return x, mid


def inputs(raw, tag, view):
    data = q.inputs(raw, tag)
    x, mid = additional(raw, view)
    delta = q.center(mid, data["owners"], data["sizes"])
    # Work links remain public in all three conditions.
    data["x"] = torch.cat([data["x"], x], -1)
    data["y"] = data["y"] - delta
    return data, delta.numpy()


def fit(train, held, seed):
    if seed not in q.SEEDS:
        raise ValueError("training seed")
    for key in ("names", "links_schema", "fields"):
        np.testing.assert_array_equal(train[key], held[key])
    order = list(q.batches(torch.tensor(train["sizes"]), q.BASE.EPOCHS))
    for arm in q.ARMS:
        tag = f"{arm}_joint_{seed}"
        for view in SEEN:
            key = f"{arm}_{view}_{seed}"
            t = time.monotonic()
            first, _ = inputs(train, tag, view)
            test, anchor = inputs(held, tag, view)
            result, loss = q.fit(first, test, seed, "local", order)
            print(key, round(time.monotonic() - t, 1), round(loss[-1], 6), flush=True)
            yield key, result + anchor, loss


def simple(train, held):
    # Re-use the same sparse job links, public regression features,
    # weights and estimators as the first delivery study.
    for view in SEEN:

        def table(raw, view=view):
            reg = control.regressors(raw)
            x, mid = additional(raw, view)
            reg["base"] = torch.cat([reg["base"], x], -1)
            shift = q.center(mid, reg["index"], reg["groups"])
            reg["y"] = reg["y"] - shift
            return reg, shift.numpy()

        trainset, _ = table(train)
        test, base = table(held)
        out = control.predictors(trainset, test, variants=("local",))
        for name in ("trees", "ridge"):
            print(name, view, flush=True)
            yield name + "_" + view, out[name + "_local"] + base, []


def run(path, kind, choice):
    a = load(path, kind)
    h = load(path, "held")
    if kind == "expanded":
        old = load(path, "fit")
        for k in ("stream", "panel", "time", "owner", "roles", "people", "work", "sizes"):
            np.testing.assert_array_equal(a[k], old[k])
        for k in ("truth", "links", "bands", "rule_mid", "public"):
            np.testing.assert_array_equal(a[k][:, :2], old[k])
        # Change only which labels are seen. Reuse the original two
        # encodings exactly, including any floating point batch effects.
        for k, v in old.items():
            if k.startswith("state_"):
                np.testing.assert_allclose(v, a[k], atol=3e-5, rtol=3e-5)
                a[k] = v
            if k.startswith("order_") or k == "action":
                np.testing.assert_allclose(v, a[k][:, :2], atol=3e-5, rtol=3e-5)
                a[k][:, :2] = v
    scores = simple(a, h) if choice == "controls" else fit(a, h, int(choice))
    keys, estimates, loss = zip(*scores, strict=True)
    pred = np.stack(estimates)
    if not np.isfinite(pred).all() or not np.isfinite(loss).all():
        raise ValueError("invalid forecast")
    with (path / f"scores-{kind}-{choice}.npz").open("xb") as f:
        np.savez_compressed(
            f,
            methods=np.array(keys),
            forecast=pred,
            history=np.array(loss),
            fit=d.d.core.checksum(path / f"{kind}.npz"),
            held=d.d.core.checksum(path / "held.npz"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("choice", choices=("controls", *map(str, q.SEEDS)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.kind, args.choice)
