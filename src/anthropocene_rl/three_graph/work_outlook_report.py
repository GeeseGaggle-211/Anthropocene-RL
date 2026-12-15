"""Replay receipt-level choice losses after changing public forecasts and job practice."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import work_marginal as m
from . import work_order_report as metric

d, q, b, r = m.d, m.q, m.b, m.r
KEY = "work-outlook"
PRACTICE = ("fit", "expanded")
NAMES = ("workload", "midpoint")
J = d.FIELDS.index("equivalent")


def expected(kind, choice):
    if choice == "controls":
        return [f"{kind}_{arm}_{v}" for v in m.SEEN for arm in ("trees", "ridge")]
    return [f"{kind}_{arm}_{v}_{choice}" for arm in q.ARMS for v in m.SEEN]


def variation(y, mid, sizes, valid):
    # Count openings where staffing can affect first fulfillment on that list.
    def changes(v):
        start = np.r_[0, sizes.cumsum()[:-1]]
        return np.maximum.reduceat(v, start) - np.minimum.reduceat(v, start) > metric.EPS

    result = {}
    for j, tag in enumerate(b.w.orders.LISTS):
        true = changes(y[:, j])
        seen = changes(mid[:, j])
        result[tag] = dict(
            real=int((valid & true).sum()),
            forecast=int((valid & seen).sum()),
            hidden=int((valid & true & ~seen).sum()),
            spurious=int((valid & seen & ~true).sum()),
            absolute_error=float(
                np.mean(
                    (
                        np.add.reduceat(np.abs(y[:, j] - mid[:, j]), np.r_[0, sizes.cumsum()[:-1]])
                        / sizes
                    )[valid]
                )
            ),
        )
    return result


def shifts(data):
    n = data["sizes"]
    y = data["truth"][..., J]
    z = data["forecast"][..., J]
    starts = np.r_[0, n.cumsum()[:-1]]
    # Tie-average the legal employers independently for each ranking.
    ties = z == np.repeat(np.maximum.reduceat(z, starts, axis=1), n, axis=1)
    target = np.maximum.reduceat(y, starts)
    selected = np.add.reduceat(ties * y, starts, axis=1) / np.add.reduceat(
        ties.astype(int), starts, axis=1
    )
    gaps = target - selected
    result = {}
    for k, (i, j) in metric.COMPARISONS.items():
        loss = gaps[:, :, [i, j]].mean(-1)
        values = {}
        for key, p in zip(data["methods"], loss, strict=True):
            values[key] = float(np.mean(p))
        result[k] = values
    return result


def summary(data, base):
    for k in (
        "stream",
        "panel",
        "owner",
        "time",
        "sizes",
        "work",
        "roles",
        "conditions",
        "fields",
        "truth",
        "absent",
        "regime",
    ):
        np.testing.assert_array_equal(data[k], base[k])
    z = data["forecast"]
    names = data["methods"].tolist()
    wanted = [
        *NAMES,
        *(v for a in PRACTICE for choice in ("controls", *q.SEEDS) for v in expected(a, choice)),
    ]
    if (
        names != wanted
        or z.shape != (len(wanted), *data["truth"].shape)
        or not np.isfinite(z).all()
    ):
        raise ValueError("unmatched forecast methods")
    np.testing.assert_array_equal(data["public"][..., 0], base["details"][..., 0])
    _, mid = b.bands(data["public"])
    np.testing.assert_array_equal(z[1], mid)
    np.testing.assert_array_equal(
        z[0], base["forecast"][base["methods"].tolist().index("workload")]
    )
    short = np.repeat(data["work"] < 2, data["sizes"])
    for i, j in ((0, 2), (1, 3), (1, 4)):
        np.testing.assert_array_equal(data["public"][short, i], data["public"][short, j])
        np.testing.assert_allclose(z[:, short, i], z[:, short, j], atol=4e-5, rtol=4e-5)
    panels = {
        "all": np.ones(len(data["sizes"]), bool),
        "maps": data["panel"] != b.c.u.TOWN,
        "towns": data["panel"] == b.c.u.TOWN,
    }
    activity = {
        k: variation(data["truth"][..., J], mid[..., J], data["sizes"], mask)
        for k, mask in panels.items()
    }
    result = metric.graded(data, d.FIELDS, detail=True)
    # The numerical rule has no worker-interval measurement.
    for row in result["by_condition"]["mae"][result["rankers"].index("midpoint")]:
        row[0] = row[4] = None
    individual = shifts(data)
    for k, table in individual.items():
        means = r.pool_seeds(table)
        np.testing.assert_allclose(
            list(means.values()),
            result["comparisons"][k]["all"]["equivalent"]["loss"],
            atol=2e-6,
            rtol=2e-6,
        )
    return dict(**result, per_fit=individual, activity=activity)


def run(path, out):
    source = out / "delivery.npz"
    base = r.arrays(source)
    held = m.load(path, "held")
    meta = {
        k: held[k]
        for k in (
            "stream",
            "panel",
            "owner",
            "time",
            "sizes",
            "work",
            "roles",
            "conditions",
            "fields",
            "truth",
            "absent",
            "regime",
            "public",
        )
    }
    scores = dict(
        workload=np.broadcast_to(held["rule"][:, :, None], held["truth"].shape),
        midpoint=held["rule_mid"],
    )
    traces = {}
    sha = {k: d.d.core.checksum(path / f"{k}.npz") for k in (*PRACTICE, "held")}
    for kind in PRACTICE:
        for choice in ("controls", *q.SEEDS):
            values = r.arrays(path / f"scores-{kind}-{choice}.npz")
            if str(values["fit"]) != sha[kind] or str(values["held"]) != sha["held"]:
                raise ValueError("different practice sample")
            keys = [f"{kind}_{x}" for x in values["methods"]]
            if keys != expected(kind, choice):
                raise ValueError("unexpected arm")
            for key, z, curve in zip(keys, values["forecast"], values["history"], strict=True):
                scores[key] = z
                if len(curve):
                    traces[key] = curve.tolist()
    data = dict(**meta, methods=np.array(list(scores)), forecast=np.stack(list(scores.values())))
    doc = summary(data, base)
    with (out / f"{KEY}.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    r.write(
        out / f"{KEY}.json",
        dict(**doc, sha256=sha, reference=d.d.core.checksum(source), history=traces),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
