"""Selection errors, completed requests and actual output at the same crew and prices."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import delivery_data as d
from . import work_order_report as report

r, q = d.r, d.q
EPS = 1e-7


def tally(data, keep):
    n = data["sizes"][keep]
    ix = np.repeat(keep, data["sizes"])
    source = data["donor"][ix]
    goods = data["details"][ix]
    y = d.quantity(goods)
    totals = data["context"][ix]
    start = np.r_[0, n.cumsum()[:-1]]
    direct = ~source

    def effect(x):
        return x - np.repeat(x[source], n, 0)

    def mean(x):
        avg = np.add.reduceat(x, start) / (n - 1)
        return round(float(avg.mean()), 8)

    diff = effect(y)
    physical = effect(goods[..., 2])
    labor = effect(totals[..., :2])
    a = {}
    for k, condition in enumerate(data["conditions"]):
        table = dict(no_shift=len(n), shifts=int(direct.sum()))
        for j, (name, mask) in enumerate(
            (("production", np.ones(len(d.GOODS), bool)), ("infrastructure", d.SITES))
        ):
            changes = diff[:, k, 4 * j : 4 * j + 4]
            amount = y[:, k, 4 * j : 4 * j + 4]
            actual = physical[:, k, mask]
            side = goods[:, k, mask]
            qty = side[source].sum(0)
            table[name] = dict(
                goods={
                    g: row.round(7).tolist()
                    for g, row in zip(np.asarray(d.GOODS)[mask], qty, strict=True)
                    if row[0] > 0
                },
                incumbent=amount[source].mean(0).round(8).tolist(),
                max_per_metric=np.maximum.reduceat(amount, start).mean(0).round(8).tolist(),
            )
            for tag, workers in (("first", changes[:, 0]), ("two", labor[:, k, j])):
                gain = workers > EPS
                if (gain & source).any():
                    raise ValueError("nonzero no-transfer comparison")
                best = workers >= np.repeat(np.maximum.reduceat(workers, start), n) - EPS
                chosen = (
                    np.add.reduceat(amount * best[:, None], start)
                    / np.add.reduceat(best.astype(int), start)[:, None]
                )
                any_up = (actual > EPS).any(1)
                any_down = (actual < -EPS).any(1)
                table[name][tag] = dict(
                    more=int(gain.sum()),
                    any_gain=int((gain & any_up).sum()),
                    any_loss=int((gain & any_down).sum()),
                    mixed=int((gain & any_up & any_down).sum()),
                    unchanged=int((gain & ~any_up & ~any_down).sum()),
                    more_positive=int((gain & (changes[:, 1] > 0)).sum()),
                    fewer_positive=int((gain & (changes[:, 1] < 0)).sum()),
                    more_filled=int((gain & (changes[:, 2] > 0)).sum()),
                    fewer_filled=int((gain & (changes[:, 2] < 0)).sum()),
                    more_equivalent=int((gain & (changes[:, 3] > EPS)).sum()),
                    less_equivalent=int((gain & (changes[:, 3] < -EPS)).sum()),
                    average_extra_labor_rate=mean(gain.astype(int)),
                    average_labor_and_fill_rate=mean((gain & (changes[:, 2] > 0)).astype(int)),
                    achieved_if_max_labor=chosen.mean(0).round(8).tolist(),
                )
        a[condition] = table
    return a


def panels(data):
    d.check(data, len(data["conditions"]) == 5)
    masks = {"all": np.ones(len(data["panel"]), bool), "maps": data["panel"] != d.c.u.TOWN}
    masks.update({k: data["panel"] == k for k in np.unique(data["panel"])})
    return {k: tally(data, mask) for k, mask in masks.items() if mask.any()}


def summary(data):
    d.check(data, True)
    names = data["methods"].tolist()
    y = data["truth"]
    z = data["forecast"]
    if (
        len(names) != 31
        or len(set(names)) != len(names)
        or z.shape != (len(names), *y.shape)
        or not np.isfinite(z).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("wrong number of receipt predictions")
    np.testing.assert_array_equal(y, d.quantity(data["details"]).astype(np.float32))
    for k, values in zip(names, z, strict=True):
        if "_state_" in k or k in ("zero", "role"):
            np.testing.assert_allclose(
                values, np.broadcast_to(values[:, :1], values.shape), rtol=2e-5, atol=2e-5
            )
    # Numerical scores for rankers defined only up to an additive
    # constant. Compare centered effects, splitting predicted ties.
    score = report.graded(data, d.FIELDS, detail=True)
    score.update(ledger=panels(data), columns=list(d.VALUES), measures=list(d.MEASURES))
    return score


def run(path, out, seed=None):
    train, detail = d.load(path, False)
    held, observed = d.load(path, True)
    if seed is not None:
        q.train_readouts(path, seed, train, held)
        return
    log = {}
    scores = report.control.controls(train, held)
    sources = {k: d.d.core.checksum(path / f"{k}.npz") for k in ("fit", "held")}
    for s in q.SEEDS:
        trained = r.arrays(path / f"scores-{s}.npz")
        if any(str(trained[k]) != h for k, h in sources.items()):
            raise ValueError("different receipts")
        for k, z, h in zip(
            trained["methods"], trained["forecast"], trained["history"], strict=True
        ):
            if k in scores:
                raise ValueError("duplicate delivery model")
            scores[k] = z
            log[k] = h.tolist()
    data = dict(
        **observed,
        truth=held["truth"],
        absent=held["absent"],
        methods=np.asarray(list(scores)),
        forecast=np.stack(list(scores.values())),
    )
    doc = summary(data)
    doc.update(fit_ledger=panels(detail), training=log, sha256=sources)
    with (out / "delivery.npz").open("xb") as f:
        np.savez_compressed(f, **data, **{"fit_" + k: v for k, v in detail.items()})
    r.write(out / "delivery.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=q.SEEDS)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out, args.seed)
