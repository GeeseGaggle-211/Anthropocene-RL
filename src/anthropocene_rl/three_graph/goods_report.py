"""At fixed labor, isolate price selection errors from surprise changes of supplier."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import goods_collect as c
from . import inventory_report as unit
from . import opportunity_report as r
from .landscape_report import checksum

Y = unit.Y
MODE = unit.MODES
OUTCOMES = ("received_Food", "paid", "trades", "consumed", "people", *unit.CHARGES)
DIRECT = (
    "received_Food",
    "paid",
    "trades",
    "consumed",
    "people",
    "innovation",
    "first_food",
    "first_people",
    "non_slaughter",
    "shortfall",
)
LAWS = ("original", "balanced", "other")


def cross(path):
    result = {}
    for seed in (73, 79, 83):
        cells = Counter()
        with gzip.open(c.c.source(path, seed, False), "rt") as f:
            for line in f:
                raw = json.loads(line)
                active = c.mastery(c.c.u.c.Observation.decode(raw["view"]))
                mask = "".join(str(int(x)) for x in active)
                cells[(raw["panel"], raw["species"], mask, raw["offered"])] += 1
        if sum(cells.values()) != c.c.u.COUNT[seed]:
            raise ValueError("incomplete cross tabulation")
        result[str(seed)] = [[*k, n] for k, n in sorted(cells.items())]
    return dict(
        columns=["panel", "species", "mastered", "offer", "count"],
        skills=list(c.SKILLS),
        data=result,
    )


def validate(data, previous, direct):
    n = len(data["time"])
    modes = 1 if direct else len(MODE)
    if (
        tuple(data["goods"]) != c.GOODS
        or tuple(data["fields"]) != c.FIELDS
        or tuple(data["skills"]) != c.SKILLS
        or data["truth"].shape != (n, len(c.GOODS), len(data["drafts"]), modes, len(c.FIELDS))
        or data["native"].shape != (n, len(c.GOODS), len(c.FIELDS))
        or data["mastery"].shape != (n, len(c.SKILLS))
        or not np.all(data["unique"] > 0)
        or not np.isfinite(data["truth"]).all()
        or not np.isfinite(data["native"]).all()
    ):
        raise ValueError("unexpected crossed panel")
    np.testing.assert_array_equal(data["time"], np.arange(n))
    for key, name in (
        ("drafts", "drafts"),
        ("offered", "goods"),
        ("species", "species"),
        ("panel", "panels"),
    ):
        np.testing.assert_array_equal(data[key], previous[name])
    index = np.array([c.GOODS.index(k) for k in data["offered"]])
    ix = (np.arange(n), index)
    np.testing.assert_array_equal(data["truth"][ix], previous["truth"][:, :, :modes])
    np.testing.assert_array_equal(data["native"][ix], previous["native"])
    for field in ("first_food", "first_people", "first_non_slaughter"):
        for name in ("truth", "native"):
            z = data[name][..., Y[field]]
            np.testing.assert_array_equal(z, np.broadcast_to(z[:, :1], z.shape))
    return index


def weights(index, count):
    original = np.eye(count)[index]
    return dict(
        original=original,
        balanced=np.full_like(original, 1 / count),
        other=(1 - original) / (count - 1),
    )


def expected(value, w):
    if value.shape[:2] != w.shape or np.any(w < 0) or not np.allclose(w.sum(1), 1):
        raise ValueError("bad supplier distribution")
    return np.einsum("ij,ij...->i...", w, value)


def regret(value, forecasts, w):
    # value [town,good,program,price], forecasts [method,town,program,price]
    best = expected(value.max(-1), w)
    common = expected(value, w)
    feasible = common.max(-1)
    winners = forecasts == forecasts.max(-1, keepdims=True)
    selected = (winners * common).sum(-1) / winners.sum(-1)
    if np.min(best - feasible) < -1e-8 or np.min(feasible - selected) < -1e-8:
        raise ValueError("inconsistent ceilings")
    return dict(
        informed=best,
        common=feasible,
        ambiguity=best - feasible,
        baseline=common[..., 0],
        uniform=common.mean(-1),
        loss=feasible - selected,
        varying=np.ptp(common, -1) > 1e-7,
    )


def objective(y, key, location):
    if isinstance(key, float):
        return y[..., location["received"]] - key * y[..., location["paid"]]
    if key == "paid":
        return -y[..., location[key]]
    return y[..., location[key]]


def rank(data, old, index):
    truth = data["truth"].astype(float)
    pred = old["predictions"].astype(float)
    methods = [*MODE, *old["methods"].tolist()]
    names = list(r.pool_seeds(dict.fromkeys(methods, 0.0)))
    parts = {"all": np.ones(len(index), bool)}
    for panel in np.unique(data["panel"]):
        parts[panel] = data["panel"] == panel
    values = {}
    for goal in OUTCOMES:
        y = objective(truth, goal, Y)
        z = objective(pred, goal, unit.P)
        fixed = np.broadcast_to(np.eye(len(MODE))[:, None, None, :], (len(MODE), *z.shape[1:]))
        estimates = np.concatenate([fixed, z])
        tables = {}
        for name, w in weights(index, len(c.GOODS)).items():
            metrics = regret(y, estimates, w)
            loss = metrics.pop("loss").mean(-1)
            pooled = np.stack(list(r.pool_seeds(dict(zip(methods, loss, strict=True))).values()))
            tables[name] = {}
            for tag, mask in parts.items():
                row = {k: round(float(a[mask].mean()), 8) for k, a in metrics.items()}
                row.update(
                    n=int(mask.sum()),
                    regret=pooled[:, mask].mean(1).round(8).tolist(),
                    wins_vs_original=(pooled[:, mask] + 1e-7 < pooled[0, mask]).sum(1).tolist(),
                    losses_vs_original=(pooled[:, mask] - 1e-7 > pooled[0, mask]).sum(1).tolist(),
                )
                tables[name][tag] = row
        values[str(goal)] = tables
    return dict(methods=names, tasks=values)


def direct_results(data, index):
    y = np.concatenate([data["native"][:, :, None], data["truth"][:, :, :, 0]], axis=2)
    names = ["native", *data["drafts"].tolist()]
    rows = r.pool_seeds(dict(zip(names, y.transpose(2, 0, 1, 3).astype(float), strict=True)))
    use = [Y[k] for k in DIRECT]
    scores = {}
    laws = weights(index, len(c.GOODS))
    for key, panel in rows.items():
        terms = panel[..., use]
        tally = {name: expected(terms, w).mean(0).round(8).tolist() for name, w in laws.items()}
        tally.update(
            changed=(np.ptp(terms, 1) > 1e-7).sum(0).tolist(),
            spread=np.ptp(terms, 1).mean(0).round(8).tolist(),
            by_good=terms.mean(0).round(8).tolist(),
        )
        scores[key] = tally
    return dict(fields=list(DIRECT), goods=list(c.GOODS), methods=scores)


def run(path, out):
    direct = r.arrays(path / "fresh.npz")
    raw = r.arrays(path / "offers.npz")
    base = r.arrays(out / "inventory.npz")
    fresh = r.arrays(out / "inventory-fresh.npz")
    index = validate(raw, base, False)
    np.testing.assert_array_equal(index, validate(direct, fresh, True))
    for k in ("public", "native", "mastery", "species", "offered", "panel"):
        np.testing.assert_array_equal(raw[k], direct[k])
    if len(index) != 144 or len(set(raw["public"])) != 144:
        raise ValueError("incomplete inspection")
    doc = dict(
        decisions=len(index),
        suppliers=len(c.GOODS),
        interventions=int((raw["unique"] + direct["unique"]).sum() * len(c.GOODS)),
        original=cross(path),
        price=rank(raw, base, index),
        direct=direct_results(direct, index),
        reference={k: checksum(out / (k + ".npz")) for k in ("inventory", "inventory-fresh")},
    )
    raw.update(
        {
            "fresh_" + k: v
            for k, v in direct.items()
            if k in ("programs", "unique", "truth", "drafts")
        }
    )
    with (out / "goods.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "goods.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
