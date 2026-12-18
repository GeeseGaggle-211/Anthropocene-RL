"""Does a predictor recognize when two production requests actually compete?"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from anthropocene_rl.decision_interface import Observation, Relation

from . import landscape_data as ld
from . import opportunity_data as d
from . import opportunity_report as r
from . import supply_probe as p

MATERIAL = 0.05


def public(v, plan):
    """Volume of material requested by each of the last two jobs. Public inputs only."""
    home = f"settlement:{plan['Camp']}"
    account = home + "/account/HousingMaterial"
    unit = {
        e.source: d.measures(e)["coefficient"]
        for e in v.edges
        if e.kind == Relation.CONSUMES and e.target == account and "coefficient" in d.measures(e)
    }

    def needs(item):
        return item["Quantity"] * unit.get(home + "/craft/" + item["Good"], 0)

    rival, goal = plan["Work"][-2:]
    inventory = d.measures(v.entities[account])["balance"]
    return (needs(goal), needs(rival), inventory)


def inputs(path):
    features = []
    pairs = []
    for seed, shape in ld.HELD:
        ref = {(q["t"], q["owner"]): q for q in ld.read(path, seed, shape)}
        with gzip.open(path / f"supplies-{seed}-{shape}.gz", "rt") as f:
            for row in map(json.loads, f):
                v = Observation.decode(ref[row["t"], row["owner"]]["view"])
                if min(row["slots"].get(k, -1) for k in ("compete", "ahead")) < 0:
                    raise ValueError("missing priorities")
                a, b = [row["requests"][row["slots"][k]] for k in ("compete", "ahead")]
                plan = next(q for q in a["plans"] if q["Camp"] == row["camp"])
                pair = plan["Work"][-2:]
                if [x["Good"] for x in pair] != [row["rival"], row["focus"]]:
                    raise ValueError("incorrect order")
                features.append(public(v, plan))
                plan["Work"][-2:] = pair[::-1]
                if a != b:
                    raise ValueError("intervention changed more than work order")
                pairs.append([shape, str(row["t"]), str(row["owner"]), row["focus"], row["rival"]])
    return dict(features=np.array(features), pairs=np.array(pairs))


def metrics(y, score):
    # Include ties and near-ties in the negative class. The conditional
    # sign score alone can be high for an uninformative constant predictor.
    active = np.abs(y) > MATERIAL
    positive = score > MATERIAL
    truth = y > MATERIAL
    delta = score[truth, None] - score[None, ~truth]
    return np.array(
        [
            np.abs(y - score).mean(),
            np.abs(y[active] - score[active]).mean(),
            (np.sign(score[active]) == np.sign(y[active])).mean(),
            positive[truth].mean(),
            (~positive[~truth]).mean(),
            ((delta > 0) + 0.5 * (delta == 0)).mean(),
            score.mean(),
        ]
    )


def report(raw, meta):
    required = np.stack(
        [raw["panel"], raw["time"].astype(str), raw["owner"].astype(str), raw["focus"]], axis=1
    )
    if not np.array_equal(meta["pairs"][:, :4], required):
        raise ValueError("different order panel")
    target, rival, stock = meta["features"].T

    def ix(k):
        j = raw["action"][:, p.SLOTS.index(k)]
        if np.any(j < 0):
            raise ValueError("missing counterfactual")
        return raw["sizes"].cumsum() - raw["sizes"] + j

    first, second = ix("ahead"), ix("compete")
    y = raw["truth"][first, 0].astype(float) - raw["truth"][second, 0]
    guesses = raw["forecasts"][:, first, 0].astype(float) - raw["forecasts"][:, second, 0]
    physical = np.divide(rival - stock, target, out=np.zeros_like(target), where=target > 0).clip(
        0, 1
    )
    controls = {
        "no_effect": np.zeros_like(y),
        "full_effect": np.ones_like(y),
        "shared_material": physical,
    }
    results = {k: metrics(y, score) for k, score in controls.items()}
    for name, score in zip(raw["policies"], guesses, strict=True):
        results[name] = metrics(y, score)

    def rows(z):
        labels = ("mae", "large_mae", "sign", "sensitivity", "specificity", "auc", "mean_estimate")
        return {k: dict(zip(labels, v.round(7).tolist(), strict=True)) for k, v in z.items()}

    return dict(
        cases=len(y),
        greater=int((y > MATERIAL).sum()),
        worse=int((y < -MATERIAL).sum()),
        zero=int((np.abs(y) <= p.EPS).sum()),
        both=int(((target > 0) & (rival > 0)).sum()),
        actual=r.summarize(y),
        mean=rows(r.pool_seeds(results)),
        individual=rows(results),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    meta = inputs(args.path)
    result = report(r.arrays(args.out / "supplies.npz"), meta)
    with (args.out / "priority.npz").open("xb") as f:
        np.savez_compressed(f, **meta)
    r.write(args.out / "priority.json", result)
