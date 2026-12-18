"""Compare delivery, competing input uses and food costs on the same native menus."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from . import landscape_data as data
from . import landscape_report as lr
from . import opportunity_data as d
from . import opportunity_report as r
from . import supply_probe as p
from .landscape_controls import Controls

EPS = p.EPS


def pack(trials, pred):
    constraints = defaultdict(Counter)
    for t in trials:
        constraints[t.focus].update(t.constraints)
    scores = torch.stack(list(pred.values()))
    if not scores.isfinite().all():
        raise ValueError("invalid forecasts")
    return dict(
        fields=np.array(p.FIELDS),
        policies=np.array(list(pred)),
        truth=torch.cat([t.row.y for t in trials]).numpy(),
        sizes=np.array([len(t.row.y) for t in trials]),
        panel=np.array([t.shape for t in trials]),
        owner=np.array([t.owner for t in trials]),
        time=np.array([t.row.t for t in trials]),
        focus=np.array([t.focus for t in trials]),
        stock=np.array([t.opening for t in trials]),
        slots=np.array(p.SLOTS),
        action=np.array([[t.slots.get(k, -1) for k in p.SLOTS] for t in trials]),
        forecasts=scores[:, :, [0, 4, 5]].numpy(),
    ), dict(constraints)


def interventions(raw):
    y = raw["truth"].astype(float)
    n = raw["sizes"]
    start = n.cumsum() - n
    j = raw["action"]
    if not ((j[:, : len(p.c.COMMON)] >= 0).all() and (j < n[:, None]).all()):
        raise ValueError("missing common intervention")
    actual = y[start[:, None] + j]
    actual[j < 0] = np.nan
    fill = actual[:, :, 0]
    outcomes = {}
    by_project = {}
    for label in sorted(set(raw["focus"])):
        mask = raw["focus"] == label
        ref = fill[mask]
        stock = raw["stock"][mask]
        by_project[label] = dict(
            decisions=int(mask.sum()),
            closed=int((np.nanmax(ref, 1) <= EPS).sum()),
            available_material=int((stock[:, 0] > EPS).sum()),
            available_tools=int((stock[:, 1] + 4 * stock[:, 2] > EPS).sum()),
            direct=r.summarize(ref[:, 0]),
            complete=r.summarize(ref[:, 7]),
            maximum=r.summarize(np.nanmax(ref, 1)),
            positive=int((ref[:, 7] > EPS).sum()),
        )
    for j, k in enumerate(p.SLOTS):
        valid = np.isfinite(fill[:, j])
        outcomes[k] = dict(
            decisions=int(valid.sum()),
            delivered=int((fill[:, j] > EPS).sum()),
            full=int((fill[:, j] >= 1 - EPS).sum()),
            **{
                name: r.summarize(actual[:, j, i])
                for i, name in enumerate(p.FIELDS)
                if name != "delivered"
            },
        )
    cells = fill[:, :8]
    changes = {}
    construction = np.isin(raw["focus"], p.c.CAPITAL)
    masks = dict(all=np.ones(len(n), bool), construction=construction, equipment=~construction)
    for label, mask in masks.items():
        effects = {}

        def compare(a, b, mask=mask):
            delta = (a - b)[mask]
            delta = delta[np.isfinite(delta)]
            return dict(
                n=delta.size,
                average=r.summarize(delta),
                improved=int((delta > EPS).sum()),
                worse=int((delta < -EPS).sum()),
            )

        for b, k in enumerate(["tools", "materials", "extraction"]):
            lo = np.array([i for i in range(8) if not i & (1 << b)])
            effects[k] = compare(cells[:, lo + (1 << b)], cells[:, lo])
            effects[k + "_last"] = compare(cells[:, 7], cells[:, 7 - (1 << b)])
        for k in ["reversed", "excess", "low", "high", "compete", "ahead", "divide"]:
            effects[k + "_vs_complete"] = compare(fill[:, p.SLOTS.index(k)], cells[:, 7])
        effects["before_vs_after"] = compare(
            fill[:, p.SLOTS.index("ahead")], fill[:, p.SLOTS.index("compete")]
        )
        changes[label] = effects
    return dict(scripts=outcomes, projects=by_project, effects=changes)


def score(raw):
    n = raw["sizes"]
    start = n.cumsum() - n
    panels = np.split(raw["truth"].astype(float), start[1:])
    estimates = np.split(raw["forecasts"].astype(float), start[1:], 1)
    metrics = []
    oracles = []
    for i, (y, q) in enumerate(zip(panels, estimates, strict=True)):
        supply = y[:, 0]
        food = y[:, 4]
        best = supply.max()
        acceptable = supply >= 0.9 * best - EPS
        attainable = food[acceptable].max()
        order = np.argsort(-q[:, :, 0], axis=1, kind="stable")
        choice = order[:, 0]
        loss = best - supply[choice]
        err = q[:, :, 0] - supply
        short = supply[order[:, :3]].max(1)
        # A relative score is free to choose its own offset. A two-stage
        # selector only needs the range and differences within this slate.
        bound = q[:, :, 0].max(1) - 0.1 * np.ptp(q[:, :, 0], axis=1)
        close = q[:, :, 0] >= bound[:, None] - EPS
        cheap = np.where(close, q[:, :, 1], -np.inf).argmax(1)
        ok = acceptable[cheap]
        compete = raw["action"][i, p.SLOTS.index("compete")]
        before = raw["action"][i, p.SLOTS.index("ahead")]
        sign = np.full(len(choice), np.nan)
        if min(compete, before) >= 0 and abs(supply[compete] - supply[before]) > 0.05:
            sign = (
                np.sign(q[:, compete, 0] - q[:, before, 0])
                == np.sign(supply[compete] - supply[before])
            ).astype(float)
        food_pick = q[:, :, 1].argmax(1)
        metrics.append(
            dict(
                fill=supply[choice],
                gap=loss,
                top3=best - short,
                mae=np.abs(err - err.mean(1, keepdims=True)).mean(1),
                positive=(supply[choice] > EPS).astype(float),
                reach=acceptable[choice].astype(float),
                first_food=food[choice],
                people=y[choice, 6],
                shortfall=y[choice, 7],
                extra_bidirectional=sign,
                food_gap=food.max() - food[food_pick],
                cheap_fill=supply[cheap],
                cheap_reach=ok.astype(float),
                cheap_food=food[cheap],
                cheap_lost_when_met=np.where(ok, attainable - food[cheap], np.nan),
            )
        )
        oracles.append(
            dict(
                maximum=best,
                uniform=supply.mean(),
                random3=r.chance_gap(supply, min(3, len(supply))),
                near_food=attainable,
                unconstrained=food.max(),
                necessary_cost=food.max() - attainable,
                active=best > EPS,
                stable=int(best >= 1 - EPS),
                separable=np.isfinite(sign[0]),
            )
        )
    detail = {k: np.array([m[k] for m in oracles]) for k in oracles[0]}
    trace = np.array([[m[k] for k in metrics[0]] for m in metrics]).transpose(2, 0, 1)
    per = dict(zip(raw["policies"], trace, strict=True))
    pooled = r.pool_seeds(per)

    def stats(a, mask):
        return {k: r.summarize(w) for k, w in zip(metrics[0], a[mask].T, strict=True)}

    groups = dict(
        all=np.ones(len(n), bool),
        active=detail["active"],
        capital=np.isin(raw["focus"], p.c.CAPITAL),
        equipment=~np.isin(raw["focus"], p.c.CAPITAL),
        **{k: raw["panel"] == k for k in data.SHAPES},
    )
    return dict(
        groups={
            name: dict(
                decisions=int(mask.sum()),
                actions=int(n[mask].sum()),
                active=int(detail["active"][mask].sum()),
                full=int(detail["stable"][mask].sum()),
                competing=int(detail["separable"][mask].sum()),
                reference={
                    k: r.summarize(v[mask])
                    for k, v in detail.items()
                    if k not in ("active", "stable", "separable")
                },
                mean={k: stats(v, mask) for k, v in pooled.items()},
            )
            for name, mask in groups.items()
        },
        individual={k: stats(v, groups["all"]) for k, v in per.items()},
    )


def initial_shortages(path):
    """Public opening stocks and request order in the direct policy study."""
    counts = defaultdict(Counter)
    for seed, shape in data.HELD:
        with gzip.open(path / f"direct-{shape}.gz", "rt") as f:
            for ref, line in zip(data.read(path, seed, shape), f, strict=True):
                requests = json.loads(line)
                if requests["view_hash"] != p.signature(ref["view"]):
                    raise ValueError("unmatched initial state")
                v = data.Observation.decode(ref["view"])
                for req in requests["requests"]:
                    for plan in req["plans"]:
                        home = f"settlement:{plan['Camp']}"
                        stock = {
                            k: d.measures(v.entities[home + "/account/" + k])["balance"]
                            for k in ("HousingMaterial", "Tools", "HandTools")
                        }
                        roles = {z["Role"]: z["Population"] for z in plan["Intent"]["Assignments"]}
                        order = [z["Good"] for z in plan["Work"]]
                        for j, good in enumerate(order):
                            if good not in p.c.GOODS:
                                continue
                            counts[good].update(
                                requests=1,
                                builder=int(roles.get("Builder", 0) > 0),
                                tools=int(stock["HandTools"] + 4 * stock["Tools"] > EPS),
                                material=int(stock["HousingMaterial"] > EPS),
                                requested_material=int("HousingMaterial" in order),
                                priority_material=int("HousingMaterial" in order[:j]),
                            )
    return dict(counts)


def evaluate(path, out):
    train = p.panel(path, data.FIT)
    fit, spec, _ = p.setup(train)
    test = p.panel(path, data.HELD)
    ctrl = Controls(fit, spec)
    batches = [
        b
        for b, _ in data.batches(
            [v.row for v in test], d.Registry(spec["names"]), spec["columns"], spec["acts"]
        )
    ]
    pred = ctrl.predict(batches)
    extra, history = lr.neural(path, "supplies", p.VARIANTS, spec, batches)
    pred.update(extra)
    raw, limits = pack(test, pred)
    files = [path / f"supplies-{seed}-{shape}.gz" for seed, shape in data.FIT + data.HELD]
    summary = dict(
        fit=dict(
            decisions=len(train),
            actions=sum(len(t.row.y) for t in train),
            tasks=Counter(k.focus for k in train),
        ),
        training=history,
        sha256={f.name: lr.checksum(f) for f in files},
        constraints=limits,
        initial=initial_shortages(path),
        **score(raw),
        **interventions(raw),
    )
    out.mkdir(exist_ok=True, parents=True)
    with (out / "supplies.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "supplies.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evaluate(args.path, args.out)
