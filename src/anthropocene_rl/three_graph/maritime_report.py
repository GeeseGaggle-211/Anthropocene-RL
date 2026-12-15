"""Evaluate crew choices and prices on the same fishing, farming and dairy openings."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from . import landscape_controls as lc
from . import landscape_report as lr
from . import maritime_probe as m
from . import opportunity_report as r
from .opportunity_baselines import matrices

COL = {name: i for i, name in enumerate(m.FIELDS)}
AIMS = ("complete", "food", "available", "consumed", "stock", "population")
COSTS = np.array(r.CHARGES)


def expand(data, spec):
    s, a, o = data
    # Same state information as flat. Give a linear comparator every pairing of
    # a public quantity with a labor share, price or reserve and their squares.
    cols = [k for k in spec["acts"] if k.startswith("value/") or k.endswith("/0")]
    q = lc.choose(a, spec["acts"], cols)
    terms = torch.cat([q, q.square()], 1)
    return torch.cat([a, q.square(), (s[o, :, None] * terms[:, None, :]).flatten(1)], 1)


def baselines(fit, spec, test):
    model = lc.Controls(fit, spec)
    scores = model.predict(test)
    w = lc.fit_ridge(expand(model.train, spec), model.y, model.train[-1])
    scores["full_ridge"] = expand(matrices(test), spec) @ w
    return scores


def trials(path):
    examples = []
    alt, closed, actions, flows = [], [], [], []
    with gzip.open(path / "high-83.jsonl.gz", "rt") as f:
        for row, other in zip(m.records(path, 83), map(json.loads, f), strict=True):
            if any(row[k] != other[k] for k in ("i", "mask", "market", "view", "actions")):
                raise ValueError("different supply twin")
            decision = m.decode(row)
            examples.append(decision)
            actions.append([[*q["Crew"], q["Bid"], q["Reserve"]] for q in row["actions"]])
            x = row["view"]

            def read(series, x=x, row=row):
                return m.labels(series, x["Population"], row["market"], x["skills"])

            priced = []
            facts = []
            for j, (normal, high) in enumerate(
                zip(row["outcomes"], other["comparison"], strict=True)
            ):
                if normal[0] != high[0] or (j % m.BIDS == 0 and normal != high):
                    raise ValueError("supply changed an earlier or inactive decision")
                priced.append(read(high))
                if row["closed"] is not None:
                    inactive = row["closed"][j]
                    if inactive != row["outcomes"][j // m.BIDS * m.BIDS] or inactive[1]["received"]:
                        raise ValueError("closed supply altered the no-trade outcome")
                facts.append(
                    [
                        [
                            q[k]
                            for k in (
                                "FoodReceived",
                                "FoodProduced",
                                "FishFood",
                                "offshore",
                                "stock",
                                "received",
                                "wood",
                                "TradeFood",
                                "pots",
                                "people",
                            )
                        ]
                        for q in normal
                    ]
                )
            alt.append(priced)
            closed.append(row["closed"] is not None)
            flows.append(facts)
    shape = (len(alt), m.PICKS, m.BIDS, -1)
    return examples, dict(
        high=np.array(alt, np.float32).reshape(shape),
        closed=np.array(closed),
        actions=np.array(actions).reshape(shape),
        flows=np.array(flows, np.float32).reshape(*shape[:-1], 3, -1),
        market=np.array([int(r0.public.get("market/Pots", 0.0)) for r0 in examples]),
        flags=np.array([r0.t for r0 in examples]),
        native=torch.stack([q.native for q in examples]).numpy(),
        truth=torch.stack([q.y for q in examples]).numpy().reshape(shape),
        fields=np.asarray(m.FIELDS),
    )


def value(z, pottery):
    received = np.where(
        pottery[:, None, None], z[..., COL["received_pots"]], z[..., COL["received_food"]]
    )
    return received[:, :, None, :] - COSTS[:, None] * z[..., COL["paid"]][:, :, None, :]


def choose(p, which):
    q = p.astype(float)
    if not np.isfinite(q).all() or q.shape[1:] != (m.PICKS, m.BIDS, len(m.FIELDS)):
        raise ValueError("invalid coastal forecast")
    z = q[..., [COL[k] for k in AIMS]]
    menu = z.reshape(len(p), -1, len(AIMS))
    return dict(
        best=menu.argmax(1).astype(np.uint8),
        irregular=menu[:, 4 * m.BIDS : 8 * m.BIDS].argmax(1).astype(np.uint8) + 4 * m.BIDS,
        crew=z[..., 0].mean(2).astype(np.float32),
        bid=value(q, which).argmax(-1).astype(np.uint8),
        learn=q[..., -len(m.SKILLS) :]
        .reshape(len(p), -1, len(m.SKILLS))
        .argmax(1)
        .astype(np.uint8),
    )


def mean(x):
    return r.summarize(np.asarray(x))


def by_method(names, values):
    table = np.stack(list(values.values()), axis=2)
    methods = dict(zip(names, table, strict=True))
    return {
        name: {k: mean(a) for k, a in zip(values, x.T, strict=True)}
        for name, x in r.pool_seeds(methods).items()
    }


def select(v, i):
    return np.take_along_axis(v[None], i[..., None], axis=-1)[..., 0]


def skills(raw):
    masks = raw["flags"]
    y = raw["truth"][..., COL["complete"]].astype(float).mean(-1)
    p = raw["crew"].astype(float)
    out = {}
    for j, tech in enumerate(m.SKILLS):
        zeros = np.flatnonzero((masks & (1 << j)) == 0)
        ones = zeros + (1 << j)
        if not np.array_equal(masks[ones], masks[zeros] + (1 << j)):
            raise ValueError("unmatched skill intervention")
        role = 1 if tech == "Dairying" else 2

        def delta(z, role=role, ones=ones, zeros=zeros):
            gain = z[..., role] - z[..., 0]
            return gain[..., ones] - gain[..., zeros]

        actual = delta(y)
        guess = delta(p)
        large = np.abs(actual) > 0.01
        options = raw["truth"][zeros, :, :, COL[tech]].reshape(len(zeros), -1)
        possible = options.max(-1)
        sensitive = possible > options.min(-1)
        acquired = select(options, raw["learn"][:, zeros][..., j])
        upper = possible - acquired
        out[tech] = dict(
            pairs=len(actual),
            material=int(large.sum()),
            farm_gain=mean(y[ones, 0] - y[zeros, 0]),
            alternative_gain=mean(y[ones, role] - y[zeros, role]),
            change=mean(actual),
            mae_zero=mean(abs(actual)),
            advantage=mean(actual > 0.01),
            disadvantage=mean(actual < -0.01),
            openings_with_choice=int(sensitive.sum()),
            learnable=int(possible.sum()),
            random_miss=mean(possible - options.mean(-1)),
            native_gains=int(raw["native"][zeros, COL[tech]].sum()),
            models=by_method(
                raw["policies"],
                {
                    "change": guess,
                    "mae": abs(guess - actual),
                    "sign": np.where(large, np.sign(guess) == np.sign(actual), np.nan),
                    "missed_discovery": upper,
                    "discovery_hit": np.where(sensitive, acquired, np.nan),
                },
            ),
        )
    return out


def report(raw):
    if tuple(raw["fields"]) != m.FIELDS or not np.array_equal(
        raw["flags"], np.tile(np.arange(16), m.N)
    ):
        raise ValueError("bad market labels")
    y, high = (raw[k].astype(float) for k in ("truth", "high"))
    heads = raw["policies"].tolist()
    n = len(y)
    if (
        any((raw[k] >= m.PICKS * m.BIDS).any() for k in ("best", "learn"))
        or (raw["bid"] >= m.BIDS).any()
    ):
        raise ValueError("decision exceeds budget")
    if (raw["irregular"] < 4 * m.BIDS).any() or (raw["irregular"] >= 8 * m.BIDS).any():
        raise ValueError("wrong subset")
    if not np.array_equal(y[:, :, 0], high[:, :, 0]):
        raise ValueError("supply twin has different opt out")
    food = y[..., 0].mean(-1)
    crew = raw["crew"].argmax(-1)
    a = select(food, crew)
    mixed = {}
    outcomes = {}
    for i, key in enumerate(AIMS):
        f = y[..., COL[key]].reshape(n, -1)
        best = f.max(1)
        mixed[key] = best - select(f, raw["best"][:, :, i])
        pool = f[:, 4 * m.BIDS : 8 * m.BIDS]
        mixed[key + "_irregular"] = pool.max(1) - select(f, raw["irregular"][:, :, i])
        outcomes[key] = dict(
            native=mean(raw["native"][:, COL[key]]),
            maximum=mean(best),
            random=mean(f),
            random_irregular=mean(pool.max(1) - pool.mean(1)),
        )
    mixed["crew"] = food.max(1) - a
    mixed["crew_over_half"] = mixed["crew"] > 0.5
    mixed["crew_exact"] = mixed["crew"] <= lr.EPS
    mixed["crew_gap_error"] = abs(
        (raw["crew"] - raw["crew"].mean(2, keepdims=True)) - (food - food.mean(1, keepdims=True))
    ).mean(2)
    for j, key in enumerate(m.FIELDS):
        mixed["centered_" + key] = raw["errors"][..., j]
    # Evaluate the consequences of choosing for availability, whatever the best
    # alternative for that other physical quantity would have been.
    for k, i in COL.items():
        mixed["selected_" + k] = select(
            y[..., i].reshape(n, -1), raw["best"][:, :, AIMS.index("available")]
        )
    views = {
        "all": np.ones(n, dtype=bool),
        "familiar": np.array([int(k).bit_count() <= 2 for k in raw["flags"]]),
        "novel": np.array([int(k).bit_count() > 2 for k in raw["flags"]]),
        "all_skills": raw["flags"] == 15,
        "food": raw["market"] == 0,
        "pottery": raw["market"] == 1,
    }
    choices = {}
    for name, ix in views.items():
        choices[name] = dict(
            states=int(ix.sum()),
            physical_starts=len(set(np.flatnonzero(ix) // 16)),
            native=mean(raw["native"][ix, 0]),
            maximum=mean(food[ix].max(1)),
            random=mean(food[ix].max(1) - food[ix].mean(1)),
            methods=by_method(heads, {k: v[:, ix] for k, v in mixed.items()}),
        )
    by_init = {
        k: dict(
            crew=mean(mixed["crew"][i]),
            irregular=mean(mixed["complete_irregular"][i]),
            available=mean(mixed["available"][i]),
        )
        for i, k in enumerate(heads)
        if k.endswith(("_73", "_79"))
    }
    bids = {}
    u, v = value(y, raw["market"]), value(high, raw["market"])
    for name, ix in (("Food", views["food"]), ("Pots", views["pottery"])):
        group = {}
        for j, cost in enumerate(COSTS):
            b = raw["bid"][:, ix][..., j]
            z = u[ix, :, j]
            q = v[ix, :, j]
            both = (z + q) / 2
            first, other = z.max(-1), q.max(-1)
            unavoidable = (first + other) / 2 - both.max(-1)
            metrics = {
                k: (x.max(-1) - select(x, b)).mean(2)
                for k, x in (("ordinary", z), ("expensive", q), ("excess", both))
            }
            metrics["paired"] = (metrics["ordinary"] + metrics["expensive"]) / 2
            if not np.allclose(metrics["paired"], metrics["excess"] + unavoidable.mean(-1)):
                raise ValueError("invalid information bound")
            group[str(cost)] = dict(
                roots=int(ix.sum()),
                crews=int(first.size),
                random=mean(first - z.mean(-1)),
                no_trade=mean(first - z[..., 0]),
                fixed_low=mean(first - z[..., 1]),
                fixed_high=mean(first - z[..., 2]),
                conflict=int((unavoidable > lr.EPS).sum()),
                bound=mean(unavoidable),
                paired_random=mean((first + other) / 2 - both.mean(-1)),
                paired_static=[mean((first + other) / 2 - both[..., i]) for i in range(m.BIDS)],
                methods=by_method(heads, metrics),
            )
        bids[name] = group
    transfers = {}
    for k, ix in (("food", views["food"]), ("pots", views["pottery"])):

        def effect(a, ix=ix, k=k):
            use = a[ix]
            t = use[..., COL["received_" + k]]
            paid = use[..., COL["paid"]]
            gains = {}
            for item in ("food", "available", "stock", "consumed", "population", "pots", "timber"):
                z = use[..., COL[item]]
                gains[item] = mean(z[:, :, 1:] - z[:, :, :1])
            return dict(
                traded=int((t > 0).sum()), paid=mean(paid), received=mean(t), difference=gains
            )

        transfers[k] = dict(ordinary=effect(y), expensive=effect(high))
    flows = raw["flows"]
    return dict(
        proposals=int(np.prod(y.shape[:3])),
        receipts={k: int((y[..., i] > 1e-6).sum()) for k, i in COL.items()},
        offshore_by_turn=(flows[..., 3] > lr.EPS).sum((0, 1, 2)).tolist(),
        trade_food_nonzero=int((abs(flows[..., 7]) > lr.EPS).sum()),
        closed=int(raw["closed"].sum() * m.PICKS * m.BIDS),
        transfers=transfers,
        objectives=outcomes,
        choices=choices,
        offers=bids,
        by_init=by_init,
        skills=skills(raw),
    )


@torch.inference_mode()
def run(path, out):
    train, spec, _ = m.setup(path)
    held, raw = trials(path)
    test = [
        b for b, _ in m.ld.batches(held, m.d.Registry(spec["names"]), spec["columns"], spec["acts"])
    ]
    print("openings", len(held), flush=True)
    models = baselines(train, spec, test)
    estimates, log = lr.neural(path, "coastal-market", m.cp.VARIANTS, spec, test)
    models.update(estimates)
    predictions = [outcomes(z.numpy(), raw) for z in models.values()]
    raw.update(
        policies=np.array(list(models)),
        **{k: np.stack([q[k] for q in predictions]) for k in predictions[0]},
    )
    scores = report(raw)
    scores.update(
        training=log, sha256={f.name: lr.checksum(f) for f in sorted(path.glob("*.jsonl.gz"))}
    )
    with (out / "coastal-market.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "coastal-market.json", scores)


def outcomes(z, raw):
    y = raw["truth"]
    z = z.reshape(y.shape)
    choices = choose(z, raw["market"])
    residual = z.astype(float) - y
    centered = residual - residual.mean((1, 2), keepdims=True)
    choices["errors"] = np.mean(abs(centered), axis=(1, 2)).astype(np.float32)
    return choices


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
