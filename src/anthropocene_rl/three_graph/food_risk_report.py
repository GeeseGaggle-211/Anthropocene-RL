"""Real consumption, delivered food, and the price of knowing the next ask."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import food_risk as q
from . import inventory_report as inv
from . import landscape_report as r

p = inv.p
FIELDS = (
    "initial",
    "people",
    "consumed",
    "starvation",
    "imports",
    "paid",
    "deliveries",
    "closingFood",
    "mastery",
    "deaths",
    "slaughter",
    "required",
    "firstPeople",
    "firstFood",
    "harvest",
    "sites",
    "wood",
)
J = {k: i for i, k in enumerate(FIELDS)}
MODE_ID = {k: i for i, k in enumerate(q.MODES)}
BANDS = ("low", "middle", "ample")
METRICS = ("consumption", "net", "population")


def value(y, receipt, stock):
    def get(k):
        if k == "paid":
            return receipt.get("2/exports/Wood", 0.0)
        if k == "wood":
            return stock
        return y[k]

    return [get(k) for k in FIELDS]


def unpack(record, direct, *, methods=q.mix.METHODS):
    view = q.c.Observation.decode(record["view"])
    orders = record["requests"]
    expanded, groups, multiple = q.expand(view, orders)
    if not (
        math.isclose(multiple, q.STOCK[record["t"] % len(BANDS)], rel_tol=1.0e-6)
        and groups == record["expansion"]
        and q.c.pc.signature(expanded) == record["signature"]
    ):
        raise ValueError("different physical price query")
    outputs = record["outcomes"]
    q.verify(outputs, expanded, groups)
    native = []
    labels = []
    stock = p.c.positions(view)
    wood = sum(x["Wood"] for x in stock.values())
    for side in outputs:
        native.append(value(side["native"], side["outcomes"][0], wood))
        actual = [
            value(y, v, wood) for y, v in zip(side["labels"], side["outcomes"][1:], strict=True)
        ]
        labels.append(np.array(actual)[np.asarray(groups)])
    if direct:
        if set(record["traces"]) != set(methods):
            raise ValueError("missing policy")
        ids = [record["traces"][k]["index"] for k in methods]
    else:
        ids = record["index"]
        if q.publish(record, None, False) != {"index": ids, "requests": orders}:
            raise ValueError("changed exploration")
    if set(ids) != set(range(len(orders))):
        raise ValueError("mismatched alternatives")
    chosen = np.stack(labels, axis=2)[ids]  # proposer x intervention x ask x field
    details = []
    for a in orders:
        terms = {x["Good"] for h, x in p.c.policies(a)}
        details.append([bool(a["plans"]), "Food" in terms, "Wood" in terms])
    tagged = dict(
        truth=chosen,
        native=np.array(native),
        gates=np.array(details)[ids],
        panel=outputs[0]["panel"],
        species=outputs[0]["species"],
        unique=len(expanded),
    )
    if direct:
        return tagged, None
    # Supervision and the seller ask are never visible to the forecast
    # path. Rebind the exact request catalog, then zero every outcome.
    example = p.net.ldata.decode(
        dict(
            view=record["view"],
            t=record["t"],
            requests=expanded,
            native=outputs[0]["native"],
            labels=outputs[0]["labels"],
        )
    )
    for a, program in zip(example.flat, expanded, strict=True):
        for i, v in enumerate(p.exposure(program, stock)):
            a[f"public-price/{i}"] = v
    select = np.array(groups).ravel()
    clean = replace(
        example,
        flat=[example.flat[i] for i in select],
        links=[example.links[i] for i in select],
        y=torch.zeros(len(select), len(p.FIELDS)),
        native=torch.zeros(len(p.FIELDS)),
        counts=q.Counter(),
    )
    return tagged, p.Market(clean, "Food", "", ids, details, len(expanded), [], "")


def pack(path, direct, roots=q.ROOTS, *, methods=q.mix.METHODS):
    raw = []
    examples = []
    hashes = {}
    files = sorted(path.glob(("fresh" if direct else "orders") + "-??-??.gz"))
    for f in files:
        start, count = map(int, f.stem.split("-")[1:])
        if start * len(BANDS) != len(raw):
            raise ValueError("overlapping opening")
        with gzip.open(f, "rt") as stream:
            for _ in range(count * len(BANDS)):
                v = json.loads(next(stream))
                if v["t"] != len(raw) or v["owner"] != 2:
                    raise ValueError("misaligned observations")
                if len(raw) % len(BANDS) == 0:
                    print("root", len(raw) // len(BANDS), flush=True)
                a, b = unpack(v, direct, methods=methods)
                raw.append(a)
                if b is not None:
                    examples.append(b)
            if stream.readline():
                raise ValueError("extra openings")
        hashes[f.name] = r.checksum(f)
    if len(raw) != roots * len(BANDS):
        raise ValueError("missing stock siblings")
    z = {}
    for k in raw[0]:
        values = np.stack([x[k] for x in raw])
        z[k] = values.reshape(roots, len(BANDS), *values.shape[1:])
    names = methods if direct else q.c.PROFILES
    z.update(
        fields=np.array(FIELDS),
        proposers=np.array(names),
        modes=np.array(q.MODES),
        stock=np.array(q.STOCK),
        ask=np.array(q.ASK),
    )
    return z, examples, hashes


def validate(raw):
    y = raw["truth"]
    n = len(y)
    t = len(raw["proposers"])
    if (
        tuple(raw["fields"]) != FIELDS
        or tuple(raw["modes"]) != q.MODES
        or tuple(raw["stock"]) != q.STOCK
        or tuple(raw["ask"]) != q.ASK
        or not n
        or not np.isfinite(y).all()
        or not np.isfinite(raw["native"]).all()
        or y.shape != (n, len(BANDS), t, len(MODE_ID), len(q.ASK), len(J))
        or raw["gates"].shape != (*y.shape[:3], 3)
        or raw["native"].shape != (n, len(BANDS), len(q.ASK), len(J))
        or (y[..., J["initial"]] <= 0).any()
        or np.any(raw["unique"] <= 0)
    ):
        raise ValueError("missing pressure data")
    for k in ("panel", "species"):
        if np.any(raw[k] != raw[k][:, :1]):
            raise ValueError("different stock siblings")
    for k in ("firstPeople", "firstFood", "initial"):
        z = y[..., J[k]]
        if np.any(z != z[..., :1, :1]):
            raise ValueError("price response on publication day")
    managed = raw["gates"][..., 0]
    if np.any(y[..., MODE_ID["closed"], :, J["deliveries"]][managed] > 0):
        raise ValueError("invalid closure")
    repeated = y[~managed]
    if np.any(repeated != repeated[:, :1]):
        raise ValueError("uncontrolled repricing")
    if "predictions" in raw:
        expected = (len(raw["methods"]), *y.shape[:4], len(inv.TARGETS))
        if raw["predictions"].shape != expected or not np.isfinite(raw["predictions"]).all():
            raise ValueError("unexpected forecast")
        if tuple(raw["proposers"]) != q.c.PROFILES:
            raise ValueError("incorrect forecast set")


def outcome(y, metric, forecast=False):
    if forecast:
        if metric == "population":
            return y[..., inv.P["people"]]
        eaten = y[..., inv.P["consumed"]]
        paid = y[..., inv.P["paid"]]
    else:
        if metric == "population":
            return y[..., J["people"]] / y[..., J["initial"]]
        eaten = y[..., J["consumed"]]
        paid = y[..., J["paid"]]
    if metric == "consumption":
        return eaten
    if metric == "net":
        return eaten - 0.25 * paid
    raise ValueError("unrecognized metric")


def ceilings(y):
    # y has [decision, proposer, mode, ask]. A blind price cannot vary by ask.
    mean = y.mean(-1)
    within = mean.max(-1)
    full = mean.max((1, 2))
    return dict(
        within=within,
        whole=full,
        hidden_within=y.max(2).mean(-1) - within,
        hidden_whole=y.max((1, 2)).mean(-1) - full,
        optimism=full - mean[:, :, MODE_ID["original"]].max(1),
        strong_only=full - mean[:, :, MODE_ID["strong"]].max(1),
        uniform=full - mean.mean((1, 2)),
    )


def performances(y, scores):
    from .inventory_report import tied_pick

    mean = y.mean(-1)
    if scores.shape != mean.shape:
        raise ValueError("seller-dependent selection")
    within = mean.max(-1) - np.take_along_axis(mean, scores.argmax(-1)[..., None], -1)[..., 0]

    def pick(a, b):
        actual = a.reshape(len(y), -1)
        return actual.max(1) - actual[np.arange(len(y)), b.reshape(len(y), -1).argmax(1)]

    j = MODE_ID["strong"]
    all_prices = mean.reshape(len(mean), -1)
    return dict(
        within=within,
        whole=pick(mean, scores),
        strong=pick(mean[:, :, j], scores[:, :, j]),
        tied_within=mean.max(-1) - tied_pick(mean, scores),
        tied_whole=all_prices.max(1) - tied_pick(all_prices, scores.reshape(len(mean), -1)),
        tied_strong=mean[:, :, j].max(1) - tied_pick(mean[:, :, j], scores[:, :, j]),
    )


def summary(y):
    values = {k: r.summarize(y[..., j]) for k, j in J.items() if k not in ("wood", "initial")}
    values.update(
        trades=int((y[..., J["deliveries"]] > 0).sum()),
        programs=int(y[..., J["initial"]].size),
        fraction=r.summarize(y[..., J["people"]] / y[..., J["initial"]]),
        burden=r.summarize(outcome(y, "net")),
    )
    return values


def effects(y):
    alt = {}
    for m, j in MODE_ID.items():
        x = y[..., j, :, :]
        ref = y[..., MODE_ID["closed"], :, :]
        d = x - ref
        got = x[..., J["imports"]] > 1.0e-6
        diff = d[..., J["consumed"]]
        alt[m] = dict(
            **summary(x),
            extra_consumption=r.summarize(diff),
            more_food=int((diff > 1.0e-6).sum()),
            less_food=int((diff < -1.0e-6).sum()),
            traded_no_consumption_change=int((got & (abs(diff) <= 1.0e-6)).sum()),
            people_gained=int((d[..., J["people"]] > 0).sum()),
            people_lost=int((d[..., J["people"]] < 0).sum()),
            extra_people=r.summarize(d[..., J["people"]]),
            extra_skills=r.summarize(d[..., J["mastery"]]),
        )
    return alt


def quality(y, raw, metric, mask):
    truth = outcome(y, metric)
    z = ceilings(truth)
    blind = truth.mean(-1)
    spread = np.ptp(blind, axis=-1) > 1.0e-5
    common = dict(
        **{k: r.summarize(v) for k, v in z.items()},
        changed=int(spread.sum()),
        hidden=int((z["hidden_within"] > 1.0e-5).sum()),
        fixed={m: r.summarize(z["within"] - blind[:, :, j]) for m, j in MODE_ID.items()},
    )
    if "predictions" not in raw:
        return common
    errors = {}
    for name, b in zip(raw["methods"].tolist(), raw["predictions"], strict=True):
        selected = b.reshape(-1, *b.shape[2:])[mask]
        errors[name] = performances(truth, outcome(selected, metric, True))
    pooled = {
        k: r.pool_seeds({t: v[k] for t, v in errors.items()}) for k in next(iter(errors.values()))
    }
    common["methods"] = {
        name: dict(
            **{k: r.summarize(d[name]) for k, d in pooled.items()},
            sensitive=r.summarize(pooled["within"][name][spread]),
        )
        for name in pooled["within"]
    }
    common["individual"] = {k: {a: r.summarize(b) for a, b in x.items()} for k, x in errors.items()}
    return common


def tables(raw):
    validate(raw)
    n = len(raw["truth"])
    y = raw["truth"].reshape(-1, *raw["truth"].shape[2:])
    gate = raw["gates"].reshape(-1, *raw["gates"].shape[2:])
    base = raw["native"].reshape(-1, *raw["native"].shape[2:])
    result = {}
    level = np.tile(np.arange(len(BANDS)), n)
    masks = {"all": np.ones(len(level), bool), **{k: level == i for i, k in enumerate(BANDS)}}
    for key, mask in masks.items():
        offers = y[mask]
        treated = gate[mask]
        outcome_by_proposer = dict(
            zip(raw["proposers"].tolist(), offers.transpose(1, 0, 2, 3, 4), strict=True)
        )
        managed = treated[..., 0]
        effective = (
            offers[..., MODE_ID["strong"], :, J["consumed"]].mean(-1)
            - offers[..., MODE_ID["closed"], :, J["consumed"]].mean(-1)
            > 1.0e-5
        )
        gave = treated[..., 1] & treated[..., 2]
        pooled = r.pool_seeds(outcome_by_proposer)
        # Average rates over the two starts, retain the exact number of
        # events on each original draw in the separate opening totals.
        strategies = {}
        for name in pooled:
            starts = [name] if name in outcome_by_proposer else [name + "_73", name + "_79"]
            items = np.concatenate([outcome_by_proposer[k] for k in starts], 0)
            strategies[name] = {
                k: summary(items[:, MODE_ID[k]]) for k in ("original", "both", "closed", "strong")
            }
            strategies[name]["possible"] = {
                metric: r.summarize(outcome(items, metric).mean(-1).max(-1)) for metric in METRICS
            }
        result[key] = dict(
            roots=n,
            decisions=int(mask.sum()),
            managed=int(managed.sum()),
            published_pair=int(gave.sum()),
            strong_beats_closed=int(effective.sum()),
            without_both=int((effective & ~gave).sum()),
            native=summary(base[mask]),
            effects=effects(offers),
            strategies=strategies,
            by_ask={str(ask): effects(offers[..., j : j + 1, :]) for j, ask in enumerate(q.ASK)},
            performance={m: quality(offers, raw, m, mask) for m in METRICS},
        )
    return result


def run(path, out, direct):
    name = "risk-fresh" if direct else "risk"
    z, examples, hashes = pack(path, direct)
    trained = {}
    if not direct:
        fit = path.parent / "units"
        train, spec, _ = p.fitting(fit)
        scores, trained = inv.score(fit, train, spec, examples, modes=q.MODES)
        pred = scores["predictions"]
        scores["predictions"] = pred.reshape(len(pred), q.ROOTS, len(BANDS), *pred.shape[2:])
        z.update(scores)
        for s in p.net.d.TRAINING:
            for file in (p.c.file(fit, s, False), p.c.source(fit, s, False)):
                hashes[file.name] = r.checksum(file)
    else:
        ref = inv.p.net.d.TRAINING
        if len(ref) != 2:
            raise ValueError("different policy pairing")
        with np.load(out / "risk.npz", allow_pickle=False) as old:
            for key in ("panel", "species", "native", "stock", "ask"):
                np.testing.assert_array_equal(old[key], z[key])
    doc = dict(groups=tables(z), sha256=hashes, training=trained)
    with (out / (name + ".npz")).open("xb") as f:
        np.savez_compressed(f, **z)
    r.write(out / (name + ".json"), doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out, args.direct)
