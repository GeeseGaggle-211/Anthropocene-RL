"""Compare slope and scale changes at one staffing, then across the entire menu."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import inventory_probe as p
from . import landscape_report as r

MODES = p.c.MODES
CHARGES = (0.25, 0.75, 1.5)
Y = {k: i for i, k in enumerate(p.FIELDS)}
# Forecasters never select on the actual supplied commodity.
TARGETS = ("received", "paid", "received_Food", "trades", "consumed", "people", "innovation")
P = {k: i for i, k in enumerate(TARGETS)}
EPS = 1.0e-5


def cases(rows, direct, methods=None):
    if direct:
        from .union_probe import METHODS

        drafts = METHODS if methods is None else methods
    else:
        drafts = p.c.u.c.PROFILES
    truth = []
    support = []
    details = []
    for market in rows:
        if len(market.ids) != len(drafts) or set(market.ids) != set(range(len(market.metadata))):
            raise ValueError("missing program")
        truth.append(market.row.y.numpy().reshape(-1, len(MODES), len(Y))[market.ids])
        support.append(np.array(market.metadata)[market.ids])
        details.append((market.goods, market.panel, market.species, market.native, market.unique))
    goods, panels, species, native, unique = zip(*details, strict=True)
    return dict(
        drafts=np.asarray(drafts),
        goods=np.array(goods),
        panels=np.array(panels),
        species=np.array(species),
        truth=np.stack(truth),
        native=np.array(native, dtype=np.float32),
        details=np.stack(support),
        unique=np.array(unique),
    )


@torch.inference_mode()
def score(path, train, spec, rows, modes=MODES):
    batches = [
        b
        for b, _ in p.net.ldata.batches(
            [x.row for x in rows], p.net.d.Registry(spec["names"]), spec["columns"], spec["acts"]
        )
    ]
    ptr = 0
    order = []
    for x in rows:
        order.append(ptr + np.array(x.ids))
        ptr += len(x.metadata)
    take = np.array(order)
    predictions = {}

    def record(k, z):
        if k in predictions or len(z) != ptr * len(modes) or not z.isfinite().all():
            raise ValueError("invalid price predictions")
        predictions[k] = z[:, [Y[j] for j in TARGETS]].numpy().reshape(ptr, len(modes), -1)[take]

    training = {}
    for view in p.REGIMES:

        def inputs(b, view=view):
            return b if view == "current" else p.strip(b, spec["price"])

        controls = r.Controls([(inputs(b), y) for b, y in train], spec)
        for k, y in controls.predict([inputs(b) for b in batches]).items():
            record(k + "_" + view, y)
        del controls
        for arm in p.net.base.ARMS:
            for seed in p.net.d.TRAINING:
                model, payload = p.net.restore(
                    path, arm, view, seed, prefix="price", network=p.Forecast
                )
                if not r.matches(payload["spec"], spec):
                    raise ValueError("changed training schema")
                name = f"{arm}_{view}_{seed}"
                training[name] = dict(
                    parameters=sum(v.numel() for v in model.parameters()), trace=payload["history"]
                )
                shared, cost = zip(*(model.predict(b) for b in batches), strict=True)
                record(name, torch.cat(cost))
                record(f"{arm}_{view}_shared_{seed}", torch.cat(shared))
                print(name, flush=True)
    return dict(
        predictions=np.stack(list(predictions.values())), methods=np.array(list(predictions))
    ), training


def describe(z):
    delivered = z[..., Y["trades"]] > 0
    return dict(
        deals=int(delivered.sum()),
        rate=r.summarize(delivered),
        volumes={
            k: round(float(z[..., Y[k]].astype(float).sum()), 6)
            for k in ("received_Food", "paid", "trades", "consumed")
        },
        **{
            k: r.summarize(z[..., Y[k]])
            for k in (*TARGETS, "acquired", "traction", "non_slaughter")
        },
    )


def opening(raw):
    y = raw["truth"]
    details = raw["details"]
    if (
        not np.isfinite(y).all()
        or not np.isfinite(details).all()
        or y.shape != (*details.shape[:2], len(MODES), len(Y))
        or details.shape[-1] != 6
        or set(raw["goods"]) - set(p.GOODS)
    ):
        raise ValueError("invalid price outcomes")
    if not np.array_equal(y[..., Y["received"]] > 0, y[..., Y["trades"]] > 0):
        raise ValueError("missing imports")
    if np.any(np.ptp(y[details[..., 0] == 0], axis=1) > EPS):
        raise ValueError("different outcome with all prices off")
    for field in ("first_people", "first_food", "first_non_slaughter"):
        if np.any(np.ptp(y[..., Y[field]], axis=-1) > EPS):
            raise ValueError("publication date leak")

    def report(z, d):
        opened = d[..., 4] > 0
        deals = z[..., Y["trades"]] > 0
        return dict(
            programs=int(d[..., 0].size),
            schedules=int(d[..., 0].sum()),
            cap=int(d[..., 1].sum()),
            food_open=int(d[..., 2].sum()),
            wood_open=int(d[..., 3].sum()),
            offered_open=int(opened.sum()),
            both_open=int((opened & (d[..., 3] > 0)).sum()),
            median_scale=round(float(np.median(d[..., 5][opened])), 5) if opened.any() else None,
            acquired=int((~deals[..., 0] & deals[..., 3]).sum()),
            lost=int((deals[..., 0] & ~deals[..., 3]).sum()),
            changed_units=int((np.ptp(z[..., Y["received"]], axis=-1) > EPS).sum()),
            changed_people=int((np.ptp(z[..., Y["people"]], axis=-1) > EPS).sum()),
            changed_consumption=int((np.ptp(z[..., Y["consumed"]], axis=-1) > EPS).sum()),
            changed_skills=int((np.ptp(z[..., Y["innovation"]], axis=-1) > EPS).sum()),
            **{k: describe(z[..., i, :]) for i, k in enumerate(MODES)},
        )

    by_good = {}
    for g in sorted(set(raw["goods"].tolist())):
        mask = raw["goods"] == g
        by_good[g] = dict(
            towns=int(mask.sum()),
            native=describe(raw["native"][mask]),
            **report(y[mask], details[mask]),
        )
    return dict(
        towns=len(y),
        unique=int(raw["unique"].sum()),
        native=describe(raw["native"]),
        totals=report(y, details),
        by_good=by_good,
        by_proposer={
            k: report(y[:, i], details[:, i]) for i, k in enumerate(raw["drafts"].tolist())
        },
    )


def tied_pick(y, u):
    """Uniform expectation on exact forecast ties along the final axis."""
    keep = u == u.max(-1, keepdims=True)
    return (y * keep).sum(-1) / keep.sum(-1)


def choices(y, u):
    """Opportunity loss in each town. Exact ties favor the earliest proposal."""
    within = np.take_along_axis(y, u.argmax(-1)[..., None], axis=-1)[..., 0]
    full = y.reshape(len(y), -1)
    whole = full[np.arange(len(y)), u.reshape(len(y), -1).argmax(1)]
    first = y[:, :, 0]
    literal = first[np.arange(len(y)), u[:, :, 0].argmax(1)]
    return dict(
        within=y.max(-1) - within,
        whole=full.max(1) - whole,
        literal=first.max(1) - literal,
        tied_within=y.max(-1) - tied_pick(y, u),
        tied_whole=full.max(1) - tied_pick(full, u.reshape(len(y), -1)),
        tied_literal=first.max(1) - tied_pick(first, u[:, :, 0]),
        value=whole,
        extra=whole - literal,
    )


def charge(raw, cost):
    prices = raw["predictions"].astype(float)
    names = raw["methods"].tolist()
    truth = raw["truth"].astype(float)
    y = truth[..., Y["received"]] - cost * truth[..., Y["paid"]]
    u = prices[..., P["received"]] - cost * prices[..., P["paid"]]
    if u.shape != (len(names), *y.shape) or not np.isfinite(u).all():
        raise ValueError("bad choice array")
    active = np.ptp(y, axis=-1) > EPS
    full = np.ptp(y.reshape(len(y), -1), axis=-1) > EPS
    loss = {k: choices(y, pred) for k, pred in zip(names, u, strict=True)}

    def summarize(z, mask):
        relevant = z["within"][mask][active[mask]]
        return dict(
            within=r.summarize(z["within"][mask]),
            on_changes=r.summarize(relevant),
            within_misses=r.summarize(relevant > EPS),
            whole=r.summarize(z["whole"][mask]),
            whole_misses=r.summarize(z["whole"][mask][full[mask]] > EPS),
            literal=r.summarize(z["literal"][mask]),
            tied_within=r.summarize(z["tied_within"][mask]),
            tied_whole=r.summarize(z["tied_whole"][mask]),
            tied_literal=r.summarize(z["tied_literal"][mask]),
            extra=r.summarize(z["extra"][mask]),
            value=r.summarize(z["value"][mask]),
        )

    pooled = {
        name: r.pool_seeds({k: z[name] for k, z in loss.items()})
        for name in next(iter(loss.values()))
    }

    def stats(mask):
        by_model = {k: summarize({m: pooled[m][k] for m in pooled}, mask) for k in pooled["within"]}
        # Pool losses within each town. For misses pool the indicators
        # after the decisions, not the logits or both losses jointly.
        for metric, which, scope in (
            ("within_misses", "within", active),
            ("whole_misses", "whole", full),
        ):
            misses = r.pool_seeds({k: (z[which] > EPS).astype(float) for k, z in loss.items()})
            for k, result in by_model.items():
                result[metric] = r.summarize(misses[k][mask][scope[mask]])
        z = y[mask]
        best = z.max(-1)
        ceiling = best.max(1)
        return dict(
            changed=int(active[mask].sum()),
            towns=int(mask.sum()),
            responsive=int(full[mask].sum()),
            literal_ceiling=r.summarize(z[..., 0].max(1)),
            ceiling=r.summarize(ceiling),
            uniform_whole=r.summarize(ceiling - z.mean((1, 2))),
            uniform_within=r.summarize(best - z.mean(2)),
            fixed={k: r.summarize(best - z[..., i]) for i, k in enumerate(MODES)},
            methods=by_model,
        )

    masks = {k: raw["goods"] == k for k in sorted(set(raw["goods"].tolist()))}
    return dict(
        overall=stats(np.ones(len(y), dtype=bool)),
        by_good={k: stats(m) for k, m in masks.items()},
        individual={k: summarize(z, slice(None)) for k, z in loss.items()},
    )


def tables(raw):
    result = opening(raw)
    if "fit_truth" in raw:
        result["fitting"] = opening({k[4:]: v for k, v in raw.items() if k.startswith("fit_")})
    if "predictions" in raw:
        truth = raw["truth"][..., [Y[k] for k in TARGETS]].astype(float)
        delta = truth - truth[:, :, :1, :]
        error = {}
        for name, pred in zip(
            raw["methods"].tolist(), raw["predictions"].astype(float), strict=True
        ):
            e = pred - pred[:, :, :1, :] - delta
            error[name] = {k: r.summarize(abs(e[:, :, 1:, j])) for k, j in P.items()}
        result.update(contrast_mae=error, charges={str(c): charge(raw, c) for c in CHARGES})
    return result


def run(path, out, direct):
    key = "inventory-fresh" if direct else "inventory"
    seeds = [83] if direct else [*p.net.d.TRAINING, 83]
    hashes = {
        file.name: r.checksum(file)
        for s in seeds
        for file in (p.c.file(path, s, direct), p.c.source(path, s, direct))
    }
    training = {}
    if not direct:
        inputs = [row for s in p.net.d.TRAINING for row in p.read(path, s)]
        fitting = cases(inputs, False)
        train, spec, _ = p.setup([v.row for v in inputs])
        del inputs
    with torch.inference_mode():
        # Direct probes only tabulate observed outcomes. Release each
        # bound catalog after use rather than retaining all action programs.
        rows = p.read(path, 83, direct=direct)
        if not direct:
            rows = list(rows)
        raw = cases(rows, direct)
        if not direct:
            device, training = score(path, train, spec, rows)
            raw.update(device)
            raw.update({"fit_" + k: v for k, v in fitting.items()})
    report = tables(raw)
    report.update(training=training, sha256=hashes)
    with (out / (key + ".npz")).open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / (key + ".json"), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out, args.direct)
