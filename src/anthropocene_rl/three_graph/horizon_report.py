"""Rescore frozen, short and multi-horizon economic forecasts on the same realized orders."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import harvest_probe as harvest
from . import harvest_report as z
from . import herd_probe as herd
from . import herd_report as expert
from . import horizon_data as data
from . import horizon_probe as net
from . import opportunity_probe as p
from . import opportunity_report as r
from . import transfer_report as tr
from .landscape_controls import fit_ridge
from .landscape_report import checksum, matches
from .opportunity_baselines import Controls, matrices

N = len(data.ORDERS)
C = len(data.CONTEXTS)
T = len(data.TIMES)
J = {k: i for i, k in enumerate(data.MEASURES)}
OBJECTIVES = ("complete", "people", "consumed", "receipts")
IRREGULAR = [j for j, k in enumerate(data.ORDERS) if k.startswith("mixed")]
PAIR = {
    "herd": ("herd", "farm"),
    "fish": ("fish", "farm"),
    "gather": ("gather", "farm"),
    "expand": ("expand", "farm"),
    "remote": ("herd_away", "herd"),
    "breed": ("breed", "herd"),
    "cull": ("cull", "herd"),
    "buy": ("buy", "herd"),
    "sell": ("sell", "herd"),
    "traction": ("farm_traction", "farm"),
    "draft": ("herd_traction", "herd"),
    "builders": ("builders", "farm"),
    "weir": ("weir", "farm"),
    "order": ("weir", "builders"),
}


def price(y):
    return y[..., J["received"]] - 0.75 * y[..., J["paid"]] + 0.25 * y[..., J["farmTools"]]


def physical(cases):
    n = len(cases)
    return dict(
        truth=torch.stack([q.truth for q in cases]).reshape(n, C, N, data.BIDS, T, len(J)).numpy(),
        native=torch.stack([q.native for q in cases]).numpy(),
        population=np.array([q.opening_population for q in cases]),
        species=np.asarray([q.kind for q in cases]),
        days=np.array([q.row.view.scheduled_days for q in cases]),
        orders=np.asarray(data.ORDERS),
        continuations=np.asarray(data.CONTEXTS),
        times=np.asarray(data.TIMES),
        fields=np.asarray(data.MEASURES),
    )


def controls(fit, spec, test, *, trees=True):
    train = matrices(b for b, _, _ in fit)
    y = torch.cat([q for _, q, _ in fit])
    model = Controls(train, y, spec["columns"], trees=trees)
    result = model.predict([b for b, _ in test])
    del model
    states, _, owner = train
    # Also provide the complete action-by-strategy products to a linear predictor.
    u = torch.cat([torch.cat([b.x, x], 1) for b, _, x in fit])
    w = fit_ridge(u, p.center(y, owner, len(states)), owner)
    result["linked_ridge"] = torch.cat([torch.cat([b.x, x], 1) @ w for b, x in test])
    return result


def compact(forecast):
    q = forecast.reshape(-1, C, N, data.BIDS, T, len(J)).numpy()
    return dict(
        scores=q[..., J["complete"]].mean(3),
        population_scores=q[..., J["people"]].mean(3),
        bids=price(q[..., 1, :].astype(float)).argmax(-1).astype(np.uint8),
        selections=q[..., [J[k] for k in OBJECTIVES]].mean(3).argmax(2).astype(np.uint8),
    )


@torch.inference_mode()
def predictions(path, train, test, *, trees=True):
    fit, spec, _ = net.setup(train)
    batches = net.queries(test, spec)
    # A blind observer submits exactly one ranking per opening. Evaluating
    # duplicate graphs at different offsets can break ties through rounding.
    once = [net.terms(b, spec) for b in r.blocks(net.rows(test)[::C], spec)]
    outputs = {k: compact(v) for k, v in controls(fit, spec, batches, trees=trees).items()}
    logs = {}
    for v in net.VARIANTS:
        for arm in p.ARMS:
            for seed in p.SEEDS:
                model, saved = net.load(path, arm, v, seed)
                if not matches(saved["spec"], spec):
                    raise ValueError("different normalization")
                logs[saved["tag"]] = saved["history"]
                panel = once if v == "blind" else batches
                pairs = [model.predict(b, x) for b, x in panel]
                for i, head in enumerate(("shared", "cost")):
                    values = torch.cat([q[i] for q in pairs])
                    if v == "blind":
                        values = values.reshape(len(test), data.OPTIONS, -1)
                        values = values.repeat_interleave(C, dim=0)
                    outputs[f"{arm}_{v}_{head}_{seed}"] = compact(values)
    return dict(
        policies=np.array(list(outputs)),
        **{k: np.stack([q[k] for q in outputs.values()]) for k in next(iter(outputs.values()))},
    ), logs


@torch.inference_mode()
def market_scores(path, cases):
    fit, spec, _ = harvest.training(path)
    test = r.blocks([q.original for q in cases], spec)
    forecasts, _ = z.forecasts(path, fit, spec, test)
    return {f"market_{k}": v[:, z.COLUMN["complete"]] for k, v in forecasts.items()}


@torch.inference_mode()
def herd_predictions(path, cases):
    fit, spec, _ = herd.setup(data.herd.read(path, p.SEEDS))
    batches = []
    for i, b in enumerate(r.blocks([q.row for q in cases], spec)):
        attrs = torch.tensor(
            [
                [q.row.public["rule/" + k] for k in data.herd.RULES]
                for q in cases[i * p.BATCH : (i + 1) * p.BATCH]
            ]
        )
        batches.append(herd.query((b, None, attrs), spec))
    result = {k: x.numpy() for k, x in expert.controls(fit, spec, batches).items()}
    for arm in p.ARMS:
        for v in herd.VARIANTS:
            for seed in p.SEEDS:
                m, saved = herd.load(path, arm, v, seed)
                if not matches(spec, saved["spec"]):
                    raise ValueError("different husbandry training")
                pairs = [m.predict(b, x) for b, _, x in batches]
                for i, head in enumerate(("shared", "cost")):
                    result[f"{arm}_{v}_{head}_{seed}"] = torch.cat([q[i] for q in pairs]).numpy()
    return {"herd_" + k: v for k, v in result.items()}


def herd_scores(path, cases):
    return {k: z[:, 0] for k, z in herd_predictions(path, cases).items()}


def frozen(path, cases):
    scores = market_scores(path.parent / "harvest", cases)
    print("two-turn market forecasts", flush=True)
    scores.update(herd_scores(path.parent / "herds", cases))
    return dict(
        frozen=np.array(list(scores)),
        short=np.stack([x.reshape(-1, N, data.BIDS).mean(-1) for x in scores.values()]),
    )


def audit(raw):
    n = len(raw["population"])
    m = len(raw["policies"])
    for k, names in (
        ("fields", data.MEASURES),
        ("orders", data.ORDERS),
        ("times", data.TIMES),
        ("continuations", data.CONTEXTS),
    ):
        if tuple(raw[k]) != names:
            raise ValueError("different horizons")
    for key, shape in (
        ("truth", (n, C, N, data.BIDS, T, len(J))),
        ("native", (n, C + 1, T, len(J))),
        ("scores", (m, n, C, N, T)),
        ("population_scores", (m, n, C, N, T)),
        ("bids", (m, n, C, N)),
        ("selections", (m, n, C, T, len(OBJECTIVES))),
        ("short", (len(raw["frozen"]), n, N)),
    ):
        if raw[key].shape != shape or not np.isfinite(raw[key]).all():
            raise ValueError(f"invalid {key}")
    for k in ("policies", "frozen"):
        if len(set(raw[k])) != len(raw[k]):
            raise ValueError("repeat method")
    if (raw["population"] <= 0).any() or not np.isin(raw["days"], (91, 182)).all():
        raise ValueError("invalid opening")
    if raw["bids"].max() >= data.BIDS or raw["selections"].max() >= N:
        raise ValueError("illegal selection")
    for k, i in (("scores", 0), ("population_scores", 1)):
        np.testing.assert_array_equal(raw[k].argmax(3), raw["selections"][..., i])
        for name, v in zip(raw["policies"], raw[k], strict=True):
            if "_blind_" in name:
                np.testing.assert_array_equal(v[:, 0], v[:, 1])
    for k in ("bids", "selections"):
        for name, v in zip(raw["policies"], raw[k], strict=True):
            if "_blind_" in name:
                np.testing.assert_array_equal(v[:, 0], v[:, 1])
    x = raw["truth"]
    if not (x[..., 0, :] == x[:, 0:1, :, 0:1, 0, :]).all():
        raise ValueError("future effect at opening")
    np.testing.assert_allclose(
        x[..., J["complete"]],
        x[..., J["lake"]] + x[..., J["marine"]] + x[..., J["local"]],
        rtol=2e-6,
        atol=1e-5,
    )
    opening = raw["native"][:, :, 0, :]
    if not (opening == opening[:, :1]).all():
        raise ValueError("unequal native action")


def table(names, items):
    values = {k: v.reshape(len(names), -1).mean(1) for k, v in items.items()}
    models = dict(zip(names, np.stack(list(values.values()), axis=1), strict=True))
    return dict(
        mean=expert.rows(r.pool_seeds(models), values), individual=expert.rows(models, values)
    )


def contrasting(y, f, names):
    """A fully matched change of employment or expenditure, averaged over prices."""

    def delta(x, i, j):
        return x[..., data.ORDERS.index(i), :] - x[..., data.ORDERS.index(j), :]

    result = {}
    for k, (i, j) in PAIR.items():
        truth = delta(y[..., J["complete"]], i, j)
        pred = delta(f, i, j)
        end = truth[:, :, -1]
        early = truth[:, :, 1]
        active = abs(end) > 1
        shifted = (abs(early) > 1) & active & (end * early < 0)
        changed = active.all(1) & (end[:, 0] * end[:, 1] < 0)
        right = np.sign(pred[..., -1]) == np.sign(end)
        items = dict(mae=abs(pred[..., -1] - end))
        if active.any():
            items["sign"] = right[:, active]
        if shifted.any():
            items["on_reversal"] = right[:, shifted]
        if changed.any():
            items["both"] = right[:, changed].all(-1)
        quantities = {
            name: delta(y[..., c], i, j).mean(0).round(5).tolist() for name, c in J.items()
        }
        result[k] = dict(
            means=quantities,
            positive=int((end > 1).sum()),
            negative=int((end < -1).sum()),
            reversed=int(shifted.sum()),
            changed=int(changed.sum()),
            zero_mae=expert.stats(abs(end)),
            **table(names, items),
        )
    return result


def maxima(raw, y):
    units = raw["population"][:, None]
    result = {}
    for i, t in enumerate(data.TIMES):
        native = raw["native"][:, :C, i].astype(float)
        auto = raw["native"][:, C, i].astype(float)
        book = {}
        for k in (*OBJECTIVES, "animals", "slaughter", "missing"):
            values = y[:, :, :, i, J[k]]
            high = values.max(-1) if k != "missing" else values.min(-1)
            sign = -1 if k == "missing" else 1
            opening = native[..., J[k]]
            continuing = auto[:, None, J[k]]
            book[k] = dict(
                menu=expert.stats(high / units),
                uniform=expert.stats(values.mean(-1) / units),
                native=expert.stats(opening / units),
                automated=expert.stats(continuing / units),
                native_ahead=int((sign * (opening - high) > 1e-4).sum()),
                automatic_ahead=int((sign * (continuing - high) > 1e-4).sum()),
            )
        result[t] = book
    return result


def delayed(y, units):
    """Best action with first or second horizon knowledge, allowing every exact tie."""
    result = {}
    for outcome in OBJECTIVES:
        q = y[..., J[outcome]]
        final = q[..., -1]
        best = final.max(-1)
        available = final.mean(1).max(-1)
        curve = {}
        for j, t in enumerate(data.TIMES[:-1]):
            z = q[..., j]
            still_good = np.where(z >= z.max(-1, keepdims=True) - 1e-4, final, -np.inf)
            gap = best - still_good.max(-1)
            curve[t] = dict(
                changed=int((gap > 1e-4).sum()),
                material=int((gap > 1).sum()),
                per_person=expert.stats(gap / units),
            )
        minimum = best.mean(1) - available
        result[outcome] = dict(
            horizons=curve,
            information_floor=expert.stats(minimum / units[:, 0]),
            changes=int((minimum > 1e-4).sum()),
            above_one=int((minimum > 1).sum()),
            best_static=expert.stats(best / units)
            - round(float((final / units[..., None]).mean((0, 1)).max()), 6),
        )
    return result


def food_scores(names, scores, y, units):
    value = y[..., J["complete"]]
    late = value[..., -1]
    z = scores[..., -1]
    order = np.argsort(-z, kind="stable", axis=-1)
    choice = order[..., 0]
    top = np.take_along_axis(np.broadcast_to(late, z.shape), order[..., :3], axis=-1).max(-1)
    regret = tr.regret(late, choice) / units
    items = dict(
        end=regret,
        land=regret[:, :, 0],
        water=regret[:, :, 1],
        shortlist=(late.max(-1) - top) / units,
        use_early=tr.regret(late, scores[..., 1].argmax(-1)) / units,
        mixed=tr.regret(late[..., IRREGULAR], z[..., IRREGULAR].argmax(-1)) / units,
        staff=tr.regret(late[..., :4], z[..., :4].argmax(-1)) / units,
    )
    for j, t in enumerate(data.TIMES[:-1]):
        items[t] = tr.regret(value[..., j], scores[..., j].argmax(-1)) / units
    for k in ("people", "consumed", "animals", "slaughter", "missing", "receipts"):
        items["chosen_" + k] = tr.take(y[..., -1, J[k]], choice) / units
    return table(names, items)


def extra_scores(raw, y, units):
    names = list(raw["policies"])
    bids = price(raw["truth"][..., 1, :].astype(float))
    items = dict(bid=tr.regret(bids, raw["bids"]))
    for i, k in enumerate(OBJECTIVES):
        selected = raw["selections"][..., -1, i]
        result = y[..., -1, J[k]]
        items[k + "_gap"] = tr.regret(result, selected) / units
        items[k + "_early"] = tr.regret(result, raw["selections"][..., 1, i]) / units
        for consequence in ("people", "animals", "slaughter", "complete"):
            items[k + "_with_" + consequence] = (
                tr.take(y[..., -1, J[consequence]], selected) / units
            )
    return table(names, items)


def report(raw):
    audit(raw)
    y = raw["truth"].astype(float).mean(3)
    n = len(y)
    units = raw["population"][:, None]
    names = [*raw["policies"], *raw["frozen"]]
    frozen = np.broadcast_to(raw["short"][:, :, None, :, None], (len(raw["frozen"]), n, C, N, T))
    scores = np.concatenate([raw["scores"], frozen]).astype(float)
    actual = y[..., J["complete"]]
    prices = price(raw["truth"][..., 1, :].astype(float))
    ref = dict(
        openings=n,
        branches=n * C * N * data.BIDS,
        calendar={str(d): int((raw["days"] == d).sum()) for d in (91, 182)},
        order_frequency={
            k: int((actual[..., -1].argmax(-1) == i).sum()) for i, k in enumerate(data.ORDERS)
        },
        active_bid=int((np.ptp(prices, axis=-1) > 1e-4).sum()),
        uniform_bid=expert.stats(prices.max(-1) - prices.mean(-1)),
        no_trade=expert.stats(prices.max(-1) - prices[..., 0]),
        extinction=int((raw["truth"][..., -1, J["people"]] == 0).sum()),
        weirs=int(
            (raw["truth"][:, 0, data.ORDERS.index("weir"), 0, 0, J["construction"]] > 1e-6).sum()
        ),
        acquisition_by_horizon=[
            int((raw["truth"][:, 0, data.ORDERS.index("buy"), 0, j, J["purchase"]] > 0).sum())
            for j in range(T)
        ],
    )
    sections = {}
    familiar = np.isin(raw["species"], data.herd.SINGLE[:3])
    for key, keep in (("all", np.ones(n, bool)), ("familiar", familiar), ("new", ~familiar)):
        if keep.any():
            sections[key] = food_scores(names, scores[:, keep], y[keep], units[keep])
    return dict(
        reference=ref,
        limits=maxima(raw, y),
        delay=delayed(y, units),
        selectors=sections,
        other=extra_scores(raw, y, units),
        effects=contrasting(y, scores, names),
    )


def run(path, out):
    cases = data.read(path, [83])
    raw = physical(cases)
    raw.update(frozen(path, cases))
    print("herd panel transferred", flush=True)
    extra, training = predictions(path, data.read(path, p.SEEDS), cases)
    raw.update(extra)
    doc = report(raw)
    doc.update(
        training=training,
        sha256={str(s): checksum(path / f"{s}.jsonl.gz") for s in (*p.SEEDS, 83)},
    )
    with (out / "horizon.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "horizon.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
