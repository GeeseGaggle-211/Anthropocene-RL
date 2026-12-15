"""Reconcile the upstream intervention and separate response estimates from allocation choices."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import textile_probe as p

x = p.x
TAG = "textile"
TOL = 1e-5
TRIALS = ("intact", "no_hand_tools")


def methods():
    yield "mean"
    for view in p.VIEWS:
        for simple in p.SIMPLE[1:]:
            yield simple + "_" + view
    for seed in p.q.SEEDS:
        for view in p.VIEWS:
            for arm in p.q.ARMS:
                for head in p.HEADS:
                    yield f"{arm}_{view}_{head}_{seed}"


def levels(data):
    order = data["request"][:, :, x.TEXTILE]
    public = data["bands"][:, :, x.f.BANDS.index("Cloth"), :2].mean(-1)
    optimistic = data["capacity"][..., -1]
    initial = [np.minimum(order, q) for q in (public, optimistic)]
    signals = [np.stack((v / order, np.log1p(v)), -1) for v in initial]
    combined = np.concatenate((np.stack(signals), data["predictions"].astype(float)))
    # Only absolute predictions have a physical level. Keep opportunity scores
    # on their own scale for ranking instead of treating them as quantities.
    keep = np.array(["_cost_" not in name for name in ("midpoint", "optimistic", *data["methods"])])
    a, b = np.moveaxis(combined[keep], -1, 0)
    amounts = np.stack((a.clip(0, 1) * order, np.expm1(np.clip(b, 0, np.log1p(order)))), axis=-1)
    return combined, amounts, keep


def mask_accuracy(y, pred, ix):
    if not ix.any():
        return None
    truth = y[ix]
    estimates = pred[:, ix, :]
    votes = np.where(
        np.abs(estimates) <= TOL,
        0.5,
        (np.sign(estimates) == np.sign(truth)[None, :, None]).astype(float),
    )
    return votes.mean(1).tolist()


def paired(y, amounts, request, sizes):
    # Removing a requested input can raise or lower output. Keep all null effects.
    change = y[:, 1] - y[:, 0]
    predicted = amounts[:, :, 1] - amounts[:, :, 0]
    error = predicted - change[None, :, None]
    out = amounts - y[None, :, :, None]
    qty = request[:, 0]
    weights = np.repeat(1.0 / sizes, sizes)

    def avg(z):
        return np.average(z, axis=1, weights=weights).tolist()

    return dict(
        mean_absolute=avg(np.abs(out)),
        fraction_error=avg(np.abs(out) / qty[None, :, None, None]),
        effect_error=avg(np.abs(error)),
        effect_fraction_error=avg(np.abs(error) / qty[None, :, None]),
        zero_effect_error=float(np.average(np.abs(change), weights=weights)),
        zero_fraction_error=float(np.average(np.abs(change) / qty, weights=weights)),
        response=int((np.abs(change) > TOL).sum()),
        gain=int((change > TOL).sum()),
        loss=int((change < -TOL).sum()),
        sign=mask_accuracy(change, predicted, np.abs(change) > TOL),
        gain_sign=mask_accuracy(change, predicted, change > TOL),
        loss_sign=mask_accuracy(change, predicted, change < -TOL),
        fixed_positive=float((change[np.abs(change) > TOL] > 0).mean())
        if (np.abs(change) > TOL).any()
        else None,
        predicted_ties=(np.abs(predicted[:, np.abs(change) > TOL, :]) <= TOL).sum(1).tolist(),
    )


def ranking(y, forecast, request, sizes):
    starts = sizes.cumsum() - sizes
    results = []
    hit = []
    active = []
    switches = 0
    uniform = []
    fixed = []
    for i, n in zip(starts, sizes, strict=True):
        result = y[i : i + n]
        best = result.max(0)
        competitive = best - result <= TOL
        switches += int(not np.any(competitive[:, 0] & competitive[:, 1]))
        active.append(np.ptp(result, axis=0) > TOL)
        scores = forecast[:, i : i + n]
        high = scores == scores.max(axis=1, keepdims=True)
        prob = high / high.sum(1, keepdims=True)
        loss = (best - result) / request[i]
        results.append((prob * loss[None, :, :, None]).sum(1))
        hit.append((prob * competitive[None, :, :, None]).sum(1))
        uniform.append(loss.mean(0))
        fixed.append(loss[0])
    paid = np.array(results)
    varying = np.array(active)
    rate = np.array(hit)
    return dict(
        different=varying.sum(0).tolist(),
        switches=switches,
        keep=np.mean(fixed, 0).tolist(),
        uniform=np.mean(uniform, 0).tolist(),
        loss=paid.mean(0).tolist(),
        informative=[
            dict(loss=paid[v, :, j].mean(0).tolist(), top=rate[v, :, j].mean(0).tolist())
            if v.any()
            else None
            for j, v in enumerate(varying.T)
        ],
    )


def physical(data, sel, mask):
    size = data["sizes"]
    first = (size.cumsum() - size)[sel]
    weights = np.repeat(1 / size[sel], size[sel])
    receipt = data["details"][mask]
    units = receipt[..., x.OUTPUT]
    y = units[:, :, x.TEXTILE]
    effect = y[:, 1] - y[:, 0]
    roles = data["by_role"][mask]
    released = roles[:, 0, 0, x.t.TARGETS.index("Craftsperson")] > TOL

    def across(k):
        return np.average(k, axis=0, weights=weights).tolist()

    def observed(ix):
        opened = np.repeat(np.arange(sel.sum()), size[sel])
        return dict(
            roles=int(ix.sum()),
            openings=len(set(opened[ix])),
            shared_staff=int((ix & released).sum()),
            more_regular_tools=int(
                (ix & (units[:, 1, x.REGULAR] - units[:, 0, x.REGULAR] > TOL)).sum()
            ),
        )

    before = data["outcomes"][first, 0]
    no_cloth = data["omitted_outcomes"][sel]
    hand = data["omitted_details"][sel, x.HAND, x.OUTPUT]
    out = data["outcomes"][mask]
    return dict(
        openings=int(sel.sum()),
        eligible=int(mask.sum()),
        support=dict(
            zip(
                *[v.tolist() for v in np.unique(data["roles"][mask], return_counts=True)],
                strict=True,
            )
        ),
        affected=observed(np.abs(effect) > TOL),
        gains=observed(effect > TOL),
        losses=observed(effect < -TOL),
        production=across(units),
        changes=across(out[:, 1] - out[:, 0]),
        no_cloth=(no_cloth - before).mean(0).tolist(),
        hand_when_omitting_cloth=float((hand - data["details"][first, 0, x.HAND, x.OUTPUT]).mean()),
        false_zero=across((data["bands"][mask, :, x.f.BANDS.index("Cloth"), 1] == 0) & (y > TOL)),
    )


def summary(data):
    x.validate(data, True)
    names = ["midpoint", "optimistic", *data["methods"].tolist()]
    n = len(data["roles"])
    scores = data["predictions"]
    if (
        list(data["methods"]) != list(methods())
        or scores.shape != (len(names) - 2, n, 2, 2)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("unexpected forecasts")
    if not np.all(data["details"][:, 1, x.HAND, x.OUTPUT] == 0) or np.any(
        data["omitted_details"][:, x.TEXTILE, x.OUTPUT]
    ):
        raise ValueError("produced deleted request")
    forecast, amounts, live = levels(data)
    panels = {}
    town = data["panel"] == x.c.u.TOWN
    for group, sel in dict(
        all=town | ~town, towns=town, maps=~town, Archipelagos=data["panel"] == "Archipelagos"
    ).items():
        if not sel.any():
            continue
        sizes = data["sizes"][sel]
        mask = np.repeat(sel, data["sizes"])
        quantity = data["request"][mask, :, x.TEXTILE]
        output = data["details"][mask, :, x.TEXTILE, x.OUTPUT]
        panels[group] = dict(
            physical=physical(data, sel, mask),
            calibration=paired(output, amounts[:, mask], quantity, sizes),
            choice=ranking(output, forecast[:, mask], quantity, sizes),
        )
    return dict(
        methods=names,
        absolute=np.array(names)[live].tolist(),
        conditions=list(TRIALS),
        readout=list(p.READOUT),
        goods=list(x.d.GOODS),
        metrics=list(x.METRICS),
        attempts=list(x.ATTEMPT),
        occupations=list(x.t.TARGETS),
        opening=list(x.f.SCHEMA),
        bands=list(x.f.BANDS),
        capacity=list(x.f.BOUND),
        seen=int(data["seen"]),
        transferable=int(data["roots"]),
        panels=panels,
    )


def run(path, out):
    held = x.r.arrays(path / "held.npz")
    train = x.r.arrays(path / "fit.npz")
    x.validate(train, False)
    rows = [x.r.arrays(path / f"answers-{tag}.npz") for tag in ("controls", *p.q.SEEDS)]
    for name in ("methods", "predictions"):
        held[name] = np.concatenate([row[name] for row in rows])
    for name in ("runs", "losses"):
        held[name] = np.concatenate([row[name] for row in rows[1:]])
    doc = summary(held)
    doc["fit"] = dict(
        seen=int(train["seen"]),
        transferable=int(train["roots"]),
        openings=len(train["sizes"]),
        roles=int(train["sizes"].sum()),
    )
    with (out / (TAG + ".npz")).open("xb") as h:
        np.savez_compressed(h, **held)
    x.r.write(out / (TAG + ".json"), doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=x.r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
