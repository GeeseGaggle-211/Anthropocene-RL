"""Compare matched species, land, pasture, crew, livestock orders and exchange terms."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import herd_data as h
from . import herd_probe as net
from . import opportunity_baselines as base
from . import opportunity_probe as p
from . import opportunity_report as r
from . import transfer_report as tr
from .landscape_controls import fit_ridge
from .landscape_report import checksum, matches

CATEGORIES = {
    "all": slice(None),
    "familiar": slice(0, 3),
    "novel": slice(3, 6),
    "mixture": slice(6, 8),
}
# These are comparisons of actual interventions, with the same bid lottery.
READINGS = (
    ("newborn", "breed", "herd"),
    ("slaughter", "cull", "herd"),
    ("purchase", "buy", "herd"),
    ("sold", "sell", "herd"),
    ("traction", "farm_traction", "farm"),
    ("grazing", "herd_away", "herd"),
)
SHAPE = (h.HELD, 2, 2, len(h.HERDS), 2)
PROGRAMS = (*SHAPE, len(h.CHOICES), 3)


def physical(labels, native):
    return dict(
        truth=torch.stack(labels).reshape(*PROGRAMS, len(h.FIELDS)).numpy(),
        native=torch.stack(native).reshape(*SHAPE, len(p.MEASURES)).numpy(),
        fields=np.array(h.FIELDS),
        herds=np.array(h.HERDS),
        plans=np.array(h.CHOICES),
        native_fields=np.array(p.MEASURES),
    )


def delta(matrix, successor, source):
    return matrix[..., h.CHOICES.index(successor)] - matrix[..., h.CHOICES.index(source)]


def at(y, name):
    return y[..., h.FIELDS.index(name)]


def price(y):
    return at(y, "received") - 0.75 * at(y, "paid") + 0.25 * at(y, "FarmTools")


def compare(y):
    return np.stack([delta(at(y, k).mean(-1), i, j) for k, i, j in READINGS], -1)


def compact(z):
    y = z.reshape(*PROGRAMS, len(h.FIELDS)).numpy()
    if not np.isfinite(y).all():
        raise ValueError("invalid measurement")
    return dict(
        scores=at(y, "local").mean(-1),
        first=at(y, "first").mean(-1).argmax(-1).astype(np.uint8),
        bids=price(y).argmax(-1).astype(np.uint8),
        changes=compare(y),
    )


def controls(fit, spec, test, *, trees=True):
    inp = base.matrices(b for b, _, _ in fit)
    y = torch.cat([z for _, z, _ in fit])
    model = base.Controls(inp, y, spec["columns"], trees=trees)
    result = model.predict([b for b, _, _ in test])
    s, _, o = inp
    for measure, name in enumerate(("exposure_ridge", "trait_ridge"), 1):

        def design(b, x, measure=measure):
            return torch.cat([b.x, *x[:measure]], 1)

        w = fit_ridge(torch.cat([design(b, x) for b, _, x in fit]), p.center(y, o, len(s)), o)
        result[name] = torch.cat([design(b, x) @ w for b, _, x in test])
    return result


def stats(q):
    return round(float(q.mean()), 6)


def rows(groups, keys):
    return {
        k: {name: round(float(x), 6) for name, x in zip(keys, z, strict=True)}
        for k, z in groups.items()
    }


def paired(delta_y, delta_z, names, threshold):
    truth = delta_y.reshape(-1)
    forecast = delta_z.reshape(len(names), -1)
    active = np.abs(truth) > threshold
    diff = np.abs(forecast - truth)
    values = dict(mae=diff.mean(1), estimate=forecast.mean(1))
    if active.any():
        values.update(
            active_mae=diff[:, active].mean(1),
            sign=(np.sign(forecast[:, active]) == np.sign(truth[active])).mean(1),
        )
    if (~active).any():
        values.update(inactive_mae=diff[:, ~active].mean(1))
    group = dict(zip(names, np.stack(list(values.values()), 1), strict=True))
    return dict(
        contrasts=len(truth),
        active=int(active.sum()),
        positive=int((truth > threshold).sum()),
        negative=int((truth < -threshold).sum()),
        average=stats(truth),
        zero_mae=stats(abs(truth)),
        mean=rows(r.pool_seeds(group), values),
        individual=rows(group, values),
    )


def summary(raw, section):
    names = list(raw["policies"])
    truth = raw["truth"][:, :, :, section].astype(float)
    native = raw["native"][:, :, :, section, :, 0].astype(float)
    y = at(truth, "local").mean(-1)
    z = raw["scores"][:, :, :, :, section].astype(float)

    def average(x):
        return x.reshape(len(names), -1).mean(1)

    maximum = y.max(-1)
    order = np.argsort(-z, kind="stable", axis=-1)
    chosen = tr.take(y, order[..., 0])
    shortlist = np.take_along_axis(np.broadcast_to(y, z.shape), order[..., :3], axis=-1)
    crew = [0, 1, 2, 3, 4, 5, 6]
    prices = price(truth)
    gap = tr.regret(prices, raw["bids"][:, :, :, :, section])
    first = at(truth, "first").mean(-1)
    active = np.ptp(prices, axis=-1) > tr.EPS
    measures = dict(
        menu=average(maximum - chosen),
        top3=average(maximum - shortlist.max(-1)),
        core=average(tr.regret(y[..., crew], z[..., crew].argmax(-1))),
        specialist=average(tr.regret(y[..., 13:], z[..., 13:].argmax(-1))),
        beats_native=average(chosen > native + tr.EPS),
        local=average(chosen),
        price=average(gap),
        first=average(tr.regret(first, raw["first"][:, :, :, :, section])),
    )
    if active.any():
        measures["price_active"] = average(gap[:, active])
    for k in ("animals", "slaughter", "shortage", "products", "land", "fish", "people"):
        measures["chosen_" + k] = average(tr.take(at(truth, k).mean(-1), order[..., 0]))
    group = dict(zip(names, np.stack(list(measures.values()), 1), strict=True))

    def relevant(a):
        care = delta(a, "herd", "farm")
        remote = delta(a, "herd_away", "farm")
        stay = delta(a, "herd_away", "herd")
        return dict(
            herding=care,
            herding_over_expansion=delta(a, "herd", "expand"),
            herding_over_fishing=delta(a, "herd", "fish"),
            distant_over_home=stay,
            distant_over_farming=remote,
            herd_traction=delta(a, "herd_traction", "herd"),
            farm_traction=delta(a, "farm_traction", "farm"),
            dairying=np.diff(care, axis=-1),
            better_fields=np.diff(care, axis=-4),
            better_pasture=np.diff(stay, axis=-3),
            milk_on_remote=np.diff(remote, axis=-1),
            # Only compare field regimes at the same biology and pasture.
            land_flip=care[..., 1, :, :, :] - care[..., 0, :, :, :],
        )

    # Work from the trailing axes so that the extra policy axis does not
    # change the meaning of any contrast.
    real = relevant(y)
    estimated = relevant(z)
    if not np.allclose(real["better_fields"].squeeze(axis=-4), real["land_flip"]):
        raise ValueError("misaligned land comparison")
    del real["land_flip"]
    contrasts = {k: paired(q, estimated[k], names, 1.0) for k, q in real.items()}
    bound = dict(
        offers=prices.size,
        states=maximum.size,
        native=stats(native),
        ceiling=stats(maximum),
        outside=int((maximum < native - tr.EPS).sum()),
        uniform_regret=stats(maximum - y.mean(-1)),
        uniform_price=stats(prices.max(-1) - prices.mean(-1)),
        responsive=int(active.sum()),
        intervention_frequency={
            h.CHOICES[k]: int((y.argmax(-1) == k).sum()) for k in range(y.shape[-1])
        },
    )
    return dict(
        reference=bound,
        mean=rows(r.pool_seeds(group), measures),
        individual=rows(group, measures),
        comparisons=contrasts,
    )


def geography(raw):
    """Summarize both physical baselines and the decision value of remote forage."""
    y = raw["truth"].astype(float)
    food = at(y, "local").mean(-1)
    result = {}
    for i, field in enumerate(("marginal", "productive")):
        for j, supply in enumerate(("thin", "rich")):
            group = food[:, i, j]
            home = delta(group, "herd", "farm")
            remote = delta(group, "herd_away", "farm")
            better = delta(group, "herd_away", "herd")
            result[f"{field}_{supply}"] = dict(
                cases=group[..., 0].size,
                means=dict(zip(h.CHOICES, group.mean((0, 1, 2)).round(6).tolist(), strict=True)),
                home_gain=stats(home),
                remote_gain=stats(remote),
                travel_gain=stats(better),
                remote_wins=int((remote > 1).sum()),
                home_wins=int((home > 1).sum()),
                travel_wins=int((better > 1).sum()),
                remote_forage=stats(at(y[:, i, j], "grazing")[..., 6, :]),
            )
    return result


def evaluation(raw):
    for k, expected in (
        ("herds", h.HERDS),
        ("plans", h.CHOICES),
        ("fields", h.FIELDS),
        ("native_fields", p.MEASURES),
    ):
        if tuple(raw[k]) != expected:
            raise ValueError("incompatible panel")
    names = list(raw["policies"])
    if len(set(names)) != len(names):
        raise ValueError("repeated method")
    for k, dims in (
        ("truth", (*PROGRAMS, len(h.FIELDS))),
        ("native", (*SHAPE, len(p.MEASURES))),
        ("scores", (len(names), *PROGRAMS[:-1])),
        ("bids", (len(names), *PROGRAMS[:-1])),
        ("first", (len(names), *SHAPE)),
        ("changes", (len(names), *SHAPE, len(READINGS))),
    ):
        if raw[k].shape != dims or not np.isfinite(raw[k]).all():
            raise ValueError("incomplete herd panel")
    if raw["bids"].max() >= 3 or raw["first"].max() >= len(h.CHOICES):
        raise ValueError("invalid selection")
    sections = {name: summary(raw, part) for name, part in CATEGORIES.items()}
    y = raw["truth"].astype(float)
    changes = compare(y)
    orders = {
        k: paired(changes[..., j], raw["changes"][..., j], names, tr.EPS)
        for j, (k, _, _) in enumerate(READINGS)
    }
    animals = {}
    for j, herd in enumerate(h.HERDS):
        t = y[:, :, :, j]
        z = raw["scores"][:, :, :, :, j].astype(float)

        def effects(a):
            return np.diff(delta(a, "herd", "farm"), axis=-1)

        a = at(t, "local").mean(-1)
        animals[herd] = dict(
            dairy=paired(effects(a), effects(z), names, 1),
            traction=paired(
                delta(a, "farm_traction", "farm"), delta(z, "farm_traction", "farm"), names, 1
            ),
            first_dairy=stats(np.diff(at(t, "firstProducts")[..., 1, :].mean(-1), axis=-1)),
            paid_draft=int((at(t, "traction")[..., 11, :] > tr.EPS).sum()),
            grazing=int((at(t, "grazing")[..., 6, :] > tr.EPS).sum()),
        )
    return dict(geography=geography(raw), sections=sections, orders=orders, animals=animals)


@torch.inference_mode()
def run(path, out):
    fit_cases = h.read(path, p.SEEDS)
    train, spec, _ = net.setup(fit_cases)
    del fit_cases
    # Keep packed tensors only. A single physical start provides four full
    # minibatches, so releasing the public catalogs does not change reduction order.
    test, labels, native = [], [], []
    for panel in h.panels(path, [83]):
        if any(q.rules != spec["rules"] for q in panel):
            raise ValueError("different species catalog")
        test.extend(net.query(batch, spec) for batch in h.batches(panel, spec, size=16))
        labels.extend(q.y for q in panel)
        native.extend(q.native for q in panel)
    raw = physical(labels, native)
    print("panels", len(test), flush=True)
    guesses = {k: compact(x) for k, x in controls(train, spec, test).items()}
    del train
    logs = {}
    for v in net.VARIANTS:
        for arm in p.ARMS:
            for seed in p.SEEDS:
                model, payload = net.load(path, arm, v, seed)
                if not matches(spec, payload["spec"]):
                    raise ValueError("different fitted representation")
                key = f"{arm}_{v}_{seed}"
                answers = [model.predict(b, x) for b, _, x in test]
                for name, group in zip(
                    (f"{arm}_{v}_shared_{seed}", key), zip(*answers, strict=True), strict=True
                ):
                    guesses[name] = compact(torch.cat(group))
                logs[key] = dict(
                    parameters=sum(z.numel() for z in model.parameters()),
                    history=payload["history"],
                )
                print(key, flush=True)
    raw["policies"] = np.array(list(guesses))
    for field in next(iter(guesses.values())):
        raw[field] = np.stack([q[field] for q in guesses.values()])
    report = evaluation(raw)
    hashes = {f"{seed}.jsonl.gz": checksum(path / f"{seed}.jsonl.gz") for seed in (*p.SEEDS, 83)}
    report.update(sha256=hashes, training=logs, rules=spec["rules"])
    with (out / "herds.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "herds.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
