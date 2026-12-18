"""Results for previous fishing evidence and the cost of acquiring it."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import ground_probe as g
from . import opportunity_data as d
from . import opportunity_probe as p
from . import opportunity_report as r
from . import transfer_data as t
from .landscape_controls import fit_ridge
from .landscape_report import checksum
from .opportunity_baselines import Controls, matrices
from .transfer_report import regret, take

EPS = 1e-5
CHECKS = ("observed", "omit", "swap")


def design(s, a, o, columns, augmented):
    exposure = t.interactions(s, a, o, columns)
    z = [a, exposure]
    if augmented:

        def field(j, name):
            return s[o, columns.index(f"receipt/lag{j}" + name)].expm1()

        u = a[:, d.ACTION_NAMES.index("assign/Fisher:1")] * a[:, d.ACTION_NAMES.index("harvest")]
        u = u * s[o, len(columns) + len(d.GOODS) + 1]
        memory = []
        for j in (1, 2):
            amount = field(j, "Food")
            harvest = field(j, "HarvestWorkerYears")
            memory.extend(
                [
                    amount / 100,
                    harvest,
                    amount / harvest.clamp_min(0.1),
                    field(j, "CoveredHarvestYears"),
                ]
            )
        h = torch.stack(memory, 1)
        z.extend([u[:, None] * h, u.square()[:, None] * h])
    return torch.cat(z, 1)


class Baselines:
    def __init__(self, fit, spec):
        self.columns = spec["columns"]
        train = matrices(b for b, _ in fit)
        y = p.outcomes(torch.cat([v for _, v in fit]))
        self.base = Controls(train, y, self.columns)
        self.coef = {}
        s, _, o = train
        target = p.center(y, o, len(s))
        for key, extra in (("exposure", False), ("receipt", True)):
            self.coef[key] = fit_ridge(design(*train, self.columns, extra), target, o)

    def predict(self, batches):
        outputs = self.base.predict(batches)
        for name, w in self.coef.items():
            outputs[name] = design(*matrices(batches), self.columns, name == "receipt") @ w
        return outputs


def views(entries, view, check):
    if check == "observed":
        return [g.projection(e, view) for e in entries]
    if check == "swap":
        # Same town, same earlier decision, other physical lake. Only
        # owner fishing receipts are swapped in this off-policy check.
        return [g.projection(e, view, entries[i ^ 2].public) for i, e in enumerate(entries)]
    if check == "omit":
        return [g.projection(e, "band" if view in ("band", "both") else "current") for e in entries]
    raise ValueError("unknown check")


def as_menu(x):
    return x.reshape(-1, 8, 3, len(p.MEASURES))


def value(y):
    return y[..., 4] - 0.75 * y[..., 5] + 0.25 * y[..., 6]


def compact(table):
    # Preserve each fit separately. A root receives one vote, even when
    # different actions lead to an exact tie.
    z = as_menu(torch.cat(list(table.values())).numpy())
    if not np.isfinite(z).all():
        raise ValueError("invalid estimate")
    return dict(
        policies=np.array(list(table)),
        scores=z[..., 0].mean(-1).reshape(len(table), -1, 8),
        bid=value(z).argmax(-1).astype(np.uint8).reshape(len(table), -1, 8),
    )


def physical(entries):
    full = np.stack([x.row.labels.numpy() for x in entries])
    y = as_menu(p.outcomes(torch.from_numpy(full)).numpy())
    return dict(
        truth=y,
        fields=np.asarray(p.MEASURES),
        paired=np.array([e.paired for e in entries]),
        native=p.outcomes(torch.stack([e.row.native for e in entries])).numpy(),
        prior=np.array([e.prior for e in entries]),
        receipts=np.array([e.public for e in entries]),
        bands=np.array([e.band for e in entries]),
        mask=np.array([e.initial for e in entries]),
        change=np.array([e.row.count["changed"] for e in entries], bool),
        people=full[:, :, d.LABELS.index("people")].reshape(-1, 8, 3),
    )


def diagnostics(z):
    n = len(z["truth"])
    if n != 4 * g.HELD or (z["paired"] != np.array(list(np.ndindex(g.HELD, 2, 2)))).any():
        raise ValueError("incorrect lake pairing")
    crew = z["truth"][..., 0].astype(float).mean(-1)
    best = crew.max(-1)
    actual = z["receipts"]
    same = (actual[::4, 0] == actual[2::4, 0]).all(-1)
    same_intense = (actual[1::4, 0] == actual[3::4, 0]).all(-1)
    shifts = np.abs(best[::2] - best[1::2]) > EPS
    result = dict(
        states=n,
        programs=int(z["truth"][..., 0].size),
        identical_light_receipt=int(same.sum()),
        identical_intense_receipt=int(same_intense.sum()),
        changed_ceiling=int(shifts.sum()),
        native=r.summarize(z["native"][:, 0]),
        ceiling=r.summarize(best),
        random_regret=r.summarize(best - crew.mean(-1)),
        random3=r.summarize(np.array([r.chance_gap(x, 3) for x in crew])),
        invalid_crew_pairs=int((actual[::2, 0, 1] >= actual[1::2, 0, 1]).sum()),
        uniform_bid=r.summarize(value(z["truth"]).max(-1) - value(z["truth"]).mean(-1)),
    )
    for twin, label in enumerate(["low", "high"]):
        light = np.arange(twin * 2, n, 4)
        heavy = light + 1
        before = z["prior"][heavy] - z["prior"][light]
        after = best[heavy] - best[light]
        total = before[:, 0] + after
        result[label] = dict(
            prior_gap=r.summarize(before[:, 0]),
            prior_fish_gap=r.summarize(before[:, 1]),
            prior_people_gap=r.summarize(before[:, 3]),
            later_ceiling_gap=r.summarize(after),
            total_ceiling_gap=r.summarize(total),
            total_wins=int((total > EPS).sum()),
            light_first_fish=r.summarize(actual[light, 0, 0]),
            heavy_first_fish=r.summarize(actual[heavy, 0, 0]),
        )
    return result


def evaluate(raw):
    ref = diagnostics(raw)
    scores = raw["scores"].astype(float)
    bids = raw["bid"]
    actors = raw["policies"].tolist()
    y = raw["truth"].astype(float)
    local = y[..., 0].mean(-1)
    funds = value(y)
    native = raw["native"][:, 0]
    prior = raw["prior"][:, 0]
    sample = local.max(-1)
    if not np.all(np.isfinite(scores)) or not np.all(bids < 3):
        raise ValueError("invalid predictions")
    test = raw["paired"]
    cue = raw["mask"] == 15
    masks = dict(
        low=test[:, 1] == 0,
        high=test[:, 1] == 1,
        light=test[:, 2] == 0,
        intense=test[:, 2] == 1,
        joined=cue,
        other=~cue,
        switched=raw["change"],
        stable=~raw["change"],
    )
    indices = scores[0].argmax(-1)
    chosen = take(local, indices)
    diff = sample - chosen
    order = np.argsort(-scores[0], axis=-1, kind="stable")
    top = np.take_along_axis(np.broadcast_to(local, scores[0].shape), order[..., :3], axis=-1)
    income = regret(funds, bids[0])

    def avg(x):
        return x.reshape(len(actors), -1).mean(1)

    chosen_price = take(bids[0].astype(int), indices)

    def selected(outcome):
        return take(take(outcome, bids[0]), indices)

    physical = take(y[..., 0], bids[0])
    centered = scores[0] - local
    contrast = centered[..., 2] - centered[..., 0]
    big = np.abs(local[..., 2] - local[..., 0]) > 10
    price = take(income, indices)
    stats = dict(
        all=avg(diff),
        top3=avg(sample - top.max(-1)),
        shifts=avg(regret(local[:, :4], scores[0, ..., :4].argmax(-1))),
        mixed=avg(regret(local[:, 4:], scores[0, ..., 4:].argmax(-1))),
        native_win=avg(chosen > native + EPS),
        native_loss=avg(chosen < native - EPS),
        contrast_mae=avg(np.abs(contrast)),
        sign=avg(((scores[0, ..., 2] > scores[0, ..., 0]) == (local[:, 2] > local[:, 0]))[:, big]),
        bid_gap=avg(income),
        chosen_bid_gap=avg(price),
        open_bid=avg(chosen_price > 0),
        switch_gap=avg(income[:, masks["switched"]]),
        stable_gap=avg(income[:, masks["stable"]]),
        actual=avg(take(physical, indices)),
        total=avg(take(physical, indices) + prior),
        chosen_trade=avg(selected(funds)),
        people=avg(selected(raw["people"])),
        animals=avg(selected(y[..., 7])),
        slaughter=avg(selected(y[..., 10])),
    )
    for i, label in enumerate(CHECKS[1:], 1):
        altered = scores[i].argmax(-1)
        stats[label + "_effect"] = avg(chosen - take(local, altered))
        stats[label + "_fraction"] = avg(indices != altered)
    for k, mask in masks.items():
        stats["regret_" + k] = avg(diff[:, mask])
    for i, label in enumerate(("low", "high")):
        light = np.arange(2 * i, len(sample), 4)
        heavy = light + 1
        total = take(physical, indices) + prior
        stats["intense_minus_light_" + label] = avg(total[:, heavy] - total[:, light])

    def rows(x):
        return {
            k: {metric: round(float(u), 6) for metric, u in zip(stats, v, strict=True)}
            for k, v in x.items()
        }

    a = dict(zip(actors, np.stack(list(stats.values()), 1), strict=True))
    return dict(reference=ref, mean=rows(r.pool_seeds(a)), individual=rows(a))


def run(path, out, mode):
    training = g.read(path, p.SEEDS)
    schema = g.vocabulary(training)
    held = g.read(path, [83])
    hashes = {f"{s}.jsonl": checksum(path / f"{s}.jsonl") for s in (*p.SEEDS, 83)}
    for view in g.VIEWS:
        fit, _, spec = g.setup(training, view, schema)
        file = path / view / "controls.npz"
        file.parent.mkdir(exist_ok=True)
        simple = mode == "controls"
        if simple:
            ctrl = Baselines(fit, spec)
        else:
            models, meta = r.models_at(file.parent, spec)
        readings = []
        for check in CHECKS:
            if readings and view in ("current", "band"):
                readings.append(readings[0])
            else:
                b = r.blocks(views(held, view, check), spec)
                readings.append(compact(ctrl.predict(b) if simple else r.forecasts(b, models)))
        if any(not np.array_equal(x["policies"], readings[0]["policies"]) for x in readings):
            raise ValueError("policy order changed")
        raw = dict(
            checks=np.array(CHECKS),
            policies=readings[0]["policies"],
            **{k: np.stack([x[k] for x in readings]) for k in ("scores", "bid")},
            **physical(held),
        )
        if simple:
            dest = file
        else:
            saved = r.arrays(file)
            for k in raw:
                if k == "policies":
                    raw[k] = np.concatenate([saved[k], raw[k]])
                elif k in ("scores", "bid"):
                    raw[k] = np.concatenate([saved[k], raw[k]], 1)
                elif not np.array_equal(raw[k], saved[k]):
                    raise ValueError("controls and neural have different physical outcomes")
            dest = out / f"ground-{view}.npz"
            out.mkdir(exist_ok=True, parents=True)
            metrics = evaluate(raw)
            metrics.update(sha256=hashes, training=meta, view=view)
            r.write(dest.with_suffix(".json"), metrics)
        with dest.open("xb") as f:
            np.savez_compressed(f, **raw)
        print(mode, view, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("controls", "report"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out, args.stage)
