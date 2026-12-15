"""Technology effects, hidden-state bounds and held decisions from the matched experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import opportunity_probe as p
from . import opportunity_report as r
from . import transfer_data as t
from . import transfer_probe as net
from .landscape_controls import fit_ridge
from .landscape_report import checksum, matches
from .opportunity_baselines import Controls, matrices

EPS = 1.0e-5
SKILLS = ("Dairying", "Netmaking", "OperatingWeir", "Plough")


def compact(pred):
    """Scores of each crew averaged over the offer lottery, plus the chosen bid."""
    y = pred.reshape(t.TEST_N, 2, t.STATES, 8, 3, len(t.FIELDS))
    if not torch.isfinite(y).all():
        raise ValueError("nonfinite forecasts")
    benefit = y[..., 5] - 0.75 * y[..., 6] + 0.25 * y[..., 7]
    return dict(
        score=y[..., 0].mean(-1).numpy(),
        early=y[..., 4].mean(-1).argmax(-1).byte().numpy(),
        bids=benefit.argmax(-1).byte().numpy(),
    )


def physical(cubes):
    def stack(field):
        return torch.stack([getattr(cube, field) for cube in cubes]).numpy()

    shape = (t.TEST_N, 2, t.STATES)
    return dict(
        fields=np.array(t.FIELDS),
        native=stack("native").reshape(shape),
        truth=stack("y").reshape(*shape, 8, 3, len(t.FIELDS)),
        advice=stack("outlook").reshape(*shape, 8, 3),
        band=np.array([cube.band for cube in cubes]).reshape(t.TEST_N, 2),
    )


def design(batch):
    return torch.cat([torch.cat([b.x, extras], 1) for b, _, extras in batch])


def controls(train, spec, test):
    inputs = matrices(b for b, _, _ in train)
    y = torch.cat([y for _, y, _ in train])
    base = Controls(inputs, y, spec["columns"])
    scores = base.predict([b for b, _, _ in test])
    s, _, o = inputs
    w = fit_ridge(design(train), p.center(y, o, len(s)), o)
    scores["exposure_ridge"] = design(test) @ w
    return {name: compact(value) for name, value in scores.items()}


@torch.inference_mode()
def neural(path, aided, spec, test):
    result = {}
    meta = {}
    for variant in net.VARIANTS:
        for arm in p.ARMS:
            for seed in p.SEEDS:
                model, save = net.restore(path, aided, arm, variant, seed)
                if not matches(spec, save["spec"]):
                    raise ValueError("different fit schema")
                key = f"{arm}_{variant}_{seed}"
                meta[key] = dict(
                    history=save["history"], parameters=sum(z.numel() for z in model.parameters())
                )
                preds = [model.predict(b, x) for b, _, x in test]
                a, b = (torch.cat(v) for v in zip(*preds, strict=True))
                result[f"{arm}_{variant}_shared_{seed}"] = compact(a)
                result[key] = compact(b)
    return result, meta


def value(y):
    return y[..., 5] - 0.75 * y[..., 6] + 0.25 * y[..., 7]


def take(y, indices):
    return np.take_along_axis(
        np.broadcast_to(y, (*indices.shape, y.shape[-1])), indices[..., None], axis=-1
    )[..., 0]


def regret(y, indices):
    return y.max(-1) - take(y, indices)


def reference(raw):
    outcome = raw["truth"].astype(float)
    local = outcome[..., 0].mean(-1)
    first = outcome[..., 4].mean(-1)
    result = dict(
        openings=t.TEST_N,
        states=int(np.prod(local.shape[:-1])),
        programs=local.size * 3,
        native=r.summarize(raw["native"]),
        ceiling=r.summarize(local.max(-1)),
        uniform=r.summarize(local),
        advice_regret=r.summarize(regret(first, raw["advice"].mean(-1).argmax(-1))),
        uniform_first=r.summarize(first.max(-1) - first.mean(-1)),
        uniform_price=r.summarize(value(outcome).max(-1) - value(outcome).mean(-1)),
    )
    # Bound the value of *one* chosen strategy on two equiprobable hidden worlds
    # with the same entire decision surface. A decision can see which pair it
    # is in but cannot identify a member. The true learning problem is harder.
    for category, z in [("all", local), ("shifts", local[..., :4]), ("irregular", local[..., 4:])]:
        bound = z.max(-1).mean(1) - z.mean(1).max(-1)
        result[category] = dict(
            states=bound.size,
            conflicts=int((bound > EPS).sum()),
            unavoidable=r.summarize(bound),
            when_conflicted=r.summarize(bound[bound > EPS]),
            uniform=r.summarize(z.max(-1) - z.mean(-1)),
            zero_forecast_floor=r.summarize(np.abs(z[:, 1] - z[:, 0]) * 0.5),
        )
    return result


def evaluation(raw):
    y = raw["truth"].astype(float)
    z = y[..., 0].mean(-1)
    early = y[..., 4].mean(-1)
    score = raw["score"].astype(float)
    names = raw["policies"].tolist()
    if not bool(raw["aided"]):
        # Even an infinitesimal side-channel can spoil an information bound.
        for k in ("score", "bids", "early"):
            if not np.array_equal(raw[k][:, :, 0], raw[k][:, :, 1]):
                raise ValueError(f"public twins had different {k}")

    def average(x):
        return x.reshape(len(names), -1).mean(1)

    def rows(traces):
        return {
            name: {k: round(float(v), 6) for k, v in zip(scores, row, strict=True)}
            for name, row in traces.items()
        }

    all_gap = regret(z, score.argmax(-1))
    order = np.argsort(-score, kind="stable", axis=-1)
    short = np.take_along_axis(np.broadcast_to(z, score.shape), order[..., :3], -1)
    market = value(y)
    responsive = np.ptp(market, axis=-1) > EPS
    scores = {
        "price_active": average(regret(market, raw["bids"])[:, responsive]),
        "native_win": average(take(z, score.argmax(-1)) > raw["native"] + EPS),
        "native_loss": average(take(z, score.argmax(-1)) < raw["native"] - EPS),
        "minus_public_floor": average(all_gap) - (z.max(-1).mean(1) - z.mean(1).max(-1)).mean(),
        "all": average(all_gap),
        "low": average(all_gap[:, :, 0]),
        "high": average(all_gap[:, :, 1]),
        "shifts": average(regret(z[..., :4], score[..., :4].argmax(-1))),
        "irregular": average(regret(z[..., 4:], score[..., 4:].argmax(-1))),
        "early": average(regret(early, raw["early"])),
        "price": average(regret(value(y), raw["bids"])),
        "top3": average(z.max(-1) - short.max(-1)),
        "swap": average(score[:, :, 0].argmax(-1) != score[:, :, 1].argmax(-1)),
    }
    ref = reference(raw)
    ref["responsive"] = int(responsive.sum())
    ref["price_uniform_active"] = r.summarize((market.max(-1) - market.mean(-1))[responsive])
    ref["max_below_native"] = int((z.max(-1) < raw["native"] - EPS).sum())
    ref["seasonal_bands"] = np.unique(raw["band"], axis=0, return_counts=True)[0].tolist()
    for j, k in enumerate(SKILLS):
        i0, i1 = t.EDGES[8 * j : 8 * j + 8].numpy().T
        job = (1, 2, 2, 0)[j]
        base = int(job == 0)

        def effect(x, job=job, base=base, i0=i0, i1=i1):
            change = x[..., i1, :] - x[..., i0, :]
            return change[..., job] - change[..., base]

        delta = effect(z)
        estimate = effect(score)
        scores["effect_" + k] = average(np.abs(estimate - delta))
        material = np.abs(delta) > 1.0
        scores["sign_" + k] = average((np.sign(estimate) == np.sign(delta))[:, material])
        sign_difference = (delta[:, 0] * delta[:, 1] < 0) & material.all(1)
        low, high = delta[:, 0], delta[:, 1]
        scores["mean_low_" + k] = average(estimate[:, :, 0])
        scores["mean_high_" + k] = average(estimate[:, :, 1])
        # Given two equiprobable unseen members, the best common estimate of
        # their effect has MAE |a-b|/2. This bound only applies without the cue.
        ref[k] = dict(
            average_low=r.summarize(low),
            average_high=r.summarize(high),
            pairs=low.size,
            material_pairs=int(material.all(1).sum()),
            opposite_sign=int(sign_difference.sum()),
            max_public_sign=r.summarize(np.array([1 - sign_difference.sum() / material.sum()])),
            public_mae_floor=r.summarize(abs(low - high) / 2),
            no_interaction_mae=r.summarize(np.abs(delta)),
            material=int(material.sum()),
            count=delta.size,
            positive=r.summarize(delta[material] > 0),
        )
    raw_means = dict(zip(names, np.stack(list(scores.values()), axis=1), strict=True))
    return dict(reference=ref, mean=rows(r.pool_seeds(raw_means)), individual=rows(raw_means))


def bundle(records, aided, held):
    return dict(
        aided=np.asarray(aided),
        policies=np.array(list(records)),
        **physical(held),
        **{k: np.stack([x[k] for x in records.values()]) for k in ("score", "early", "bids")},
    )


def evaluate(path, out, stage):
    training = t.read(path, p.SEEDS)
    held = t.read(path, [83])
    hashes = {f"{s}.jsonl": checksum(path / f"{s}.jsonl") for s in (*p.SEEDS, 83)}
    for aided, key in ((False, "public"), (True, "band")):
        fit, spec, _ = t.setup(training, aided)
        test = t.build(held, aided, t.d.Registry(spec["registry"]), spec["columns"])
        cache = path / f"simple-{key}.npz"
        if stage == "controls":
            r1 = controls(fit, spec, test)
            with cache.open("xb") as f:
                np.savez_compressed(f, **bundle(r1, aided, held))
        else:
            saved = r.arrays(cache)
            if not all(np.array_equal(x, saved[k]) for k, x in physical(held).items()):
                raise ValueError("control panel changed")
            simple = {
                name: {k: saved[k][i] for k in ("score", "early", "bids")}
                for i, name in enumerate(saved["policies"].tolist())
            }
            extra, meta = neural(path, aided, spec, test)
            raw = bundle({**simple, **extra}, aided, held)
            report = evaluation(raw)
            report.update(sha256=hashes, training=meta)
            out.mkdir(exist_ok=True, parents=True)
            r.write(out / f"transfer-{key}.json", report)
            with (out / f"transfer-{key}.npz").open("xb") as f:
                np.savez_compressed(f, **raw)
        del fit, test
        print(stage, key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("controls", "report"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evaluate(args.path, args.out, args.stage)
