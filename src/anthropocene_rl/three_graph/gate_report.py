"""Natural teacher frequency, mode likelihood, forecast errors and realized outcomes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import gate_probe as p
from . import opportunity_report as r
from . import union_report as u
from .landscape_report import checksum

d = p.d
SPLIT = (
    "stream",
    "panel",
    "t",
    "owner",
    "residents",
    "mask",
    "draws",
    "choice",
    "frequency",
    "outcomes",
)


def regions(panel):
    maps = np.isin(panel, d.p.ld.SHAPES)
    masks = dict(all=np.ones(len(panel), bool), maps=maps, towns=~maps)
    masks.update({str(tag): panel == tag for tag in np.unique(panel)})
    return {k: v for k, v in masks.items() if v.any()}


def summary(raw):
    train = {k: raw["fit_" + k] for k in SPLIT}
    for x, held in ((train, False), (raw, True)):
        d.validate(x, held)
    mask = raw["mask"]
    out = raw["logp"].astype(float)
    names = list(raw["names"])
    n = len(raw["draws"])
    if (
        out.shape != (len(names), n, p.N)
        or len(names) != len(set(names))
        or not np.isfinite(out).all()
        or (out[:, ~mask] != 0).any()
    ):
        raise ValueError("invalid mode likelihoods")
    prob = np.exp(out) * mask[None]
    if not np.allclose(prob.sum(2), 1, rtol=1e-6):
        raise ValueError("unnormalized mode likelihoods")
    loss = -out[:, np.arange(n), raw["choice"]]
    top = prob == prob.max(2, keepdims=True)
    match = top[:, np.arange(n), raw["choice"]] / top.sum(2)
    brier = ((prob - np.eye(p.N)[raw["choice"]][None]) ** 2).sum(2)
    results = {}
    for k, take in regions(raw["panel"]).items():
        scores = np.stack(
            [
                loss[:, take].mean(1),
                match[:, take].mean(1),
                brier[:, take].mean(1),
                prob[:, take, 1].mean(1),
                np.average(prob[:, take, 1], axis=1, weights=raw["residents"][take]),
            ],
            1,
        )
        stats = {}
        for name in sorted({s[:-3] for s in names}):
            ids = [i for i, t in enumerate(names) if t[:-3] == name]
            stats[name] = dict(mean=scores[ids].mean(0).tolist(), individual=scores[ids].tolist())
        results[k] = dict(
            teacher=d.distribution(raw, take), scores=stats, settlements=int(take.sum())
        )
    active = raw["frequency"] > 0

    def centered(x):
        return x - (x * active[..., None]).sum(-2, keepdims=True) / active.sum(1)[:, None, None]

    target = raw["outcomes"]
    estimate = raw["cost"].astype(float)
    true = centered(target)
    pred = centered(estimate)
    delta = np.abs(pred - true[:, :, :])
    informative = active & (active.sum(1) > 1)[:, None]
    if not np.isfinite(delta).all() or not np.isfinite(raw["absolute"]).all():
        raise ValueError("bad program forecasts")
    errors = {"zero": np.abs(true[informative]).mean(0).tolist()}
    for name, x in zip(raw["forecasters"], delta, strict=True):
        errors[str(name)] = x[informative].mean(0).tolist()
    return dict(
        terms=["cross_entropy", "top_accuracy", "brier", "economy", "economy_by_resident"],
        modes=list(d.MODES),
        fitting={k: d.distribution(train, z) for k, z in regions(train["panel"]).items()},
        inspection=results,
        fields=list(d.QUESTIONS),
        effect_error=errors,
        mode_observations=int(informative.sum()),
    )


@torch.inference_mode()
def assess(path, out):
    fit = p.load(path)
    obs = p.load(path, True)
    mask = torch.as_tensor(obs["mask"])
    alts = {}
    levels = {}
    cost = {}
    curves = {}
    for arm in p.a.ARMS:
        for seed in p.a.SEEDS:
            key = p.a.key(arm, seed)
            alts[f"{arm}_base_{seed}"] = torch.as_tensor(obs[key + "_mode"]).masked_fill(
                ~mask, -torch.inf
            )
    for name, (arm, version, seed) in p.METHODS.items():
        if version in p.SIMPLE:
            alts[name] = p.constant(fit, version)[p.support_index(mask)].masked_fill(
                ~mask, -torch.inf
            )
            continue
        model, raw = p.restore(path, name, obs["source"])
        scores, forecast, diff = model.predict(*p.visible(obs, p.a.key(arm, seed), version))
        if version != "muted":
            curves[name] = raw["log"]
        alts[name] = scores
        if version in ("forecast", "linked"):
            levels[name] = forecast.numpy()
            cost[name] = diff.numpy()
    logp = torch.stack(list(alts.values())).double().log_softmax(-1).masked_fill(~mask[None], 0)
    arrays = {**{k: obs[k] for k in SPLIT}, **{"fit_" + k: fit[k] for k in SPLIT}}
    arrays.update(
        names=np.array(list(alts)),
        logp=logp.numpy(),
        forecasters=np.array(list(levels)),
        absolute=np.stack(list(levels.values())),
        cost=np.stack(list(cost.values())),
    )
    report = summary(arrays)
    doc = dict(
        sha256={s.name: checksum(s) for s in sorted(path.glob("*.pt"))}, history=curves, **report
    )
    with (out / "gate-weight.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)
    r.write(out / "gate-weight.json", doc)


def combined(data, old, methods=p.METHODS):
    u.validate(old)
    for k in (
        "panel",
        "regime",
        "time",
        "owner",
        "population",
        "native",
        "truth",
        "sizes",
        "fields",
        "side",
    ):
        if not np.array_equal(data[k], old[k]):
            raise ValueError("gate comparisons do not share an opening")
    if data["methods"].tolist() != list(methods):
        raise ValueError("missing gate")

    def outcomes(raw):
        ix = raw["indices"] + raw["counts"].cumsum() - raw["counts"]
        y = np.concatenate([raw["outputs"], raw["behavior"]], axis=1)
        return dict(zip(raw["methods"], y[ix], strict=True))

    direct = outcomes(data)
    prior = outcomes(old)
    for tag, x in prior.items():
        if tag.startswith("pooled_") or tag in d.m.FIXED:
            direct[tag] = x
    fields = (*d.p.ld.FIELDS, *u.old.SIDE)
    report = {}
    for name, take in regions(data["regime"]).items():
        n = data["population"][take]
        selected = {}
        for k in sorted({tag[:-3] for tag in direct}):
            z = np.stack([direct[k + "_" + str(s)][take] for s in p.a.SEEDS]).astype(float)
            selected[k] = dict(
                per_start=z.mean(1).tolist(),
                mean=z.mean((0, 1)).tolist(),
                weighted=np.average(z.mean(0), axis=0, weights=n).tolist(),
            )
        native = data["native"][take].astype(float)
        report[name] = dict(
            count=int(take.sum()),
            native=native.mean(0).tolist(),
            native_weighted=np.average(native, axis=0, weights=n).tolist(),
            scores=selected,
        )
    return dict(fields=list(fields), groups=report)


def direct(path, out):
    with np.load(out / "union.npz", allow_pickle=False) as f:
        old = dict(f)
    _, data, coverage = u.inspect(path, tuple(p.METHODS), path.parent / "common")
    doc = combined(data, old)
    with (out / "gate-play.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    r.write(out / "gate-play.json", dict(coverage=coverage, **doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    (direct if args.direct else assess)(args.path, args.out)
