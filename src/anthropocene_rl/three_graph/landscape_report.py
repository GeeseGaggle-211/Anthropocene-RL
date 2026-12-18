"""Frozen paired evaluation of heterogeneous menus or the separate coastal factorial."""

from __future__ import annotations

import argparse
import gzip
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import coastal_probe as sea
from . import landscape_data as ld
from . import landscape_probe as net
from . import opportunity_data as d
from .landscape_controls import Controls
from .opportunity_report import chance_gap, pool_seeds, summarize, write

OUTPUT = Path("evidence/three-graph-elder/opportunity")
ABSOLUTE = dict(detached="shared", joint="aux", product="aux_product", local="aux_local")
LOWER = {"deaths", "shortfall"}
EPS = 1.0e-5


def checksum(path):
    with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def counts(rows):
    total = Counter(roots=len(rows))
    for row in rows:
        total.update(row.counts)
        total.update(
            actions=len(row.y),
            entities=len(row.view.entities),
            edges=len(row.view.edges),
            candidates=len(row.view.candidates),
        )
    return dict(sorted(total.items()))


def matches(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(v, b[k]) for k, v in a.items())
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    return a == b


@torch.inference_mode()
def neural(path, prefix, variants, spec, batches):
    predictions = {}
    training = {}
    for arm, variant in variants:
        for seed in d.TRAINING:
            model, raw = net.restore(path, arm, variant, seed, prefix)
            if not matches(raw["spec"], spec):
                raise ValueError("changed normalization or schema")
            key = f"{arm}_{variant}_{seed}"
            absolute = f"{arm}_{ABSOLUTE[variant]}_{seed}"
            training[key] = {
                "history": raw["history"],
                "parameters": sum(t.numel() for t in model.parameters()),
            }
            values = [model.predict(b) for b in batches]
            predictions[absolute], predictions[key] = (
                torch.cat(z) for z in zip(*values, strict=True)
            )
    return predictions, training


def pack(rows, fields, predictions, subset, cluster):
    """Store per-request primary scores and the best indices for every target."""
    truth = torch.cat([r.y for r in rows]).numpy()
    native = torch.stack([r.native for r in rows]).numpy()
    sizes = np.array([len(r.y) for r in rows])
    if sizes.min() < 1 or sizes.max() > 255:
        raise ValueError("review the stored action-index width")
    cut = np.cumsum(sizes)[:-1]
    y = np.split(truth, cut)
    sign = np.array([-1 if k in LOWER else 1 for k in fields])
    primary, choices, winners, errors = [], [], [], []
    for prediction in predictions.values():
        if tuple(prediction.shape) != truth.shape or not prediction.isfinite().all():
            raise ValueError("invalid candidate scores")
        p = prediction.numpy()
        pieces = np.split(p, cut)
        # Stable catalog order breaks exact ties consistently across scorers.
        primary.append(p[:, 0])
        choices.append([np.resize(np.argsort(-a[:, 0], kind="stable"), 3) for a in pieces])
        winners.append([np.argmax(a * sign, axis=0) for a in pieces])
        delta = [a - b for a, b in zip(pieces, y, strict=True)]
        errors.append([np.abs(v - v.mean(0)).mean(0) for v in delta])
    return dict(
        fields=np.array(fields),
        policies=np.array(list(predictions)),
        truth=truth,
        native=native,
        sizes=sizes,
        sign=sign,
        primary=np.stack(primary),
        shortlist=np.array(choices, dtype=np.uint8),
        picks=np.array(winners, dtype=np.uint8),
        error=np.array(errors, dtype=np.float32),
        index=np.array([r.t for r in rows]),
        panel=np.array(subset),
        cluster=np.array(cluster),
    )


def outcomes(raw):
    """Each root and each initialization casts one vote. No policy ensembling."""
    y = raw["truth"].astype(np.float64)
    n = raw["sizes"]
    start = n.cumsum() - n
    best = np.maximum.reduceat(y * raw["sign"], start, axis=0)
    worst = np.minimum.reduceat(y * raw["sign"], start, axis=0)
    ref = raw["native"].astype(np.float64)
    uniform = np.add.reduceat(y, start, axis=0) / n[:, None]
    values = y[start[None, :, None] + raw["picks"], np.arange(y.shape[1])]
    costs = best - values * raw["sign"]
    contenders = y[start[None, :, None] + raw["shortlist"], 0]
    gap3 = best[:, 0] - contenders.max(2)
    chance3 = np.array(
        [chance_gap(a, min(len(a), 3)) for a in np.split(y[:, 0], np.cumsum(n)[:-1])]
    )
    active = (best - worst) > EPS
    pairs = np.array(
        [
            [chance_gap(a, 1) for a in np.split(y[:, 0], np.cumsum(n)[:-1])],
            best[:, 0] - uniform[:, 0],
        ]
    )
    if not np.allclose(*pairs) or not np.allclose(contenders[:, :, 0], values[:, :, 0]):
        raise ValueError("mismatched choice")
    return best, ref, uniform, values, costs, gap3, chance3, active


def score(raw, masks):
    fields = raw["fields"].tolist()
    names = raw["policies"].tolist()
    best, ref, uniform, values, costs, gap3, chance3, active = outcomes(raw)
    primary = active[:, 0]
    metrics = {
        "regret": costs[:, :, 0],
        "top3": gap3,
        "best_fraction": np.where(primary, (costs[:, :, 0] <= EPS).astype(float), np.nan),
        "above_native": (values[:, :, 0] > ref[:, 0] + EPS).astype(float),
        "below_native": (values[:, :, 0] < ref[:, 0] - EPS).astype(float),
        "contrast_mae": raw["error"][:, :, 0],
    }
    # Physical quantities accompanying the food choice, not independent maxima.
    start = raw["sizes"].cumsum() - raw["sizes"]
    actual = raw["truth"][start + raw["picks"][:, :, 0]]
    for k in (
        "food",
        "non_slaughter",
        "people",
        "welfare",
        "deaths",
        "shortfall",
        "slaughter",
        "fish",
        "offshore",
        "stock",
        "trades",
        "innovation",
    ):
        if k in fields:
            metrics["selected_" + k] = actual[:, :, fields.index(k)]
    all_metrics = np.stack(list(metrics.values()), axis=-1)
    by_model = dict(zip(names, all_metrics, strict=True))
    means = pool_seeds(by_model)
    contrasts = pool_seeds(dict(zip(names, costs, strict=True)))

    def summarize_metrics(row, mask=slice(None)):
        return {k: summarize(v) for k, v in zip(metrics, row[mask].T, strict=True)}

    report = {
        "comparators": {
            "roots": len(best),
            "actions": len(raw["truth"]),
            "active": int(primary.sum()),
            "native": summarize(ref[:, 0]),
            "ceiling": summarize(best[:, 0]),
            "above_ceiling": summarize(ref[:, 0] > best[:, 0] + EPS),
            "below_ceiling": summarize(ref[:, 0] < best[:, 0] - EPS),
            "random_regret": summarize(best[:, 0] - uniform[:, 0]),
            "random_top3": summarize(chance3),
        },
        "means": {k: summarize_metrics(v) for k, v in means.items()},
        "per_fit": {k: summarize_metrics(v) for k, v in by_model.items()},
        "strata": {},
        "effects": {},
    }
    for name, mask in masks.items():
        if not np.any(mask):
            continue
        report["strata"][name] = dict(
            roots=int(mask.sum()),
            active=int(primary[mask].sum()),
            native=summarize(ref[mask, 0]),
            ceiling=summarize(best[mask, 0]),
            uniform=summarize(uniform[mask, 0]),
            random_top3=summarize(chance3[mask]),
            regret={k: summarize(v[mask, 0]) for k, v in means.items()},
            top3={k: summarize(v[mask, 1]) for k, v in means.items()},
        )
    for j, field in enumerate(fields):
        valid = active[:, j]
        report["effects"][field] = dict(
            active=int(valid.sum()),
            native=summarize(ref[:, j]),
            uniform=summarize(uniform[:, j]),
            random_regret=summarize((best[:, j] - uniform[:, j] * raw["sign"][j])[valid]),
            regret={k: summarize(v[valid, j]) for k, v in contrasts.items()},
        )

    # Report paired dispersion by the largest unit available. All held maps
    # share one seed, so shape means are sensitivity checks, never confidence intervals.
    def paired(a, b):
        x = means[a][:, 0] - means[b][:, 0]
        cluster = raw["cluster"]
        diffs = np.array([x[cluster == i].mean() for i in np.unique(cluster)])
        return dict(
            mean=summarize(x),
            below=int((diffs < -EPS).sum()),
            above=int((diffs > EPS).sum()),
            groups=len(diffs),
            min=round(float(diffs.min()), 6),
            max=round(float(diffs.max()), 6),
        )

    ref_keys = ["flat_joint", "interaction", "trees"]
    report["paired"] = {}
    for arm in net.base.ARMS:
        for key in [
            arm + "_shared",
            arm + "_detached",
            arm + "_product",
            arm + "_local",
            *ref_keys,
        ]:
            k = arm + "_joint"
            if key in means and key != k:
                report["paired"][k + " minus " + key] = paired(k, key)
    return report


def coastal(raw):
    """Difference-in-differences between matched technologies at fixed crews."""
    size = len(raw["sizes"]) // 8
    truth = raw["truth"].reshape(size, 8, 5, 2, -1)
    score = raw["primary"].reshape(-1, size, 8, 5, 2)
    rates = {}
    for j, k in enumerate(sea.SKILLS):
        low = [v for v in range(8) if not (v >> j) & 1]
        high = [v + (1 << j) for v in low]
        value = truth[:, :, :, :, 0]

        def shift(y, high=high, low=low):
            return y[..., high, :, :] - y[..., low, :, :]

        effect = shift(value)
        actual = effect[..., 1:, :] - effect[..., :1, :]
        estimated = shift(score)
        error = estimated[..., 1:, :] - estimated[..., :1, :] - actual
        important = np.abs(actual) > 0.05
        rates[k] = dict(
            paired_requests=effect.size,
            changed=int((np.abs(effect) > EPS).sum()),
            average=summarize(effect),
            changed_staff=int((value[:, high].argmax(2) != value[:, low].argmax(2)).sum()),
            comparisons=actual.size,
            material=int(important.sum()),
            zero_mae=summarize(np.abs(actual)),
            mae={
                n: summarize(np.abs(e))
                for n, e in pool_seeds(
                    dict(zip(raw["policies"], np.abs(error), strict=True))
                ).items()
            },
        )
    return rates


def evaluate(path, out, prefix):
    if prefix == "coast":
        train = sea.panel(path, d.TRAINING)
        fit, spec, _ = net.specification(train, sea.FIELDS, sea.GROUPS, size=16)
        test = sea.panel(path, [83])
        variants = sea.VARIANTS
        index = np.array([r.t for r in test])
        subset = ["joined" if r.t == 7 else "other" for r in test]
        cluster = np.arange(len(test)) // 8
        masks = dict(
            joined=index == 7, other=index != 7, sailing=index % 2 == 1, no_sailing=index % 2 == 0
        )
        files = [path / f"{s}.jsonl" for s in (*d.TRAINING, 83)]
        engine = "36f799d38a3993e75bd32e179e28749510538788"
    else:
        train = net.panel(path, ld.FIT)
        fit, spec, _ = net.specification(train)
        variants = net.fits()
        test = []
        subset = []
        for seed, shape in ld.HELD:
            rows = net.panel(path, [(seed, shape)])
            test.extend(rows)
            subset.extend([shape] * len(rows))
        index = np.array([r.t for r in test])
        cluster = np.array(subset)
        masks = {m: cluster == m for m in ld.SHAPES}
        masks.update(early=index < 7, middle=(index >= 7) & (index < 28), late=index >= 28)
        for key in (
            "AnimalHusbandry",
            "Dairying",
            "Watercraft",
            "Netmaking",
            "FishWeirs",
            "Plough",
            "Irrigation",
        ):
            masks[key] = np.array([bool(r.counts["mastered/" + key]) for r in test])
        files = [path / f"{s}-{m}.gz" for s, m in ld.FIT + ld.HELD]
        engine = "0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2"
    ctrl = Controls(fit, spec)
    batches = [
        b for b, _ in ld.batches(test, d.Registry(spec["names"]), spec["columns"], spec["acts"])
    ]
    predictions = ctrl.predict(batches)
    extra, meta = neural(path, prefix, variants, spec, batches)
    predictions.update(extra)
    raw = pack(test, spec["fields"], predictions, subset, cluster)
    summary = score(raw, masks)
    if prefix == "coast":
        summary["skills"] = coastal(raw)
    summary.update(
        engine=engine,
        training=meta,
        fit=counts(train),
        test=counts(test),
        sha256={f.name: checksum(f) for f in files},
    )
    out.mkdir(exist_ok=True, parents=True)
    with (out / f"{prefix}.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    write(out / f"{prefix}.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", choices=("coast", "world"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    evaluate(args.path, args.out, args.prefix)
