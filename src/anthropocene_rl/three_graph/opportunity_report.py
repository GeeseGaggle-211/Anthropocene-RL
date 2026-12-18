"""Inspect matched decisions, regret and actual branch effects, with frozen weights."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import opportunity_data as data
from . import opportunity_probe as probe
from .history_probe import CHARGES, HELD
from .opportunity_baselines import Controls, matrices

OUTPUT = Path("evidence/three-graph-elder/opportunity")
M = {k: i for i, k in enumerate(probe.MEASURES)}
THRESHOLDS = (10, 50)


def compact(rows, predictions):
    y = torch.cat([probe.outcomes(r.labels) for r in rows])
    sizes = [len(r.labels) for r in rows]
    opposite = torch.cat([probe.outcomes(r.opposite) for r in rows if r.opposite is not None])
    return dict(
        truth=y.numpy(),
        sizes=np.asarray(sizes),
        opposite=opposite.numpy(),
        native=probe.outcomes(torch.stack([r.native for r in rows])).numpy(),
        markets=torch.stack(
            [torch.tensor(r.common[: len(data.GOODS)]).argmax() for r in rows]
        ).numpy(),
        revised=np.asarray([bool(r.count["changed"]) for r in rows]),
        **{name: t.numpy() for name, t in predictions.items()},
    )


def audit(rows):
    counts = Counter()
    for r in rows:
        counts.update(r.count)
    counts.update(
        roots=len(rows),
        actions=sum(len(r.x) for r in rows),
        hidden_pairs=sum(r.opposite is not None for r in rows),
    )
    return dict(sorted(counts.items()))


def blocks(rows, spec):
    reg = data.Registry(spec["registry"])
    return [
        data.compile_batch(rows[i : i + probe.BATCH], reg, spec["columns"])
        for i in range(0, len(rows), probe.BATCH)
    ]


@torch.no_grad()
def forecasts(batches, models):
    result = {}
    for name, m in models.items():
        values = [m.predict(b) for b in batches]
        abs_y, delta = (torch.cat(group) for group in zip(*values, strict=True))
        key = name.replace("detached", "shared").replace("joint", "aux")
        result[key] = probe.outcomes(abs_y)
        result[name] = delta
    return result


def write(path, v):
    with path.open("x") as f:
        json.dump(v, f, indent=2, allow_nan=False)
        f.write("\n")


def fit_controls(path):
    rows = probe.train_rows(path)
    counts = audit(rows)
    batches, _, spec = probe.setup(rows)
    del rows
    # Persist just tensors. Refit the fixed controls cheaply from the same
    # public training rows, without loading arbitrary Python estimators.
    data = matrices(b for b, _ in batches)
    targets = probe.outcomes(torch.cat([y for _, y in batches]))
    with (path / "controls.pt").open("xb") as f:
        torch.save(dict(spec=spec, train=counts, inputs=data, targets=targets), f)


def read_controls(path):
    saved = torch.load(path / "controls.pt", weights_only=True)
    spec = saved["spec"]
    return spec, Controls(saved["inputs"], saved["targets"], spec["columns"]), saved["train"]


def models_at(path, spec):
    models = {}
    meta = {}
    for arm in probe.ARMS:
        for seed in probe.SEEDS:
            for treatment in ("detached", "joint"):
                model, raw = probe.restore(path, arm, treatment, seed)
                name = f"{arm}_{treatment}_{seed}"
                for k, x in spec.items():
                    y = raw["spec"][k]
                    if not (torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y):
                        raise ValueError("incompatible model normalization")
                models[name] = model
                meta[name] = {k: raw[k] for k in ("parameters", "history")}
    return models, meta


def evaluate(path):
    spec, controls, train = read_controls(path)
    models, meta = models_at(path, spec)
    manifest = dict(train=train, training=meta, panels={}, sha256={})
    for panel, n in data.PARTITIONS.items():
        rows = list(data.cases(path, 83, panel, n))
        batches = blocks(rows, spec)
        guesses = controls.predict(batches)
        guesses.update(forecasts(batches, models))
        if any(not p.isfinite().all() for p in guesses.values()):
            raise ValueError("nonfinite prediction")
        compressed = compact(rows, guesses)
        with (path / f"prediction-{panel}.npz").open("xb") as f:
            np.savez_compressed(f, **compressed)
        manifest["panels"][panel] = audit(rows)
        print(panel, len(rows), len(compressed["truth"]), flush=True)
    for file in [
        *(path / f"83-{p}.jsonl" for p in data.PARTITIONS),
        *(path / f"{s}-mix.jsonl" for s in data.TRAINING),
    ]:
        with file.open("rb") as f:
            manifest["sha256"][file.name] = hashlib.file_digest(f, "sha256").hexdigest()
    write(path / "manifest.json", manifest)


def arrays(datafile):
    with np.load(datafile, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def price(x, charges=CHARGES):
    return (
        x[..., M["received"], None]
        - x[..., M["paid"], None] * np.asarray(charges)
        + 0.25 * x[..., M["tools"], None]
    )


def loss(y, p, axis=-1):
    best = p.argmax(axis=axis, keepdims=True)
    return y.max(axis=axis) - np.take_along_axis(y, best, axis=axis).squeeze(axis)


def blind(y, alt):
    u, v = [price(a[:12].reshape(4, 3, -1)) for a in (y, alt)]
    return dict(
        unavoidable=float(((u.max(1) + v.max(1) - (u + v).max(1)) / 2).mean()),
        import_floor=float(np.abs(y[:, M["received"]] - alt[:, M["received"]]).mean() / 2),
        differ=float((np.abs(y[:, M["received"]] - alt[:, M["received"]]) > 1e-5).mean()),
    )


def chance_gap(y, k):
    # Exact top k without replacement, counting distinct requests.
    from math import comb

    return sum((max(y) - v) * comb(i, k - 1) for i, v in enumerate(sorted(y)) if i >= k - 1) / comb(
        len(y), k
    )


def decision(y, p):
    """Raw physical outputs and unanchored predictions. Only contrasts can be scored."""
    y0, p0 = y[:12].reshape(4, 3, -1), p[:12].reshape(4, 3, -1)
    f = y[:, M["local"]]
    g = p[:, M["local"]]
    grid = loss(y0[..., 0], p0[..., 0], axis=0)
    trade = loss(price(y0), price(p0), axis=1)
    # Resolve equal-score choices in catalog order, consistently for every model.
    j = np.argsort(-p[12:, 0], kind="stable") + 12
    ranks = np.argsort(-g, kind="stable")
    i, k = np.triu_indices(len(j), 1)
    target = f[12:][i] - f[12:][k]
    pred = g[12:][i] - g[12:][k]
    result = {
        "grid": grid.mean(),
        "grid_win": (grid <= 1e-5).mean(),
        "price": trade.mean(),
        "price_win": (trade <= 1e-5).mean(),
        "novel_charge": loss(price(y0, HELD), price(p0, HELD), 1).mean(),
        "mixed": f[12:].max() - f[j[0]],
        "mixed_win": float(f[j[0]] >= f[12:].max() - 1e-5),
        "top3": f[12:].max() - f[j[:3]].max(),
        "all": f.max() - f[ranks[0]],
        "all_win": float(f[ranks[0]] >= f.max() - 1e-5),
        "all_local": f[ranks[0]],
        "local_contrast": np.abs(target - pred).mean(),
        "mixed_costly": float(f[12:].max() - f[j[0]] > 50),
        "market_contrast": np.abs(np.diff(y0[..., 4] - p0[..., 4], axis=1)).mean(),
        "selected_imports": y0[..., 4][
            np.arange(4), price(p0, (0.75,)).squeeze(-1).argmax(1)
        ].mean(),
    }
    for threshold in THRESHOLDS:
        mask = np.abs(target) > threshold
        result[f"sign{threshold}"] = (
            float((np.sign(pred[mask]) == np.sign(target[mask])).mean()) if mask.any() else np.nan
        )
    for name in [
        "food",
        "animals",
        "learn",
        "milk",
        "net",
        "weir",
        "traction",
        "grazing",
        "expedition",
        "extraction",
        "livestock",
        "herding",
        "fishing",
        "agriculture",
    ]:
        t = y[12:, M[name]]
        result["effect_" + name] = loss(t, p[12:, M[name]]) if np.ptp(t) > 1e-5 else np.nan
    return result, j[:3]


def script(y, native):
    f = y[:, M["local"]]
    y0 = y[:12].reshape(4, 3, -1)
    val = price(y0)
    result = dict(
        local_oracle=f.max(),
        mixed_oracle=f[12:].max(),
        mixed_random=chance_gap(f[12:], 1),
        top3_random=chance_gap(f[12:], 3),
        grid_random=(y0[..., 0].max(0) - y0[..., 0].mean(0)).mean(),
        full_random=chance_gap(f, 1),
        native_local=native[M["local"]],
        native_food=native[M["food"]],
        native_animals=native[M["animals"]],
        native_slaughter=native[M["slaughter"]],
        native_learn=native[M["learn"]],
        native_received=native[M["received"]],
    )
    for i, name in enumerate(data.FOOD_JOBS):
        result["grid_" + name] = (y0[..., 0].max(0) - y0[i, :, 0]).mean()
        result["winner_" + name] = (y0[..., 0].max(0) - y0[i, :, 0] <= 1e-5).mean()
    for i, name in enumerate(("closed", "low", "high")):
        result[name] = (val.max(1) - val[:, i, :]).mean()
    for name in (
        "food",
        "animals",
        "learn",
        "milk",
        "net",
        "weir",
        "traction",
        "grazing",
        "expedition",
        "extraction",
        "livestock",
        "herding",
        "fishing",
        "agriculture",
    ):
        x = y[12:, M[name]]
        result["random_" + name] = x.max() - x.mean() if np.ptp(x) > 1e-5 else np.nan
    return result


def summarize(x):
    finite = x[np.isfinite(x)].astype(np.float64)
    if not len(finite):
        return None
    return round(float(finite.mean()), 6)


def pool_seeds(traces):
    out = {}
    for k, v in traces.items():
        if k.endswith("_73"):
            out[k[:-3]] = (v + traces[k[:-2] + "79"]) / 2
        elif not k.endswith("_79"):
            out[k] = v
    return out


def report(p):
    n = p["sizes"]
    n_alt = n[::4]
    truth = np.split(p["truth"].astype(np.float64), np.cumsum(n)[:-1])
    native = p["native"].astype(np.float64)
    alternative = np.split(p["opposite"].astype(np.float64), np.cumsum(n_alt)[:-1])
    pair = [blind(y, x) for y, x in zip(truth[::4], alternative, strict=True)]
    direct = [script(y, z) for y, z in zip(truth, native, strict=True)]
    summary = {
        "paired_supplier": {k: summarize(np.array([r[k] for r in pair])) for k in pair[0]},
        "direct": {k: summarize(np.array([r[k] for r in direct])) for k in direct[0]},
        "informative": {
            k: int(np.isfinite([r[k] for r in direct]).sum())
            for k in direct[0]
            if k.startswith("random_")
        },
    }
    traces = {}
    picks = {}
    for name, a in p.items():
        if name in ("truth", "sizes", "opposite", "native", "markets", "revised"):
            continue
        preds = np.split(a.astype(np.float64), np.cumsum(n)[:-1])
        ds = [decision(y, guess) for y, guess in zip(truth, preds, strict=True)]
        keys = list(ds[0][0])
        traces[name] = np.array([[x[k] for k in keys] for x, _ in ds])
        picks[name] = np.stack([v for _, v in ds]).astype(np.uint8)
    raw_traces = dict(traces)
    traces = pool_seeds(traces)

    def metrics(values):
        return {k: summarize(a) for k, a in zip(keys, values.T, strict=True)}

    summary["mean"] = {name: metrics(t) for name, t in traces.items()}
    summary["tails"] = {
        name: {
            k: round(float(np.quantile(t[:, keys.index(k)], 0.9)), 5)
            for k in ("grid", "mixed", "all", "price")
        }
        for name, t in traces.items()
    }
    summary["by_init"] = {
        name: {k: summarize(t[:, keys.index(k)]) for k in ("grid", "mixed", "all", "price", "top3")}
        for name, t in raw_traces.items()
        if name.endswith(("_73", "_79"))
    }
    # Re-sample scenarios, never individual plans. Conditional sensitivity only.
    ix = np.random.default_rng(73).integers(0, len(n), size=(2000, len(n)))

    def uncertainty(delta):
        return [
            round(float(q), 5)
            for q in [delta.mean(), *np.quantile(delta[ix].mean(1), [0.025, 0.975])]
        ]

    comparisons = {}
    for arm in probe.ARMS:
        for a, b in (("joint", "shared"), ("joint", "aux"), ("detached", "shared")):
            comparisons[arm + "_" + a + "-" + b] = traces[arm + "_" + a] - traces[arm + "_" + b]
        for name in ("trees", "interaction", "flat_joint"):
            comparisons[arm + "_joint-" + name] = traces[arm + "_joint"] - traces[name]
    summary["paired"] = {
        name: {
            k: uncertainty(t[:, keys.index(k)]) for k in ("grid", "mixed", "price", "all", "top3")
        }
        for name, t in comparisons.items()
    }
    raw = {
        "keys": np.array(keys),
        "policies": np.array(list(raw_traces)),
        "scores": np.stack(list(raw_traces.values())).astype(np.float32),
        "picks": np.stack(list(picks.values())),
        "sizes": n,
        "markets": p["markets"],
        "revised": p["revised"],
        "native": p["native"],
        "truth": p["truth"],
        "opposite": p["opposite"],
    }
    return summary, raw


def export(path, out):
    out.mkdir(exist_ok=True, parents=True)
    for panel in data.PARTITIONS:
        summary, raw = report(arrays(path / f"prediction-{panel}.npz"))
        write(out / f"{panel}.json", summary)
        with (out / f"{panel}.npz").open("xb") as f:
            np.savez_compressed(f, **raw)
    write(out / "manifest.json", json.loads((path / "manifest.json").read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("controls", "evaluate", "report"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.stage == "controls":
        fit_controls(args.path)
    elif args.stage == "evaluate":
        evaluate(args.path)
    else:
        export(args.path, args.out)
