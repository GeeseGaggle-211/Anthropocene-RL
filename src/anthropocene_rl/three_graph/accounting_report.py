"""Separate additional supervision, physical information and culling arithmetic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import accounting_probe as a
from . import harvest_probe as h
from . import harvest_report as z
from . import herd_data
from . import opportunity_report as r
from .landscape_report import checksum, matches

KEYS = ("picks", "crew", "bid")
FOOD = z.COLUMN["complete"]
RECEIPTS = z.COLUMN["receipts"]
MEAT = z.COLUMN["slaughter"]
READ = ("production", "direct", "plus_estimate")
SCORES = ("missed", "receipts", "production", "slaughter", "eaten", "missing", "stock", "animals")


def cull(counts, carcass, targets):
    """Expectation using opening counts only. Zero means unarmed in these two panels."""
    if any(v < 0 for v in counts.values()) or not np.isfinite(targets).all() or (targets < 0).any():
        raise ValueError("invalid opening or target")
    count = sum(counts.values())
    if not count:
        return np.zeros_like(targets, dtype=np.float64)
    yield_per_head = sum(n * carcass[species] for species, n in counts.items()) / count
    return np.where(targets > 0, np.maximum(0, count - targets) * yield_per_head, 0.0)


def estimates(rows, rules):
    carcass = {k: v["carcass"] for k, v in rules.items()}
    values = []
    for row in rows:
        counts, _ = herd_data.knowledge(row.view, rules)
        t = np.asarray(row.x)[:, h.d.ACTION_NAMES.index("cull")] * h.d.SCALES["Economy"][3]
        if not np.allclose(t, t.round()) or ((t > 0) & (t.round() < 4)).any():
            raise ValueError("unexpected livestock instruction")
        values.append(cull(counts, carcass, t.round()))
    return np.concatenate(values)


@torch.inference_mode()
def additional(path, spec, test):
    outputs, training = {}, {}
    for arm in h.p.ARMS:
        for variant in a.VARIANTS:
            for seed in h.p.SEEDS:
                model, info = a.load(path, arm, variant, seed)
                if not matches(spec, info["spec"]):
                    raise ValueError("different training representation")
                training[info["tag"]] = info["history"]
                pairs = [model.predict(b) for b in test]
                for name, values in zip(("shared", "cost"), zip(*pairs, strict=True), strict=True):
                    outputs[f"{arm}_{variant}_{name}_{seed}"] = torch.cat(values).numpy()
    return outputs, training


def capture(previous, scores, extra):
    """Reproduce every retained choice before comparing the new selectors."""
    indices = {k: i for i, k in enumerate(previous["policies"])}
    for k, pred in scores.items():
        for field, v in zip(KEYS, z.choices(previous["sizes"], pred), strict=True):
            np.testing.assert_array_equal(previous[field][indices[k]], v)
    if set(scores) & set(extra) or set(extra) & set(indices):
        raise ValueError("repeated auxiliary variant")
    choices = [z.choices(previous["sizes"], v) for v in extra.values()]
    raw = {field: np.stack(q) for field, q in zip(KEYS, zip(*choices, strict=True), strict=True)}
    raw["policies"] = np.asarray(list(extra))
    # Summed-source versions mix different primary estimators. Use only
    # the direct primary forecasts for the inference-time comparison.
    all_scores = {k: v for k, v in (scores | extra).items() if "_sum_" not in k}
    raw["estimators"] = np.asarray(list(all_scores))
    raw["predicted"] = np.stack([v[:, [FOOD, RECEIPTS]] for v in all_scores.values()])
    return raw


def liquidation(data, raw):
    sizes = data["sizes"]
    start = sizes.cumsum() - sizes
    y = data["truth"].astype(np.float64)
    n = len(start)
    m = raw["estimated"]
    scores = raw["predicted"].astype(np.float64)
    names = list(raw["estimators"])
    if (
        m.shape != (len(y),)
        or (m < 0).any()
        or scores.shape != (len(names), len(y), 2)
        or not all(np.isfinite(x).all() for x in (m, scores))
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid public estimates")
    rank = np.stack([scores[:, :, 0], scores[:, :, 1], scores[:, :, 0] + m], axis=1)
    rank = rank.reshape(-1, len(m))
    rank = np.concatenate([rank, m[None], y[:, RECEIPTS][None]], axis=0)
    orders = np.stack([v.argmax(1) for v in np.split(rank, start[1:], axis=1)], 1)
    ids = {k: i for i, k in enumerate(data["policies"])}
    for j, name in enumerate(names):
        picks = data["picks"][ids[name]]
        np.testing.assert_array_equal(picks[:, 3], orders[3 * j])
        np.testing.assert_array_equal(picks[:, 6], orders[3 * j + 1])
    best = np.maximum.reduceat(y[:, RECEIPTS], start)

    def extract(q):
        return np.stack(
            [
                best - q[..., RECEIPTS],
                q[..., RECEIPTS],
                q[..., FOOD],
                q[..., MEAT],
                *(q[..., z.COLUMN[k]] for k in ("consumed", "missing", "stock", "animals")),
            ],
            -1,
        ).mean(-2)

    result = extract(y[orders + start])
    group = result[:-2].reshape(len(names), len(READ), len(SCORES))
    metrics = dict(zip(names, group, strict=True))

    def record(v):
        return dict(zip(SCORES, np.round(v, 6).tolist(), strict=True))

    def table(g):
        return {k: dict(zip(READ, map(record, v), strict=True)) for k, v in g.items()}

    gap = abs(m - y[:, MEAT])
    return dict(
        states=n,
        offers=len(m),
        positive=int((m > 0).sum()),
        observed=int((y[:, MEAT] > 0).sum()),
        exact=int((gap < 1e-4).sum()),
        error=z.means(dict(absolute=gap, active=gap[y[:, MEAT] > 0], bias=m - y[:, MEAT])),
        maximum=float(gap.max()),
        estimate_only=record(result[-2]),
        oracle=record(result[-1]),
        native=record(extract(data["native"].astype(np.float64))),
        mean=table(r.pool_seeds(metrics)),
        individual=table(metrics),
    )


def report(previous, raw):
    data = {k: previous[k] for k in ("sizes", "native", "truth", "fields", "panels")}
    include = [q for q, k in enumerate(previous["policies"]) if not k.startswith("prior_")]
    for k in (*KEYS, "policies"):
        data[k] = np.concatenate([previous[k][include], raw[k]])
    if len(set(data["policies"])) != len(data["policies"]):
        raise ValueError("duplicate forecasters")
    result = {label: z.report(data, label) for label in z.PANELS}
    result["all"] = z.report(data)
    result["liquidation"] = liquidation(data, raw)
    return result


def run(path, out):
    previous = r.arrays(out / "harvest.npz")
    fit, spec, _ = h.training(path)
    rows = [row for label in z.PANELS for row in h.read(path, 83, label)]
    np.testing.assert_array_equal(previous["truth"], torch.cat([q.labels for q in rows]))
    np.testing.assert_array_equal(previous["native"], torch.stack([q.native for q in rows]))
    batches = r.blocks(rows, spec)
    scores, _ = z.forecasts(path, fit, spec, batches)
    extra, training = additional(path, spec, batches)
    raw = capture(previous, scores, extra)
    rules = json.loads((out / "herds.json").read_text())["rules"]
    raw["estimated"] = estimates(rows, rules)
    results = report(previous, raw)
    results["training"] = training
    results["yields"] = {k: v["carcass"] for k, v in rules.items()}
    results["source"] = checksum(out / "harvest.npz")
    with (out / "accounting.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "accounting.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
