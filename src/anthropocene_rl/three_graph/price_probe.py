"""Isolate price response and the diagnostic value of one market observation."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import nn

from .farm_herd_probe import TEST, TRAIN
from .market_probe import invoke, load, quote, schedule, views
from .trade_probe import encode

FIT = (0.2, 0.4, 0.6, 0.9, 1.3, 1.8, 2.5, 3.5, 5, 9)
HELD = (0.3, 0.5, 0.75, 1.1, 1.55, 2.2, 3, 4.25, 7)
OBSERVE = 2.0
VALUES = (0.25, 1.0, 2.0)
TRANSFER = (0.5, 1.5)
FIELDS = ("imports", "exports", "housing")


def panel(probe, seed):
    rows = views(probe, seed)
    prices = HELD if seed == TEST else FIT
    plans = [quote(2, v, 0) for v in (OBSERVE, *prices)]
    result = invoke(probe, seed, "execute", [plans for _ in rows])
    y = torch.tensor([[[b[k] for k in FIELDS] for b in root] for root in result])
    return rows, y


def interpolate(distance, labels):
    # Average equally close training neighbors, including indistinguishable twins.
    nearest = distance <= distance.min(1, keepdim=True).values + 1e-6
    weights = nearest.float() / nearest.sum(1, keepdim=True)
    means = torch.einsum("ij,jkf->ikf", weights, labels)
    fit, held = torch.tensor(FIT), torch.tensor(HELD)
    hi = torch.searchsorted(fit, held)
    frac = (held - fit[hi - 1]) / (fit[hi] - fit[hi - 1])
    return torch.lerp(means[:, hi - 1], means[:, hi], frac[None, :, None])


def inputs(z, receipt, prices):
    x = torch.cat((z, receipt / 20), -1)
    return torch.cat(
        (
            x[:, None].expand(-1, len(prices), -1),
            torch.tensor(prices)[None, :, None].expand(len(z), -1, -1),
        ),
        -1,
    )


def margins(state):
    prices = state.shape[1]
    i, j = torch.triu_indices(prices, prices, 1)
    v = value(state)
    return v[:, i] - v[:, j]


def ranking(pred, actual):
    diff = margins(actual)
    mask = diff.abs() >= 1e-5
    signed = margins(pred) * diff.sign()
    count = mask.sum().clamp_min(1)
    loss = (torch.nn.functional.softplus(-signed) * mask).sum() / count
    accuracy = ((signed > 0) & mask).sum() / count
    return loss, accuracy


def learn(x, labels, test, seed, paired=False):
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(x.size(-1), 64), nn.GELU(), nn.Linear(64, 3))
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    chunks, order = schedule()
    for j in order:
        idx = chunks[j]
        pred = head(x[idx])
        err = pred - labels[idx] / 20
        loss = err.square().mean() + (err - err.mean(1, keepdim=True)).square().mean()
        if paired:
            loss = loss + ranking(pred * 20, labels[idx])[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        return head(test) * 20


def run(probe, path, out):
    reg, models, _ = load(path)
    with ThreadPoolExecutor(3) as pool:
        panels = list(pool.map(lambda s: panel(probe, s), (*TRAIN, TEST)))
    rows = [r for block, _ in panels for r in block]
    b, stock, _ = encode(rows, reg)
    n = sum(len(block) for block, _ in panels[:-1])
    labels = torch.cat([y[:, 1:] for _, y in panels[:-1]])
    feedback = torch.cat([y[:, 0] for _, y in panels])
    records = [
        dict(stock=s, receipt=f, actual=a, models={})
        for s, f, a in zip(
            stock[n:, 1].tolist(), feedback[n:].tolist(), panels[-1][1][:, 1:].tolist(), strict=True
        )
    ]
    with torch.no_grad():
        features = {arm: m.represent(b)[0] for arm, m in models.items()}
    for condition, signals in (("public", torch.zeros_like(feedback)), ("receipt", feedback)):
        lookup = torch.cat((stock[:, 1:], signals), 1)
        distance = torch.cdist(lookup[n:], lookup[:n], compute_mode="donot_use_mm_for_euclid_dist")
        predictions = {
            "nearest": interpolate(distance, labels),
            "constant": interpolate(torch.zeros_like(distance), labels),
        }
        for arm, z in features.items():
            x = inputs(z[:n], signals[:n], FIT)
            test = inputs(z[n:], signals[n:], HELD)
            for seed in TRAIN:
                for paired in (False, True):
                    key = arm + ("_paired" if paired else "") + f"_{seed}"
                    predictions[key] = learn(x, labels, test, seed, paired)
        for arm, p in predictions.items():
            if condition == "public" and not torch.equal(p[::2], p[1::2]):
                raise ValueError("public forecast differs across hidden twins")
            for row, pred in zip(records, p.tolist(), strict=True):
                row["models"].setdefault(arm, {})[condition] = pred
    out.mkdir(parents=True, exist_ok=True)
    with (out / "price.jsonl").open("x") as f:
        for row in records:
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    report = summarize(records)
    with (out / "price.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))


def errors(diff):
    return dict(zip(FIELDS, [round(x, 5) for x in diff.abs().mean((0, 1)).tolist()], strict=True))


def value(x, weights=VALUES):
    return x[:, :, 0, None] + x[:, :, 2, None] * torch.tensor(weights)


def regrets(y, p, weights=VALUES):
    v = value(y, weights)
    chosen = value(p, weights).argmax(1, keepdim=True)
    diff = v.amax(1) - v.gather(1, chosen).squeeze(1)
    return dict(mean=round(float(diff.mean()), 5), by_weight=diff.mean(0).tolist())


def summarize(records):
    y = torch.tensor([r["actual"] for r in records])
    v = value(y)
    fixed = v.amax(1).mean(0) - v.mean(0).amax(0)
    public = v.amax(1).mean(0) - ((v[::2] + v[1::2]) / 2).amax(1).mean(0)
    changes = y.diff(dim=1)
    report = dict(
        roots=len(y),
        prices=HELD,
        weights=VALUES,
        transfer_weights=TRANSFER,
        zero_change=errors(changes),
        changed=int((changes[:, :, 0].abs() > 1e-5).sum()),
        common_lower=errors((y[::2] - y[1::2]) / 2),
        fixed_hindsight_regret=fixed.tolist(),
        public_min_regret=public.tolist(),
    )
    for arm in records[0]["models"]:
        report[arm] = {}
        for name in ("public", "receipt"):
            p = torch.tensor([r["models"][arm][name] for r in records])
            report[arm][name] = dict(
                pair_accuracy=round(float(ranking(p, y)[1]), 5),
                level=errors(p - y),
                delta=errors(p.diff(dim=1) - changes),
                regret=regrets(y, p),
                transfer=regrets(y, p, TRANSFER),
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("evidence/three-graph-elder"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.probe, args.path, args.out)
