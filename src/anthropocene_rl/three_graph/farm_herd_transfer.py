"""Matched two-year history, coarse projection and policy-transfer diagnostic.

Run with the learner's research-only CapitalProbe --farm-transfer data.
The automatic planner has unrestricted choices. Its return is a separate
benchmark and is never a target for either fitting stage.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn

from .dependency_probe import ARMS
from .farm_herd_probe import (
    PLANS,
    TEST,
    TRAIN,
    Scorer,
    batch,
    center,
    pairs,
    read,
    totals,
)
from .graph import Registry

TREATMENTS = ("current", "history", "projection")
HISTORY = ("farmers", "herders", "crop", "animal", "nutrition", "forage")


def extra_inputs(prior, commands, treatment):
    """All quantities precede the root. No future plan receipt is accepted."""
    if treatment not in TREATMENTS or len(prior) != 2:
        raise ValueError("expected one paired warmup")
    first, last = prior
    if [(r["farmers"], r["herders"]) for r in prior] != [(110, 3), (122, 3)]:
        raise ValueError("unexpected experimental staffing")
    x = torch.zeros(len(PLANS), 2 * len(HISTORY) + 2)
    if treatment == "current":
        return x
    x[:, :-2] = torch.tensor([r[k] for r in prior for k in HISTORY]).log1p()
    if treatment == "projection":
        # Ten-year persistence estimate. Interpolate crop response between
        # the two observed labor levels. Extrapolate care at the recent
        # per-herder rate. No future pasture, land or herd state is queried.
        fraction = commands[:, 1] * 10 / 12
        crop = first["crop"] + fraction * (last["crop"] - first["crop"])
        animal = last["animal"] * (3 + 10 * commands[:, 2]) / 3
        rough = torch.stack((crop, animal), dim=-1) * 10
        x[:, -2:] = (rough.clamp_min(0) / 100).round().log1p()
    return x


def prepare(rows, registry, treatment):
    # Keep the same public view, routes and existing end-of-turn flows in
    # every arm. Only the incremental history/projection channels vary.
    g, ids, actions, cmd, flat = batch(rows, registry)
    history = torch.stack(
        [extra_inputs(r.trace["prior"], c, treatment) for r, c in zip(rows, cmd, strict=True)]
    )
    return g, ids, actions, torch.cat([cmd, history], -1), flat


def outcomes(rows):
    pop = torch.tensor([r.trace["branches"][0][0]["n"] for r in rows])
    if any(
        len(r.trace["branches"]) != len(PLANS)
        or any(len(b) != 3 or b[0]["n"] != int(n) for b in r.trace["branches"])
        for r, n in zip(rows, pop, strict=True)
    ):
        raise ValueError("incomplete or unmatched fork")
    return (totals(rows) / pop[:, None]).float(), pop


def loss_for(scores, food, stage):
    error = center(scores - food)
    if stage == "pre":
        return (error / 10).square().mean()
    # Exact counterfactual policy gradient over all eight native returns.
    reward = (torch.softmax(scores / 2, dim=-1) * center(food)).sum(-1).mean()
    return -reward + (0.1 if stage == "retained" else 0.0) * error.square().mean()


def update(model, data, stage):
    pre = stage == "pre"
    opt = torch.optim.AdamW(model.parameters(), lr=0.003 if pre else 0.0003)
    rng = torch.Generator().manual_seed(73)
    for step in range(160 if pre else 40):
        if step % len(data) == 0:
            order = torch.randperm(len(data), generator=rng).tolist()
        b, food = data[order[step % len(data)]]
        opt.zero_grad(set_to_none=True)
        loss_for(10 * model(b), food, stage).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()


@torch.no_grad()
def report(model, batches, rows):
    food, pop = outcomes(rows)
    auto = torch.tensor([r.trace["automatic"] for r in rows]) / pop
    scores = torch.cat([10 * model(b) for b in batches])
    greedy = food.gather(1, scores.argmax(1, keepdim=True)).flatten()
    expected = (food * torch.softmax(scores / 2, dim=-1)).sum(1)
    best = food.amax(1)
    return {
        "pair_mae": float((pairs(scores) - pairs(food)).abs().mean()),
        "greedy_regret": float((best - greedy).mean()),
        "expected_regret": float((best - expected).mean()),
        "greedy_minus_automatic": float((greedy - auto).mean()),
        "expected_minus_automatic": float((expected - auto).mean()),
        "menu_ceiling_minus_automatic": float((best - auto).mean()),
        "roots_outside_menu": int((auto > best + 1e-4).sum()),
        "scores": scores.tolist(),
    }


def export_panel(rows, results, folder):
    """Archive predictions and held receipts separately from the learner inputs."""
    folder.mkdir(parents=True, exist_ok=True)
    summary = {
        name: {
            stage: {k: v for k, v in values.items() if k != "scores"}
            for stage, values in stages.items()
        }
        for name, stages in results.items()
    }
    food, pop = outcomes(rows)
    automatic = torch.tensor([r.trace["automatic"] for r in rows]) / pop
    report_data = {
        "plans": PLANS,
        "train": TRAIN,
        "held": TEST,
        "optimizer_seed": 73,
        "roots": len(rows),
        "automatic": float(automatic.mean()),
        "menu_best": float(food.amax(1).mean()),
        "runs": summary,
    }
    with (folder / "farm-herd-native.json").open("x") as f:
        json.dump(report_data, f, indent=2, allow_nan=False)
        f.write("\n")
    with (folder / "farm-herd-native.jsonl").open("x") as f:
        for i, r in enumerate(rows):
            scores = {
                name: {stage: values["scores"][i] for stage, values in stages.items()}
                for name, stages in results.items()
            }
            record = {
                "index": i,
                "crew": r.extra,
                "prior": r.trace["prior"],
                "population": int(pop[i]),
                "audit": r.trace["audit"],
                "food": totals([r])[0].tolist(),
                "scores": scores,
            }
            f.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


def run(path, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train = [r for seed in TRAIN for r in read(path, seed)]
    held = read(path, TEST)
    reg = Registry.fit(r.view for r in train)
    gen = torch.Generator().manual_seed(73)
    train = [train[i] for i in torch.randperm(len(train), generator=gen).tolist()]
    food, _ = outcomes(train)
    results = {}

    def inputs(rows, variant):
        return [prepare(rows[i : i + 10], reg, variant) for i in range(0, len(rows), 10)]

    for treatment in TREATMENTS:
        chunks = inputs(train, treatment)
        data = list(zip(chunks, food.split(10), strict=True))
        evaluation = inputs(held, treatment)
        for arm in ARMS:
            torch.manual_seed(73)
            model = Scorer(arm, reg, chunks[0][-1].shape[-1])
            model.head[0] = nn.Linear(model.head[0].in_features + 2 * len(HISTORY) + 2, 64)
            update(model, data, "pre")
            run_id = f"{arm}/{treatment}"
            results[run_id] = {"pre": report(model, evaluation, held)}
            for stage in ("policy", "retained"):
                clone = copy.deepcopy(model)
                update(clone, data, stage)
                results[run_id][stage] = report(clone, evaluation, held)
            print(run_id, flush=True)
    with out.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--export", type=Path, help="Archive an existing run without fitting")
    args = parser.parse_args()
    if args.export:
        export_panel(read(args.path, TEST), json.loads(args.out.read_text()), args.export)
    else:
        run(args.path, args.out)
