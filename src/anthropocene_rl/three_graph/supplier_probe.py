"""Compare public transaction histories on identical native decisions, with trade enabled."""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import opportunity_baselines as base
from . import opportunity_probe as p
from . import supplier_data as data

ROOT_BATCH = 4
TRACE = ("current", "recent", "carry", "internal")
SIZES = (2, 3, 2, 2, 2)


def positions(arms=p.ARMS):
    return [(arm, mode) for arm in arms for mode in TRACE if mode != "internal" or arm != "flat"]


def chunks(rows, reg, columns, *, fitting=False):
    order = torch.arange(len(rows))
    if fitting:
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(73))
    result = []
    for group in order.split(ROOT_BATCH):
        items = [rows[i] for i in group]
        batch = []
        for t in range(data.STEPS):
            views = [path[t] for start in items for path in start.paths]
            b = p.data.compile_batch(views, reg, columns)
            y = torch.from_numpy(np.concatenate([start.grid[:, t, :24] for start in items])).float()
            trace = torch.from_numpy(np.concatenate([start.trace[:, t] for start in items])).float()
            batch.append((b, y, trace.flatten(1)))
        result.append(batch)
    return result


def setup(rows):
    views = [q for start in rows for side in start.paths for q in side]
    columns = tuple(sorted(set().union(*(v.public for v in views))))
    reg = p.data.Registry.fit(q.view for q in views)
    datafit = chunks(rows, reg, columns, fitting=True)
    batches = [step for chunk in datafit for step in chunk]
    x = torch.cat([b.state for b, _, _ in batches])
    y = torch.cat([q for _, q, _ in batches])

    def std(z, low):
        return z.std(0, correction=int(len(z) > 1)).clamp_min(low)

    spec = dict(
        registry=reg.names,
        columns=columns,
        action=tuple(p.data.ACTION_NAMES),
        labels=tuple(p.data.LABELS),
        fields=tuple(data.J),
        state_mean=x.mean(0),
        state_scale=std(x, 0.15),
        means=y.mean((0, 1)),
        scale=std(y.flatten(0, 1), 0.01),
        costs=(y - y.mean(1, keepdim=True)).square().mean((0, 1)).sqrt().clamp_min(0.01),
        common=batches[0][0].common.shape[1],
    )
    return datafit, spec


def history(b, mode, trace=None):
    if mode == "current":
        return replace(
            b, common=torch.cat([b.common[:, :-8], torch.zeros_like(b.common[:, -8:])], 1)
        )
    if mode == "full":
        if trace is None or not torch.equal(trace[:, -8:], b.common[:, -8:]):
            raise ValueError("misaligned public receipts")
        return replace(b, common=torch.cat([b.common[:, :-8], trace], 1))
    if mode not in TRACE:
        raise ValueError("unrecognized history")
    return b


class Forecast(p.PlanEncoder):
    def __init__(self, arm, mode, spec):
        if (
            (arm, mode) not in positions()
            or spec["fields"] != tuple(data.J)
            or len(data.J) != sum(SIZES)
        ):
            raise ValueError("invalid recurrent experiment")
        super().__init__(arm, spec)
        self.mode = mode
        self.cell = nn.GRUCell(64 + 4, 64)
        self.shared = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, len(data.J)))
        self.cost = nn.ModuleList(
            nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, size)) for size in SIZES
        )

    def forward(self, b, previous=None):
        # Exactly one carry operation per publication. Every alternative reads
        # this same current state, regardless of when the menu is decoded.
        b = history(b, self.mode)
        ctx = None
        if self.graph:
            ctx = self.graph.observe(b.graph, previous if self.mode == "internal" else None)
        state, plan = self.encode(b, context=ctx)
        update = self.cell(
            torch.cat([state, b.common[:, -4:]], 1), previous if self.mode == "carry" else None
        )
        memory = ctx.memory if self.mode == "internal" else update if self.mode == "carry" else None
        z = torch.cat([(state + update)[b.owner], plan], 1)
        return self.shared(z), torch.cat([head(z) for head in self.cost], 1), memory

    def sequence(self, batches, reset=False):
        memory = None
        levels, costs = [], []
        for b in batches:
            value, cost, memory = self(b, None if reset else memory)
            levels.append(value.reshape(b.graph.size, 24, -1))
            costs.append(cost.reshape(b.graph.size, 24, -1))
        return torch.stack(levels, 1), torch.stack(costs, 1)

    def objective(self, chunk):
        a, c = self.sequence([b for b, _, _ in chunk])
        y = torch.stack([label for _, label, _ in chunk], 1)
        delta = a - (y - self.means) / self.scale
        return delta.square().mean() + demean(delta).square().mean(), (
            demean(c) - demean(y) / self.costs
        ).square().mean()

    @torch.inference_mode()
    def predict(self, batches, reset=False):
        a, c = self.sequence(batches, reset=reset)
        return a * self.scale + self.means, demean(c) * self.costs


def demean(x):
    return x - x.mean(-2, keepdim=True)


def fit(path, seed, rows, arms, epochs=p.EPOCHS):
    chunks, spec = setup(rows)
    gen = torch.Generator().manual_seed(73)
    orders = [torch.randperm(len(chunks), generator=gen).tolist() for _ in range(epochs)]
    for arm, mode in positions(arms):
        start = time.time()
        tag = f"{arm}-{mode}-{seed}"
        torch.manual_seed(seed)
        model = Forecast(arm, mode, spec)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        main = [v for k, v in model.named_parameters() if not k.startswith("cost.")]
        trace = []
        for j, order in enumerate(orders):
            losses = []
            for idx in order:
                a, c = model.objective(chunks[idx])
                opt.zero_grad(set_to_none=True)
                (a + c).backward()
                for params in (main, model.cost.parameters()):
                    nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
                opt.step()
                losses.append(torch.stack([a, c]).detach())
            trace.append(torch.stack(losses).mean(0).tolist())
            print(tag, j + 1, round(time.time() - start, 2), trace[-1], flush=True)
        with (path / (tag + ".pt")).open("xb") as file:
            torch.save(
                dict(
                    arm=arm,
                    mode=mode,
                    seed=seed,
                    spec=spec,
                    model=model.state_dict(),
                    loss=trace,
                    parameters=sum(q.numel() for q in model.parameters()),
                ),
                file,
            )


def restore(path, arm, mode, seed):
    record = torch.load(path / f"{arm}-{mode}-{seed}.pt", weights_only=True)
    if (record["arm"], record["mode"], record["seed"]) != (arm, mode, seed):
        raise ValueError("wrong supplier checkpoint")
    model = Forecast(arm, mode, record["spec"])
    model.load_state_dict(record["model"])
    return model.eval(), record


def predict(path, held, *, recall=None):
    stats = {}
    scores = {}
    batches = None
    for arm, mode in positions():
        for seed in p.SEEDS:
            model, r = restore(path, arm, mode, seed)
            if batches is None:
                spec = r["spec"]
                batches = chunks(held, p.data.Registry(spec["registry"]), spec["columns"])
            elif (
                spec["columns"] != r["spec"]["columns"] or spec["registry"] != r["spec"]["registry"]
            ):
                raise ValueError("different state encodings")
            tag = f"{arm}_{mode}_{seed}"
            stats[tag] = {k: r[k] for k in ("parameters", "loss")}
            for reset in [False, True] if mode in ("carry", "internal") else [False]:
                output = [model.predict([b for b, _, _ in batch], reset) for batch in batches]
                for j, k in enumerate(("levels", "cost")):
                    key = tag + ("_reset" if reset else "") + "_" + k
                    scores[key] = torch.cat([x[j] for x in output]).numpy()
            if recall is not None:
                changed = recall.replay(model, batches, tag, scores)
                scores.update(changed)
            print(tag, flush=True)
    return scores, stats


def controls(fitting, held, *, recall=None):
    train, spec = setup(fitting)
    test = chunks(held, p.data.Registry(spec["registry"]), spec["columns"])
    scores = {}
    for mode in ("current", "recent", "full"):
        inputs = base.matrices([history(b, mode, h) for batch in train for b, _, h in batch])
        labels = torch.cat([y.flatten(0, 1) for batch in train for _, y, _ in batch])
        ctrl = base.Controls(inputs, labels, spec["columns"])
        preds = []
        for batch in test:
            q = ctrl.predict([history(b, mode, h) for b, _, h in batch])
            if recall is not None and mode == "full":
                shifted = ctrl.predict([history(b, mode, recall(h, 2)) for b, _, h in batch])
                q.update({k + "_swap": v for k, v in shifted.items()})
            preds.append(
                {
                    k: z.reshape(data.STEPS, -1, 24, len(data.J)).transpose(0, 1)
                    for k, z in q.items()
                }
            )
        for k in preds[0]:
            key = k.removesuffix("_swap") + "_" + mode + ("_swap" if k.endswith("_swap") else "")
            scores[key] = torch.cat([v[k] for v in preds]).numpy()
        print("controls", mode, flush=True)
    return scores


def fit_starts(path):
    return [x for s in p.SEEDS for x in data.read(path, s)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, choices=p.SEEDS, required=True)
    parser.add_argument("--arms", nargs="+", choices=p.ARMS, default=p.ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit(args.path, args.seed, fit_starts(args.path), args.arms)
