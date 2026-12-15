"""Supervised trade forecasts and price choice after a supplier changes terms."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Observation

from .capital_probe import entity
from .dependency_probe import ARMS
from .farm_herd_probe import TEST, TRAIN
from .graph import Registry, pack
from .model import Elder

BIDS = (0, 0.55, 0.95, 1.4, 2.25, 4.5)
CHARGES = (0.25, 0.75, 1.5)
HELD = (0.5, 1.0)
MODES = ("current", "last", "history", "trial", "stale")
FIELDS = ("received", "paid", "crafted", "crop", "products", "fish")
SCALE = (20, 25, 16, 300, 50, 60)
COUNT = 192


def read(path, seed):
    rows = []
    with (path / f"{seed}.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            v = Observation.decode(r["view"])
            if (
                len(r["prior"]) != 3 + r["age"]
                or len(r["actions"]) != 18
                or len(r["controls"]) != 6
            ):
                raise ValueError("incomplete intervention")
            good = {0: "Cloth", 3: "Food"}[r["good"]]
            transfers = [
                q
                for e in v.entities.values()
                if e.kind == K.FLOW and e.concept == "trade"
                for q in e.fields
            ]
            for name, k in [(good, "received"), ("Wood", "paid")]:
                if (
                    sum(f.value for f in transfers if f.unit == "trade." + name)
                    != r["prior"][-1][k]
                ):
                    raise ValueError("history and actor receipt differ")
            # Mask explicit receipt nodes for every arm. Keep earned inventories.
            keep = {k: e for k, e in v.entities.items() if e.kind != K.FLOW}
            r["view"] = replace(
                v,
                entities=keep,
                edges=tuple(e for e in v.edges if e.source in keep and e.target in keep),
            )
            rows.append(r)
    if seed in ("delay", "reverse"):
        if len(rows) != COUNT // 3 or any(r["age"] != 2 for r in rows):
            raise ValueError("incomplete terminal panel")
        return rows
    if len(rows) != COUNT:
        raise ValueError("missing market roots")
    for a, b in zip(rows[::6], rows[3::6], strict=True):
        if a["prior"] != b["prior"] or a["view"] != b["view"] or a["change"] or not b["change"]:
            raise ValueError("unexpected information at switch")
    return rows


def information(prior, probe):
    def vector(events, trial=False):
        values = [[1.0, e["offer"] / 4, e["received"] / 6, e["paid"] / 6] for e in events]
        return [float(trial)] + [0.0] * (20 - 4 * len(values)) + [x for v in values for x in v]

    return [
        vector([]),
        vector(prior[-1:]),
        vector(prior),
        vector([dict(offer=2, received=probe["received"], paid=probe["paid"])], True),
        vector(prior[:3]),
    ]


def state(v, good):
    def values(key, names):
        fields = {f.name: f.value for f in v.entities[key].fields}
        return [fields[name] for name in names.split()]

    home = entity(v, K.SETTLEMENT, "village")
    herd = entity(v, K.HERD, "goat")
    sea = entity(v, K.GROUND, "Shallows")
    ground = entity(v, K.TILE, "Shallows")
    accounts = [
        entity(v, K.ACCOUNT, name)
        for name in ("Wood", "PlantFood", "AnimalFood", "AquaticFood", "Cloth")
    ]
    fields = [
        k
        for k, e in v.entities.items()
        if e.kind == K.TILE and e.provenance == "visible" and values(k, "cultivation")[0] > 0
    ]
    if len(fields) != 6:
        raise ValueError("expected six coastal fields")
    x = values(home, "population nutrition welfare")
    x += values(herd, "count nutrition management")
    x += values(ground, "food productivity biomass")
    x += [
        sum(values(k, name)[0] for k in fields) / 6
        for name in ("food", "productivity", "biomass", "cultivation")
    ]
    x += [values(k, "balance")[0] for k in accounts]
    x += [v.start_days / v.days_per_year, float(good == 3)]
    return [home, herd, sea, ground, *accounts, *fields], x


def batch(rows, reg):
    g = pack([r["view"] for r in rows], reg)
    lookup = {
        (i, g.views[i].entities[c.target].concept): j
        for j, (i, c) in enumerate(g.candidates)
        if c.family == "value"
    }
    flat, ids, quotes, hist = [], [], [], []
    for i, r in enumerate(rows):
        keys, x = state(g.views[i], r["good"])
        flat.append(x)
        ids.append([g.addresses[i][k] for k in keys])
        quotes.append([lookup[i, "Wood"], lookup[i, "Food" if r["good"] == 3 else "Cloth"]])
        hist.append(information(r["prior"], r["probe"]))
    return (
        g,
        torch.tensor(ids),
        torch.tensor(quotes),
        torch.tensor(flat).log1p(),
        torch.tensor(hist),
    )


def targets(rows, key="actions"):
    return torch.tensor(
        [[[a[k] for k in FIELDS] for a in r[key]] for r in rows], dtype=torch.float32
    ).reshape(len(rows), 3, -1, len(FIELDS))


class Forecast(nn.Module):
    def __init__(self, arm, reg, width):
        super().__init__()
        self.graph = Elder(reg, 32, 64) if arm != "flat" else None
        self.flat = arm != "graph"
        d = width * int(self.flat) + (12 * 32 + 6) * int(bool(self.graph))
        self.state = nn.Sequential(nn.Linear(d, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 32))
        # Categorical schedules. One shared readout per import/export candidate
        # pair, conditional on the explicitly requested workforce.
        self.terms = nn.Sequential(
            nn.Linear(32 + 21 + 3, 96), nn.GELU(), nn.Linear(96, 6 * len(FIELDS))
        )

    def encode(self, b):
        g, ids, q, flat, _ = b
        parts = [flat] if self.flat else []
        if self.graph:
            ctx = self.graph.observe(g)
            nodes = ctx.nodes[ids]
            scores = self.graph.scores(g, ctx, flat.new_full((len(flat), 2), 0.5))
            parts.extend(
                [
                    nodes[:, :9].flatten(1),
                    nodes[:, 9:].mean(1),
                    ctx.candidates[q].flatten(1),
                    scores[q][:, :, :3].flatten(1),
                ]
            )
        return self.state(torch.cat(parts, 1))

    def forward(self, b):
        return self.decode(self.encode(b), b[-1])

    def decode(self, z, hist):
        common = torch.cat([z[:, None].expand(-1, hist.size(1), -1), hist], -1)
        jobs = torch.eye(3).expand(len(z), hist.size(1), -1, -1)
        context = torch.cat([common[:, :, None].expand(-1, -1, 3, -1), jobs], -1)
        return self.terms(context).reshape(len(z), hist.size(1), 3, 6, len(FIELDS))


def value(y, charges=CHARGES):
    return y[..., 0, None] - torch.tensor(charges) * y[..., 1, None] + 0.25 * y[..., 2, None]


def workforce_loss(pred, target):
    i, j = torch.triu_indices(3, 3, 1)
    food = (pred * torch.tensor(SCALE))[..., 3:].sum(-1)
    actual = target[:, None, ..., 3:].sum(-1)
    d = actual[:, :, i] - actual[:, :, j]
    mask = d.abs() > 1e-5
    rank = F.softplus(-d.sign() * (food[:, :, i] - food[:, :, j]) / 10)
    return (mask * rank).sum() / (mask.sum().clamp_min(1) * pred.size(1))


def objective(pred, target, paired=False):
    err = pred - target[:, None] / torch.tensor(SCALE)
    diff = err - err.mean((2, 3), keepdim=True)
    i, j = torch.triu_indices(6, 6, 1)
    p = value(pred * torch.tensor(SCALE))
    y = value(target[:, None])
    d = y[..., i, :] - y[..., j, :]
    mask = d.abs() > 1e-5
    rank = F.softplus(-d.sign() * (p[..., i, :] - p[..., j, :]))
    return (
        (0.1 * workforce_loss(pred, target) if paired else 0)
        + err.square().mean()
        + diff.square().mean()
        + 0.1 * (mask * rank).sum() / (mask.sum().clamp_min(1) * pred.size(1))
    )


def fit(path, paired=False):
    rows = [r for seed in TRAIN for r in read(path, seed)]
    reg = Registry.fit(r["view"] for r in rows)
    gen = torch.Generator().manual_seed(73)
    chunks = []
    for group in torch.randperm(len(rows), generator=gen).split(16):
        block = [rows[j] for j in group]
        b = batch(block, reg)
        chunks.append(((*b[:-1], b[-1][:, :4]), targets(block)))
    order = [i for _ in range(8) for i in torch.randperm(len(chunks), generator=gen).tolist()]
    width = chunks[0][0][3].size(1)
    states = {}
    for seed in TRAIN:
        for arm in ARMS:
            torch.manual_seed(seed)
            m = Forecast(arm, reg, width)
            opt = torch.optim.AdamW(m.parameters(), lr=0.003)
            for i in order:
                b, y = chunks[i]
                loss = objective(m(b), y, paired)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
                opt.step()
            print(arm, seed, flush=True)
            states[f"{arm}_food_{seed}" if paired else f"{arm}_{seed}"] = m.state_dict()
    with (path / ("food.pt" if paired else "history.pt")).open("xb") as f:
        torch.save(dict(states=states, width=width, names=reg.names), f)


def baseline(train, test, train_rows, test_rows):
    # Never look up a counterfactual by root index. Match only on public
    # observations and supplied receipts for the same requested commodity.
    a, history = train[-2:]
    x, signals = test[-2:]
    match = torch.tensor([[r["good"] == t["good"] for r in train_rows] for t in test_rows])
    y = targets(train_rows)
    labels = y.flatten(1)

    def predict(w):
        return ((w.float() / w.sum(1, keepdim=True)) @ labels).reshape(len(x), *y.shape[1:])

    out = {"mean": predict(match)[:, None].expand(-1, len(MODES), -1, -1, -1)}
    nearest, ridge = [], []
    for j in range(len(MODES)):
        k = MODES.index("history") if MODES[j] == "stale" else j
        tr = torch.cat((a, history[:, k], torch.ones(len(a), 1)), 1)
        ev = torch.cat((x, signals[:, j], torch.ones(len(x), 1)), 1)
        distance = torch.cdist(ev, tr, compute_mode="donot_use_mm_for_euclid_dist")
        distance[~match] = torch.inf
        nearest.append(predict(distance <= distance.amin(1, keepdim=True) + 1e-6))
        design = tr.double()
        coef = torch.linalg.solve(
            design.T @ design + 0.1 * torch.eye(tr.size(1)), design.T @ labels.double()
        )
        ridge.append((ev.double() @ coef).float().reshape(len(x), *y.shape[1:]))
    out["nearest"] = torch.stack(nearest, 1)
    out["ridge"] = torch.stack(ridge, 1)
    return out


@torch.no_grad()
def predict(path, rows):

    ckpt = torch.load(path / "history.pt", weights_only=True)
    food = torch.load(path / "food.pt", weights_only=True)
    if food["names"] != ckpt["names"] or food["width"] != ckpt["width"]:
        raise ValueError("mismatched training features")
    ckpt["states"].update(food["states"])
    reg = Registry(ckpt["names"])
    train = [r for seed in TRAIN for r in read(path, seed)]
    batches = [batch(rows[i : i + 16], reg) for i in range(0, len(rows), 16)]
    test = (torch.cat([b[3] for b in batches]), torch.cat([b[4] for b in batches]))
    predictions = baseline(batch(train, reg), test, train, rows)
    for key, state_dict in ckpt["states"].items():
        arm = key.split("_")[0]
        m = Forecast(arm, reg, ckpt["width"])
        m.load_state_dict(state_dict)
        m.eval()
        predictions[key] = torch.cat([m(b) for b in batches]) * torch.tensor(SCALE)
    return predictions


def evaluate(path, out):
    import numpy as np

    rows = read(path, TEST)
    predictions = predict(path, rows)
    for p in predictions.values():
        if not torch.isfinite(p).all() or not torch.allclose(
            p[::6, :3], p[3::6, :3], atol=1e-5, rtol=1e-5
        ):
            raise ValueError("unexpected twin prediction at switch")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "history.jsonl").open("x") as f:
        for row in rows:
            f.write(
                json.dumps(
                    {k: x for k, x in row.items() if k != "view"},
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
    with (out / "history.npz").open("xb") as f:
        np.savez_compressed(f, **{k: v.numpy() for k, v in predictions.items()})
    report = summarize(rows, predictions)
    with (out / "history.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


def stress(path, out):
    original = read(path, TEST)[2::3]
    changed = {}
    for mode, group in [
        ("persistent", original),
        ("delay", read(path, "delay")),
        ("reverse", read(path, "reverse")),
    ]:
        if group[::2] != original[::2]:
            raise ValueError("stable controls changed")
        if not all(
            r["change"] and r["prior"][:3] == o["prior"][:3]
            for r, o in zip(group[1::2], original[1::2], strict=True)
        ):
            raise ValueError("unmatched terminal observations")
        changed[mode] = group[1::2]
    combined = [r for group in changed.values() for r in group]
    forecasts = predict(path, combined)
    report = {}
    for i, (mode, group) in enumerate(changed.items()):
        truth = targets(group)
        by_model = {}
        for name, p in forecasts.items():
            block = p.split(len(group))[i]
            by_model[name] = {
                k: dict(
                    regret=avg(regret(truth, v)), import_mae=avg((truth[..., 0] - v[..., 0]).abs())
                )
                for k, v in zip(MODES, block.unbind(1), strict=True)
            }
        report[mode] = dict(count=len(group), models=by_model)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "history-switch.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


def avg(x):
    return round(float(x.double().mean()), 5)


def regret(y, p, charges=CHARGES):
    true = value(y, charges)
    pick = value(p, charges).argmax(2, keepdim=True)
    return (true.amax(2) - true.gather(2, pick).squeeze(2)).mean((1, 2))


def food_gap(y, p):
    food = y[..., 3:].sum(-1)
    pick = p[..., 3:].sum(-1).argmax(1, keepdim=True)
    return (food.amax(1) - food.gather(1, pick).squeeze(1)).mean(1)


def summarize(rows, predictions):
    y = targets(rows)
    controls = targets(rows, "controls")
    changed = torch.tensor([r["change"] for r in rows])
    age = torch.tensor([r["age"] for r in rows])
    old = torch.tensor([r["initial"] for r in rows])
    meals = torch.tensor([r["good"] == 3 for r in rows])
    poor = torch.tensor([r["poor"] for r in rows])
    rich = torch.tensor([r["timber"] for r in rows])
    groups = dict(
        all=torch.ones_like(changed),
        stable=~changed,
        switched=changed,
        food=meals,
        cloth=~meals,
        complement=poor & rich,
    )
    for k in range(3):
        groups["stable" + str(k)] = (~changed) & (age == k)
        groups["switch" + str(k)] = changed & (age == k)
    groups["tightened"] = changed & (~old) & (age > 0)
    groups["eased"] = changed & old & (age > 0)

    def breakdown(x):
        return {name: avg(x[ix]) for name, ix in groups.items()}

    food = y[..., 3:].sum(-1)
    best = food.argmax(1)
    v = value(y)
    upper = v.amax(2)
    blind = (upper[::6] + upper[3::6] - (v[::6] + v[3::6]).amax(2)) / 2
    report = dict(
        roots=len(rows),
        groups={name: int(ix.sum()) for name, ix in groups.items()},
        blind_min_regret=avg(blind),
        blind_min_import_mae=avg((y[::6, ..., 0] - y[3::6, ..., 0]).abs() / 2),
        complementary={},
        food_wins=[int((best == j).sum()) for j in range(3)],
        fixed_food_gap=[avg(food.amax(1) - food[:, j]) for j in range(3)],
        scripted={},
        models={},
    )
    for name, a in (
        ("closed", y[:, :, 0]),
        ("native", controls[:, :, 0]),
        ("reserve", controls[:, :, 1]),
    ):
        report["scripted"][name] = dict(
            trades=int((a[:, :, 0] > 0).sum()), regret=breakdown((upper - value(a)).mean((1, 2)))
        )
    for item, mask in (("food", meals), ("cloth", ~meals)):
        subset = [r for i, r in enumerate(rows) if mask[i] and poor[i] and rich[i]]
        draws = [r["actions"][j] for r in subset for j in (5, 11, 17)]
        paired = [r["actions"][j] for r in subset for j in (0, 6, 12)]
        report["complementary"][item] = dict(
            trials=len(draws),
            trades=sum(a["received"] > 0 for a in draws),
            peer_more_tools=sum(
                a["peerCrafted"] > b["peerCrafted"] + 1e-6
                for a, b in zip(draws, paired, strict=True)
            ),
            means={
                k: avg(torch.tensor([a[k] for a in draws]))
                for k in ("received", "paid", "crop", "peerCrop")
            },
            effects={
                k: avg(torch.tensor([a[k] - b[k] for a, b in zip(draws, paired, strict=True)]))
                for k in ("food", "cloth", "crafted", "peerCrafted", "peerFood", "peerCloth")
            },
        )
    for name, all_p in predictions.items():
        by_mode = {}
        for mode, p in zip(MODES, all_p.unbind(1), strict=True):
            d = regret(y, p)
            err = (p - y).abs()
            by_mode[mode] = dict(
                regret=breakdown(d),
                import_mae=breakdown(err[..., 0].mean((1, 2))),
                held_regret=avg(regret(y, p, HELD)),
                mae=dict(zip(FIELDS, [avg(f) for f in err.unbind(-1)], strict=True)),
                food_gap=avg(food_gap(y, p)),
                food_correct=avg(best == p[..., 3:].sum(-1).argmax(1)),
            )
        report["models"][name] = by_mode
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "food", "evaluate", "stress"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=Path("evidence/three-graph-elder"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.stage in ("fit", "food"):
        fit(args.path, args.stage == "food")
    elif args.stage == "stress":
        stress(args.path, args.out)
    else:
        evaluate(args.path, args.out)
