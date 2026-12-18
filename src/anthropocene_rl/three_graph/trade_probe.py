"""Supervised trade dynamics and native execution of goal-conditioned valuation heads."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Observation

from .capital_probe import entity
from .civic_probe import features
from .dependency_probe import ARMS
from .farm_herd_probe import TEST, TRAIN
from .graph import Registry
from .model import CONTROLS, Elder
from .workforce_probe import inputs

GOODS = ("Cloth", "HousingMaterial")
CODES = (0, 2)
GOALS = (0.0, 0.25, 0.8)
FIELDS = (
    "cloth_net",
    "material_net",
    "cloth_end",
    "material_end",
    "stratification_change",
    "coverage",
    "population",
)
SCALE = (200.0, 200.0, 200.0, 200.0, 0.05, 1.0, 160.0)


def read(path, seed):
    rows = [json.loads(line) for line in (path / f"trade-{seed}.jsonl").read_text().splitlines()]
    if len(rows) != 32 or any(len(r["branches"]) != 12 for r in rows):
        raise ValueError("missing interventions")
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if a["view"] != b["view"]:
            raise ValueError("private partner inventory leaked")
    for r in rows:
        r["view"] = Observation.decode(r["view"])
    return rows


def encode(rows, reg):
    views = [r["view"] for r in rows]
    public = inputs(views, reg)
    graph = public.graph
    offers = {
        (i, views[i].entities[c.target].concept): j
        for j, (i, c) in enumerate(graph.candidates)
        if c.family == "value"
    }
    indices = torch.tensor([[offers[i, name] for name in GOODS] for i in range(len(rows))])
    ids, extra, stock, lean = [], [], [], []
    for view, addr in zip(views, graph.addresses, strict=True):
        gov, cap, x, s, _ = features(view, [])
        accounts = [entity(view, K.ACCOUNT, k) for k in GOODS]
        stock.append(
            [
                next(f.value for f in view.entities[k].fields if f.name == "balance")
                for k in accounts
            ]
        )
        ids.append([addr[k] for k in (gov, cap, *accounts)])
        extra.append(x)
        lean.append(s[0])
    stock = torch.tensor(stock)
    flat = torch.cat((public.flat, torch.tensor(extra), stock / 200), 1)
    return (public, indices, torch.tensor(ids), flat), stock, torch.tensor(lean)


def action_features(a):
    by_good = {t["Good"]: t for t in a["terms"]}

    def vector(t):
        if t is None:
            return [0.0] * 5
        return [
            1.0,
            t["V"],
            math.log(t["N"]),
            float(t["Floor"] > 0),
            math.log(t["Floor"] or 1),
        ]

    return [vector(by_good.get(g)) for g in CODES]


def targets(rows, stock, lean):
    terms, states, rules = [], [], []
    for r, initial_lean in zip(rows, lean.tolist(), strict=True):
        terms.append([])
        states.append([])
        rules.append([])
        for b in r["branches"]:
            a = b["action"]
            rules[-1].append(a["rule"])
            terms[-1].append(action_features(a))
            states[-1].append(
                [
                    *b["net"],
                    *b["stock"],
                    b["stratification"] - initial_lean,
                    b["coverage"],
                    b["population"],
                ]
            )
    y = torch.tensor(states)
    achieved = y[:, :, :2].clamp_min(0).sum(-1) / stock.sum(1, keepdim=True)
    return torch.tensor(rules), torch.tensor(terms), y / torch.tensor(SCALE), achieved


def controls(rows):
    def slot(name):
        start = 3 * (1 + CONTROLS.index(name))
        return rows[..., :3] + rows[..., start : start + 3]

    return torch.stack(
        [
            rows[..., 0],
            F.softplus(rows[..., 1]),
            slot("quantity-scale")[..., 1],
            slot("floor")[..., 0],
            slot("floor")[..., 1],
        ],
        -1,
    )


class Trader(nn.Module):
    def __init__(self, arm, reg, width):
        super().__init__()
        self.graph = Elder(reg, 32, 64) if arm != "flat" else None
        self.flat = arm != "graph"
        d = 32 * 7 * int(bool(self.graph)) + width * int(self.flat)
        self.state = nn.Sequential(nn.Linear(d, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 32))
        self.transition = nn.Sequential(nn.Linear(45, 64), nn.GELU(), nn.Linear(64, 7))
        self.goal = nn.Sequential(
            nn.Linear(36, 64), nn.GELU(), nn.Linear(64, 32 if self.graph else 10)
        )

    def represent(self, b):
        public, _, ids, flat = b
        ctx = None
        parts = [flat] if self.flat else []
        if self.graph:
            g = public.graph
            ctx = self.graph.observe(g)
            local = ctx.nodes[public.ids]
            parts.extend(
                [local[:, 0], local[:, 1], local[:, 2:].mean(1), ctx.nodes[ids].flatten(1)]
            )
        return self.state(torch.cat(parts, -1)), ctx

    @staticmethod
    def condition(z, rules):
        return torch.cat(
            (z[:, None].expand(-1, rules.size(1), -1), F.one_hot(rules, 3).float()), -1
        )

    def forward(self, b, rules, terms, desired):
        public, idx, _, flat = b
        g = public.graph
        z, ctx = self.represent(b)
        common = self.condition(z, rules)
        forecast = self.transition(torch.cat((common, terms.flatten(2)), -1))
        query = self.goal(torch.cat((common, desired.unsqueeze(-1)), -1))
        if self.graph:
            pref = z.new_full((len(flat), 2), 0.5)
            predictions = []
            for q in query.unbind(1):
                conditioned = replace(ctx, candidates=ctx.candidates + q[g.action_owner])
                predictions.append(controls(self.graph.scores(g, conditioned, pref)[idx]))
            predicted = torch.stack(predictions, 1)
        else:
            raw = query.reshape(*rules.shape, 2, 5)
            predicted = torch.stack(
                [raw[..., 0], F.softplus(raw[..., 1]), *raw[..., 2:].unbind(-1)], -1
            )
        return forecast, predicted


def objective(pred, y, action, t):
    active = t[..., 0]
    floor = t[..., 3]
    loss = F.binary_cross_entropy_with_logits(action[..., 0], active)
    loss += ((action[..., 1:3] - t[..., 1:3]).square().mean(-1) * active).mean()
    loss += (
        F.binary_cross_entropy_with_logits(action[..., 3], floor, reduction="none") * active
    ).mean()
    loss += ((action[..., 4] - t[..., 4]).square() * floor).mean()
    error = pred - y
    return loss + 5 * (
        error.square().mean() + (error - error.mean(1, keepdim=True)).square().mean()
    )


def fit(path):
    rows = [r for seed in TRAIN for r in read(path, seed)]
    reg = Registry.fit(r["view"] for r in rows)
    gen = torch.Generator().manual_seed(73)
    rows = [rows[i] for i in torch.randperm(len(rows), generator=gen).tolist()]
    batches = []
    for i in range(0, len(rows), 8):
        chunk = rows[i : i + 8]
        b, s, initial_lean = encode(chunk, reg)
        batches.append((b, *targets(chunk, s, initial_lean)))
    order = [j for _ in range(20) for j in torch.randperm(len(batches), generator=gen).tolist()]
    width = batches[0][0][-1].size(1)
    states = {}
    for arm in ARMS:
        torch.manual_seed(73)
        model = Trader(arm, reg, width)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for i in order:
            b, rules, t, y, goals = batches[i]
            pred, a = model(b, rules, t, goals)
            loss = objective(pred, y, a, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        states[arm] = model.state_dict()
        print(arm, flush=True)
    with (path / "trade.pt").open("xb") as f:
        torch.save(dict(states=states, width=width, names=reg.names), f)


def proposal(rule, values):
    terms = []
    for good, (gate, v, n, protect, floor) in zip(CODES, values, strict=True):
        if gate > 0:
            terms.append(
                dict(
                    Good=good,
                    V=v,
                    N=math.exp(max(-30, min(30, n))),
                    K=1,
                    Exponential=True,
                    Floor=math.exp(min(30, floor)) if protect > 0 else 0,
                )
            )
    return dict(rule=rule, terms=terms)


def execute(probe, plans, roots):
    data = "".join(json.dumps(line, allow_nan=False) + "\n" for line in plans)
    result = subprocess.run(
        ["dotnet", str(probe), "--trade-execute", str(TEST)],
        input=data,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    for row, r, p in zip(actual, roots, plans, strict=True):
        if Observation.decode(row["view"]) != r["view"] or len(row["branches"]) != len(p):
            raise ValueError("native fork mismatch")
    return [row["branches"] for row in actual]


def compact(b):
    return dict(
        terms=[[t[k] for k in ("Good", "V", "N", "Floor")] for t in b["action"]["terms"]],
        net=b["net"],
        stock=b["stock"],
        trades=b["trades"],
    )


def quantity(b):
    return sum(max(0, x) for x in b["net"])


def ablate(actions):
    # Hold publication fixed. Test reservation and price sensitivity separately.
    def change(a, **overrides):
        return dict(rule=a["rule"], terms=[dict(t, **overrides) for t in a["terms"]])

    return [change(a, Floor=0) for a in actions] + [change(a, V=1, N=120) for a in actions]


def direct_reserve(stock):
    # Unit-for-unit exchange approximation, using only opening balances.
    return [
        dict(
            rule=i // 3,
            terms=[
                dict(
                    Good=code,
                    V=1 if amount else 5,
                    N=120,
                    K=1,
                    Exponential=True,
                    Floor=amount * (1 - GOALS[i % 3]),
                )
                for code, amount in zip(CODES, stock, strict=True)
            ],
        )
        for i in range(9)
    ]


def summarize(records):
    def score(choices):
        errors = []
        for r in records:
            for i in range(9):
                goal = GOALS[i % 3]
                errors.append(min(abs(quantity(b) / sum(r["stock"]) - goal) for b in choices(r, i)))
        return dict(
            hits=sum(e <= 0.10 for e in errors),
            mae=round(sum(errors) / len(errors), 6),
            by_goal=[sum(e <= 0.1 for e in errors[j::3]) for j in range(3)],
        )

    report = dict(roots=len(records), queries=9 * len(records))
    for index, name in enumerate(("native", "retain", "reserve", "open")):
        report[name] = score(lambda r, i, j=index: [r["scripts"][i // 3 * 4 + j]])
    report["direct_reserve"] = score(lambda r, i: [r["direct"][i]])
    report["selector"] = score(lambda r, i: [r["scripts"][i // 3 * 4 + 1 + i % 3]])
    report["best_script"] = score(lambda r, i: r["scripts"][i // 3 * 4 : i // 3 * 4 + 4])
    for arm in ARMS:

        def outputs(r, i, name=arm):
            return r["models"][name]["trials"][i]

        pred = torch.tensor([r["models"][arm]["forecast"] for r in records])
        truth = torch.tensor([r["actual"] for r in records])
        mae = (pred - truth).abs().mean((0, 1))
        first = [outputs(r, i)[0] for r in records for i in range(9)]
        predicted = torch.tensor([x for r in records for x in r["models"][arm]["own_forecast"]])
        actual = torch.tensor([x["net"] + x["stock"] for x in first])
        report[arm] = dict(
            own_forecast_mae=dict(
                zip(FIELDS[:4], (predicted - actual).abs().mean(0).tolist(), strict=True)
            ),
            forecast_mae=dict(zip(FIELDS, mae.tolist(), strict=True)),
            published=sum(len(b["terms"]) for b in first),
            traded=sum(b["trades"] > 0 for b in first),
            no_floor=score(lambda r, i: outputs(r, i)[3:4]),
            equal_prices=score(lambda r, i: outputs(r, i)[4:5]),
            changed=[
                sum(
                    abs(quantity(outputs(r, i)[j]) - quantity(outputs(r, i)[0])) > 1e-6
                    for r in records
                    for i in range(9)
                )
                for j in (3, 4)
            ],
            single=score(lambda r, i: outputs(r, i)[:1]),
            fixed=score(lambda r, i: outputs(r, i)[:2]),
            adaptive=score(lambda r, i: outputs(r, i)[:3:2]),
        )
    return report


@torch.no_grad()
def evaluate(path, probe, out):
    ckpt = torch.load(path / "trade.pt", weights_only=True)
    reg = Registry(ckpt["names"])
    rows = read(path, TEST)
    b, stock, lean = encode(rows, reg)
    rules, t, y, _ = targets(rows, stock, lean)
    records = [
        dict(
            stock=s,
            first=[x["first"] for x in r["branches"][::4]],
            actual=a,
            scripts=[compact(x) for x in r["branches"]],
            models={},
        )
        for r, s, a in zip(rows, stock.tolist(), (y * torch.tensor(SCALE)).tolist(), strict=True)
    ]
    direct = execute(probe, [direct_reserve(s) for s in stock.tolist()], rows)
    for r, actions in zip(records, direct, strict=True):
        r["direct"] = [compact(a) for a in actions]
    goal = torch.tensor(GOALS * 3).repeat(len(rows), 1)
    packages = torch.arange(3).repeat_interleave(3).repeat(len(rows), 1)
    for arm in ARMS:
        model = Trader(arm, reg, ckpt["width"])
        model.load_state_dict(ckpt["states"][arm])
        model.eval()
        pred, _ = model(b, rules, t, torch.zeros_like(y[:, :, 0]))

        def propose(query, model=model):
            # No realized labels or scripted schedules enter the action path.
            _, a = model(b, packages, torch.zeros(*packages.shape, 2, 5), query)
            return [[proposal(i // 3, v) for i, v in enumerate(root)] for root in a.tolist()]

        first = propose(goal)
        # Forecast each decoded offer before either village executes it.
        decoded = torch.tensor([[action_features(a) for a in root] for root in first])
        own, _ = model(b, packages, decoded, torch.zeros_like(goal))
        fixed = propose(torch.where(goal < 0.5, (goal + 1) / 2, goal / 2))
        outcomes = execute(
            probe, [a + f + ablate(a) for a, f in zip(first, fixed, strict=True)], rows
        )
        received = torch.tensor([[quantity(x) for x in root[:9]] for root in outcomes]) / stock.sum(
            1, keepdim=True
        )
        adaptive = execute(probe, propose((2 * goal - received).clamp(0, 1)), rows)
        for r, p, own_pred, base, extra in zip(
            records,
            (pred * torch.tensor(SCALE)).tolist(),
            (own * torch.tensor(SCALE)).tolist(),
            outcomes,
            adaptive,
            strict=True,
        ):
            r["models"][arm] = dict(
                forecast=p,
                own_forecast=[x[:4] for x in own_pred],
                trials=[
                    [
                        compact(base[i]),
                        compact(base[i + 9]),
                        compact(extra[i]),
                        compact(base[i + 18]),
                        compact(base[i + 27]),
                    ]
                    for i in range(9)
                ],
            )
        print("settled", arm, flush=True)
    report = summarize(records)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "trade.jsonl").open("x") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
    with (out / "trade.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--out", type=Path, default=Path("evidence/three-graph-elder"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.stage == "fit":
        fit(args.path)
    elif args.probe is None:
        parser.error("evaluate requires --probe")
    else:
        evaluate(args.path, args.probe, args.out)
