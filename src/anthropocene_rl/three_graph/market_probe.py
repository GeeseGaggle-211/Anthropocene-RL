"""Small native market with competing buyers and domestic material use."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import Observation

from .dependency_probe import ARMS
from .farm_herd_probe import TEST, TRAIN
from .graph import Registry
from .trade_probe import Trader, action_features, encode, objective, proposal

FIELDS = ("imports", "exports", "housing", "left", "cloth", "food", "stratification")
SCALE = (20, 20, 20, 20, 20, 800, 0.05)
GOALS = (0.2, 0.5, 0.8)
TRAIN_GOALS = (0.25, 0.65)
MIN_HOME = (0, 6, 12)
ROOTS = 24
STEPS = 120


def quote(rule, v, floor, n=30.0, sell=1.0):
    return dict(
        rule=rule,
        terms=[
            dict(Good=g, V=value, N=n, K=1, Exponential=True, Floor=keep)
            for g, value, keep in ((0, v, 0), (2, sell, floor))
        ],
    )


def scripts(stock):
    return [
        quote(rule, v, stock * keep, n)
        for rule in range(3)
        for v, keep, n in (
            (1, 1, 30),
            (0.65, 0, 22),
            (1.5, 0.7, 30),
            (4, 0.4, 30),
            (4, 0, 20),
            (9, 0, 40),
        )
    ]


def direct(stock):
    return [
        quote(rule, 5, max(stock * (1 - g), MIN_HOME[rule])) for rule in range(3) for g in GOALS
    ]


def independent(stock, gen):
    def uniform():
        return torch.rand((), generator=gen).item()

    return [
        quote(
            rule, 0.5 + 9 * uniform(), stock * uniform(), 10 + 40 * uniform(), 0.5 + 1.5 * uniform()
        )
        for rule in range(3)
        for _ in range(6)
    ]


def variants(p, stock):
    # Preserve abstentions. A missing curve cannot be perturbed in isolation.
    price, protect = copy.deepcopy(p), copy.deepcopy(p)
    for t in price["terms"]:
        if t["Good"] == 0:
            t["V"] *= 2
    for t in protect["terms"]:
        if t["Good"] == 2:
            t["Floor"] += 0.25 * stock
    return [p, price, protect]


def invoke(probe, seed, mode, plans=None):
    if plans is not None and len(plans) != ROOTS:
        raise ValueError("incomplete intervention")
    data = "" if plans is None else "".join(json.dumps(p, allow_nan=False) + "\n" for p in plans)
    proc = subprocess.run(
        ["dotnet", str(probe), "--market-" + mode, str(seed)],
        input=data,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    if len(rows) != ROOTS or (
        plans is not None and any(len(a) != len(b) for a, b in zip(plans, rows, strict=True))
    ):
        raise ValueError("incomplete native output")
    return rows


def views(probe, seed):
    raw = invoke(probe, seed, "views")
    if raw[::2] != raw[1::2]:
        raise ValueError("hidden market is observable")
    return [dict(view=Observation.decode(v)) for v in raw]


def features(plans):
    rules = torch.tensor([[a["rule"] for a in row] for row in plans])
    terms = torch.tensor([[action_features(a) for a in row] for row in plans])
    return rules, terms


def outcomes(result, lean):
    y = torch.tensor([[[x[k] for k in FIELDS] for x in row] for row in result])
    y[:, :, -1] -= lean[:, None]
    return y


def schedule():
    gen = torch.Generator().manual_seed(73)
    chunks = torch.randperm(ROOTS * len(TRAIN), generator=gen).split(8)
    order = [
        j
        for _ in range(STEPS // len(chunks))
        for j in torch.randperm(len(chunks), generator=gen).tolist()
    ]
    assert len(order) == STEPS
    return chunks, order


def fit(probe, path):
    rows = [r for s in TRAIN for r in views(probe, s)]
    reg = Registry.fit(r["view"] for r in rows)
    b, stocks, lean = encode(rows, reg)
    stock = stocks[:, 1]
    plans = [scripts(x) for x in stock.tolist()]
    with ThreadPoolExecutor(2) as pool:
        results = list(
            pool.map(
                lambda i: invoke(probe, TRAIN[i], "execute", plans[i * ROOTS : (i + 1) * ROOTS]),
                range(2),
            )
        )
    results = results[0] + results[1]
    rules, t = features(plans)
    y = outcomes(results, lean)
    desired = y[:, :, 0] / stock[:, None]
    y /= torch.tensor(SCALE)
    chunks, order = schedule()
    batches = [
        (encode([rows[j] for j in idx], reg)[0], rules[idx], t[idx], y[idx], desired[idx])
        for idx in chunks
    ]
    states = {}
    width = b[-1].size(1)
    for arm in ARMS:
        torch.manual_seed(73)
        model = Trader(arm, reg, width)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for i in order:
            batch, r, a, target, goal = batches[i]
            pred, terms = model(batch, r, a, goal)
            loss = objective(pred, target, terms, a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        states[arm] = model.state_dict()
        print("trained", arm, flush=True)
    with (path / "initial.pt").open("xb") as f:
        torch.save(dict(names=reg.names, width=width, states=states, results=results), f)


def load(path):
    checkpoint = torch.load(path / "initial.pt", weights_only=True)
    reg = Registry(checkpoint["names"])
    models = {}
    for arm in ARMS:
        m = Trader(arm, reg, checkpoint["width"])
        m.load_state_dict(checkpoint["states"][arm])
        models[arm] = m.eval()
    return reg, models, checkpoint["results"]


@torch.no_grad()
def propose(model, b, stock, goals):
    rule = torch.arange(3).repeat_interleave(len(goals)).repeat(len(stock), 1)
    goal = torch.tensor(goals * 3).repeat(len(stock), 1)
    _, a = model(b, rule, torch.zeros(*rule.shape, 2, 5), goal)
    return [
        [p for i, x in enumerate(row) for p in variants(proposal(i // len(goals), x), s)]
        for row, s in zip(a.tolist(), stock.tolist(), strict=True)
    ]


def collect(probe, path):
    reg, models, _ = load(path)
    rows = [r for seed in TRAIN for r in views(probe, seed)]
    b, s, _ = encode(rows, reg)
    gen = torch.Generator().manual_seed(79)
    proposals = {"independent": [independent(x, gen) for x in s[:, 1].tolist()]}
    for arm, m in models.items():
        proposals[arm] = propose(m, b, s[:, 1], TRAIN_GOALS)

    def run(job):
        name, i = job
        a = proposals[name][i * ROOTS : (i + 1) * ROOTS]
        result = invoke(probe, TRAIN[i], "execute", a)
        print("collected", name, TRAIN[i], flush=True)
        return result

    jobs = [(name, i) for name in proposals for i in range(2)]
    with ThreadPoolExecutor(3) as pool:
        settled = dict(zip(jobs, pool.map(run, jobs), strict=True))
    bank = {name: (a, settled[name, 0] + settled[name, 1]) for name, a in proposals.items()}
    with (path / "bank.json").open("x") as f:
        json.dump(bank, f, allow_nan=False)


def transition_input(model, z, plans):
    rules, t = features(plans)
    return torch.cat([model.condition(z, rules), t.flatten(2)], -1)


def refine(probe, path):
    reg, models, results = load(path)
    rows = [r for seed in TRAIN for r in views(probe, seed)]
    b, s, lean = encode(rows, reg)
    scripted = [scripts(x) for x in s[:, 1].tolist()]
    bank = json.loads((path / "bank.json").read_text())
    chunks, order = schedule()
    checkpoints = {}
    for arm, model in models.items():
        with torch.no_grad():
            z, _ = model.represent(b)
        checkpoints[arm] = {"initial": model.transition.state_dict()}
        for key, (extra, targets) in (
            ("repeat", (scripted, results)),
            ("independent", bank["independent"]),
            ("own", bank[arm]),
        ):
            head = copy.deepcopy(model.transition)
            opt = torch.optim.AdamW(head.parameters(), lr=0.003)
            x = transition_input(model, z, [a + d for a, d in zip(scripted, extra, strict=True)])
            y = outcomes(
                [a + d for a, d in zip(results, targets, strict=True)], lean
            ) / torch.tensor(SCALE)
            if x.size(1) != 36 or y.shape[:2] != x.shape[:2]:
                raise ValueError("uneven bank")
            for j in order:
                index = chunks[j]
                err = head(x[index]) - y[index]
                loss = err.square().mean() + (err - err.mean(1, keepdim=True)).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
                opt.step()
            checkpoints[arm][key] = head.state_dict()
    with (path / "predictors.pt").open("xb") as f:
        torch.save(checkpoints, f)


@torch.no_grad()
def evaluate(probe, path, out):
    reg, models, _ = load(path)
    heads = torch.load(path / "predictors.pt", weights_only=True)
    b, s, lean = encode(views(probe, TEST), reg)
    stock = s[:, 1]
    common = [scripts(x) + direct(x) for x in stock.tolist()]
    offers = {arm: propose(model, b, stock, GOALS) for arm, model in models.items()}
    predictions = {}
    for arm, model in models.items():
        z, _ = model.represent(b)
        # Also score the other two actors' unperturbed offers on the exact same panel.
        x = transition_input(
            model,
            z,
            [
                a
                + offers[arm][i]
                + [p for other in ARMS if other != arm for p in offers[other][i][::3]]
                for i, a in enumerate(common)
            ],
        )
        predictions[arm] = {}
        for name, state in heads[arm].items():
            model.transition.load_state_dict(state)
            predictions[arm][name] = (model.transition(x) * torch.tensor(SCALE)).tolist()
    # No native responses until all first choices and forecasts are frozen.
    with ThreadPoolExecutor(3) as pool:
        alone = pool.submit(invoke, probe, TEST, "alone", [a[:18] for a in common])
        base = pool.submit(invoke, probe, TEST, "execute", common)
        executed = {
            arm: pool.submit(invoke, probe, TEST, "execute", plans) for arm, plans in offers.items()
        }
        base, alone = base.result(), alone.result()
        executed = {arm: f.result() for arm, f in executed.items()}
    records = []
    for i, x in enumerate(stock.tolist()):
        models_for_root = {
            arm: dict(
                plans=offers[arm][i],
                actual=executed[arm][i],
                predictions={k: v[i] for k, v in predictions[arm].items()},
            )
            for arm in ARMS
        }
        records.append(
            dict(
                stock=x, lean=lean[i].item(), common=base[i], alone=alone[i], models=models_for_root
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "market.jsonl").open("x") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
    report = summarize(records)
    with (out / "market.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report, indent=2))


def score_goal(states, quantity, minimum):
    return (states[..., 0] - quantity).abs() + (minimum - states[..., 2]).relu()


def retry(pred, quantity, minimum, observe):
    rank = score_goal(pred, quantity, minimum).argsort(stable=True)
    first = int(rank[0])
    adjusted = pred + observe(first) - pred[first]
    cost = score_goal(adjusted, quantity, minimum)
    cost[first] = torch.inf
    return first, int(rank[1]), int(cost.argmin())


def hits(pred, y, stock):
    counts = dict(raw=0, reserve=0, chosen=0, fixed=0, adaptive=0, available=0, public_ceiling=0)
    for i in range(9):
        start = i // 3 * 6
        ids = [*range(start, start + 6), 27 + 3 * i, 18 + i]
        goal = stock * GOALS[i % 3]
        floor = MIN_HOME[i // 3]
        truth = y[:, ids]
        valid = ((truth[:, :, 0] - goal[:, None]).abs() <= stock[:, None] * 0.1 + 1e-6) & (
            truth[:, :, 2] >= floor - 1e-6
        )
        counts["raw"] += int(valid[:, -2].sum())
        counts["reserve"] += int(valid[:, -1].sum())
        counts["available"] += int(valid.any(1).sum())
        # Identical observations imply the same first choice in both markets.
        counts["public_ceiling"] += int((valid[::2].int() + valid[1::2].int()).amax(1).sum())
        for j, p in enumerate(pred[:, ids]):
            first, static, second = retry(p, goal[j], floor, truth[j].__getitem__)
            ok = valid[j]
            counts["chosen"] += int(ok[first])
            counts["fixed"] += int(ok[first] or ok[static])
            counts["adaptive"] += int(ok[first] or ok[second])
    return counts


def mae(diff):
    return {
        name: round(x, 5) for name, x in zip(FIELDS, diff.abs().mean((0, 1)).tolist(), strict=True)
    }


def effects(pred, y, shift):
    def contrast(t):
        return t[:, 27 + shift : 54 : 3] - t[:, 27:54:3]

    actual = contrast(y)
    forecast = contrast(pred)
    result = dict(mae=mae(forecast - actual), constant=mae(actual))
    for col in (0, 2):
        changed = actual[:, :, col].abs() > 1e-5
        correct = (actual[:, :, col] * forecast[:, :, col] > 0) & changed
        result[FIELDS[col]] = dict(changed=int(changed.sum()), direction=int(correct.sum()))
    return result


def summarize(records):
    stock = torch.tensor([r["stock"] for r in records])
    lean = torch.tensor([r["lean"] for r in records])
    base = outcomes([r["common"] for r in records], lean)
    alone = outcomes([r["alone"] for r in records], lean)
    common = base[:, :18]
    deals = [b for r in records for b in r["common"][:18]]
    diff = common - alone
    baseline = common[:, :, 2].reshape(len(records), 3, 6)
    lost = baseline[:, :, :1] - baseline
    stats = dict(
        roots=len(records),
        queries=len(records) * 9,
        scripted=len(deals),
        traded=sum(bool(b["legs"]) for b in deals),
        both=sum(len({leg[0] for leg in b["legs"]}) > 1 for b in deals),
        nonunit=sum(any(abs(x - y) > 1e-6 for _, x, y in b["legs"]) for b in deals),
        displaced=int((lost > 1e-6).sum()),
        displaced_total=round(float(lost.sum()), 4),
        competitor_traded=sum(b["competing"] > 0 for b in deals),
        competitor_changed_imports=int((diff[:, :, 0].abs() > 1e-6).sum()),
        competitor_changed_housing=int((diff[:, :, 2].abs() > 1e-6).sum()),
        common_lower=mae((common[::2] - common[1::2]) / 2),
    )
    actual = {arm: outcomes([r["models"][arm]["actual"] for r in records], lean) for arm in ARMS}
    for arm in ARMS:
        rows = [r["models"][arm] for r in records]
        primary = actual[arm][:, ::3]
        other = torch.cat([actual[a][:, ::3] for a in ARMS if a != arm], 1)
        y = torch.cat((base, actual[arm], other), 1)
        report = dict(
            lower=mae((primary[::2] - primary[1::2]) / 2),
            published=sum(len(p["terms"]) for m in rows for p in m["plans"][::3]),
            traded=int((primary[:, :, 0] > 1e-6).sum()),
        )
        for key in rows[0]["predictions"]:
            pred = torch.tensor([r["predictions"][key] for r in rows])
            if not torch.isfinite(pred).all() or not torch.equal(pred[::2], pred[1::2]):
                raise ValueError("non-finite forecasts or visible twin difference")
            err = pred - y
            report[key] = dict(
                common=mae(err[:, :18]),
                own=mae(err[:, 27:54:3]),
                others=mae(err[:, 54:]),
                price=effects(pred, y, 1),
                floor=effects(pred, y, 2),
                hits=hits(pred, y, stock),
            )
        stats[arm] = report
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "collect", "refine", "evaluate"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("evidence/three-graph-elder"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.path.mkdir(parents=True, exist_ok=True)
    if args.stage == "evaluate":
        evaluate(args.probe, args.path, args.out)
    else:
        {"fit": fit, "collect": collect, "refine": refine}[args.stage](args.probe, args.path)
