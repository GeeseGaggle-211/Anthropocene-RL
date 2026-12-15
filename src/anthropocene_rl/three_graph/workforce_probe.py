"""Supervised workforce imitation and physical forecasts in a single-village research fixture."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Observation, apportion
from anthropocene_rl.decision_interface import Relation as R

from .capital_probe import entity
from .dependency_probe import ARMS
from .farm_herd_probe import TEST, TRAIN
from .graph import Registry, pack
from .model import Elder

ROLES = (
    "Gatherer",
    "Farmer",
    "Herder",
    "Fisher",
    "Craftsperson",
    "Toolmaker",
    "Potter",
    "Weaver",
    "Carpenter",
    "Builder",
    "Woodcutter",
    "Stonecutter",
    "ClayMiner",
    "Steward",
)
N = len(ROLES)
FARM = ROLES.index("Farmer")
STEPS = 160
BATCH = 12


class Inputs(NamedTuple):
    graph: object
    ids: torch.Tensor
    flat: torch.Tensor
    enabled: torch.Tensor
    pop: list[int]


def read(path, seed):
    with (path / f"{seed}.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    if [r["step"] for r in rows] != [0, 1, 2] * 80:
        raise ValueError("incomplete block")
    for r in rows:
        r["view"] = Observation.decode(r["view"])
    return rows


def inputs(views, reg):
    g = pack(views, reg)
    indices, flat, enabled, pops = [], [], [], []
    for v, addr in zip(views, g.addresses, strict=True):
        home = entity(v, K.SETTLEMENT, "village")
        herd = entity(v, K.HERD, "goat")
        roles = [entity(v, K.PROFESSION, name) for name in ROLES]
        fields = [
            e.target for e in v.edges if e.kind == R.AT and v.entities[e.source].kind == K.FIELD
        ]
        if len(fields) != 7:
            raise ValueError("expected the seven fixture fields")
        indices.append([addr[k] for k in (home, herd, *fields)])

        def values(key, names, view=v):
            d = {f.name: f.value for f in view.entities[key].fields}
            return [d[name] for name in names.split()]

        n = int(values(home, "population")[0])
        pops.append(n)
        offers = {c.target for c in v.candidates if c.family == "assign"}
        enabled.append([key in offers for key in roles])
        x = values(home, "population free stationary breeding nutrition welfare housing")
        x += values(herd, "count nutrition management")
        x += [values(k, "assigned")[0] for k in roles]
        x += [
            values(entity(v, K.ACCOUNT, name), "balance")[0]
            for name in (
                "PlantFood",
                "AnimalFood",
                "FarmTools",
                "HerdingTools",
                "LightHousing",
                "Tools",
            )
        ]
        tiles = sorted(
            k for k, e in v.entities.items() if e.kind == K.TILE and e.provenance == "visible"
        )
        if len(tiles) != 19:
            raise ValueError("unexpected visible board")
        for k in tiles:
            x += values(k, "cultivation productivity biomass moisture water")
        flat.append(x)
    return Inputs(g, torch.tensor(indices), torch.tensor(flat).log1p(), torch.tensor(enabled), pops)


def action_vector(a, n):
    counts = a["workers"]
    if set(counts) - set(ROLES) or sum(counts.values()) != n:
        raise ValueError("invalid workforce")
    return [counts.get(k, 0) / n for k in ROLES] + [
        a["expansion"] / max(1, counts.get("Farmer", 0)),
        float(a["target"] is not None),
        math.log1p(a["target"] or 0) / 4,
        a["breeding"],
    ]


def targets(rows, b):
    labels = []
    values = []
    for r, n in zip(rows, b.pop, strict=True):
        labels.append([action_vector(p["action"], n) for p in r["paired"]])
        values.append(
            [
                [p["food"] / n / 60, p["population"] / n, p["herd"] / 100, p["q"]]
                for p in r["paired"]
            ]
        )
    a = torch.tensor(labels)
    if (a[:, 0, :N][~b.enabled] > 0).any():
        raise ValueError("teacher used disabled role")
    return a, torch.tensor(values)


class Apprentice(nn.Module):
    def __init__(self, arm, reg, width):
        super().__init__()
        self.graph = Elder(reg, 32, 64) if arm != "flat" else None
        self.flat = arm != "graph"
        size = (width if self.flat else 0) + (96 if self.graph else 0)
        self.encoder = nn.Sequential(
            nn.Linear(size, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 64), nn.GELU()
        )
        self.actor = nn.Linear(64, N + 4)
        self.forecast = nn.Sequential(nn.Linear(64 + N + 4, 64), nn.GELU(), nn.Linear(64, 4))

    def decide(self, b):
        features = [b.flat] if self.flat else []
        if self.graph is not None:
            nodes = self.graph.observe(b.graph).nodes[b.ids]
            features.extend([nodes[:, 0], nodes[:, 1], nodes[:, 2:].mean(1)])
        z = self.encoder(torch.cat(features, -1))
        outputs = self.actor(z)
        logits = outputs[:, :N].masked_fill(~b.enabled, -1e9)
        return z, logits, outputs[:, N:]

    def predict(self, z, actions):
        expanded = z[:, None].expand(-1, actions.shape[1], -1)
        return self.forecast(torch.cat([expanded, actions], -1))


def loss(model, b, a, y):
    z, logits, other = model.decide(b)
    label = a[:, 0]
    shares = -(label[:, :N] * logits.log_softmax(-1)).sum(-1).mean()
    expand, active, amount, breeding = other.unbind(1)
    control = F.mse_loss(expand.sigmoid(), label[:, N]) * 4
    control += F.binary_cross_entropy_with_logits(active, label[:, N + 1])
    control += ((F.softplus(amount) - label[:, N + 2]).square() * label[:, N + 1]).mean()
    control += F.mse_loss(breeding.sigmoid(), label[:, N + 3])
    err = model.predict(z, a) - y
    forecast = err.square().mean() + (err - err.mean(1, keepdim=True)).square().mean()
    return shares + control + forecast


def fit(path):
    rows = [r for seed in TRAIN for r in read(path, seed)]
    reg = Registry.fit(r["view"] for r in rows)
    rng = torch.Generator().manual_seed(73)
    rows = [rows[i] for i in torch.randperm(len(rows), generator=rng).tolist()]
    batches = []
    for i in range(0, len(rows), BATCH):
        chunk = rows[i : i + BATCH]
        b = inputs([r["view"] for r in chunk], reg)
        batches.append((b, *targets(chunk, b)))
    width = batches[0][0].flat.shape[1]
    schedule = [
        i
        for _ in range(STEPS // len(batches))
        for i in torch.randperm(len(batches), generator=rng).tolist()
    ]
    if len(schedule) != STEPS:
        raise ValueError("incomplete schedule")
    states = {}
    for arm in ARMS:
        torch.manual_seed(73)
        model = Apprentice(arm, reg, width)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for i in schedule:
            opt.zero_grad(set_to_none=True)
            loss(model, *batches[i]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        states[arm] = model.state_dict()
        print("fitted", arm, flush=True)
    with (path / "pretrained.pt").open("xb") as f:
        torch.save(dict(names=reg.names, width=width, states=states), f)


def decode(logits, other, pops):
    # Role numbers are stable tie breaks. No thresholds on how many farmers
    # or herders should work, and no residual crew assigned by a planner.
    output = []
    shares = logits.double().softmax(1)
    for p, o, n in zip(shares, other, pops, strict=True):
        counts = apportion(n, dict(enumerate(p.tolist())))
        workers = {ROLES[i]: v for i, v in counts.items() if v}
        expand, active, amount, breeding = o
        output.append(
            dict(
                workers=workers,
                expansion=counts[FARM] * float(expand.sigmoid()),
                target=round(math.expm1(4 * float(F.softplus(amount)))) if active >= 0 else None,
                breeding=float(breeding.sigmoid()),
            )
        )
    return output


def forecast(model, z, actions, pops):
    a = torch.tensor(
        [[action_vector(x, n) for x in row] for row, n in zip(actions, pops, strict=True)]
    )
    return (model.predict(z, a)[:, :, 0] * 60).tolist()


def models(path):
    ckpt = torch.load(path / "pretrained.pt", weights_only=True)
    reg = Registry(ckpt["names"])
    result = {}
    for arm, state in ckpt["states"].items():
        model = Apprentice(arm, reg, ckpt["width"])
        model.load_state_dict(state)
        result[arm] = model.eval()
    return reg, result


def exchange(stream, host, model, reg):
    trace = [[] for _ in range(80)]
    for _ in range(3):
        views = [Observation.decode(json.loads(stream.readline())) for _ in trace]
        actions = []
        forecasts = []
        for i in range(0, len(views), BATCH):
            b = inputs(views[i : i + BATCH], reg)
            if model is None:
                actions.extend(
                    dict(workers={"Farmer": n}, expansion=0, target=None, breeding=0) for n in b.pop
                )
                continue
            z, logits, other = model.decide(b)
            plans = decode(logits, other, b.pop)
            actions.extend(plans)
            forecasts.extend(p[0] for p in forecast(model, z, [[a] for a in plans], b.pop))
        host.write("".join(json.dumps(a, allow_nan=False) + "\n" for a in actions))
        host.flush()
        outcomes = json.loads(stream.readline())
        for j, (events, action, event) in enumerate(zip(trace, actions, outcomes, strict=True)):
            if action != event["action"]:
                raise ValueError("changed action")
            if model is not None:
                event["forecast"] = forecasts[j]
            events.append(event)
    return trace


def rollout(probe, model, reg):
    # At each decision the native host sends only public data, then waits
    # for one action per world. Outcomes stay in the evaluation record.
    cmd = ["dotnet", str(probe), "--workforce-roll", str(TEST)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        try:
            traces = exchange(process.stdout, process.stdin, model, reg)
            if process.wait(timeout=30):
                raise RuntimeError("native evaluation failed")
            return traces
        except BaseException:
            process.kill()
            raise


def average(xs):
    values = list(xs)
    return sum(values) / len(values)


def population(action):
    return sum(action["workers"].values())


def labor_distance(a, b):
    # Total variation in role shares, further splitting the farmer role.
    def split(x):
        shares = action_vector(x, population(x))[:N]
        expand = x["expansion"] / population(x)
        shares[FARM] -= expand
        return [*shares, expand]

    return sum(abs(i - j) for i, j in zip(split(a), split(b), strict=True)) / 2


def summarize(records):
    results = {}
    for name in ("native", "replay", "operate", *ARMS):
        paths = [r["live"][name] for r in records]
        food = [sum(e["food"] for e in path) / population(path[0]["action"]) for path in paths]
        stats = {
            "food": average(food),
            "end_population": average(p[-1]["population"] for p in paths),
            "end_herd": average(p[-1]["herd"] for p in paths),
            "end_q": average(p[-1]["q"] for p in paths),
        }
        results[name] = stats
        if name not in ARMS:
            continue
        stats["own_food_mae"] = average(
            abs(e["forecast"] - e["food"] / population(e["action"])) for p in paths for e in p
        )
        labor = []
        farm = []
        error = []
        contrasts = []
        for r in records:
            for e in r["common"]:
                expert = e["action"]
                pred = e[name]
                labor.append(labor_distance(expert, pred["action"]))
                farm.append(abs(expert["expansion"] - pred["action"]["expansion"]))
                residual = [x - y for x, y in zip(pred["forecast"], e["food"], strict=True)]
                error.extend(abs(d) for d in residual)
                contrasts.extend(
                    abs(d - other) for i, d in enumerate(residual) for other in residual[:i]
                )
        stats.update(
            labor_tv=average(labor),
            expansion_mae=average(farm),
            common_food_mae=average(error),
            pair_mae=average(contrasts),
        )
    return results


@torch.no_grad()
def evaluate(path, probe, out):
    reg, arms = models(path)
    rows = read(path, TEST)
    records = [dict(index=i, common=[], live={"native": [], "replay": []}) for i in range(80)]
    for i in range(0, len(rows), BATCH):
        chunk = rows[i : i + BATCH]
        b = inputs([r["view"] for r in chunk], reg)
        actions = [[x["action"] for x in r["paired"]] for r in chunk]
        common = []
        for j, (r, n) in enumerate(zip(chunk, b.pop, strict=True)):
            rec = records[(i + j) // 3]
            for key in ("native", "replay"):
                rec["live"][key].append(r[key])
            entry = {"action": r["native"]["action"], "food": [p["food"] / n for p in r["paired"]]}
            rec["common"].append(entry)
            common.append(entry)
        for name, m in arms.items():
            z, logits, other = m.decide(b)
            predicted = decode(logits, other, b.pop)
            forecasts = forecast(m, z, actions, b.pop)
            for e, a, f in zip(common, predicted, forecasts, strict=True):
                e[name] = dict(action=a, forecast=f)
    for name, model in {"operate": None, **arms}.items():
        for rec, trace in zip(records, rollout(probe, model, reg), strict=True):
            rec["live"][name] = trace
        print("rolled out", name, flush=True)
    summary = summarize(records)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "workforce.jsonl").open("x") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
    with (out / "workforce.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(summary, indent=2))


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
