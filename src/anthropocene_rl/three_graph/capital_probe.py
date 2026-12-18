"""One-step paired construction diagnostic. Never selects policies or unlocks a training gate."""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor, nn

from anthropocene_rl.decision_interface import (
    Checkpoint,
    DecisionClient,
    Edge,
    EntityKind,
    Field,
    Observation,
    Relation,
    production_plan,
)

from .graph import Registry, pack
from .model import Elder

PROJECTS = ("Housing", "KilnConstruction", "CanalConstruction")
ORDERS = tuple(itertools.permutations(range(3)))
TRAIN = (41, 43)
TEST = 47


@dataclass(frozen=True)
class Case:
    seed: int
    regime: str
    index: int
    view: Observation
    nodes: tuple[str, ...]
    workers: int
    amounts: tuple[float, ...]
    # One row per permutation, in project identity order throughout.
    paid: Tensor


def entity(view: Observation, kind: EntityKind, concept: str) -> str:
    (key,) = (k for k, n in view.entities.items() if n.kind == kind and n.concept == concept)
    return key


def collect(executable: Path, seed: int) -> list[Case]:
    """Load synthetic starting stocks, then only read public records and own work receipts."""
    cmd = ["dotnet", str(executable)]
    roots = subprocess.check_output([*cmd, "--roots", str(seed)], text=True)
    cases = []
    with DecisionClient(cmd, privileged=True) as client:
        for line in roots.splitlines():
            spec = json.loads(line)
            world = client.load(Checkpoint(client.build, spec["checkpoint"], ()))
            view = client.observe(world, 0)
            (home,) = (c.subject for c in view.candidates if c.family == "Economy")
            (site,) = (e.target for e in view.edges if e.source == home and e.kind == Relation.AT)
            nodes = tuple(entity(view, EntityKind.ACTIVITY, name) for name in PROJECTS)
            choices = [
                next(c for c in view.candidates if c.family == "craft" and c.target == k)
                for k in nodes[:2]
            ]
            choices.append(
                min(
                    (c for c in view.candidates if c.family == PROJECTS[2] and c.target == site),
                    key=lambda c: len(c.route),
                )
            )
            workers = spec["builders"]
            staff = {"Farmer": 40, "Builder": workers, "Gatherer": 60 - workers}
            amounts = tuple(spec["demand"])
            anchor = client.capture(world)
            observed = []
            try:
                for i, order in enumerate(ORDERS):
                    root = client.restore(anchor)
                    work = [(choices[j], amounts[j]) for j in order]
                    plan = production_plan(view, home, staff, work)
                    step = client.step(root, f"rank-{i}", plans={0: [plan]})
                    (receipt,) = step.receipts[0]
                    if receipt["Accepted"]["Assignments"] != plan["Intent"]["Assignments"]:
                        raise ValueError("staffing diverged")
                    if [r["Good"] for r in receipt["Work"]] != [PROJECTS[j] for j in order]:
                        raise ValueError("rank changed")
                    outputs = {r["Good"]: r for r in receipt["Work"]}
                    row = []
                    for j, good in enumerate(PROJECTS):
                        item = outputs[good]
                        if (
                            item["Requested"] != amounts[j]
                            or not 0 <= item["Output"] <= amounts[j] + 1e-8
                        ):
                            raise ValueError("invalid or mismatched construction receipt")
                        row.append(item["Output"] / amounts[j])
                    observed.append(row)
            finally:
                client.drop(anchor)
            cases.append(
                Case(
                    seed,
                    spec["regime"],
                    spec["index"],
                    view,
                    nodes,
                    workers,
                    amounts,
                    torch.tensor(observed),
                )
            )
    if len(cases) != 12:
        raise ValueError("incomplete seed block")
    return cases


@dataclass(frozen=True)
class Budget:
    labor: float
    materials: float
    hand: float
    regular: float
    # Per unit, in project identity order.
    worker_years: tuple[float, ...]
    inputs: tuple[float, ...]


def budget(case: Case) -> Budget:
    v = case.view

    def stock(name):
        account = v.entities[entity(v, EntityKind.ACCOUNT, name)]
        balance, present = account.feature("balance", "good." + name)
        if not present:
            raise ValueError("missing stock")
        return balance

    material = entity(v, EntityKind.ACCOUNT, "HousingMaterial")
    usage = {
        e.source: next(f.value for f in e.fields if f.name == "coefficient")
        for e in v.edges
        if e.kind == Relation.CONSUMES and e.target == material
    }
    times = tuple(
        1 / v.entities[k].feature("baseRate", "output/worker.year")[0] for k in case.nodes
    )
    return Budget(
        case.workers * v.scheduled_days / v.days_per_year,
        stock("HousingMaterial"),
        stock("HandTools"),
        stock("Tools"),
        times,
        tuple(usage[k] for k in case.nodes),
    )


def greedy(b: Budget, amounts: tuple[float, ...], order: tuple[int, ...]) -> list[float]:
    """One shared budget. Grade-blind approximation, no simulator queries or fitted terms."""
    labor, material, tools = b.labor, b.materials, b.hand + 4 * b.regular
    out = [0.0] * 3
    for j in order:
        qty = max(0.0, min(amounts[j], labor / b.worker_years[j], material / b.inputs[j], tools))
        out[j] = qty / amounts[j]
        labor -= qty * b.worker_years[j]
        material -= qty * b.inputs[j]
        tools -= qty
    return out


def overlay(case: Case, order: tuple[int, ...]) -> Observation:
    """Bind the proposed rank and amount directly to the three recipe nodes."""
    v = case.view
    nodes = dict(v.entities)
    edges = list(v.edges)
    builder = entity(v, EntityKind.PROFESSION, "Builder")

    def append(key, *fields):
        n = nodes[key]
        nodes[key] = n._replace(fields=(*n.fields, *fields))

    append(builder, Field("requested", "people", case.workers))
    for rank, j in enumerate(order):
        k = case.nodes[j]
        append(
            k,
            Field("requested", "output." + PROJECTS[j], case.amounts[j]),
            Field("priority", "rank", rank),
        )
        # Public rule for these three equipment recipes. Native material and role
        # dependencies already exist. Share account identities across requests.
        for good in ("HandTools", "Tools"):
            edges.append(Edge(Relation.USES, k, entity(v, EntityKind.ACCOUNT, good), ()))
    return replace(v, entities=nodes, edges=tuple(edges))


def flat(case: Case, b: Budget, order: tuple[int, ...]):
    """Same numeric features supplied to ridge, flat network and graph readout."""
    # Only public inputs and requests. Nominal bills allow overcommitment.
    rows = []
    common = [
        b.labor,
        b.materials,
        b.hand,
        b.regular,
        *case.amounts,
        *b.worker_years,
        *b.inputs,
        *(order.index(i) for i in range(3)),
    ]
    for i in range(3):
        earlier = order[: order.index(i)]
        pressure = []
        for limits, cost in (
            (b.labor, b.worker_years),
            (b.materials, b.inputs),
            (b.hand + 4 * b.regular, (1.0, 1.0, 1.0)),
        ):
            pressure.extend(
                (
                    sum(cost[j] * case.amounts[j] for j in earlier) / limits,
                    cost[i] * case.amounts[i] / limits,
                )
            )
        rows.append([*common, *(float(i == j) for j in range(3)), order.index(i), *pressure])
    return rows


def tensors(cases):
    features = []
    rule = []
    for case in cases:
        b = budget(case)
        features.append([flat(case, b, o) for o in ORDERS])
        rule.append([greedy(b, case.amounts, o) for o in ORDERS])
    return torch.tensor(features).log1p(), torch.stack([r.paid for r in cases]), torch.tensor(rule)


def graph_inputs(cases, registry):
    g = pack([overlay(r, o) for r in cases for o in ORDERS], registry)
    idx = torch.tensor(
        [
            [address[k] for k in cases[i // len(ORDERS)].nodes]
            for i, address in enumerate(g.addresses)
        ]
    )
    return g, idx


def lifts(x: Tensor) -> Tensor:
    # Move the first project to last. The two other projects retain relative order.
    return torch.stack(
        [
            x[:, i, o[0]] - x[:, ORDERS.index((o[1], o[2], o[0])), o[0]]
            for i, o in enumerate(ORDERS)
        ],
        1,
    )


def forecast_head(d: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(d, 48), nn.GELU(), nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 1), nn.Sigmoid()
    )


class GraphForecast(nn.Module):
    """A small direct Elder encoder with an extra readout on each recipe."""

    def __init__(self, registry: Registry, width: int):
        super().__init__()
        self.encoder = Elder(registry, d=32, hidden=64)
        self.project = nn.Sequential(nn.Linear(32, 8), nn.Tanh())
        self.head = forecast_head(width + 8)

    def forward(self, x: Tensor, graph) -> Tensor:
        batch, indices = graph
        encoded = self.encoder.observe(batch).nodes[indices]
        tokens = self.project(encoded).reshape(*x.shape[:-1], 8)
        return self.head(torch.cat([x, tokens], -1)).squeeze(-1)


def loss(yhat, y):
    return (yhat - y).square().mean() + 0.5 * (lifts(yhat) - lifts(y)).square().mean()


def ridge(x, y, test):
    design = x.flatten(0, 2).double()
    response = y.flatten().double()
    weights = torch.linalg.solve(
        design.T @ design + torch.eye(design.size(1), dtype=torch.float64),
        design.T @ (response - response.mean()),
    )
    return (test.double() @ weights + response.mean()).clamp(0, 1).float()


def means(y, by_rank):
    predicted = torch.zeros_like(y[0])
    for j in range(3):
        for i, o in enumerate(ORDERS):
            match = [k for k, p in enumerate(ORDERS) if not by_rank or p.index(j) == o.index(j)]
            predicted[i, j] = y[:, match, j].mean()
    return predicted


def score(pred: Tensor, y: Tensor) -> dict:
    def mae(delta):
        return round(100 * delta.abs().mean().item(), 4)

    return {
        "fill_mae_pp": mae(pred - y),
        "priority_lift_mae_pp": mae(lifts(pred) - lifts(y)),
        "fill_by_project_pp": {p: mae(pred[:, :, j] - y[:, :, j]) for j, p in enumerate(PROJECTS)},
    }


def run(host: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    torch.manual_seed(41)
    torch.use_deterministic_algorithms(True)
    train = [case for seed in TRAIN for case in collect(host, seed)]
    x, y, _ = tensors(train)
    center = x.mean((0, 1, 2))
    scale = x.std((0, 1, 2)).clamp_min(1e-5)
    x = (x - center) / scale
    registry = Registry.fit(overlay(c, ORDERS[0]) for c in train)
    # Root-level batches. All permutations stay together through fitting and scoring.
    batches = [
        (x[i : i + 3], y[i : i + 3], graph_inputs(train[i : i + 3], registry))
        for i in range(0, len(train), 3)
    ]
    flat_model = forecast_head(x.size(-1))
    graph_model = GraphForecast(registry, x.size(-1))
    models = {"flat_mlp": flat_model, "gnn_plus_flat": graph_model}
    optimizers = {name: torch.optim.AdamW(m.parameters(), lr=0.003) for name, m in models.items()}
    for epoch in range(12):
        for i in torch.randperm(len(batches)).tolist():
            features, labels, graph = batches[i]
            for name, model in models.items():
                opt = optimizers[name]
                opt.zero_grad(set_to_none=True)
                pred = (
                    model(features, graph) if model is graph_model else model(features).squeeze(-1)
                )
                loss(pred, labels).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        if epoch in (0, 5, 11):
            print("Completed supervised epoch", epoch + 1, flush=True)

    for model in models.values():
        model.eval()
    torch.save(
        {
            "encoder": graph_model.encoder.export(),
            "project": graph_model.project.state_dict(),
            "head": graph_model.head.state_dict(),
            "flat": flat_model.state_dict(),
            "center": center,
            "scale": scale,
            "stage": "capacity-diagnostic-no-policy",
            "train_seeds": TRAIN,
            "projects": PROJECTS,
        },
        output,
    )

    # No validation world is generated until both regressors are frozen.
    check = collect(host, TEST)
    z, targets, rule = tensors(check)
    z = (z - center) / scale
    with torch.inference_mode():
        predictions = {
            "project_mean": means(y, False).expand_as(targets),
            "project_rank_mean": means(y, True).expand_as(targets),
            "ridge": ridge(x, y, z),
            "greedy_budget": rule,
            "flat_mlp": flat_model(z).squeeze(-1),
            "gnn_plus_flat": torch.cat(
                [
                    graph_model(z[i : i + 3], graph_inputs(check[i : i + 3], registry))
                    for i in range(0, len(check), 3)
                ]
            ),
        }
        report = {
            "train": list(TRAIN),
            "validation": TEST,
            "optimizer_seed": 41,
            "updates_per_model": 12 * len(batches),
            "torch": str(torch.__version__),
            "train_roots": len(train),
            "validation_roots": len(check),
            "settlements_per_root": 1,
            "orders_per_root": len(ORDERS),
            "outputs_per_order": len(PROJECTS),
            "models": {name: sum(p.numel() for p in m.parameters()) for name, m in models.items()},
            "actual_mean_priority_lift_pp": round(100 * lifts(targets).mean().item(), 4),
            "scores": {name: score(pred, targets) for name, pred in predictions.items()},
            "regimes": {},
        }
        for regime in sorted({c.regime for c in check}):
            mask = [c.regime == regime for c in check]
            report["regimes"][regime] = {
                name: score(pred[mask], targets[mask])["fill_mae_pp"]
                for name, pred in predictions.items()
            }
        # Compact audit table permits recomputing all reported held-out metrics.
        rows = [
            {
                "regime": c.regime,
                "index": c.index,
                "requested": c.amounts,
                "budget": vars(budget(c)),
                "paid_fraction": targets[i].tolist(),
                "predictions": {name: p[i].tolist() for name, p in predictions.items()},
            }
            for i, c in enumerate(check)
        ]
        return report, rows


@torch.inference_mode()
def verify(host: Path, output: Path) -> dict:
    """Frozen replay plus post-hoc sensitivity. No refitting, tuning or new seeds."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    saved = torch.load(output, weights_only=True, map_location="cpu")
    rows = [json.loads(line) for line in output.with_suffix(".jsonl").read_text().splitlines()]
    check = collect(host, TEST)
    x, y, rule = tensors(check)
    x = (x - saved["center"]) / saved["scale"]
    encoder = Elder.restore(saved["encoder"])
    graph = GraphForecast(encoder.registry, x.size(-1))
    graph.encoder = encoder
    graph.head.load_state_dict(saved["head"])
    graph.project.load_state_dict(saved["project"])
    flat_model = forecast_head(x.size(-1))
    flat_model.load_state_dict(saved["flat"])
    graph.eval()
    flat_model.eval()
    states = []
    for i in range(0, len(check), 3):
        batch, indices = graph_inputs(check[i : i + 3], encoder.registry)
        states.append(
            graph.project(encoder.observe(batch).nodes[indices]).reshape(
                -1, len(ORDERS), len(PROJECTS), 8
            )
        )
    tokens = torch.cat(states)

    def predict(t):
        return graph.head(torch.cat([x, t], -1)).squeeze(-1)

    pred = predict(tokens)
    result = {}
    for name, t in (
        ("native", y),
        ("gnn_plus_flat", pred),
        ("flat_mlp", flat_model(x).squeeze(-1)),
        ("greedy_budget", rule),
    ):
        cached = torch.tensor(
            [r["paid_fraction"] if name == "native" else r["predictions"][name] for r in rows]
        )
        torch.testing.assert_close(t, cached, rtol=0.0, atol=1e-6)
        result[name] = {
            "max_abs_replay_error": float((t - cached).abs().max()),
            "mean_effect_pp": float(100 * lifts(t).mean()),
        }
    # Shift only the eight graph channels. Project identity and flat inputs stay fixed.
    for dim, name in enumerate(("across_roots", "across_orders")):
        shifted = torch.stack(
            [predict(tokens.roll(i, dims=dim)) for i in range(1, tokens.shape[dim])]
        )
        result[name] = {
            "mean_prediction_movement_pp": float(100 * (shifted - pred).abs().mean()),
            "fill_mae_pp": float(100 * (shifted - y).abs().mean()),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--verify", action="store_true", help="replay an existing .pt and .jsonl without training"
    )
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.host, args.output), indent=2, allow_nan=False))
        return
    if args.output.suffix != ".pt" or any(
        args.output.with_suffix(s).exists() for s in (".json", ".jsonl")
    ):
        parser.error("use a fresh .pt basename for the checkpoint and both metric files")
    report, rows = run(args.host, args.output)
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    args.output.with_suffix(".jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
