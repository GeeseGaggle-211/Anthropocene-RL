"""Matched recipe transfer and sparse action union diagnostic. No actor updates."""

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
    Field,
    Observation,
    production_plan,
)
from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Relation as R

from .capital_probe import ORDERS, entity, lifts
from .graph import Registry, pack
from .model import Elder

NAMES = dict(
    M="HousingMaterial",
    H="Housing",
    F="FarmTools",
    C="CanalConstruction",
    K="KilnConstruction",
    P="Pots",
)
SEEN = ("MHF", "MHC", "HKP", "CKP", "FCP")
TEST = {"MHF": "seen", "MHC": "seen", "MFC": "recombined", "MPH": "new_pair", "MKC": "new_pair"}
TRAIN = (61, 67)
HELD = 71
SUPPLIES = ("Wood", "Clay", "HousingMaterial", "HandTools", "Tools")
ROLES = ("Builder", "Carpenter", "Potter")
SCOPES = 4
STAFF = {"Builder": 2, "Potter": 1, "Carpenter": 1, "Farmer": 40, "Gatherer": 56}


@dataclass(frozen=True)
class Panel:
    seed: int
    template: int
    mix: int
    trio: str
    view: Observation
    amounts: dict[str, float]
    # Row order is ORDERS. Columns keep identity order in trio.
    paid: Tensor
    joint: Tensor | None


def sequence(trio: str, order: tuple[int, ...], joint: bool = False) -> str:
    original = "".join(trio[i] for i in order)
    # The same second queue also serves as a disconnected distractor.
    return "CKP" + original if joint else original


def collect(host: Path, seed: int) -> list[Panel]:
    cmd = ["dotnet", str(host)]
    lines = subprocess.check_output([*cmd, "--dependencies", str(seed)], text=True)
    panels = []
    with DecisionClient(cmd, privileged=True) as cl:
        for line in lines.splitlines():
            spec = json.loads(line)
            b = cl.load(Checkpoint(cl.build, spec["checkpoint"], ()))
            v = cl.observe(b, 0)
            (home,) = (a.subject for a in v.candidates if a.family == "Economy")
            (site,) = (e.target for e in v.edges if e.source == home and e.kind == R.AT)
            craft = {v.entities[a.target].concept: a for a in v.candidates if a.family == "craft"}
            craft[NAMES["C"]] = min(
                (a for a in v.candidates if a.family == NAMES["C"] and a.target == site),
                key=lambda a: len(a.route),
            )
            qty = {k: spec["demand"][name] for k, name in NAMES.items()}
            wood, clay = stocks(v)[:2]
            mix = 0 if clay == 0 else 2 if wood == 0 else 1
            anchor = cl.capture(b)
            try:
                for trio in SEEN if seed in TRAIN else TEST:
                    labels = []
                    for joint in [False, True] if seed == HELD and trio == "MHF" else [False]:
                        paid = []
                        for order in ORDERS:
                            queue = sequence(trio, order, joint)
                            work = [(craft[NAMES[k]], qty[k]) for k in queue]
                            plan = production_plan(v, home, STAFF, work)
                            step = cl.step(cl.restore(anchor), queue, plans={0: [plan]})
                            (receipt,) = step.receipts[0]
                            rows = receipt["Work"]
                            if receipt["Accepted"]["Assignments"] != plan["Intent"][
                                "Assignments"
                            ] or [r["Good"] for r in rows] != [NAMES[k] for k in queue]:
                                raise ValueError("staff or priority changed")
                            fill = {}
                            for k, r in zip(queue, rows, strict=True):
                                if (
                                    r["Requested"] != qty[k]
                                    or not 0 <= r["Output"] <= qty[k] + 1e-8
                                ):
                                    raise ValueError("invalid native outcome")
                                fill[k] = r["Output"] / qty[k]
                            paid.append([fill[k] for k in trio])
                        labels.append(torch.tensor(paid))
                    panels.append(
                        Panel(
                            seed,
                            spec["template"],
                            mix,
                            trio,
                            v,
                            qty,
                            labels[0],
                            labels[1] if len(labels) > 1 else None,
                        )
                    )
            finally:
                cl.drop(anchor)
    return panels


def stocks(v):
    return [
        next(f.value for f in v.entities[entity(v, K.ACCOUNT, n)].fields if f.name == "balance")
        for n in SUPPLIES
    ]


def scope(p: Panel, queue: str, prefix: str):
    """Induce a requested subgraph. Keep active recipes, specialist pools and public accounts."""
    v = p.view
    nodes = {}
    edges = []
    keys = {}
    years = v.scheduled_days / v.days_per_year
    for kind, names in ((K.ACCOUNT, SUPPLIES), (K.PROFESSION, ROLES)):
        for name in names:
            old = entity(v, kind, name)
            key = prefix + name
            nodes[key] = v.entities[old]
            keys[old] = key
            if kind == K.PROFESSION:
                nodes[key] = nodes[key]._replace(
                    fields=(Field("available", "worker.year", years * STAFF[name]),)
                )
    for rank, k in enumerate(queue, 1):
        old = entity(v, K.ACTIVITY, NAMES[k])
        key = prefix + k
        keys[old] = key
        n = v.entities[old]
        nodes[key] = n._replace(
            fields=(
                *n.fields,
                Field("rank", "priority", rank),
                Field("amount", "output", p.amounts[k]),
            )
        )
        # M needs an available tool grade, but does not wear it out.
        for tool in ("HandTools", "Tools"):
            edges.append(
                Edge(R.USES, key, prefix + tool, (Field("wear", "bool", float(k != "M")),))
            )
    for e in v.edges:
        if e.source in keys and e.target in keys and e.kind in (R.CONSUMES, R.YIELDS, R.ELIGIBLE):
            edges.append(Edge(e.kind, keys[e.source], keys[e.target], e.fields))
    # Fixed named slots for the MLP. Supply quantities, requested amounts, ranks and
    # nominal recipe metadata only. No hand-derived pressure or expected grants.
    flat = [1.0, *stocks(v), *(years * STAFF[r] for r in ROLES)]
    for k in NAMES:
        if k in queue:
            n = nodes[prefix + k]
            flat.extend(
                [
                    1.0,
                    p.amounts[k],
                    queue.index(k) + 1,
                    n.feature("baseRate", "output/worker.year")[0],
                ]
            )
        else:
            flat.extend([0.0] * 4)
    return nodes, edges, flat


def project(p: Panel, queue: str, extras: dict[int, tuple[Panel, str]]):
    """One actor context, disjoint endpoints. Keep focal inputs in named slot zero."""
    nodes, edges, base = scope(p, queue, "0/")
    blocks = [base] + [[0.0] * len(base) for _ in range(SCOPES - 1)]
    for i, (other, jobs) in extras.items():
        if not 1 <= i < SCOPES:
            raise ValueError("invalid scope")
        child, links, blocks[i] = scope(other, jobs, f"{i}/")
        nodes.update(child)
        edges.extend(links)
    # All six recipes have fixed role and substitution rules. Encode the public
    # per-unit bills alongside recipe IDs to capture changes in canal cost.
    flat = [v for block in blocks for v in block]
    for i in range(SCOPES):
        for k in NAMES:
            for good in ("Wood", "Clay", "HousingMaterial"):
                flat.append(
                    next(
                        (
                            f.value
                            for e in edges
                            if e.source == f"{i}/{k}"
                            and e.target == f"{i}/{good}"
                            and e.kind == R.CONSUMES
                            for f in e.fields
                            if f.name == "coefficient"
                        ),
                        0.0,
                    )
                )
    target = [
        [*flat, *(float(k == t) for t in NAMES), queue.index(k) + 1, p.amounts[k]] for k in p.trio
    ]
    return replace(p.view, entities=nodes, edges=tuple(edges), candidates=()), target


def samples(cases, mode):
    """Extra scopes use only predecision requests, never another case's outcome."""
    result = []
    for i, p in enumerate(cases):
        if mode == "shared" and p.joint is None:
            continue
        # All six orders for a root use exactly the same independent scopes.
        extras = {}
        if mode == "train":
            if i % 2:
                slot = 1 + (i // 2) % 3
                extras[slot] = (cases[(i + 13) % len(cases)], SEEN[(i + 2) % len(SEEN)])
        elif mode in ("two", "four"):
            extras[1] = (p, "CKP")
            if mode == "four":
                extras[2] = (cases[(i + 7) % len(cases)], "FCP")
                extras[3] = (cases[(i + 17) % len(cases)], "MHC")
        for order in ORDERS:
            view, flat = project(p, sequence(p.trio, order, mode == "shared"), extras)
            result.append((view, flat, p.trio))
    return result


def batch(rows, registry):
    g = pack([r[0] for r in rows], registry)
    ids = torch.tensor([[g.addresses[i]["0/" + k] for k in r[2]] for i, r in enumerate(rows)])
    x = torch.tensor([r[1] for r in rows]).log1p()
    return g, ids, x


class Network(nn.Module):
    """Independent weights per arm. Graph-only reads a post-message recipe token."""

    def __init__(self, arm, registry, width):
        super().__init__()
        self.graph = Elder(registry, 32, 64) if arm != "flat" else None
        self.flat = arm != "graph"
        size = (width if self.flat else 0) + (32 if self.graph is not None else 0)
        self.readout = nn.Sequential(
            nn.Linear(size, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, b):
        g, ids, x = b
        parts = [x] if self.flat else []
        if self.graph is not None:
            parts.append(self.graph.observe(g).nodes[ids])
        return self.readout(torch.cat(parts, -1)).reshape(-1, len(ORDERS), 3)


ARMS = ("graph", "flat", "combined")


def setup():
    torch.set_num_threads(2)
    torch.manual_seed(61)
    torch.use_deterministic_algorithms(True)


def fit(host, path):
    setup()
    cases = [p for seed in TRAIN for p in collect(host, seed)]
    rows = samples(cases, "train")
    registry = Registry.fit(v for v, _, _ in rows)
    width = len(rows[0][1][0])
    data = [
        (
            batch(rows[i * 6 : (i + 5) * 6], registry),
            torch.stack([p.paid for p in cases[i : i + 5]]),
        )
        for i in range(0, len(cases), 5)
    ]
    models = {arm: Network(arm, registry, width) for arm in ARMS}
    optim = {a: torch.optim.AdamW(m.parameters(), lr=0.003) for a, m in models.items()}
    for epoch in range(10):
        for i in torch.randperm(len(data)).tolist():
            inputs, y = data[i]
            for name, m in models.items():
                opt = optim[name]
                opt.zero_grad(set_to_none=True)
                diff = m(inputs) - y
                loss = diff.square().mean() + 0.5 * lifts(diff).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        if epoch in (0, 4, 9):
            print("completed epoch", epoch + 1, flush=True)
    with path.open("xb") as f:
        torch.save(
            {
                "registry": registry.names,
                "width": width,
                "models": {a: m.state_dict() for a, m in models.items()},
                "updates": 10 * len(data),
                "stage": "diagnostic",
            },
            f,
        )


def mae(error):
    return round(float(100 * error.abs().mean()), 4)


def compare(pred, y):
    return {"fill_mae": mae(pred - y), "priority_effect_mae": mae(lifts(pred) - lifts(y))}


def summarize(cases, estimates):
    y = torch.stack([p.paid for p in cases])
    joint = torch.stack([p.joint for p in cases if p.joint is not None])
    matched = [p.joint is not None for p in cases]

    def delta(t):
        # Constant template, requests, rank and total feedstock. Pure to mixed.
        t = t.reshape(3, 3, len(TEST), 6, 3)
        return t[:, 1:2] - t[:, [0, 2]]

    report = {
        "native": {
            "mix_change": mae(delta(y)),
            "priority_change": mae(lifts(y)),
            "shared_change": mae(joint - y[matched]),
        }
    }
    for name, outputs in estimates.items():
        base = outputs["one"]
        metrics = compare(base, y)
        metrics["mix_effect_mae"] = mae(delta(base) - delta(y))
        for label in ("seen", "recombined", "new_pair"):
            mask = [TEST[p.trio] == label for p in cases]
            metrics[label] = compare(base[mask], y[mask])
        for trio in TEST:
            mask = [p.trio == trio for p in cases]
            metrics[trio] = mae(base[mask] - y[mask])
        for mode in ("two", "four"):
            change = outputs[mode] - base
            metrics[mode] = {
                "fill_mae": mae(outputs[mode] - y),
                "drift": mae(change),
                "p95_drift": round(float(change.abs().quantile(0.95) * 100), 4),
            }
        metrics["shared"] = {
            "fill_mae": mae(outputs["shared"] - joint),
            "effect_mae": mae((outputs["shared"] - outputs["two"][matched]) - (joint - y[matched])),
            "predicted_change": mae(outputs["shared"] - outputs["two"][matched]),
        }
        report[name] = metrics
    return report


def inspect_frozen(cases, models, reg, estimates):
    """Post-fit diagnostics only. No synthetic counterfactual is used as a label."""
    single = samples(cases, "one")
    union = samples(cases, "four")
    shared = samples(cases, "shared")
    result = {}
    for name, model in models.items():
        base = estimates[name]["one"]
        by_stock = base.reshape(3, 3, len(TEST), 6, 3)
        fields = {
            "priority_response": mae(lifts(base)),
            "mix_response": mae(by_stock[:, 1:2] - by_stock[:, [0, 2]]),
        }
        if model.graph is not None:
            clamped = []
            flat_only = []
            for i in range(0, len(single), 30):
                g, _, x = batch(single[i : i + 30], reg)
                enlarged = batch(union[i : i + 30], reg)
                # Remove only the route through pooled recurrent context.
                isolated = model.graph.broadcast(model.graph.observe(g).memory)

                def use_original(module, args, out, original=isolated):
                    return original

                hook = model.graph.broadcast.register_forward_hook(use_original)
                try:
                    clamped.append(model(enlarged))
                    flat_only.append(model((*enlarged[:2], x)))
                finally:
                    hook.remove()
            fields["clamped_broadcast_drift"] = mae(torch.cat(clamped) - base)
            # Holding the dense vector fixed too should recover the focal prediction.
            torch.testing.assert_close(torch.cat(flat_only), base, atol=1e-5, rtol=0)
            # Cut just the additional CKP recipe links. All nodes, rank values,
            # available resources, flat inputs and global pooling remain present.
            cut = []
            extras = {"0/C", "0/K", "0/P"}
            for v, x, trio in shared:
                links = tuple(
                    e for e in v.edges if e.source not in extras and e.target not in extras
                )
                cut.append((replace(v, edges=links), x, trio))
            no_links = torch.cat(
                [model(batch(cut[i : i + 30], reg)) for i in range(0, len(cut), 30)]
            )
            fields["competitor_link_sensitivity"] = mae(no_links - estimates[name]["shared"])
        result[name] = fields
    return result


@torch.inference_mode()
def evaluate(host, path, inspect=False):
    setup()
    saved = torch.load(path, weights_only=True, map_location="cpu")
    reg = Registry(tuple(saved["registry"]))
    models = {arm: Network(arm, reg, saved["width"]).eval() for arm in ARMS}
    for name, model in models.items():
        model.load_state_dict(saved["models"][name])
    cases = collect(host, HELD)
    if [(p.template, p.mix, p.trio) for p in cases] != list(
        itertools.product(range(3), range(3), TEST)
    ):
        raise ValueError("incomplete matched validation blocks")
    estimates = {a: {} for a in ARMS}
    for mode in ("one", "two", "four", "shared"):
        rows = samples(cases, mode)
        chunks = [batch(rows[i : i + 30], reg) for i in range(0, len(rows), 30)]
        for name, m in models.items():
            estimates[name][mode] = torch.cat([m(b) for b in chunks])
    report = {
        "seeds": [*TRAIN, HELD],
        "updates": saved["updates"],
        "torch": str(torch.__version__),
        "parameters": {a: sum(p.numel() for p in m.parameters()) for a, m in models.items()},
        "percentage_points": summarize(cases, estimates),
    }
    raw = []
    for i, p in enumerate(cases):
        raw.append(
            {
                "template": p.template,
                "mix": p.mix,
                "trio": p.trio,
                "amounts": p.amounts,
                "stocks": stocks(p.view),
                "native": p.paid.tolist(),
                "shared": p.joint.tolist() if p.joint is not None else None,
                "predictions": {
                    name: {
                        mode: t[i if mode != "shared" else i // len(TEST)].tolist()
                        for mode, t in outputs.items()
                        if mode != "shared" or p.joint is not None
                    }
                    for name, outputs in estimates.items()
                },
            }
        )
    return report, raw, inspect_frozen(cases, models, reg, estimates) if inspect else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = args.path
    summary = path.with_suffix(".json")
    rows = path.with_suffix(".jsonl")
    if not args.verify:
        if path.suffix != ".pt" or any(p.exists() for p in (summary, rows, path)):
            parser.error("use a fresh .pt output path")
        fit(args.host, path)
    report, raw, diagnostic = evaluate(args.host, path, args.verify)
    if args.verify:
        if report != json.loads(summary.read_text()) or raw != [
            json.loads(s) for s in rows.read_text().splitlines()
        ]:
            raise ValueError("replay differs")
        print(json.dumps({"exact_replay": True, "percentage_points": diagnostic}, indent=2))
    else:
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        rows.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in raw))
        print(summary.read_text())


if __name__ == "__main__":
    main()
