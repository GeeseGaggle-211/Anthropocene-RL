"""Small matched native opportunity-cost diagnostic. No policy updates."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Observation
from anthropocene_rl.decision_interface import Relation as R

from .capital_probe import entity
from .dependency_probe import ARMS
from .graph import Registry, pack
from .model import Elder

PLANS = ("expand", "split", "operate", "home", "herd_a", "herd_b", "expand_a", "expand_b")
TRAIN = (73, 79)
TEST = 83
POP = 160
SLOTS = 169


@dataclass(frozen=True)
class Root:
    view: Observation
    extra: int
    sites: tuple[str, str]
    # These are evaluation sidecars, excluded from encode().
    trace: dict


def read(path: Path, seed: int | str):
    rows = []
    with (path / f"{seed}.jsonl").open() as f:
        for line in f:
            spec = json.loads(line)
            view = Observation.decode(spec.pop("view"))
            a, b = spec.pop("sites")
            rows.append(Root(view, spec.pop("extra"), (f"tile:{a}", f"tile:{b}"), spec))
    if len(rows) != (10 if seed == "sweep" else 80):
        raise ValueError("incomplete native block")
    return rows


def totals(rows, field="food"):
    return torch.tensor(
        [[sum(t[field] for t in branch) for branch in r.trace["branches"]] for r in rows],
        dtype=torch.float64,
    )


def encode(view, extra, sites):
    """Proposal deltas in the full public catalogue, plus aligned physical features."""
    home = entity(view, K.SETTLEMENT, "village")
    (origin,) = (e.target for e in view.edges if e.kind == R.AT and e.source == home)
    herd = entity(view, K.HERD, "goat")
    fields = [
        e.target for e in view.edges if e.kind == R.AT and view.entities[e.source].kind == K.FIELD
    ]
    # Remembered tiles have no current biomass or productivity measurements.
    # Keep those nodes in the graph, and align the flat slots on visible tiles.
    tiles = sorted(
        k for k, n in view.entities.items() if n.kind == K.TILE and n.provenance == "visible"
    )
    # Same fixed board across all cases. These row numbers address the model only.
    slots = {(c.family, c.target): i for i, c in enumerate(view.candidates)}
    if len(view.candidates) != SLOTS or len(tiles) != 19 or len(fields) != 7:
        raise ValueError("unexpected fixture geometry")

    def val(key, name):
        return next(f.value for f in view.entities[key].fields if f.name == name)

    def tile(key):
        return [val(key, f) for f in ("cultivation", "productivity", "biomass", "cultivable")]

    count = val(herd, "count")
    mean = torch.tensor([tile(k) for k in fields]).mean(0).tolist()
    stocks = [val(entity(view, K.ACCOUNT, n), "balance") for n in ("Stone", "Wood", "Clay")]
    base = [count, *mean, *stocks, *(x for k in tiles for x in tile(k))]
    commands, flat, targets = [], [], []
    action = torch.zeros(len(PLANS), SLOTS)
    for i, (expand, care, dest) in enumerate(
        [
            (extra, 0, None),
            (extra // 2, 0, None),
            (0, 0, None),
            (0, extra, None),
            (0, extra, sites[0]),
            (0, extra, sites[1]),
            (extra, 0, sites[0]),
            (extra, 0, sites[1]),
        ]
    ):
        operate = extra - expand - care
        for task, workers in (("expand", expand), ("cultivate", operate), ("herd", care)):
            action[i, slots["activity", home + "/task/" + task]] = workers / 10
        if dest:
            action[i, slots["pasture", dest]] = 0.8
        commands.append([expand / 10, operate / 10, care / 10, 0.8 if dest else 0.0])
        targets.append(dest or origin)
        flat.append([*base, *tile(dest or origin)])
    # Low-dimensional comparator has no access to hidden carrying capacities.
    local = [mean[0] * 5, mean[1] / 2, count / 20, extra / 10]
    return herd, fields, targets, action, torch.tensor(commands), torch.tensor(flat).log1p(), local


def batch(rows, registry):
    g = pack([r.view for r in rows], registry)
    inputs = [encode(r.view, r.extra, r.sites) for r in rows]
    ids, actions, commands, flat = [], [], [], []
    for addr, (herd, fields, targets, action, cmd, x, _) in zip(g.addresses, inputs, strict=True):
        ids.append([addr[k] for k in (herd, *fields, *targets)])
        actions.append(action)
        commands.append(cmd)
        flat.append(x)
    return g, torch.tensor(ids), torch.stack(actions), torch.stack(commands), torch.stack(flat)


class Scorer(nn.Module):
    """One shared scoring head for every proposal, with no plan index."""

    def __init__(self, arm, registry, width):
        super().__init__()
        self.graph = Elder(registry, 32, 64) if arm != "flat" else None
        self.flat = arm != "graph"
        size = 4 + (width + SLOTS if self.flat else 0) + (4 * 32 if self.graph is not None else 0)
        self.head = nn.Sequential(
            nn.Linear(size, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1)
        )

    def forward(self, b):
        g, ids, actions, commands, x = b
        features = [commands]
        if self.flat:
            features.extend([actions, x])
        if self.graph is not None:
            context = self.graph.observe(g)
            nodes = context.nodes[ids]
            common = torch.cat([nodes[:, 0], nodes[:, 1:8].mean(1)], -1)
            proposal = actions @ context.candidates.reshape(len(ids), SLOTS, -1)
            features.extend([common[:, None].expand(-1, len(PLANS), -1), nodes[:, 8:], proposal])
        return center(self.head(torch.cat(features, -1)).squeeze(-1))


def center(y):
    return y - y.mean(-1, keepdim=True)


def fit(path):
    rows = [r for seed in TRAIN for r in read(path, seed)]
    registry = Registry.fit(r.view for r in rows)
    rows = [rows[i] for i in torch.randperm(len(rows)).tolist()]
    batches = []
    for i in range(0, len(rows), 10):
        chunk = rows[i : i + 10]
        batches.append((batch(chunk, registry), center(totals(chunk) / 1600).float()))
    width = batches[0][0][-1].shape[-1]
    models = {k: Scorer(k, registry, width) for k in ARMS}
    opts = {k: torch.optim.AdamW(m.parameters(), lr=0.003) for k, m in models.items()}
    for epoch in range(10):
        for idx in torch.randperm(len(batches)).tolist():
            b, y = batches[idx]
            for name, m in models.items():
                opt = opts[name]
                opt.zero_grad(set_to_none=True)
                (m(b) - y).square().mean().backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        print("completed epoch", epoch + 1, flush=True)
    with (path / "frozen.pt").open("xb") as output:
        torch.save(
            dict(
                names=registry.names,
                width=width,
                models={k: m.state_dict() for k, m in models.items()},
            ),
            output,
        )


def contrasts(y, side):
    rich, poor = 4 + side, 5 - side
    i = torch.arange(len(y))
    return {
        "care_vs_expand": y[:, 3] - y[:, 0],
        "care_vs_operate": y[:, 3] - y[:, 2],
        "grass_vs_home": y[i, rich] - y[:, 3],
        "grass_vs_expand": y[i, rich] - y[:, 0],
        "grass_vs_bare": y[i, rich] - y[i, poor],
        "interaction": (y[i, rich] - y[i, poor]) - (y[i, rich + 2] - y[i, poor + 2]),
    }


def pairs(y):
    i, j = torch.triu_indices(len(PLANS), len(PLANS), 1)
    return y[:, i] - y[:, j]


def avg(x):
    return round(x.double().mean().item(), 5) if x.numel() else None


def compare(y, pred, side):
    delta = pairs(y)
    material = delta.abs() > 1
    a = contrasts(y, side)
    report = {
        "roots": len(y),
        "material_pairs": int(material.sum()),
        "native": {
            k: dict(mean=avg(v), positive=int((v > 1).sum()), negative=int((v < -1).sum()))
            for k, v in a.items()
        },
        "fixed_regret": dict(zip(PLANS, [avg(y.amax(1) - v) for v in y.T], strict=True)),
    }
    for name, p in pred.items():
        d = pairs(p)
        b = contrasts(p, side)
        best = y.amax(1)
        chosen = y.gather(1, p.argmax(1, keepdim=True)).flatten()
        report[name] = dict(
            pair_mae=avg((d - delta).abs()),
            sign=avg(d[material] * delta[material] > 0),
            regret=avg(best - chosen),
            within_one=avg(best - chosen <= 1),
            effects={
                k: dict(
                    mean=avg(b[k]), mae=avg((b[k] - v).abs()), sign=avg((b[k] * v > 0)[v.abs() > 1])
                )
                for k, v in a.items()
            },
        )
    return report


def neighbors(train, test):
    # Align public pasture bands before copying donor effects back to A/B order.
    def data(rows):
        features = []
        perm = []
        for r in rows:
            local = encode(r.view, r.extra, r.sites)[-1]
            biomass = [r.view.entities[k].feature("biomass", "band.biomass")[0] for k in r.sites]
            j = int(biomass[1] > biomass[0])
            perm.append([0, 1, 2, 3, 4 + j, 5 - j, 6 + j, 7 - j])
            features.append(local)
        return torch.tensor(features), torch.tensor(perm)

    x, src = data(train)
    z, dest = data(test)
    ids = torch.cdist(z, x).argsort(stable=True)[:, :5]
    aligned = center(totals(train) / POP).gather(1, src)
    return aligned[ids].mean(1).gather(1, dest)


def summarize(records):
    def group(rows):
        y = torch.tensor([r["food"] for r in rows], dtype=torch.float64) / POP
        pred = {
            m: torch.tensor([r["scores"][m] for r in rows], dtype=torch.float64)
            for m in rows[0]["scores"]
        }
        return compare(y, pred, torch.tensor([r["lush"] for r in rows]))

    knee = [r for r in records if r["q"] == 0.4]
    return {
        "all": group(records),
        "knee": group(knee),
        "knee_stress": group([r for r in knee if r["land"] <= 3]),
        "knee_productive": group([r for r in knee if r["land"] >= 300]),
        "saturated": group([r for r in records if r["animals"] == 6]),
    }


@torch.no_grad()
def evaluate(path, out, sweep=False):
    state = torch.load(path / "frozen.pt", weights_only=True)
    registry = Registry(state["names"])
    rows = read(path, "sweep" if sweep else TEST)
    batches = [batch(rows[i : i + 10], registry) for i in range(0, len(rows), 10)]
    train = [r for s in TRAIN for r in read(path, s)]
    y = totals(rows) / POP
    # Average A/B at training time to remove the arbitrary direction prior.
    mean = center(totals(train) / POP).mean(0)
    for i in [4, 6]:
        mean[i : i + 2] = mean[i : i + 2].mean()
    pred = {
        "zero": torch.zeros_like(y),
        "mean": mean.expand_as(y),
        "neighbors": neighbors(train, rows),
    }
    for name in ARMS:
        model = Scorer(name, registry, state["width"])
        model.load_state_dict(state["models"][name])
        model.eval()
        pred[name] = torch.cat([model(b) for b in batches]).double() * 10
    records = []
    for i, r in enumerate(rows):
        records.append(
            dict(
                **r.trace,
                extra=r.extra,
                productivity=[
                    next(
                        f.value
                        for f in r.view.entities[e.target].fields
                        if f.name == "productivity"
                    )
                    for e in r.view.edges
                    if e.kind == R.AT and r.view.entities[e.source].kind == K.FIELD
                ],
                sites=r.sites,
                food=(y[i] * POP).tolist(),
                scores={name: p[i].tolist() for name, p in pred.items()},
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    name = "farm-herd-sweep" if sweep else "farm-herd"
    (out / f"{name}.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in records)
    )
    if sweep:
        return
    report = {
        "plans": PLANS,
        "seed": TEST,
        "train": TRAIN,
        "updates": 160,
        "optimizer_seed": 73,
        "candidates": SLOTS,
        "food_per_initial_resident": summarize(records),
    }
    (out / "farm-herd.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "evaluate", "sweep"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=Path("evidence/three-graph-elder"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(73)
    torch.use_deterministic_algorithms(True)
    if args.stage == "fit":
        fit(args.path)
    else:
        evaluate(args.path, args.out, args.stage == "sweep")
