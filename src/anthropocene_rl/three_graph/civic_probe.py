"""Native civic transitions, inverse action retrieval and bounded exploration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Observation

from .capital_probe import entity
from .dependency_probe import ARMS
from .farm_herd_probe import TEST, TRAIN
from .graph import Registry
from .model import Elder
from .workforce_probe import inputs

FIELDS = ("stratification", "complexity", "coverage", "population", "food", "intensity")
SCALE = (0.2, 0.1, 1.0, 160.0, 70.0, 0.003)
KNOWN = 27


def read(path, seed):
    with (path / f"civic-{seed}.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != 32:
        raise ValueError("missing civic roots")
    for r in rows:
        r["view"] = Observation.decode(r["view"])
        if len(r["branches"]) != (43 if seed == "cross" else 33 if seed == TEST else KNOWN):
            raise ValueError("incorrect civic candidate count")
    return rows


def features(view, actions):
    def val(k, name):
        return next(f.value for f in view.entities[k].fields if f.name == name)

    gov = entity(view, K.INSTITUTION, "governance")
    cap = entity(view, K.FACILITY, "Civic")
    home = entity(view, K.SETTLEMENT, "village")
    pop = val(home, "population")
    q = [val(k, "cultivation") for k, n in view.entities.items() if n.kind == K.FIELD]
    start = [val(gov, name) for name in FIELDS[:3]] + [pop, 0.0, sum(q) / len(q)]
    extra = [*start[:3], val(cap, "balance") / 30, start[-1]]
    offers = {(c.family, f.value) for c in view.candidates for f in c.fields if f.name == "choice"}
    candidates = []
    for a in actions:
        codes = [a[k] for k in ("focus", "admission", "fission")]
        for name, code in zip(
            ("CivicFocus", "ImmigrationPolicy", "FissionPolicy"), codes, strict=True
        ):
            if (name, code) not in offers:
                raise ValueError("unavailable policy")
        candidates.append(
            [float(code == i) for code in codes for i in range(3)]
            + [a["care"] * 5 / pop, a["service"] * 10 / pop, a["build"] * 5 / pop]
        )
    return gov, cap, extra, start, candidates


def batch(rows, reg):
    public = inputs([r["view"] for r in rows], reg)
    ids, extra, start, actions, states = [], [], [], [], []
    for r, addr in zip(rows, public.graph.addresses, strict=True):
        gov, cap, x, s, a = features(r["view"], [t["action"] for t in r["branches"]])
        ids.append([addr[gov], addr[cap]])
        extra.append(x)
        start.append(s)
        actions.append(a)
        outcomes = []
        for t in r["branches"]:
            y = [t[k] for k in FIELDS]
            y[4] /= s[3]
            outcomes.append(y)
        states.append(outcomes)
    origin = torch.tensor(start)
    y = (torch.tensor(states) - origin[:, None]) / torch.tensor(SCALE)
    flat = torch.cat((public.flat, torch.tensor(extra)), 1)
    return (public, torch.tensor(ids), flat, torch.tensor(actions)), y, origin


class Dynamics(nn.Module):
    def __init__(self, arm, reg, width):
        super().__init__()
        self.graph = Elder(reg, 32, 64) if arm != "flat" else None
        self.flat = arm != "graph"
        d = (width if self.flat else 0) + (160 if self.graph else 0)
        self.state = nn.Sequential(nn.Linear(d, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 32))
        self.transition = nn.Sequential(nn.Linear(44, 64), nn.GELU(), nn.Linear(64, len(FIELDS)))
        self.query = nn.Sequential(nn.Linear(32 + len(FIELDS), 64), nn.GELU(), nn.Linear(64, 32))
        self.key = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 32))

    def forward(self, b):
        public, ids, flat, actions = b
        parts = [flat] if self.flat else []
        if self.graph:
            nodes = self.graph.observe(public.graph).nodes
            local = nodes[public.ids]
            parts.extend([local[:, 0], local[:, 1], local[:, 2:].mean(1), nodes[ids].flatten(1)])
        latent = self.state(torch.cat(parts, -1))
        combined = torch.cat((latent[:, None].expand(-1, actions.size(1), -1), actions), -1)
        return self.transition(combined), latent

    def inverse(self, latent, actions, goals):
        x = torch.cat((latent[:, None].expand(-1, goals.size(1), -1), goals), -1)
        return self.query(x) @ self.key(actions).transpose(1, 2)


def fit(path):
    rows = [r for seed in TRAIN for r in read(path, seed)]
    reg = Registry.fit(r["view"] for r in rows)
    gen = torch.Generator().manual_seed(73)
    rows = [rows[i] for i in torch.randperm(len(rows), generator=gen).tolist()]
    chunks = [batch(rows[i : i + 8], reg) for i in range(0, len(rows), 8)]
    width = chunks[0][0][2].size(1)
    order = [i for _ in range(20) for i in torch.randperm(len(chunks), generator=gen).tolist()]
    states = {}
    for arm in ARMS:
        torch.manual_seed(73)
        model = Dynamics(arm, reg, width)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for i in order:
            b, y, _ = chunks[i]
            opt.zero_grad(set_to_none=True)
            pred, z = model(b)
            err = pred - y
            # For each observed transition, retrieve its own action among
            # siblings. The forward head never sees realized goals.
            logits = model.inverse(z, b[3], y)
            labels = torch.arange(KNOWN).repeat(len(y))
            loss = err.square().mean() + (err - err.mean(1, keepdim=True)).square().mean()
            loss += 0.1 * F.cross_entropy(logits.flatten(0, 1), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        print("fitted", arm, flush=True)
        states[arm] = model.state_dict()
    with (path / "civic.pt").open("xb") as f:
        torch.save(dict(states=states, width=width, names=reg.names), f)


# Per-feature tolerances for indistinguishable achieved results. Population
# counts and food per resident are in their physical units throughout scoring.
TOL = (0.01, 0.005, 0.05, 2.0, 1.0, 0.0005)
GOALS = [(change, service) for change in (-0.10, 0.0, 0.10) for service in (0.0, 0.60)]


CROSS_GOALS = [
    (change, coverage, True)
    for change in (-0.15, -0.075, 0.0, 0.075, 0.15)
    for coverage in (0.0, 0.35, 0.9)
]


def trial_cost(states, goal):
    # Only rank feasibility violations for goal queries, never for fitting.
    change, service = goal[:2]
    lean = (states[..., 0] - change).abs().sub(0.045).relu() / 0.045
    gap = (service - states[..., 2]).relu() / 0.60
    if len(goal) == 3:
        lean = (states[..., 0] - change).abs().sub(0.02).relu() / 0.02
        gap = (states[..., 2] - service).abs().sub(0.15).relu() / 0.15
    short = (35 - states[..., 4]).relu() / 35
    return lean + gap + short


def trials(pred, goal, observe, actions):
    # Reserve the second trial until the simulator returns the first. The
    # cultural residual transfers across policies. Food and coverage errors
    # transfer only to actions with the same workforce.
    cost = trial_cost(pred, goal)
    first = cost.argmin().item()
    error = observe(first) - pred[first]
    adjusted = pred.clone()
    adjusted[:, 0] += error[0]
    same = (actions[:, -3:] == actions[first, -3:]).all(-1)
    adjusted[same, 2] += error[2]
    adjusted[same, 4] += error[4]
    second_cost = trial_cost(adjusted, goal)
    second_cost[first] = torch.inf
    second = second_cost.argmin().item()
    return [first, second]


def linear_fit(chunks):
    # Additive ridge baseline. Public flat state plus factorized action.
    xs, ys = [], []
    for b, y, _ in chunks:
        xs.append(design(b).flatten(0, 1))
        ys.append(y.flatten(0, 1).double())
    x = torch.cat(xs)
    return torch.linalg.solve(x.T @ x + 0.01 * torch.eye(x.shape[1]), x.T @ torch.cat(ys))


def design(b):
    flat, a = b[2:]
    x = torch.cat((flat[:, None].expand(-1, a.shape[1], -1), a, torch.ones_like(a[:, :, :1])), -1)
    return x.double()


def avg(x):
    return round(float(x.double().mean()), 6)


def summarize(records):
    y = torch.tensor([r["delta"] for r in records])
    goals = CROSS_GOALS if y.size(1) == 43 else GOALS
    valid = torch.stack([trial_cost(y, goal) <= 1e-6 for goal in goals], 1)
    feasible = valid.any(2)
    n = y.shape[1]
    misses = (~valid).sum(2).double()
    uniform = 1 - misses * (misses - 1) / (n * (n - 1))
    required = feasible & ~valid[:, :, :KNOWN].any(2)
    distances = (y[:, KNOWN:, None] - y[:, None, :KNOWN]).abs()
    stats = dict(
        novel_required=int(required.sum()),
        familiar_match=avg((distances <= 1e-6).all(-1).any(-1)),
        roots=len(y),
        queries=feasible.numel(),
        feasible=int(feasible.sum()),
        random_one=avg(valid.double().mean(2)[feasible]),
        random_two=avg(uniform[feasible]),
    )
    for arm in records[0]["models"]:
        group = [r["models"][arm] for r in records]
        pred = torch.tensor([r["delta"] for r in group])
        inverse = torch.tensor([r["inverse"] for r in group])
        actions = torch.tensor([r["trials"] for r in group])
        result = {}
        for name, sl in [("familiar", slice(None, KNOWN)), ("unseen", slice(KNOWN, None))]:
            err = pred[:, sl] - y[:, sl]
            ids = inverse[:, sl]
            achieved = y[torch.arange(len(y))[:, None], ids]
            exact = ids == torch.arange(n)[sl]
            close = ((achieved - y[:, sl]).abs() <= torch.tensor(TOL)).all(-1)
            # Error in the predicted effect relative to the same workforce
            # under neutral policy. This removes the starting-state offset.
            index = torch.arange(n)[sl]
            neutral = index % 3
            if n == 43 and name == "unseen":
                neutral = (index - KNOWN) % 4
            # Fourth workforce has no matched neutral continuation.
            neutral = neutral[neutral < 3]
            effects = err[:, (index - KNOWN) % 4 < 3] if n == 43 and name == "unseen" else err
            effects = effects - (pred[:, neutral] - y[:, neutral])
            result[name] = dict(
                mae={k: avg(v.abs()) for k, v in zip(FIELDS, err.unbind(-1), strict=True)},
                policy_effect_mae=avg(effects[:, :, 0].abs()),
                exact=avg(exact),
                equivalent=avg(close),
            )
        success = valid.gather(2, actions)
        costs = torch.stack([trial_cost(pred, g) for g in goals], 1)
        upfront = costs.argsort(stable=True)[:, :, :2]
        result["explore"] = dict(
            fixed_two_hits=int(valid.gather(2, upfront).any(2).sum()),
            novel_hits=int((success.any(2) & required).sum()),
            one=avg(success[:, :, 0][feasible]),
            two=avg(success.any(2)[feasible]),
            first_hits=int(success[:, :, 0].sum()),
            two_hits=int(success.any(2).sum()),
            unseen_trials=int((actions >= KNOWN).sum()),
        )
        stats[arm] = result
    return stats


@torch.no_grad()
def evaluate(path, out, cross=False):
    ckpt = torch.load(path / "civic.pt", weights_only=True)
    reg = Registry(ckpt["names"])
    chunks = [batch(read(path, s), reg) for s in TRAIN]
    coef = linear_fit(chunks)
    b, y, origin = batch(read(path, "cross" if cross else TEST), reg)
    scale = torch.tensor(SCALE)
    actual = y * scale
    records = [
        dict(initial=s.tolist(), actions=a.tolist(), delta=t.tolist(), models={})
        for s, a, t in zip(origin, b[3], actual, strict=True)
    ]
    for arm in ("ridge", *ARMS):
        if arm == "ridge":
            predicted = (design(b) @ coef).float()
            ids = torch.cdist(y, predicted).argmin(-1)
        else:
            m = Dynamics(arm, reg, ckpt["width"])
            m.load_state_dict(ckpt["states"][arm])
            m.eval()
            predicted, z = m(b)
            ids = m.inverse(z, b[3], y).argmax(-1)
        for record, p, truth, idx in zip(records, predicted * scale, actual, ids, strict=True):
            candidates = torch.tensor(record["actions"])
            probes = [
                trials(p, goal, truth.__getitem__, candidates)
                for goal in (CROSS_GOALS if cross else GOALS)
            ]
            record["models"][arm] = dict(delta=p.tolist(), inverse=idx.tolist(), trials=probes)
    report = summarize(records)
    out.mkdir(exist_ok=True, parents=True)
    name = "civic-cross" if cross else "civic"
    with (out / f"{name}.jsonl").open("x") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
    with (out / f"{name}.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate", "cross"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=Path("evidence/three-graph-elder"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.stage == "fit":
        fit(args.path)
    else:
        evaluate(args.path, args.out, args.stage == "cross")
