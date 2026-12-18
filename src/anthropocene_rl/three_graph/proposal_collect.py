"""Produce fresh conditional requests without running a settlement during proposal."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import Observation

from . import landscape_collect as lc
from . import landscape_data as data
from . import opportunity_data as d
from . import proposal_probe as a
from .landscape_controls import QUANTITIES, choose
from .landscape_report import matches
from .opportunity_report import write

SIMPLE = ("mean", "nearest", "ridge", "interaction", "trees")
METHODS = (*SIMPLE, "prior", *(f"{arm}_{variant}" for arm in a.base.ARMS for variant in a.VARIANTS))


def ridge(x, y):
    z = x.double()
    return torch.linalg.solve(z.T @ z + torch.eye(z.size(1), dtype=z.dtype), z.T @ y.double())


def expanded(x, columns):
    z = choose(x, columns, QUANTITIES)
    i, j = torch.triu_indices(z.size(1), z.size(1))
    return torch.cat([x, z[:, i] * z[:, j]], 1)


class ProposalControls:
    """Fit once on the training maps. No updates while observing a new economy."""

    def __init__(self, training, spec):
        from sklearn.ensemble import ExtraTreesClassifier

        x = torch.cat([torch.cat([b.state, b.common], 1) for b, _, _, _ in training])
        y = torch.tensor([label.profile for _, _, _, labels in training for label in labels])
        self.columns = spec["columns"]
        self.target = torch.nn.functional.one_hot(y, len(lc.PROFILES)).float()
        self.mu = x.mean(0)
        self.sd = x.std(0).clamp_min(0.1)
        self.x = self.transform(x)
        self.trees = ExtraTreesClassifier(
            n_estimators=48, min_samples_leaf=8, max_features=0.35, n_jobs=1, random_state=73
        ).fit(self.x.numpy(), y.numpy())
        self.linear = ridge(self.x, self.target)
        self.cross = ridge(expanded(self.x, self.columns), self.target)

    def transform(self, x):
        return ((x - self.mu) / self.sd).clamp(-8, 8)

    def predict(self, q):
        q = self.transform(q)
        ix = torch.cdist(q, self.x).topk(8, largest=False).indices
        return dict(
            mean=self.target.sum(0).argmax().expand(len(q)),
            nearest=self.target[ix].sum(1).argmax(1),
            ridge=(q.double() @ self.linear).argmax(1),
            interaction=(expanded(q, self.columns).double() @ self.cross).argmax(1),
            trees=torch.tensor(self.trees.predict(q.numpy())),
        )


def controls(training, spec, q):
    return ProposalControls(training, spec).predict(q)


def observation(raw):
    v = Observation.decode(raw)
    public, common, groups, c = data.public_view(v)
    # Scoring a policy does not require access to any original proposal.
    return d.Example(v, public, common, groups, [], [], None, None, None, c)


def signature(x):
    return hashlib.sha256(a.canonical(x).encode()).hexdigest()


def read_public(path, shape):
    return [dict(t=r["t"], owner=r["owner"], view=r["view"]) for r in data.read(path, 83, shape)]


@torch.no_grad()
def emit(path):
    train, spec, _ = a.setup(path)
    models = {}
    training = {}
    for arm in a.base.ARMS:
        for variant in a.VARIANTS:
            for seed in d.TRAINING:
                model, raw = a.restore(path, arm, variant, seed)
                name = f"{arm}_{variant}_{seed}"
                if not matches(spec, raw["spec"]):
                    raise ValueError("different training normalization")
                models[name] = model
                training[name] = dict(
                    history=raw["history"], parameters=sum(v.numel() for v in model.parameters())
                )
    reg = d.Registry(spec["names"])
    for _, shape in data.HELD:
        inputs = read_public(path, shape)
        batches = []
        for i in range(0, len(inputs), 8):
            rows = [observation(q["view"]) for q in inputs[i : i + 8]]
            batches.append(d.compile_batch(rows, reg, spec["columns"]))
        x = torch.cat([torch.cat([b.state, b.common], 1) for b in batches])
        simple = controls(train, spec, x)
        dest = path / f"drafts-{shape}.gz"
        with gzip.open(dest, "xt", compresslevel=2) as f:
            offset = 0
            for b in batches:
                start = torch.cat([a.prior(v) for v in b.graph.views])
                scores = {name: m.logits(b, m.observe(b), start) for name, m in models.items()}
                for i, v in enumerate(b.graph.views):
                    row = inputs[offset]
                    requests = []
                    locations = {}
                    traces = {}
                    sg = lc.pack([v], reg)
                    for method in METHODS:
                        for s in d.TRAINING:
                            k = a.key(shape, row["t"], row["owner"], s)
                            name = f"{method}_{s}"
                            if method in simple:
                                j = int(simple[method][offset])
                                score = lc.profile_logits(v, v.candidates, j)
                                # Use the whole template including its forage instruction.
                                req = lc.decode(v, sg, 0, score, k)
                                body = lc.body(v, req, j)
                                logp, n = req.log_prob, len(req.draws)
                            else:
                                logits = start if method == "prior" else scores[name]
                                body, logp, n = a.sample(v, b.graph, i, logits, k)
                            if not torch.isfinite(logp):
                                raise ValueError("nonfinite action probability")
                            sig = signature(body)
                            if sig not in locations:
                                locations[sig] = len(requests)
                                requests.append(body)
                            traces[name] = [locations[sig], float(logp), n]
                    catalog = data.Catalog(v)
                    for request in requests:
                        catalog.program(request, Counter())
                    record = dict(
                        t=row["t"],
                        owner=row["owner"],
                        view_hash=signature(row["view"]),
                        traces=traces,
                        requests=requests,
                    )
                    f.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                    offset += 1
        print(shape, offset, flush=True)
    write(path / "actor-training.json", training)


def evaluate(path, probe, shape, *, work=None):
    """Enforce identical worlds, owners, public inputs and native references."""
    original = data.read(path, 83, shape)
    work = path if work is None else work
    dest = work / f"direct-{shape}.gz"
    args = [
        "dotnet",
        str(probe),
        "--landscape-audit",
        "83",
        shape,
        ",".join(map(str, lc.AGES)),
        "10",
    ]
    start = time.time()
    with (
        gzip.open(work / f"drafts-{shape}.gz", "rt") as menus,
        gzip.open(dest, "xt", compresslevel=2) as f,
        subprocess.Popen(args, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc,
    ):
        try:
            for ref, text in zip(original, menus, strict=True):
                menu = json.loads(text)
                q = json.loads(proc.stdout.readline())
                if (
                    q["view"] != ref["view"]
                    or signature(q["view"]) != menu["view_hash"]
                    or (q["t"], q["owner"]) != (ref["t"], ref["owner"])
                    or (q["t"], q["owner"]) != (menu["t"], menu["owner"])
                ):
                    raise ValueError("world mismatch")
                saved = {
                    signature(x): y for x, y in zip(ref["requests"], ref["labels"], strict=True)
                }
                fresh = [x for x in menu["requests"] if signature(x) not in saved]
                print(json.dumps(menu["requests"], allow_nan=False), file=proc.stdin, flush=True)
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"missing direct response at {q['t']} {q['owner']}")
                outcome = json.loads(line)
                if outcome["native"] != ref["native"]:
                    raise ValueError("changed native reference")
                for x, y in zip(menu["requests"], outcome["labels"], strict=True):
                    sig = signature(x)
                    if sig in saved and saved[sig] != y:
                        raise ValueError("changed original request outcome")
                if len(menu["requests"]) != len(outcome["execution"]):
                    raise ValueError("missing execution audit")
                menu["labels"] = outcome["labels"]
                menu["execution"] = outcome["execution"]
                menu["novel"] = len(fresh)
                f.write(json.dumps(menu, allow_nan=False, separators=(",", ":")) + "\n")
                print(q["t"], q["owner"], len(fresh), round(time.time() - start, 1), flush=True)
            if proc.stdout.readline() or proc.wait() != 0:
                raise RuntimeError("incomplete conditional panel")
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--shape", choices=data.SHAPES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.probe and args.shape:
        evaluate(args.path, args.probe, args.shape)
    else:
        emit(args.path)
