"""Paired local pretraining, aggregate supervision and a non-selecting replay check."""

from __future__ import annotations

import argparse
import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import dagger_data as d

f, m, c = d.f, d.m, d.c
UPDATES = 192
RATE = 0.0005
TEMP = 0.25
ACTION_WEIGHT = 0.05
FIT_VERSION = "aggregate-v1"


@dataclass(frozen=True)
class Run:
    kind: str
    seed: int
    arm: str
    wave: int

    def __post_init__(self):
        if (
            self.kind not in d.KINDS
            or self.seed not in f.SEEDS
            or self.wave not in (0, *d.WAVES)
            or self.arm not in d.all_arms(self.wave)
        ):
            raise ValueError("unregistered fit")

    @property
    def name(self):
        return f"{self.arm}-{self.kind}-{self.seed}-{self.wave}"

    @property
    def parent(self):
        if self.wave == 0:
            return None
        prev = {d.RETAIN: "dagger", d.OWN_RETAIN: "own"}.get(self.arm, self.arm)
        if self.wave == 2:
            prev = {"own": "visited", "relabel": "dagger"}.get(prev, prev)
        return Run(self.kind, self.seed, prev if self.wave > 1 else "varied", self.wave - 1)

    @property
    def source(self):
        if self.arm in (*d.OTHER_SOURCE, d.OWN_RETAIN):
            return f"{d.MIRROR}{self.kind}-{self.seed}"
        if self.arm in ("visited", "dagger", d.RETAIN, *d.SHADOW):
            return f"{self.kind}-{self.seed}"
        if self.arm in ("expert", "scripts"):
            return "rotation"
        return None


def runs(wave, retain=False):
    arms = d.arms(wave, retain)
    # Keep architectures together between shards.
    return [Run(kind, seed, arm, wave) for arm in arms for seed in f.SEEDS for kind in d.KINDS]


def locations(path, run):
    file = path / "weights" / (run.name + ".pt")
    meta = file.with_suffix(".json.gz")
    return file, meta


def restore(path, run):
    file, meta = locations(path, run)
    info = c.read(meta)
    if (
        info["sha256"] != f.data.digest(file)
        or info["run"] != run.name
        or info["version"] != FIT_VERSION
    ):
        raise ValueError("stale checkpoint")
    data = torch.load(file, map_location="cpu", weights_only=True)
    model = m.Network(run.kind, len(d.H))
    model.load_state_dict(data["weights"])
    return model.eval(), data["scale"].numpy(), info


def imitation(z, valid, winner, complete, horizon=0, feature=0):
    if not torch.equal(winner.any(1), complete) or (winner & ~valid).any():
        raise ValueError("inconsistent expert set")
    # Drop incomplete rows *before* logsumexp. All ties then subtract identical terms.
    scores = z[complete, :, horizon, feature] / TEMP

    def total(mask):
        return torch.logsumexp(scores.masked_fill(~mask[complete], -torch.inf), 1)

    return (total(valid) - total(winner)).sum() / complete.sum().clamp_min(1)


def questions(arm):
    if arm == "mechanisms":
        return len(d.TASKS)
    return int(arm in ("dagger", "expert", "relabel", "dose", d.RETAIN))


def objective(model, pool, rows, n):
    x = pool.x[rows]
    links = m.batch_edges([pool.edges[i] for i in rows], x.shape[1]) if model.graph else None
    pred = model(x, links)
    loss = m.loss(pred, pool.y[rows])
    aux = torch.zeros(())
    for j, (h, k, _) in enumerate(d.TASKS[:n]):
        aux = aux + imitation(
            pred, pool.valid[rows], pool.winner[rows, j], pool.complete[rows, j], h, d.t.INDEX[k]
        )
    return loss, aux


def generator(source, wave):
    if source == "rotation":
        return None
    if source.startswith(d.MIRROR):
        if wave not in (2, 3):
            raise ValueError("the first learner collection is shared")
        kind, seed = source.removeprefix(d.MIRROR).split("-")
        return Run(kind, int(seed), "visited" if wave == 2 else "own", wave - 1)
    kind, seed = source.split("-")
    return Run(kind, int(seed), "varied" if wave == 1 else "dagger", wave - 1)


def incoming(source, wave):
    return (source, "rotation", d.MIRROR + source) if wave >= 2 else (source, "rotation")


def aggregate(path, out, source, wave):
    model = generator(source, wave)
    weight = restore(path, model)[2]["sha256"] if model else None
    return d.visits(out, source, wave, weights=weight)


def inputs(path, out, run, source, rms):
    base = d.old("fit", run.arm if not run.wave else "varied", source)
    old = d.Library([base], rms)
    if not run.wave:
        return old, None
    panels = (
        [aggregate(path, out, d.shared_origin(run.source, k), k) for k in range(1, run.wave + 1)]
        if run.source
        else [d.old("fit", "all", source)]
    )
    return old, d.Library(panels, rms)


def fit(path, out, run, source, rms):
    start = time.monotonic()
    old, new = inputs(path, out, run, source, rms)
    steps, rate = (UPDATES, RATE) if run.wave else (f.STEPS, f.LR)
    rng = np.random.default_rng(run.seed)
    parent = None
    torch.manual_seed(run.seed)
    if new is None:
        model = m.Network(run.kind, len(d.H))
        maps, towns = old.ranges[0]
        pairs = np.hstack((rng.choice(maps, (steps, 12)), rng.choice(towns, (steps, 4))))
        added = None
    else:
        model, previous, info = restore(path, run.parent)
        np.testing.assert_equal(previous, rms)
        parent = info["sha256"]
        # Distinct random draws per wave, with unchanged seed identities.
        for _ in range(run.wave - 1):
            old.draw(rng, steps, 8)
            new.draw(rng, steps, 8)
        pairs = old.draw(rng, steps, 8)
        added = new.draw(rng, steps, 8)
    n = questions(run.arm)
    weight = ACTION_WEIGHT / (len(d.TASKS) if run.arm in d.SHADOW else 1)
    share = 0 if not run.wave else 0.25 if run.arm in (d.RETAIN, d.OWN_RETAIN) else 0.5
    setup = dict(
        version=FIT_VERSION,
        run=run.name,
        parent=parent,
        old=old.provenance,
        new=new.provenance if new else [],
        draw=d.SIGN([pairs.tolist(), added.tolist() if added is not None else []]),
        steps=steps,
        lr=rate,
        share=share,
        teacher=weight if n else 0.0,
        temp=TEMP,
    )
    file, meta = locations(path, run)
    if meta.exists():
        info = restore(path, run)[2]
        if any(info[k] != v for k, v in setup.items()):
            raise ValueError("changed sampling protocol")
        return
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    trace = []
    print("start", run.name, flush=True)
    for j, index in enumerate(pairs):
        opt.zero_grad(set_to_none=True)
        prior, _ = objective(model, old, index, 0)
        extra = aux = torch.zeros(())
        if new is not None:
            extra, aux = objective(model, new, added[j], n)
        loss = (1 - share) * prior + share * extra + (2 * share * weight) * aux
        if not torch.isfinite(loss):
            raise FloatingPointError(run.name)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        trace.append([q.item() for q in (prior, extra, aux, loss, norm)])
        if (j + 1) % 192 == 0:
            print(run.name, j + 1, round(time.monotonic() - start, 1), flush=True)
    stream = io.BytesIO()
    torch.save(dict(weights=model.state_dict(), scale=torch.from_numpy(rms)), stream)
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".partial")
    tmp.write_bytes(stream.getvalue())
    tmp.replace(file)
    c.dump(meta, dict(**setup, trace=trace, sha256=f.data.digest(file)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("wave", type=int, choices=(0, *d.WAVES))
    parser.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--retain", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.part < args.parts or (args.retain and not args.wave):
        parser.error("invalid shard")
    f.setup()
    panel = f.Panel(f.DEFAULT_OUT, False, False)
    scales = d.scale(d.old("fit", source=panel))
    for job in runs(args.wave, args.retain)[args.part :: args.parts]:
        fit(args.path, args.out, job, panel, scales)


if __name__ == "__main__":
    main()
