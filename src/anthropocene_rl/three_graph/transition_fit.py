"""Fixed local fitting schedule. No inspection data, architecture selection or rollout policy."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import transition_data as data
from . import transition_model as m

t = m.t
r = m.r
p = data.p
SEEDS = data.c.visits.FIT
BATCH = 16
STEPS = 768
LR = 0.002
VARIANTS = ("state", "next", "no-preview")
DEFAULT_OUT = data.c.f.r.r.OUTPUT / "transitions"


def study(physical):
    return "calendar" if physical else "decision"


class Panel:
    def __init__(self, folder, physical, inspection):
        self.physical = physical
        self.inspection = inspection
        prefix = study(physical) + ("-inspection" if inspection else "-fit")
        file = folder / (prefix + ".npz")
        self.sha = data.digest(file)
        if self.sha != data.c.read(folder / (prefix + ".json.gz"))["sha256"]:
            raise ValueError("changed records")
        with np.load(file, allow_pickle=False) as bundle:
            self.data = {k: bundle[k] for k in bundle}
        b = self.data
        self.names = tuple(b["names"].tolist())
        self.horizons = tuple(b["horizons"].tolist())
        self.n = len(b["key"])
        self.town = np.char.find(b["key"], "-Towns-") >= 0
        expected = data.calendar.YEARS if physical else data.c.HORIZONS
        if (
            bool(b["physical"]) != physical
            or bool(b["inspection"]) != inspection
            or tuple(b["targets"]) != t.TARGETS
            or tuple(b["nodes"]) != r.NODES
            or self.horizons != expected
            or self.names != (p.HELD if inspection else p.FIT)
            or not all(
                int(k.split("-")[0]) in ((data.c.visits.HELD,) if inspection else SEEDS)
                for k in b["key"]
            )
            or (physical and self.town.any())
            or (not inspection and b["switched"].any())
        ):
            raise ValueError("incorrect split or schema")
        self.units = t.units(b["opening"], b["scheduled"], self.horizons, physical)
        self.edges = [
            m.local_edges(b["edges"][i:j])
            for i, j in zip(b["offset"][:-1], b["offset"][1:], strict=True)
        ]
        if (
            len(self.edges) != self.n
            or not np.isfinite(b["state"]).all()
            or not np.isfinite(b["request"]).all()
        ):
            raise ValueError("bad input")

    def slots(self, curriculum):
        names = self.names if self.inspection else data.TREATMENTS[curriculum]
        return [self.names.index(k) for k in names]

    def materialize(self, curriculum, *, outlook=True, blind=False):
        return m.assemble(
            self.data["state"],
            self.data["request"][:, self.slots(curriculum)],
            outlook=outlook,
            blind=blind,
        )

    def deltas(self):
        return t.changes(self.data["y"], self.data["opening"], self.units)

    def supervision(self, curriculum):
        if self.inspection:
            raise ValueError("inspection cannot be fitted")
        raw = self.deltas()
        if min(np.isfinite(raw[:, 0]).sum(0).flat) < 1:
            raise ValueError("a forecast target has no observed continuity baseline")
        rms = t.standardizer(raw)
        return (raw[:, self.slots(curriculum)] / rms).astype(np.float32), rms

    def samples(self, seed):
        if self.inspection or seed not in SEEDS:
            raise ValueError("outside diagnostic")
        rng = np.random.default_rng(seed)
        maps = np.flatnonzero(~self.town)
        towns = np.flatnonzero(self.town)
        n_town = 0 if self.physical else 4
        ix = rng.choice(maps, (STEPS, BATCH - n_town))
        if n_town:
            ix = np.hstack((ix, rng.choice(towns, (STEPS, n_town))))
        return ix


@dataclass(frozen=True)
class Run:
    kind: str
    curriculum: str
    seed: int
    variant: str = "full"

    @property
    def name(self):
        return f"{self.curriculum}-{self.kind}-{self.variant}-{self.seed}"


def neural(physical):
    for seed in SEEDS:
        for kind in m.ARCHES:
            for condition in data.TREATMENTS:
                yield Run(kind, condition, seed)
        if not physical:
            for kind in ("graph", "transformer"):
                for alt in VARIANTS:
                    yield Run(kind, "varied", seed, alt)


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def training_code():
    h = hashlib.sha256()
    for module in (
        "transition_fit",
        "transition_controls",
        "transition_model",
        "transition_targets",
        "transition_records",
        "transition_data",
        "model",
    ):
        h.update(Path(__file__).with_name(module + ".py").read_bytes().replace(b"\r\n", b"\n"))
    h.update(str((STEPS, BATCH, LR, torch.__version__, np.__version__)).encode())
    return h.hexdigest()


def complete(directory, run, sha):
    meta = directory / (run.name + ".json")
    if not meta.exists():
        return False
    info = json.loads(meta.read_text())
    if (
        info["data"] != sha
        or info.get("code") != training_code()
        or info["run"] != run.__dict__
        or data.digest(directory / info["file"]) != info["sha256"]
    ):
        raise ValueError("stale fit")
    return True


def finish(directory, run, panel, weight_file, history):
    labels = panel.data["y"][:, panel.slots(run.curriculum)]
    row = dict(
        run=run.__dict__,
        code=training_code(),
        valid=np.isfinite(labels).sum((0, 1)).tolist(),
        holdValid=np.isfinite(labels[:, 0]).sum(0).tolist(),
        data=panel.sha,
        sha256=data.digest(weight_file),
        file=weight_file.name,
        physical=panel.physical,
        **history,
    )
    (directory / (run.name + ".json")).write_text(
        json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
    )


def fit(panel, directory, run):
    if run not in neural(panel.physical) or panel.inspection:
        raise ValueError("unscheduled model")
    directory.mkdir(parents=True, exist_ok=True)
    if complete(directory, run, panel.sha):
        return
    start = time.monotonic()
    samples = panel.samples(run.seed)
    features = torch.from_numpy(
        panel.materialize(run.curriculum, outlook=run.variant != "no-preview")
    )
    target, rms = panel.supervision(run.curriculum)
    goals = torch.from_numpy(target)
    torch.manual_seed(run.seed)
    net = m.Network(run.kind, len(panel.horizons))
    params = sum(v.numel() for v in net.parameters())
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    history = []
    print(run.name, params, "parameters", flush=True)
    for j, idx in enumerate(samples, 1):
        x = features[idx]
        edges = m.batch_edges([panel.edges[i] for i in idx], x.shape[1]) if net.graph else None
        optimizer.zero_grad(set_to_none=True)
        prediction = net(x, edges)
        value = m.loss(prediction, goals[idx], run.variant)
        if not torch.isfinite(value):
            raise FloatingPointError(run.name)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append((value.item(), norm.item()))
        if j % 192 == 0:
            print(run.name, j, round(time.monotonic() - start, 1), flush=True)
    stream = io.BytesIO()
    torch.save(dict(weights=net.state_dict(), scale=torch.from_numpy(rms)), stream)
    path = directory / (run.name + ".pt")
    path.write_bytes(stream.getvalue())
    finish(
        directory,
        run,
        panel,
        path,
        dict(params=params, steps=STEPS, batch=BATCH, lr=LR, trace=history),
    )


def training_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--calendar", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    return args


if __name__ == "__main__":
    args = training_args()
    setup()
    train = Panel(args.out, args.calendar, False)
    for job in list(neural(args.calendar))[args.part :: args.parts]:
        fit(train, args.path / "fits" / study(args.calendar), job)
