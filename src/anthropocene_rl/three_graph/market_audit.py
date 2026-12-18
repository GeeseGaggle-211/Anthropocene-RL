"""Replay the trajectory, then audit every program and publication off the live path."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import market_weighting as weights
from . import opportunity_report as r
from . import rolling_market as live

EXTRA = tuple("weighted_" + k for k in weights.METHODS)
METHODS = (*live.METHODS, *EXTRA)
FIELDS = (
    "local",
    "value",
    "harvest",
    "receipts",
    "consumed",
    "missing",
    "slaughter",
    "animals",
    "people",
    "received",
    "paid",
)
SLOTS = 24
AUTO = SLOTS


def validate(branches, history):
    n = history.shape[1]
    if (
        history.shape != (live.PERIODS, n, 2, len(live.KEYS))
        or branches.shape != (live.PERIODS, n, 2, 25, len(FIELDS))
        or not np.isfinite(branches).all()
    ):
        raise ValueError("incomplete price audit")
    ids = history[..., live.KEYS.index("choice")]
    if (ids != ids.astype(int)).any() or (ids < -1).any() or (ids >= SLOTS).any():
        raise ValueError("invalid published action")
    np.testing.assert_array_equal(ids[:3, :, 0], ids[:3, :, 1])
    np.testing.assert_array_equal(branches[:2, :, 0], branches[:2, :, 1])
    chosen = np.take_along_axis(
        branches, np.where(ids < 0, AUTO, ids).astype(int)[..., None, None], 3
    ).squeeze(3)
    for key in set(FIELDS) & set(live.KEYS):
        np.testing.assert_array_equal(
            chosen[..., FIELDS.index(key)], history[..., live.KEYS.index(key)]
        )
    if not (ids >= 0).any():
        return
    if (ids < 0).any():
        raise ValueError("mixed authority")
    grid = branches[..., :24, :].reshape(*ids.shape, 8, 3, -1)
    jobs = np.take_along_axis(grid, ids.astype(int)[..., None, None, None] % 3, 4).squeeze(4)
    bids = np.take_along_axis(grid, ids.astype(int)[..., None, None, None] // 3, 3).squeeze(3)
    for key, options, loss in (("local", jobs, "labor_loss"), ("value", bids, "gain_loss")):
        col = FIELDS.index(key)
        regret = options[..., col].max(-1) - chosen[..., col]
        actual = history[..., live.KEYS.index(loss)]
        if loss == "labor_loss":
            mask = np.arange(n) % 8 == 0
            if not np.isnan(actual[:, ~mask]).all():
                raise ValueError("changed labor subset")
            actual, regret = actual[:, mask], regret[:, mask]
        np.testing.assert_allclose(regret, actual, rtol=0, atol=1e-10)


def episode(proc, n, decide):
    history, outputs = [], []
    original = hashlib.sha256()
    extra = hashlib.sha256()
    for step in range(live.PERIODS):
        states, book = [], []
        for start in range(0, 2 * n, 16):
            line = proc.stdout.readline()
            original.update(line.encode())
            views = json.loads(line)
            if len(views) != min(16, 2 * n - start):
                raise ValueError("incomplete publications")
            choices = decide(views, step, start)
            if step <= 2 and (views[::2] != views[1::2] or choices[::2] != choices[1::2]):
                raise ValueError("premature information")
            print(json.dumps(choices, separators=(",", ":")), file=proc.stdin, flush=True)
            line = proc.stdout.readline()
            original.update(line.encode())
            records = json.loads(line)
            states.extend(live.result(j, x) for j, x in zip(choices, records, strict=True))
            line = proc.stdout.readline()
            extra.update(line.encode())
            book.extend(json.loads(line))
        history.append(states)
        outputs.append(book)
    history = np.array(history).reshape(live.PERIODS, n, 2, len(live.KEYS))
    branches = np.array(outputs).reshape(live.PERIODS, n, 2, 25, len(FIELDS))
    validate(branches, history)
    return dict(
        history=history, branches=branches, sha256=original.hexdigest(), audit=extra.hexdigest()
    )


def replay(previous, name):
    if list(previous["policies"]) != list(live.METHODS) or tuple(previous["keys"]) != live.KEYS:
        raise ValueError("different policy list")
    actions = previous["history"][live.METHODS.index(name), :, :, :, live.KEYS.index("choice")]

    def pick(views, step, start):
        return actions[step].ravel()[start : start + len(views)].astype(int).tolist()

    return pick


def compare(previous, name, run):
    index = live.METHODS.index(name)
    if previous["sha256"][index] != run["sha256"]:
        raise ValueError(f"{name} public history or receipt changed")
    np.testing.assert_array_equal(previous["history"][index], run["history"])


@torch.inference_mode()
def play(path, probe, reference, methods):
    if not methods:
        return
    folder = path / "prices"
    folder.mkdir(exist_ok=True)
    prior = r.arrays(reference / "rolling.npz")
    todo = [k for k in methods if not (folder / (k + ".npz")).exists()]
    if not todo:
        return
    if set(todo) & set(EXTRA):
        spec, balanced = weights.controls(path)
    cmd = ["dotnet", str(probe), "--rolling-audit", str(live.OPENINGS), str(len(todo))]
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for name in todo:
                start = time.monotonic()
                if name in EXTRA:

                    def decide(views, step, i, name=name):
                        return live.choose(
                            name.removeprefix("weighted_"), spec, balanced, None, views, step, i
                        )
                else:
                    decide = replay(prior, name)
                run = episode(proc, live.OPENINGS, decide)
                if name not in EXTRA:
                    compare(prior, name, run)
                with (folder / (name + ".npz")).open("xb") as f:
                    np.savez_compressed(f, name=name, fields=FIELDS, keys=live.KEYS, **run)
                print(name, round(time.monotonic() - start, 2), flush=True)
            if proc.wait() != 0:
                raise RuntimeError("market replay failed")
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--reference", type=Path, default=r.OUTPUT)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    play(args.path, args.probe, args.reference, args.methods)
