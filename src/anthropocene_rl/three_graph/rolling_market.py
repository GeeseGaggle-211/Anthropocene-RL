"""Closed-loop bids and work over changing supply. No policy updates during play."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import opportunity_data as d
from . import opportunity_probe as p
from . import opportunity_report as r

PERIODS = 5
OPENINGS = 48
SIMPLE = ("mean", "nearest", "ridge", "interaction", "trees")
SCRIPTS = ("native", "uniform", "closed", "farm_high", "herd_high", "fish_high", "gather_high")
METHODS = (
    *SCRIPTS,
    *SIMPLE,
    *(f"{a}_{mode}_{s}" for mode in ("shared", "joint", "omit") for a in p.ARMS for s in p.SEEDS),
)
KEYS = (
    "choice",
    "bid",
    "local",
    "value",
    "received",
    "paid",
    "food",
    "people",
    "slaughter",
    "animals",
    "gain_loss",
    "labor_loss",
    "knowledge",
    "fish",
    "trade",
    "local_ability",
)


def select(z):
    if z.size(1) != len(p.MEASURES) or len(z) % 24 or not z.isfinite().all():
        raise ValueError("invalid multivariate score")
    menu = z.reshape(-1, 8, 3, len(p.MEASURES))
    jobs = menu[..., 0].mean(-1).argmax(-1)
    bids = menu[torch.arange(len(menu)), jobs]
    benefit = (
        bids[..., r.M["received"]] - 0.75 * bids[..., r.M["paid"]] + 0.25 * bids[..., r.M["tools"]]
    )
    return (jobs * 3 + benefit.argmax(1)).tolist()


@torch.inference_mode()
def choose(name, spec, ctrl, models, views, step, start):
    if name in SCRIPTS:
        if name == "uniform":
            return [
                int.from_bytes(
                    hashlib.sha256(f"rolling/{(start + i) // 2}/{step}".encode()).digest()[:8],
                    "big",
                )
                % 24
                for i in range(len(views))
            ]
        j = {
            "native": -1,
            "closed": 0,
            "farm_high": 2,
            "herd_high": 5,
            "fish_high": 8,
            "gather_high": 11,
        }
        return [j[name]] * len(views)
    # "omit" removes the explicit own bid / receipt trace, including failed
    # offers. The visible physical state and last public flows remain intact.
    examples = [
        d.decode(dict(x, past=[]) if "_omit_" in name else x, labelled=False) for x in views
    ]
    b = r.blocks(examples, spec)
    if name in SIMPLE:
        scores = ctrl.predict(b, only=name)[name]
    else:
        key = name.replace("_shared_", "_detached_").replace("_omit_", "_joint_")
        out = [models[key].predict(batch) for batch in b]
        scores = (
            p.outcomes(torch.cat([a for a, _ in out]))
            if "_shared_" in name
            else torch.cat([m for _, m in out])
        )
    return select(scores)


def result(j, x):
    y = x["y"]
    local = y["land"] + y["products"] + y["fish"]
    value = y["received"] - 0.75 * y["paid"] + 0.25 * y["outputs"][d.OUTPUTS.index("FarmTools")]
    if not np.isclose(value, y["exchange"]):
        raise ValueError("inconsistent value units")
    q = x["values"]
    f = x["food"]
    if (
        (j >= 0) != (len(q) == 3)
        or (q and not np.isclose(value, q[j % 3]))
        or (f and not np.isclose(local, f[j // 3]))
    ):
        raise ValueError("misaligned fixed-control comparison")
    return [
        j,
        x["bid"],
        local,
        value,
        y["received"],
        y["paid"],
        y["food"],
        y["people"],
        y["slaughter"],
        y["animals"],
        max(q) - value if q else np.nan,
        max(f) - local if f else np.nan,
        sum(y["unlocked"]),
        y["fish"],
        int(y["received"] > 1.0e-6),
        bool(f and np.ptp(f) > 1.0e-5),
    ]


def episode(proc, n, name, decide):
    history = []
    digest = hashlib.sha256()
    for step in range(PERIODS):
        labels = []
        for start in range(0, 2 * n, 16):
            text = proc.stdout.readline()
            if not text:
                raise RuntimeError("market ended before action")
            digest.update(text.encode())
            views = json.loads(text)
            if len(views) != min(16, 2 * n - start) or any(
                len(x["past"]) != (0 if name == "native" else step) for x in views
            ):
                raise ValueError("incomplete public history")
            choices = decide(name, views, step, start)
            if step <= 2 and (views[::2] != views[1::2] or choices[::2] != choices[1::2]):
                raise ValueError("response before evidence of supplier change")
            print(json.dumps(choices, separators=(",", ":")), file=proc.stdin, flush=True)
            text = proc.stdout.readline()
            if not text:
                raise RuntimeError(f"missing receipt for {name} t={step} start={start}")
            digest.update(text.encode())
            outcomes = json.loads(text)
            if step < 2 and outcomes[::2] != outcomes[1::2]:
                raise ValueError("pre-change drift")
            labels.extend([result(j, x) for j, x in zip(choices, outcomes, strict=True)])
        history.append(labels)
    return np.asarray(history).reshape(PERIODS, n, 2, len(KEYS)), digest.hexdigest()


def play(path, probe, methods, n):
    store = path / "rolling"
    store.mkdir(exist_ok=True)
    file = {method: store / f"{method}-{n}.npz" for method in methods}
    todo = [name for name in methods if not file[name].exists()]
    if not todo:
        return
    spec = ctrl = models = None
    if any(name not in SCRIPTS for name in todo):
        spec, ctrl, _ = r.read_controls(path)
        models, _ = r.models_at(path, spec)

    def decide(name, views, step, start):
        return choose(name, spec, ctrl, models, views, step, start)

    cmd = ["dotnet", str(probe), "--rolling", str(n), str(len(todo))]
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for name in todo:
                start = time.time()
                values, sha = episode(proc, n, name, decide)
                with file[name].open("xb") as f:
                    np.savez_compressed(f, name=name, history=values, sha256=sha, keys=KEYS)
                print(
                    name, round(time.time() - start, 1), round(values[..., 2].mean(), 3), flush=True
                )
            if proc.wait() != 0:
                raise RuntimeError("native process failed")
        finally:
            if proc.poll() is None:
                proc.terminate()


def summary(raw):
    traces = raw["history"]
    names = raw["policies"].tolist()
    if list(raw["keys"]) != list(KEYS) or traces.shape[1:] != (PERIODS, OPENINGS, 2, len(KEYS)):
        raise ValueError("schema mismatch")
    if not np.array_equal(traces[:, :3, :, 0, 0], traces[:, :3, :, 1, 0]):
        raise ValueError("hidden supplier leak")
    results = {}
    for name, v in zip(names, traces, strict=True):

        def field(k, v=v):
            return v[..., KEYS.index(k)]

        choices = field("choice").astype(int)
        changes = choices[:, :, 0] % 3 != choices[:, :, 1] % 3
        crew = choices[:, :, 0] // 3 != choices[:, :, 1] // 3

        def part(mask, field=field, choices=choices):
            data = {
                k: r.summarize(field(k)[:, mask])
                for k in (
                    "local",
                    "value",
                    "received",
                    "paid",
                    "slaughter",
                    "gain_loss",
                    "labor_loss",
                    "knowledge",
                    "trade",
                )
            }
            for k in ("food", "people", "animals"):
                x = field(k)[:, mask]
                data[k] = r.summarize(x.sum(0) if k == "food" else x[-1])
            if np.all(choices >= 0):
                data.update(
                    bid_open=r.summarize(choices[:, mask] % 3 > 0),
                    mixed=r.summarize(choices[:, mask] // 3 >= 4),
                )
            return data

        i = np.arange(OPENINGS)
        trace = {
            "both": part(i >= 0),
            "food": part(i % 2 == 0),
            "cloth": part(i % 2 == 1),
            "periods": {
                k: [r.summarize(x) for x in field(k)[:, :, 1]]
                for k in ("local", "value", "gain_loss", "paid", "trade")
            },
            "bid_switch": [r.summarize(x) for x in changes],
            "job_switch": [r.summarize(x) for x in crew],
        }
        results[name] = trace
    means = {}
    for k in ("both", "food", "cloth"):
        keys = results[names[0]][k]
        a = r.pool_seeds(
            {n: np.array([x[k][key] for key in keys], dtype=float) for n, x in results.items()}
        )
        means[k] = {
            name: {
                key: r.summarize(np.array([value])) for key, value in zip(keys, row, strict=True)
            }
            for name, row in a.items()
        }
    return dict(openings=OPENINGS, steps=PERIODS, means=means, individual=results)


def export(path, out):
    results = []
    for name in METHODS:
        record = r.arrays(path / "rolling" / f"{name}-{OPENINGS}.npz")
        if record["name"] != name or list(record["keys"]) != list(KEYS):
            raise ValueError("mismatched policy trace")
        results.append(record)
    raw = dict(
        keys=np.array(KEYS),
        policies=np.array(METHODS),
        history=np.stack([x["history"] for x in results]),
        sha256=np.array([x["sha256"] for x in results]),
    )
    out.mkdir(exist_ok=True, parents=True)
    r.write(out / "rolling.json", summary(raw))
    with (out / "rolling.npz").open("xb") as f:
        np.savez_compressed(f, **raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--count", type=int, default=OPENINGS)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.probe:
        play(args.path, args.probe, args.methods, args.count)
    else:
        export(args.path, args.out)
