"""Audit where matched technology information remains linearly recoverable."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from anthropocene_rl.decision_interface import EntityKind as K

from . import opportunity_data as d
from . import opportunity_probe as p
from . import opportunity_report as r
from . import transfer_data as t
from . import transfer_probe as net
from . import transfer_report as tr
from .landscape_report import matches

FACTS = (*tr.SKILLS, "capacity")
LAYERS = ("initial_nodes", "final_nodes", "recurrent", "pooled", "state", "action")


def nodes(b):
    keys = []
    for q, v in enumerate(b.graph.views):
        home = next(
            k for k, e in v.entities.items() if e.kind == K.SETTLEMENT and e.provenance == "owned"
        )

        def single(kind, concept, optional=False, v=v, q=q, home=home):
            choices = [
                b.graph.addresses[q][k]
                for k, e in v.entities.items()
                if e.kind == kind
                and (concept is None or e.concept == concept)
                and (kind != K.TILE or (d.measures(e).get("aquatic") and e.provenance == "visible"))
                and (kind != K.FACILITY or k.startswith(home + "/"))
            ]
            if len(choices) > 1 or (not choices and not optional):
                raise ValueError(f"ambiguous node {kind} {concept}")
            return choices[0] if choices else -1

        keys.append(
            [
                single(K.TECHNOLOGY, "Dairying"),
                single(K.TECHNOLOGY, "Netmaking"),
                single(K.FACILITY, "Weir", True),
                single(K.TECHNOLOGY, "Plough"),
                single(K.TILE, None),
            ]
        )
    return torch.tensor(keys)


def facts(b, columns):
    # Read only public facts. Neither the generator mask nor the twin id is needed.
    def val(k):
        return b.state[:, columns.index(k)].expm1()

    return torch.stack(
        [
            val("technology/Dairying/mastered"),
            val("technology/Netmaking/mastered"),
            (val("facility/Weir") > 0).float(),
            val("technology/Plough/mastered"),
            val(t.HINT),
        ],
        1,
    ).round()


def select(matrix, index):
    return (matrix[index.clamp_min(0)] * (index >= 0).unsqueeze(-1)).flatten(1)


@torch.inference_mode()
def representations(m, panels, locations):
    # Hooks leave all executed operations and values unchanged.
    snapshots = {}
    handles = []

    def hook(key, mod, first=False):
        def capture(_, values, output):
            snapshots[key] = values[0] if first else output

        handles.append(mod.register_forward_hook(capture))

    if m.graph:
        hook("initial_nodes", m.graph.input_norm)
        hook("recurrent", m.graph.gru)
        for j in range(3):
            hook(f"channel{j}", m.graph.blocks[j][2])
    hook("pooled", m.state, True)
    hook("state", m.state)
    hook("action", m.plan)
    out = defaultdict(list)
    scores = []
    try:
        for (b, _, x), index in zip(panels, locations, strict=True):
            snapshots.clear()
            score = m.predict(b, x)[1][:, 0].reshape(b.graph.size, 8, 3).mean(2)
            scores.append(score)
            if m.graph:
                z = snapshots["initial_nodes"]
                out["initial_nodes"].append(select(z, index))
                state = torch.empty_like(z)
                for j in range(3):
                    state[b.graph.domain == j] = snapshots["channel" + str(j)]
                out["final_nodes"].append(select(state, index))
                out["recurrent"].append(snapshots["recurrent"])
            for key in ("pooled", "state"):
                out[key].append(snapshots[key])
            # Only the same two matched staffing programmes in every cube.
            # Exclude irregular actions whose legality may itself change.
            actions = snapshots["action"].view(b.graph.size, 8, 3, -1).mean(2)
            out["action"].append(actions[:, [0, 2]].flatten(1))
    finally:
        for h in handles:
            h.remove()
    return {k: torch.cat(v) for k, v in out.items()}, torch.cat(scores)


def recover(x, y, q):
    # A fixed positive regularizer and fit-only scaling. Flat action
    # vectors have exactly the same facts in the two lake variants.
    mean = x.double().mean(0)
    scale = x.double().std(0).clamp_min(0.01)
    u = (x.double() - mean) / scale
    v = (q.double() - mean) / scale
    intercept = y.double().mean(0)
    a = torch.linalg.solve(
        u.T @ u + torch.eye(u.shape[1], dtype=u.dtype), u.T @ (y.double() - intercept)
    )
    return (v @ a + intercept).float()


def sensitivity(q):
    m = q.double().reshape(t.TEST_N, 2, t.STATES, -1)
    denominator = q.double().var(0, correction=0).mean().sqrt().clamp_min(1e-10)
    effect = []
    for j in range(4):
        low, high = t.EDGES[8 * j : 8 * j + 8].T
        effect.append((m[:, :, high] - m[:, :, low]).square().mean().sqrt() / denominator)
    effect.append((m[:, 1] - m[:, 0]).square().mean().sqrt() / denominator)
    return torch.stack(effect)


def report(raw):
    def summary(x):
        return {name: round(float(v), 8) for name, v in zip(FACTS, x, strict=True)}

    y = raw["truth"]
    out = {}
    for k, pred, signal in zip(raw["names"], raw["prediction"], raw["signal"], strict=True):
        if not np.isfinite(pred).all() or not np.isfinite(signal).all():
            raise ValueError("nonfinite representation")
        accuracy = (pred.round() == y).mean(0)
        accuracy[:4] = ((pred[:, :4] > 0.5) == y[:, :4]).mean(0)
        out[k] = dict(
            accuracy=summary(accuracy),
            mae=summary(np.abs(pred - y).mean(0)),
            sensitivity=summary(signal),
        )
    return out


def run(path, out):
    fit = t.read(path, p.SEEDS)
    held = t.read(path, [83])
    train, spec, _ = t.setup(fit, True)
    test = t.build(held, True, d.Registry(spec["registry"]), spec["columns"])
    panels = train + test
    locations = [nodes(b) for b, _, _ in panels]
    truth = torch.cat([facts(b, spec["columns"]) for b, _, _ in panels])
    n = len(train) * t.STATES
    y = truth[n:]
    ref = r.arrays(out / "transfer-band.npz")
    if not np.array_equal(y[:, 4].reshape(t.TEST_N, 2, t.STATES)[:, :, 0].numpy(), ref["band"]):
        raise ValueError("band not visible")
    names = []
    prediction = []
    signal = []

    def capture(name, z):
        names.append(name)
        prediction.append(recover(z[:n], truth[:n], z[n:]))
        signal.append(sensitivity(z[n:]))

    capture("visible", truth)
    capture("constant", torch.zeros_like(truth))
    for arm in p.ARMS:
        for variant in ("initial", *net.VARIANTS):
            for seed in p.SEEDS:
                key = f"{arm}_{variant}_{seed}"
                if variant == "initial":
                    torch.manual_seed(seed)
                    m = net.Forecast(arm, "ordinary", spec).eval()
                else:
                    m, raw = net.restore(path, True, arm, variant, seed)
                    if not matches(spec, raw["spec"]):
                        raise ValueError("unexpected representation")
                layers, scores = representations(m, panels, locations)
                if variant != "initial":
                    k = ref["policies"].tolist().index(key)
                    np.testing.assert_array_equal(
                        scores[n:].numpy(), ref["score"][k].reshape(-1, 8)
                    )
                for layer, z in layers.items():
                    capture(f"{key}/{layer}", z)
                capture(key + "/scores", scores - scores.mean(1, keepdim=True))
                print(key, flush=True)
    results = dict(
        names=np.array(names),
        prediction=torch.stack(prediction).numpy(),
        truth=y.numpy(),
        signal=torch.stack(signal).numpy(),
        facts=np.array(FACTS),
    )
    record = report(results)
    r.write(out / "representations.json", record)
    with (out / "representations.npz").open("xb") as f:
        np.savez_compressed(f, **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
