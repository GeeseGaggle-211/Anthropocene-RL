"""Choice and response calibration on unchanged proposals at three retention charges."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import herd_prior_probe as p

d = p.d
t = d.transfer
r = d.r
s = d.t
m = p.m
Q = t.Q
BASELINES = (
    "uniform",
    "bands",
    "rough",
    *(f"{k}_preview" for k in ("mean", "ridge", "nearest", "interaction", "trees")),
)
EFFECT = ("gain", "improved", "worse", "different", "lost", "earned")


def predict(path, x):
    """Only public records and fit-only normalization reach any predictor."""
    x = d.public(x)
    digest = s.checksum(path.parent / "returns" / "fit.npz")
    physical = {"formula": d.prior(x)}
    scores = {"formula": r.score(physical["formula"])}
    curves = {}
    for seed in m.SEEDS:
        for arm in m.ARMS:
            for mode in d.MODES:
                net, history = p.restore(path, x, arm, mode, seed, digest)
                tag = p.key(arm, mode, seed)
                curves[tag] = history
                z, _, hint = p.features(x, m.key(arm, seed), mode)
                logits, level, cost = p.predict(net, z, hint, mode == "residual")
                scores[f"{arm}_{mode}_policy_{seed}"] = logits
                for head, y in (("absolute", level), ("cost", cost)):
                    name = f"{arm}_{mode}_{head}_{seed}"
                    scores[name] = r.score(y)
                    physical[name] = y
            print(arm, seed, flush=True)
    return scores, physical, curves


def compress(a, x, scores, physical):
    # Preserve the native labels in a single, verifiable source. Save the
    # response changes from no intervention for each distinct active request.
    data = s.pack(
        audit={k: a[k] for k in ("taken", "slots")},
        predictions=dict(names=np.array(list(scores)), scores=np.stack(list(scores.values()))),
    )
    change = np.stack([z - z[x["off"]] for z in physical.values()]).astype(np.float32)
    return dict(
        **{k: data[k] for k in ("fine", "coarse", "selectors")},
        effects=change,
        physical=np.array(list(physical)),
        off=x["off"],
    )


def combined(a, z, n=t.c.f.ROOTS):
    t.validate(a, n)
    names = list(a["selectors"])
    controls = [
        n
        for n in names
        if n in BASELINES or n.startswith(("graph_preview_", "flat_preview_", "combined_preview_"))
    ]
    if not set(BASELINES) <= set(controls):
        raise ValueError("missing baseline")
    old = [names.index(n) for n in controls]
    if z["selectors"][0] != "formula" or len(set(z["selectors"])) != len(z["selectors"]):
        raise ValueError("missing estimate")
    merged = dict(a, selectors=np.concatenate((np.array(controls), z["selectors"][1:])))
    for k in ("fine", "coarse"):
        np.testing.assert_array_equal(a[k][names.index("rough")], z[k][0])
        merged[k] = np.concatenate((a[k][old], z[k][1:]), axis=0)
    return merged


def calibration(a, z):
    idx = a["taken"]
    rows = idx.cumsum() - 1
    ix = a["slots"][idx[a["slots"][..., 0]]]
    off = z["off"]
    if (
        off.shape != (idx.sum(),)
        or not np.all(idx[ix])
        or not np.all(off[rows[ix]] == rows[ix[:, 1, None]])
    ):
        raise ValueError("changed reference")
    y = a["by_ask"].mean(1)[idx, :2]
    actual = y - y[off]
    effects = z["effects"]
    if (
        effects.shape != (len(z["physical"]), *actual.shape)
        or not np.isfinite(effects).all()
        or effects[:, off].any()
    ):
        raise ValueError("invalid changes")
    changed = abs(actual).max(-1) > 1e-7
    measured = off != np.arange(len(y))
    all_groups = dict(
        all=measured,
        changed=measured & changed,
        unchanged=measured & ~changed,
        low=measured & (np.repeat(np.arange(len(a["stock"])) % 3, a["sizes"])[idx] == 0),
    )
    return {
        k: dict(
            count=int(keep.sum()),
            zero=t.format_stats(abs(actual[keep]).mean(0)),
            errors={
                n: t.format_stats(abs(effect[keep] - actual[keep]).mean(0))
                for n, effect in zip(z["physical"], effects, strict=True)
            },
        )
        for k, keep in all_groups.items()
        if keep.any()
    }


def performance(a, doc):
    """Paired choices minus the exact tie-averaged rough rule, within each charge."""
    selector = list(a["selectors"])
    slots = a["slots"].reshape(-1, len(t.c.TARGETS))
    y = r.score(a["by_ask"].mean(1))[slots].transpose(0, 2, 1)
    low = (np.arange(len(slots)) // len(a["actors"])) % 3 == 0
    actor = np.tile(a["actors"], len(a["sizes"]))

    def choice(j):
        return t.weights(a["fine"][j].reshape(-1, len(Q)), slots)

    fixed = choice(selector.index("rough"))
    base = (fixed * y).sum(-1)
    results = {}
    for k in doc["groups"]["all"]["selected"]:
        if k in selector:
            w = choice(selector.index(k))
        else:
            ix = [selector.index(f"{k}_{seed}") for seed in m.SEEDS]
            first = np.char.endswith(actor, "_73")
            w = np.where(first[:, None, None], choice(ix[0]), choice(ix[1]))
        delta = (w * y).sum(-1) - base
        altered = (abs(w - fixed) > 1e-9).any(-1)
        measure = np.stack(
            [
                delta,
                delta > 1e-7,
                delta < -1.0e-7,
                altered,
                np.maximum(0, -delta),
                np.maximum(0, delta),
            ],
            -1,
        )
        groups = dict(all=np.ones(len(w), bool), low=low)
        groups.update(
            {f"low_{seed}": low & np.char.endswith(actor, f"_{seed}") for seed in m.SEEDS}
        )
        results[k] = {g: t.format_stats(measure[mask].mean(0)) for g, mask in groups.items()}
    return results


def transitions(a):
    """Hold start and actor draw fixed across two mode distributions and target selectors."""
    actors = list(a["actors"])
    methods = list(a["selectors"])

    def positions(template):
        return np.asarray([actors.index(f"{template}_{seed}") for seed in m.SEEDS])

    physical = a["by_ask"].mean(1)
    summarised = {}
    for arm in m.ARMS:
        pooled = positions(f"pooled_{arm}_joint")
        linked = positions(f"{arm}_linked")
        old = a["slots"][:, pooled, 0]
        new = a["slots"][:, linked, 0]
        before = a["taken"][old]
        after = a["taken"][new]
        slots = a["slots"][:, linked]
        actual = physical[old]
        exact = r.score(physical[slots])
        opts = exact == exact.max(2, keepdims=True)
        unique = s.unique(slots)
        opts = opts & unique[..., None]
        opts = opts / opts.sum(2, keepdims=True)

        def repeat(z):
            return np.broadcast_to(z[:, :, None, :], (*z.shape[:2], len(Q), z.shape[2]))

        def result(w, slots=slots):
            return np.einsum("abih,abij->abhj", w, physical[slots])

        selections = dict(original=repeat(actual), linked=repeat(physical[new]), best=result(opts))
        for tag in (
            "rough",
            f"{arm}_preview_cost",
            *(f"{arm}_{k}_{h}" for k in d.MODES for h in p.HEADS),
        ):
            take = np.array(
                [methods.index(tag if tag in methods else f"{tag}_{seed}") for seed in m.SEEDS]
            )
            bits = a["fine"][take, :, linked, :].transpose(1, 0, 2)
            selections[tag] = result(t.weights(bits, slots).transpose(0, 1, 3, 2))
        answers = {}
        mode_changed = before != after
        base = -selections["original"][..., 0] + Q * selections["original"][..., 1]
        for k, which in dict(low=0, middle=1, ample=2).items():
            mask = np.broadcast_to((np.arange(len(after)) % 3 == which)[:, None], after.shape)
            changed = mask & ~before & after
            estimates = {}
            for name, z in selections.items():
                if not changed.any():
                    break
                reward = -z[..., 0] + Q * z[..., 1]
                stats = np.stack(
                    (z[..., 0], z[..., 1], reward, reward - base, z[..., t.F["second_animals"]]), -1
                )
                estimates[name] = t.format_stats(stats[changed].mean(0))
            answers[k] = dict(
                switched_on=int(changed.sum()),
                switched_off=int((mask & before & ~after).sum()),
                unchanged_mode_different_order=int((mask & ~mode_changed & (old != new)).sum()),
                roots=int(changed.any(1).sum()),
                estimates=estimates,
            )
        summarised[arm] = answers
    return summarised


def report(a, z, n=t.c.f.ROOTS):
    u = combined(a, z, n)
    doc = t.report(u, n)
    names = doc["groups"]["all"]["selected"]
    groups = {}
    for k, row in doc["groups"].items():
        if k in ("all", "low", "ample", "mixed_low", "active", "within", "above", "original_unset"):
            nameset = row["selected"]
            groups[k] = dict(
                draws=row["draws"],
                active=row["active"],
                selected={n: (x if k in ("all", "low") else x[1]) for n, x in nameset.items()},
            )
    return dict(
        questions=Q.tolist(),
        fields=list(t.PHYSICAL + t.COMPARISON),
        vs_rough=list(EFFECT),
        transition_fields=[
            "missing_share",
            "retained_share",
            "score",
            "score_vs_original",
            "second_retained_share",
        ],
        transitions=transitions(u),
        comparisons=performance(u, doc),
        groups=groups,
        calibration=calibration(a, z),
        low_gain=doc["low_gain"],
        own={
            k: {
                n: x[1]
                for n, x in g["low"]["selected"].items()
                if n in names and (n.startswith("rough") or n.endswith("_cost"))
            }
            for k, g in doc["proposers"].items()
            if k.endswith(("_linked", "_joint"))
        },
    )


def run(path, out):
    z = r.r.arrays(path / "transfer.npz")
    reference = out / "target-transfer.npz"
    if str(z["digest"]) != s.checksum(reference):
        raise ValueError("different decision state")
    # No inspection outcomes are needed to obtain the predictions.
    scores, physical, history = predict(path, z)
    a = r.r.arrays(reference)
    packed = compress(a, z, scores, physical)
    doc = report(a, packed)
    with (out / "herd-prior.npz").open("xb") as f:
        np.savez_compressed(f, **packed)
    r.r.write(
        out / "herd-prior.json",
        dict(
            reference=s.checksum(reference),
            inputs=s.checksum(path / "transfer.npz"),
            fit=s.checksum(path.parent / "returns" / "fit.npz"),
            history=history,
            **doc,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=d.OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
