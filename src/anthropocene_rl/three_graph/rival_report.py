"""Action loss due to competing policies at a fixed public WEGO boundary."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from anthropocene_rl.decision_interface import Observation

from . import landscape_data as ld
from . import opportunity_report as r
from . import rival_collect as c
from . import wego_probe as w
from . import wego_report as wr
from .landscape_report import checksum

TARGETS = ("food", "first_food", "people", "first_people")
FIELDS = (
    *TARGETS,
    "non_slaughter",
    "shortfall",
    "welfare",
    "imports",
    "exports",
    "trades",
    "daughters",
    "migration",
)
EPS = 1.0e-5


def values(q, v):
    y = ld.target(q["y"], v)
    return [y[ld.FIELDS.index(k)] for k in FIELDS] + [q["first"]["localTrades"]]


@torch.no_grad()
def one(policy, view, case):
    """No hidden row, rival order or outcome is a scoring input."""
    b = w.d.compile_batch(
        [w.example(view, case["menu"], policy.spec)], policy.reg, policy.spec["columns"]
    )
    preds = policy.models["menu"].predict([b])
    ys = []
    for label in w.MENU:
        name = label.split("-")[1]
        if name in preds:
            z = preds[name]
        else:
            z = policy.models[label].predict(b)[int(name.endswith("_joint"))]
        ys.append(z[:, [ld.FIELDS.index(k) for k in TARGETS]])
    block = torch.stack(ys)
    if not block.isfinite().all():
        raise ValueError("nonfinite choices")
    return block.numpy()


def compile_panel(path):
    policy = w.Frozen(path.parent / "live", w.MENU)
    scores = []
    truth = []
    native = []
    meta = []
    profile = []
    choices = []
    hashes = {}
    for shape, age in wr.ORIGINS:
        opening = c.snapshot(path, shape, age)
        drafts = c.read(c.file(path, shape, age, "drafts"))
        if drafts["sha"] != opening["sha"] or drafts["fingerprint"] != opening["fingerprint"]:
            raise ValueError("different world")
        for k in ("visible", "drafts", "outcomes"):
            source = c.file(path, shape, age, k)
            hashes[source.name] = checksum(source)
        records = c.read(c.file(path, shape, age, "outcomes"))
        if len(records) != len(w.METHODS) * 2:
            raise ValueError("missing policies")
        for j, case in enumerate(drafts["cases"]):
            owner = case["owner"]
            v = Observation.decode(opening["views"][str(owner)])
            scores.append(one(policy, v, case))
            menu = case["menu"]
            choice = case["chosen"]
            choices.append([choice[k] for k in w.METHODS[1:]])
            keys = [c.pc.signature(q) for q in menu]
            if len(set(keys)) != len(menu):
                raise ValueError("duplicate program")
            for method in w.METHODS[1:]:
                if keys[choice[method]] != c.pc.signature(drafts["joint"][method][str(owner)]):
                    raise ValueError("wrong incumbent option")
            block, benchmark = [], []
            for k, name in enumerate(w.METHODS):
                z = records[j * len(w.METHODS) + k]
                if z["owner"] != owner or z["rival"] != name:
                    raise ValueError("wrong counterparty")
                others = (
                    None
                    if k == 0
                    else {i: q for i, q in drafts["joint"][name].items() if int(i) != owner}
                )
                q = dict(owner=owner, menu=menu, fingerprint=opening["fingerprint"], rivals=others)
                if c.pc.signature(q) != z["key"]:
                    raise ValueError("wrong intervention")
                c.verify(path, shape, age, drafts, case, name, z)
                block.append([values(u, v) for u in z["alternatives"]])
                benchmark.append(values(z["native"], v))
            truth.append(np.array(block, dtype=float))
            native.append(np.array(benchmark, dtype=float))
            meta.append((age, owner, case["degree"], len(menu), case["original"]))
            profile.append(shape)
    return dict(
        fields=np.array([*FIELDS, "first_trades"]),
        rivals=np.array(w.METHODS),
        selectors=np.array(w.MENU),
        targets=np.array(TARGETS),
        truth=np.concatenate(truth, axis=1),
        native=np.stack(native, axis=1),
        prediction=np.concatenate(scores, axis=1),
        submitted=np.array(choices),
        meta=np.array(meta),
        shape=np.array(profile),
    ), hashes


def audit(raw):
    for k, v in (
        ("targets", TARGETS),
        ("rivals", w.METHODS),
        ("selectors", w.MENU),
        ("fields", [*FIELDS, "first_trades"]),
    ):
        if list(raw[k]) != list(v):
            raise ValueError("different archive layout")
    n = len(raw["meta"])
    sizes = raw["meta"][:, 3]
    if n != len(wr.ORIGINS) * 2 or len(raw["shape"]) != n:
        raise ValueError("missing focal owners")
    if [(str(shape), age) for shape, age in zip(raw["shape"], raw["meta"][:, 0], strict=True)] != [
        o for o in wr.ORIGINS for _ in range(2)
    ]:
        raise ValueError("unexpected origins")
    if np.any(raw["meta"][::2, 2] > raw["meta"][1::2, 2]) or np.any(
        raw["meta"][::2, 1] == raw["meta"][1::2, 1]
    ):
        raise ValueError("unpaired owners")
    if np.any(raw["submitted"] < 0) or np.any(raw["submitted"] >= sizes[:, None]):
        raise ValueError("illegal choice")
    if np.any(raw["submitted"][:, len(w.DIRECT) :] >= raw["meta"][:, 4:5]):
        raise ValueError("menu controller used an unoffered option")
    for k, shape in (
        ("truth", (len(w.METHODS), sum(sizes), len(FIELDS) + 1)),
        ("native", (len(w.METHODS), n, len(FIELDS) + 1)),
        ("prediction", (len(w.MENU), sum(sizes), len(TARGETS))),
        ("submitted", (n, len(w.METHODS) - 1)),
    ):
        if raw[k].shape != shape or not np.isfinite(raw[k]).all():
            raise ValueError("bad panel")
    return sizes


def tied_result(z, pred):
    """Evaluate the lottery over all co-maximizers using one choice across opponents."""
    if z.ndim != 2 or pred.ndim != 2 or z.shape[1] != pred.shape[1]:
        raise ValueError("misaligned public menu")
    mask = pred == pred.max(1, keepdims=True)
    if not np.isfinite(z).all() or not np.isfinite(pred).all() or not mask.any(1).all():
        raise ValueError("invalid outcome or prediction")
    return (z @ mask.T) / mask.sum(1)


def decompose(cases):
    """Each case is [rival, program]. Use a common action across hidden rivals."""
    best = np.stack([z.max(1) for z in cases], 1)
    common = np.array([z.mean(0).max() for z in cases])
    freedom = best.mean(0) - common
    varies = np.concatenate([np.ptp(z, axis=0) > EPS for z in cases])
    max_spread = np.array([np.ptp(z, axis=0).max() for z in cases])
    common_idx = np.array([int(z.mean(0).argmax()) for z in cases])
    native_idx = np.array([int(z[0].argmax()) for z in cases])
    transfer = np.stack([z[:, j] for z, j in zip(cases, native_idx, strict=True)], 1)
    tied = np.stack([tied_result(z, z[:1])[:, 0] for z in cases], 1)
    check = np.stack([z[:, j] for z, j in zip(cases, common_idx, strict=True)], 1)
    if not np.allclose(common, check.mean(0)) or np.any(freedom < -1.0e-8):
        raise ValueError("invalid information bound")
    return (
        best,
        common,
        dict(
            full_information=r.summarize(best),
            common_choice=r.summarize(common),
            mean_hidden_loss=r.summarize(freedom),
            largest_hidden_loss=round(float(freedom.max()), 7),
            conflicts=int((freedom > EPS).sum()),
            changed_programs=int(varies.sum()),
            max_spread=round(float(max_spread.max()), 7),
            price_of_native_assumption=r.summarize(best[1:] - transfer[1:]),
            tied_native_assumption=r.summarize(best[1:] - tied[1:]),
            per_owner=freedom.round(7).tolist(),
        ),
    )


def evaluate(raw):
    sizes = audit(raw)
    bounds = sizes.cumsum()[:-1]
    n = len(sizes)
    regimes = raw["rivals"].tolist()
    programs = np.split(raw["truth"], bounds, 1)
    pred = np.split(raw["prediction"], bounds, 1)
    keys = np.array([*regimes[1:], *["union-" + k for k in raw["selectors"]]])
    arcs = {}
    for t, label in enumerate(TARGETS):
        cases = [z[:, :, t] for z in programs]
        best, common, ref = decompose(cases)
        actual = raw["native"][:, :, t]
        ref.update(
            native=r.summarize(actual),
            native_above=int((actual > best + EPS).sum()),
            uniform_loss=r.summarize(best - np.stack([q.mean(1) for q in cases], 1)),
        )
        # Retain the actual direct and small-menu choices. Also score a separate
        # choice from every frozen selector on the complete common action set.
        indices = np.column_stack(
            [raw["submitted"], np.stack([q[:, :, t].argmax(1) for q in pred])]
        )
        chosen = np.stack([z[:, j, :] for z, j in zip(programs, indices, strict=True)], 1)
        value = chosen[:, :, :, t]
        # Preserve every actual sampled request. Randomize ties only in the
        # additional retrospective scoring of the full proposal union.
        lottery = np.concatenate(
            [
                value[:, :, : len(regimes) - 1],
                np.stack([tied_result(z, q[:, :, t]) for z, q in zip(cases, pred, strict=True)], 1),
            ],
            2,
        )
        gap = best[:, :, None] - value
        avoidable = common[:, None] - value.mean(0)
        if not np.allclose(gap.mean(0), avoidable + (best.mean(0) - common)[:, None]) or np.any(
            avoidable < -1.0e-8
        ):
            raise ValueError("inconsistent decomposition")
        masks = raw["meta"][:, 0]
        traces = dict(
            realized=value.mean((0, 1)),
            gap=gap.mean((0, 1)),
            avoidable=avoidable.mean(0),
            tied_avoidable=(common[:, None] - lottery.mean(0)).mean(0),
            tied_gap=(best[:, :, None] - lottery).mean((0, 1)),
            against_native=gap[0].mean(0),
            against_others=gap[1:].mean((0, 1)),
            above_native=(value > actual[:, :, None] + EPS).mean((0, 1)),
            low_contact=gap[:, ::2].mean((0, 1)),
            high_contact=gap[:, 1::2].mean((0, 1)),
            **{f"age_{k}": gap[:, masks == k].mean((0, 1)) for k in w.AGES},
            **{
                k: chosen[..., FIELDS.index(k)].mean((0, 1))
                for k in ("food", "people", "trades", "shortfall", "welfare")
            },
        )
        each = dict(zip(keys, np.stack(list(traces.values()), 1), strict=True))
        pooled = defaultdict(list)
        for k, vector in each.items():
            pooled[wr.controller(k)].append(vector)

        def figures(inp, traces=traces):
            return {
                k: dict(zip(traces, [round(float(v), 7) for v in z], strict=True))
                for k, z in inp.items()
            }

        arcs[label] = dict(
            reference=ref,
            individual=figures(each),
            mean=figures({k: np.mean(v, axis=0) for k, v in pooled.items()}),
        )
    activity = {}
    for j, k in enumerate(raw["fields"]):
        activity[k] = dict(
            variable=int(sum((np.ptp(z[:, :, j], axis=0) > EPS).sum() for z in programs)),
            positive=int((raw["truth"][:, :, j] > EPS).sum()),
            pairs=int(sum((np.ptp(z[:, :, j], axis=0) > EPS).any() for z in programs)),
        )
    return dict(
        tables=n,
        menus=sizes.tolist(),
        programs=int(sizes.sum()),
        branches=int((sizes.sum() + n) * len(regimes)),
        degree=raw["meta"][:, 2].tolist(),
        horizons=arcs,
        activity=activity,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw, hashes = compile_panel(args.path)
    summary = dict(evaluate(raw), sha256=hashes)
    with (args.out / "rivals.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(args.out / "rivals.json", summary)
