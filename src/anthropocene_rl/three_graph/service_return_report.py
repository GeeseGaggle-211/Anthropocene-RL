"""Check held-out counterfactuals, estimate changes and compare demographic readouts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import return_audit
from . import service_return_scores as e

r = e.r
s = e.sr
PRIMARY = ("first_people", "first_food", "people", "food", "shortfall", "trades")
READOUT = ("direct", "accounting", "food")
MATERIAL = 0.01
EPS = 1e-7
NAMES = ("people", "food", "closing", "two_food", "shortfall", "trades")


def weights(a, x):
    """Average the second to last axis, leaving response columns last."""
    return np.average(x, axis=-2, weights=a)


def changes(predictions):
    people, food, births, deaths, enter, leave = np.moveaxis(predictions, -1, 0)
    return np.stack((people, births - deaths + enter - leave, food), axis=-2)


def evaluate(actual, predicted):
    """Effect of choosing the first proposal in each distinct pair."""
    if not len(actual) or predicted.shape[-1] != len(actual):
        raise ValueError("missing paired outcomes")
    positive = actual > MATERIAL
    negative = actual < -MATERIAL
    material = positive | negative
    tied = np.abs(predicted) <= EPS
    correct = (np.sign(predicted) == np.sign(actual)) & ~tied
    credit = correct + tied * 0.5
    regret = (np.abs(actual) * (1 - credit)).mean(-1)
    err = predicted - actual
    return dict(
        n=len(actual),
        positive=int(positive.sum()),
        negative=int(negative.sum()),
        neutral=int((~material).sum()),
        tied=tied.sum(-1).tolist(),
        material_ties=tied[..., material].sum(-1).tolist(),
        accuracy=credit[..., material].mean(-1).tolist() if material.any() else None,
        regret=regret.tolist(),
        mae=np.abs(err).mean(-1).tolist(),
        bias=err.mean(-1).tolist(),
    )


def positions(ref, first):
    slots = {k: first + z for k, z in zip(ref["slots"], ref["scripts"].T, strict=True)}
    for name, (a, b) in r.CONTRASTS.items():
        active = slots[a] != slots[b]
        left, right = slots[a][active], slots[b][active]
        if (ref["economic"][left] != ref["economic"][right]).any() or (
            ref["economic"][left] <= 0
        ).any():
            raise ValueError("unpaired service plans")
        yield name, left, right


def check(raw, ref):
    first = r.audit(ref)
    n = len(ref["truth"])
    ids = list(raw["methods"])
    if ids != [k for stage in e.STAGES for k in e.expected(stage)] or len(set(ids)) != len(ids):
        raise ValueError("different method order")
    if list(raw["fields"]) != list(e.PREDICT) or raw["predictions"].shape != (
        len(ids),
        n,
        len(e.PREDICT),
    ):
        raise ValueError("unexpected output shape")
    if list(raw["hints"]) != ["plans", *s.HEADER, *s.COLUMNS] or list(raw["views"]) != list(
        s.EXTRA
    ):
        raise ValueError("unexpected forecast fields")
    capacity = raw["capacity"]
    if capacity.shape != (len(s.EXTRA), n, 1 + s.LENGTH) or not np.isfinite(capacity).all():
        raise ValueError("incomplete capacity estimates")
    if not np.isfinite(raw["predictions"]).all():
        raise ValueError("invalid forecast")
    if not (capacity[:, :, 0] == ref["economic"]).all() or capacity[:, ref["economic"] == 0].any():
        raise ValueError("forecast assigned to wrong plan count")
    for start, size in zip(first, ref["sizes"], strict=True):
        blocks = capacity[1:, start : start + size]
        if sorted(map(tuple, blocks[0])) != sorted(map(tuple, blocks[1])):
            raise ValueError("broken shuffle")
    for j, name in enumerate(e.expected("reference")):
        i = list(ref["policies"]).index(name)
        np.testing.assert_array_equal(raw["predictions"][j, :, 0], ref["score"][i])
    if tuple(ref["fields"][: len(PRIMARY)]) != PRIMARY:
        raise ValueError("missing service measurements")
    return first


def panel_summary(actual, selected, native, sizes, menus, active):
    def table(a):
        values = weights(a, selected[..., active, :])
        ceiling = weights(a, actual[active])
        return dict(
            selected=values.round(9).tolist(),
            regret=(ceiling[0] - values[..., 0]).round(9).tolist(),
            food_regret=(ceiling[1] - values[..., 1]).round(9).tolist(),
            native=weights(a, native[active]).round(9).tolist(),
            maximum=float(ceiling[0]),
            maximum_food=float(ceiling[1]),
            fixed={k: weights(a, v[active]).round(9).tolist() for k, v in menus.items()},
        )

    return dict(
        openings=int(active.sum()),
        residents=int(sizes[active].sum()),
        equal=table(np.ones(active.sum())),
        people=table(sizes[active]),
    )


def tied_selection(predictions, actual, first, sizes):
    hit = []
    chosen = []
    for start, n in zip(first, sizes, strict=True):
        block = predictions[..., start : start + n]
        top = block == block.max(-1, keepdims=True)
        count = top.sum(-1, keepdims=True)
        chosen.append((top / count) @ actual[start : start + n])
        hit.append(count[..., 0] > 1)
    return np.stack(chosen, axis=-2), np.stack(hit, axis=-1)


def restricted(scores, ref, first):
    """Use the original 5 x 2 x 2 service grid, excluding empty and other plans.

    For direct, demographic, and public scores the labels match the first
    entries in edits. Count repeated scripts just once in the top set.
    """
    regret = []
    varied = []
    distinct = []
    for start, slots in zip(first, ref["scripts"], strict=True):
        ids = start + np.unique(slots[1:])
        y = ref["truth"][ids, 0].astype(float)
        z = scores[:, ids]
        regret.append(y.max() - return_audit.mixture(z) @ y)
        varied.append(np.ptp(z, axis=1) > return_audit.EPS)
        distinct.append(len(y))
    return dict(
        distinct=sum(distinct),
        equal=np.mean(regret, axis=0).tolist(),
        people=np.average(regret, axis=0, weights=ref["n"]).tolist(),
        responsive=np.sum(varied, axis=0).tolist(),
    )


def summary(raw, ref):
    first = check(raw, ref)
    actual = ref["truth"][:, : len(PRIMARY)].astype(float)
    native = ref["native"][:, : len(PRIMARY)].astype(float)
    predictions = changes(raw["predictions"].astype(float))
    capacity = raw["capacity"].astype(float)
    # Pure service estimate ranks only matched service edits. It does not
    # supply a value for moving, dispatch or all other possible actions.
    public = capacity[:, :, list(raw["hints"]).index("saved")]
    picks = np.stack(
        [
            i + predictions[..., i : i + n].argmax(-1)
            for i, n in zip(first, ref["sizes"], strict=True)
        ],
        -1,
    )
    for j, name in enumerate(e.expected("reference")):
        i = list(ref["policies"]).index(name)
        np.testing.assert_array_equal(picks[j, 0] - first, ref["picks"][i, :, 0])
        np.testing.assert_array_equal(picks[j, 2] - first, ref["picks"][i, :, 1])
    ceiling = np.maximum.reduceat(actual[:, :2], first, axis=0)
    uniform, ties = tied_selection(predictions, actual, first, ref["sizes"])
    fixed = {k: actual[first + z] for k, z in zip(ref["slots"], ref["scripts"].T, strict=True)}
    held = ref["panel"] == "Archipelagos"
    late = np.isin(ref["time"], [42, 62])
    groups = dict(all=np.ones(len(first), bool), late=late, earlier=~late, Archipelagos=held)
    trials = {}
    fixed_order = np.stack([np.ones(len(actual)), -np.ones(len(actual))])
    differences = np.concatenate((predictions[:, 0], predictions[:, 1], public), axis=0)
    for name, left, right in positions(ref, first):
        actual_change = actual[left, 0] - actual[right, 0]
        projected = differences[:, left] - differences[:, right]
        trial = evaluate(actual_change, np.concatenate([projected, fixed_order[:, left]]))
        # The last five rows are ordinal controls only, in different physical units.
        trial["mae"] = trial["mae"][: 2 * len(predictions)]
        trial["bias"] = trial["bias"][: 2 * len(predictions)]
        trials[name] = trial
    return dict(
        methods=raw["methods"].tolist(),
        readouts=list(READOUT),
        quantities=list(NAMES),
        edits=[f"{method}_{key}" for key in READOUT[:2] for method in raw["methods"]]
        + list(s.EXTRA)
        + ["always_first", "always_second"],
        calibrated_edits=[f"{method}_{key}" for key in READOUT[:2] for method in raw["methods"]],
        ties=ties.sum(-1).tolist(),
        pairs=trials,
        restricted=restricted(differences, ref, first),
        changed_by_scramble=int((capacity[1] != capacity[2]).any(-1).sum()),
        changed_by_midpoint=int((capacity[0] != capacity[1]).any(-1).sum()),
        changed_choice=(picks[:, 0] != picks[:, 1]).sum(-1).tolist(),
        panels={
            name: panel_summary(ceiling, actual[picks], native, ref["n"], fixed, ix)
            for name, ix in groups.items()
        },
        uniform={
            name: panel_summary(ceiling, uniform, native, ref["n"], fixed, ix)
            for name, ix in groups.items()
        },
    )


def run(path, out):
    stages = [r.r.arrays(path / f"{k}.npz") for k in e.STAGES]
    np.testing.assert_array_equal(stages[0]["capacity"], stages[1]["capacity"])
    merged = {
        k: np.concatenate([x[k] for x in stages])
        for k in ("methods", "predictions", "history", "runs")
    }
    merged.update(
        capacity=stages[0]["capacity"],
        views=np.array(s.EXTRA),
        hints=np.array(["plans", *s.HEADER, *s.COLUMNS]),
        fields=np.array(e.PREDICT),
    )
    ref = out / "services.npz"
    doc = summary(merged, r.r.arrays(ref))
    with (out / (e.TAG + ".npz")).open("xb") as f:
        np.savez_compressed(f, **merged)
    r.r.write(out / (e.TAG + ".json"), dict(**doc, reference=r.lr.checksum(ref)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
