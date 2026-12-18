"""Score indistinguishable inputs equally, preserving uncorrected CPU choices for comparison."""

from __future__ import annotations

import numpy as np


def identities(names, sizes, neural, controls):
    """Bind both neural readouts to one input. A simple model has its own public vector."""
    # Identity for uniform and the public formula, which already return exact ties.
    starts = np.repeat(np.cumsum(sizes) - sizes, sizes)
    order = np.arange(len(starts)) - starts
    if len(set(names)) != len(names):
        raise ValueError("duplicate methods")
    keys = []
    for name in names:
        if name in ("uniform", "rule"):
            keys.append(order)
        elif "_cost_" in name or "_policy_" in name:
            keys.append(neural[name.replace("_cost_", "_policy_")])
        else:
            keys.append(controls[name])
    return np.stack(keys).astype(np.int32)


def pool(predictions, groups, sizes):
    """Return means within exact input classes. Never look at outcomes, ties or scenario labels."""
    if (
        predictions.ndim != 3
        or groups.shape != predictions.shape[:2]
        or groups.dtype.kind != "i"
        or groups.shape[1] != sum(sizes)
        or min(sizes) <= 0
        or not np.isfinite(predictions).all()
        or (groups < 0).any()
        or (groups >= np.repeat(sizes, sizes)).any()
    ):
        raise ValueError("invalid same-input comparison")
    offset = np.repeat(np.cumsum(sizes) - sizes, sizes)
    values = predictions.astype(np.float64)
    result = np.empty_like(values)
    spread = []
    for j, (rows, codes) in enumerate(zip(values, groups, strict=True)):
        indices = codes + offset
        counts = np.bincount(indices, minlength=len(rows))
        totals = np.zeros_like(rows)
        np.add.at(totals, indices, rows)
        means = totals / np.maximum(1, counts[:, None])
        result[j] = means[indices]
        delta = np.abs(result[j] - rows)
        # The encoder and both MLPs infer in float32. Large deviations
        # indicate an incorrect key or a genuine model dependency.
        if (delta > 8 * np.finfo(np.float32).eps * (1 + np.abs(rows))).any():
            raise ValueError("identical inputs gave incompatible predictions")
        spread.append(delta.max(0))
    return result, np.stack(spread)


def paired(scores, groups, sizes, compress):
    stable, change = pool(scores, groups, sizes)
    actual = compress(scores)
    return dict(
        **compress(stable),
        actual_top=actual["top"],
        actual_expected=actual["expected"],
        score_adjustment=change,
    )


def check(traces, cases, truth, groups, policy, sign):
    """Audit raw and tied choices. Count changes separately within each family."""
    actual, fair = (np.unpackbits(traces[k], axis=1) for k in ("actual_top", "top"))
    delta = np.abs(traces["actual_expected"] - traces["expected"])
    change = traces["score_adjustment"]
    if (
        actual.shape != fair.shape
        or not np.isfinite(delta).all()
        or traces["actual_expected"].shape != traces["expected"].shape
        or change.shape != (len(actual), len(sign))
        or not np.isfinite(change).all()
        or (change < 0).any()
        or not np.array_equal(fair[:2], actual[:2])
    ):
        raise ValueError("missing original predictions")
    roles = np.where(policy, 0, 1)
    by_task = {}
    offset = 0
    # Equal treatment must hold within each restricted choice as well.
    for i, case in enumerate(cases):
        n = len(case.rows)
        before, after = [a[:, offset : offset + n] for a in (actual, fair)]
        if np.any(before.sum(1) == 0) or np.any(after.sum(1) == 0):
            raise ValueError("empty top set")
        codes = groups[:, case.rows]
        sort = np.argsort(codes, axis=1)
        ordered = np.take_along_axis(codes, sort, axis=1)
        selected = np.take_along_axis(after, sort[..., None], axis=1)
        if (
            (ordered[:, 1:] == ordered[:, :-1])[..., None] & (selected[:, 1:] != selected[:, :-1])
        ).any():
            raise ValueError("identical inputs split a maximizing set")
        changes = np.any(before != after, axis=1)
        values = truth[case.rows]
        outcome = [(mask * values).sum(1) / mask.sum(1) for mask in (before, after)]
        diff = (outcome[1] - outcome[0]) * sign
        rec = by_task.setdefault(
            case.task,
            dict(
                decisions=0,
                changed=np.zeros((2, len(sign)), int),
                gained=np.zeros((2, len(sign)), int),
                lost=np.zeros((2, len(sign)), int),
                max_delta=0.0,
                max_expected=0.0,
            ),
        )
        rec["decisions"] += 1
        for k, mask in (("changed", changes), ("gained", diff > 1e-7), ("lost", diff < -1e-7)):
            for j in (0, 1):
                rec[k][j] += mask[roles == j].sum(0)
        rec["max_delta"] = max(rec["max_delta"], float(np.max(np.abs(diff))))
        rec["max_expected"] = max(rec["max_expected"], float(np.max(delta[i])))
        offset += n
    if offset > actual.shape[1] or actual[:, offset:].any() or fair[:, offset:].any():
        raise ValueError("wrong choice boundaries")
    for record in by_task.values():
        for k in ("changed", "gained", "lost"):
            record[k] = record[k].tolist()
    return dict(roles=["policy", "predictor"], max_adjustment=float(change.max()), tasks=by_task)
