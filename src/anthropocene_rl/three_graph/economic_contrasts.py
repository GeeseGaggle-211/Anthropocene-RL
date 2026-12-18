"""Paired physical differences, sign choices, and value left on the menu."""

from __future__ import annotations

import numpy as np


def divide_or_missing(x, denom):
    x, d = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(denom, dtype=float))
    out = np.empty(x.shape, dtype=object)
    valid = d > 0
    out[valid] = np.round(x[valid] / d[valid], 8)
    out[~valid] = None
    return out.tolist()


def measures(actual, scores, sizes):
    """One record per opening and objective. Include all distinct program pairs.

    actual is program by physical quantity. scores adds a leading method axis.
    An exact tie spends half the physical difference in a pair and spreads a
    top choice uniformly across maximizers. Avoid comparing logit magnitudes
    to physical units at reporting time.
    """
    y, z = np.asarray(actual, float), np.asarray(scores, float)
    sizes = np.asarray(sizes)
    if (
        y.ndim != 2
        or z.ndim != 3
        or z.shape[1:] != y.shape
        or sizes.ndim != 1
        or not np.issubdtype(sizes.dtype, np.integer)
        or not len(sizes)
        or np.any(sizes <= 0)
        or sizes.sum() != len(y)
        or not np.isfinite(z).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("incompatible menu forecasts")
    start = 0
    terms = []
    for n in sizes:
        t = y[start : start + n]
        e = z[:, start : start + n]
        start += n
        maximum = t.max(0)
        leaders = e == e.max(1, keepdims=True)
        gap = maximum - t
        loss = (leaders * gap).sum(1) / leaders.sum(1)
        chosen = maximum - loss
        if n > 1:
            i, j = np.triu_indices(n, 1)
            truth = t[i] - t[j]
            diff = e[:, i] - e[:, j]
            scale = np.abs(truth).mean(0)
            error = np.abs(diff - truth).mean(1)
            missed = ((np.abs(truth) - truth * np.sign(diff)) * 0.5).mean(1)
        else:
            scale = np.zeros_like(maximum)
            error = np.zeros_like(chosen)
            missed = error
        terms.append((maximum, gap.mean(0), scale, chosen, loss, error, missed))
    names = (
        "best",
        "uniform_loss",
        "physical_gap",
        "achieved",
        "loss",
        "contrast_error",
        "sign_loss",
    )
    return {k: np.stack(part) for k, part in zip(names, zip(*terms, strict=True), strict=True)}


def summarize(terms, take, physical):
    take = np.asarray(take)
    physical = np.asarray(physical)
    if (
        take.dtype != bool
        or physical.dtype != bool
        or not take.any()
        or take.shape != (len(terms["best"]),)
        or physical.shape != (terms["loss"].shape[1],)
    ):
        raise ValueError("invalid decision split")
    mean = {k: v[take].mean(0) for k, v in terms.items()}
    error = divide_or_missing(mean["contrast_error"], mean["physical_gap"])
    return dict(
        count=int(take.sum()),
        informative=(terms["uniform_loss"][take] > 0).sum(0).tolist(),
        best=mean["best"].round(8).tolist(),
        uniform_loss=mean["uniform_loss"].round(8).tolist(),
        physical_gap=mean["physical_gap"].round(8).tolist(),
        achieved=mean["achieved"].round(8).tolist(),
        loss=mean["loss"].round(8).tolist(),
        missed=divide_or_missing(mean["loss"], mean["uniform_loss"]),
        sign=divide_or_missing(mean["sign_loss"], mean["physical_gap"]),
        error=[e if ok else [None] * len(e) for e, ok in zip(error, physical, strict=True)],
    )
