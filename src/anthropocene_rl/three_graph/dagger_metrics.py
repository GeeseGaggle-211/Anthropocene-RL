"""Common error and choice metrics. Score the proposed order before revealing outcome masks."""

from __future__ import annotations

import numpy as np

from . import dagger_data as d

t = d.t


def mean(array):
    x = np.asarray(array)
    use = np.isfinite(x)
    return float(x[use].mean()) if use.any() else None


def diff(array):
    return array[:, 1:] - array[:, :1]


def decisions(pop, start, valid, scores):
    # Availability is public. Incomplete economic feedback never changes a selection.
    if scores.shape != pop.shape or not np.isfinite(scores).all() or not valid[:, 0].all():
        raise ValueError("invalid scores or choice set")
    picks = np.where(valid, scores, -np.inf).argmax(1)
    winners, complete = d.expert(pop, valid)
    rows = np.flatnonzero(complete)
    if not len(rows):
        return dict(total=len(pop), n=0)
    y = pop[rows]
    seen = valid[rows]
    chosen = picks[rows]
    best = np.max(np.where(seen, y, -np.inf), 1)
    worst = np.min(np.where(seen, y, np.inf), 1)
    uniform = np.sum(np.where(seen, y, 0), 1) / seen.sum(1)
    actual = pop[rows, chosen]
    gap = best - actual
    base = best - y[:, 0]
    active = best != worst
    unit = 100 / np.maximum(1, start[rows])
    return dict(
        total=len(pop),
        n=len(rows),
        active=int(active.sum()),
        uniqueBest=int((winners[rows].sum(1) == 1).sum()),
        activeHits=int(((gap == 0) & active).sum()),
        best=int((gap == 0).sum()),
        hold=int((chosen == 0).sum()),
        better=int((gap < base).sum()),
        worse=int((gap > base).sum()),
        possible=int((base > 0).sum()),
        regret=mean(gap),
        regret100=mean(gap * unit),
        gain=mean(base - gap),
        gain100=mean((base - gap) * unit),
        hold100=mean(base * unit),
        uniform100=mean((best - uniform) * unit),
        worst100=mean((best - worst) * unit),
        median100=float(np.median(gap * unit)),
        tail100=float(np.quantile(gap * unit, 0.9)),
        worstCase=float(np.max(gap)),
        residents=float(start[rows].sum()),
        missed=float(gap.sum()),
        heldMissed=float(base.sum()),
    )


def errors(real, forecast, valid, raw):
    if not np.isfinite(forecast).all():
        raise ValueError("invalid prediction")
    observed = np.where(valid[..., None], real, np.nan)
    state = np.abs(observed - forecast)
    effects = diff(observed)
    effect = np.abs(effects - diff(forecast))
    z = effect[..., 0]
    actual = diff(np.where(valid, raw[..., 0], np.nan))
    choice = diff(forecast[..., 0])
    active = np.isfinite(actual) & (actual != 0)
    same = actual == 0
    sign = (choice[active] * actual[active]) > 0
    return dict(
        stateN=int(np.isfinite(state).sum()),
        state=mean(state),
        stateZero=mean(abs(observed)),
        effectN=int(np.isfinite(effect).sum()),
        effect=mean(effect),
        effectZero=mean(abs(effects)),
        people=mean(z),
        peopleZero=mean(abs(effects[..., 0])),
        signed=int(active.sum()),
        exactDirection=int(sign.sum()),
        direction=mean(sign),
        ties=int(same.sum()),
        flatResponse=mean(abs(choice[same])),
        activeMAE=mean(z[active]),
        activeZero=mean(abs(effects[..., 0][active])),
    )


def summarize(panel, rms, z, groups=None, horizons=d.H):
    if z.shape != panel.b["y"].shape or not np.isfinite(z).all():
        raise ValueError("bad predictions")
    if groups is None:
        groups = {"maps": ~panel.town, "towns": panel.town}
    y, base = panel.b["y"], panel.b["opening"][:, 0]
    real = panel.deltas() / rms
    valid = panel.valid()
    stats = {}
    for label, mask in groups.items():
        if not mask.any():
            continue
        by_time = {}
        for h in horizons:
            j = d.H.index(h)
            raw = y[mask, :, j]
            if not np.isfinite(raw).any():
                continue
            forecast = z[mask, :, j]
            values = errors(real[mask, :, j], forecast, valid[mask], raw)
            values.update(decisions(raw[:, :, 0], base[mask], valid[mask], forecast[:, :, 0]))
            by_time[str(h)] = values
        stats[label] = by_time
    return stats


def trace(panel, rms, z):
    """Small paired ledger for audits, policy comparisons and root-level resampling."""
    real = panel.deltas() / rms
    observed = np.where(panel.valid()[..., None, None], real, np.nan)
    effect = abs(diff(observed) - diff(z))
    return dict(
        population=z[:, :, :, 0],
        effectSum=np.nansum(effect, axis=(1, 3)),
        stateSum=np.nansum(abs(observed - z), axis=(1, 3)),
        direction=((diff(observed[..., 0]) * diff(z[..., 0])) > 0).sum(1),
    )


def slopes(panel, rms, z, mask):
    """Per-channel errors and magnitudes to avoid averaging away sparse mechanics."""
    valid = panel.valid()[mask, :, None, None]
    actual = np.where(valid, panel.deltas()[mask] / rms, np.nan)
    real = diff(actual)
    guess = diff(z[mask])
    out = {}
    for h in range(len(d.H)):
        if not np.isfinite(real[:, :, h]).any():
            continue
        out[str(d.H[h])] = {
            name: dict(
                n=int(np.isfinite(v).sum()),
                state=mean(abs(actual[:, :, h, k] - z[mask, :, h, k])),
                effect=mean(abs(v - w)),
                size=mean(abs(v)),
                moved=mean(abs(w[np.isfinite(v)])),
            )
            for k, name in enumerate(t.TARGETS)
            for v, w in [(real[:, :, h, k], guess[:, :, h, k])]
        }
    return out
