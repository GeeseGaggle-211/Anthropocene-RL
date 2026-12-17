"""Do choices exploit local differences? Are all immediate population winners interchangeable?"""

from __future__ import annotations

import numpy as np

from . import dagger_feedback as replay

d, b, c, live = replay.d, replay.b, replay.c, replay.live


def assignment(cost, chosen, start, stages):
    """Expected cost of redistributing names, measured at each destination village."""
    n, width = cost.shape
    if not n or start.shape != (n,) or (start <= 0).any() or not np.isfinite(cost).all():
        raise ValueError("invalid decision costs")

    def redistribute(rows):
        share = np.bincount(chosen[rows], minlength=width) / len(rows)
        return cost[rows] @ share

    indices = np.arange(n)
    conditional = np.zeros(n)
    for stage in np.unique(stages):
        rows = indices[stages == stage]
        conditional[rows] = redistribute(rows)
    out = {}
    for label, gap in (
        ("chosen", cost[indices, chosen]),
        ("shuffled", redistribute(indices)),
        ("withinStage", conditional),
        ("fixedFloor", cost),
    ):
        # Take the minimum *after* averaging, separately for the two weightings.
        out[label + "100"] = float(np.min(np.mean(100 * gap.T / start, axis=-1)))
        out[label + "Pooled100"] = float(np.min(100 * np.sum(gap, axis=0) / start.sum()))
    return out


def strategy(panel, town, scores, *, distinct_only=False):
    x = panel.b
    valid = panel.valid()
    y = x["y"][:, :, 0, 0]
    if not panel.unilateral or scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("expected finite scores on unilateral menus")
    choice = np.where(valid, scores, -np.inf).argmax(1)
    _, complete = d.expert(y, valid)
    rows = complete & (panel.town == town)
    if distinct_only:
        rows &= valid.all(1)
    if not rows.any():
        return dict(n=0)
    names = x["names"][rows]
    if not (names == names[:1]).all() or len(np.unique(names[0])) != panel.arms:
        raise ValueError("requires the same named strategies")
    picks = choice[rows]
    counts = np.bincount(picks, minlength=panel.arms)
    stages = x["step"][rows] if town else np.array([k.split("-")[2] for k in x["key"][rows]])
    # An alias at the destination has the same recorded outcome as the original order.
    cost = y[rows].max(1, keepdims=True) - y[rows]
    return dict(
        n=len(picks),
        distinct=int(np.count_nonzero(counts)),
        frequent=names[0, counts.argmax()],
        share=float(counts.max() / len(picks)),
        **assignment(cost, picks, x["opening"][rows, 0], stages),
    )


def disagreement(panel, mask):
    valid = panel.valid()[mask]
    y = panel.b["y"][mask]
    first, eligible = d.expert(y[:, :, 0, 0], valid)
    for h, target, tol in d.TASKS[1:]:
        value = y[:, :, h, d.t.INDEX[target]]
        top, complete = d.expert(value, valid, tol)
        available = eligible & complete
        active = available & (valid & ~top).any(1)
        matches = (first & top).any(1)
        misses = (first & ~top).any(1)
        best = np.max(np.where(valid, value, -np.inf), 1)
        mean = np.where(first, value, 0).sum(1) / np.maximum(1, first.sum(1))
        yield dict(
            target=target,
            horizon=d.H[h],
            n=int(available.sum()),
            active=int(active.sum()),
            silent=int((active & (first == valid).all(1)).sum()),
            conflict=int((active & ~matches).sum()),
            ambiguous=int((active & matches & misses).sum()),
            aligned=int((active & ~misses).sum()),
            teacherGap=replay.ins.m.mean((best - mean)[available]),
            holdGap=replay.ins.m.mean((best - value[:, 0])[available]),
        )


def teacher_rows(out, through, final):
    def cohorts():
        yield "dev", b.SCRIPTS, 0, d.visits(out, b.SCRIPTS, 0, "dev")
        for wave in range(1, through + 1):
            for source in b.sources(wave):
                meta = c.read(out / "visits" / "fit" / f"{source}-{wave}.json.gz")
                yield "fit", source, wave, d.visits(out, source, wave, weights=meta["weights"])
        if final:
            yield "inspection", b.SCRIPTS, 0, d.visits(out, b.SCRIPTS, 0, "inspection")
            for anchor in live.anchors():
                weights = c.read(out / "feedback" / (anchor.name + ".json.gz"))["entries"][0][
                    "weights"
                ]
                yield "feedback", anchor.name, 0, replay.panel(out, anchor, weights)

    for split, source, wave, panel in cohorts():
        for name, mask in (("maps", ~panel.town), ("towns", panel.town)):
            for result in disagreement(panel, mask):
                yield dict(split=split, source=source, wave=wave, domain=name, **result)


def choices(out, through, final):
    """Read the public selections from existing paired ledgers without a forward pass."""
    dev = d.visits(out, b.SCRIPTS, 0, "dev")
    for wave in range(through + 1):
        for retain in (False, True):
            name = replay.ins.g.name(wave, retain)
            file = out / "monitor" / (name + ".npz")
            data = d.read_array(file)
            yield "dev", b.SCRIPTS, dev, data["runs"], data["cross_population"][:, :, :, 0]
            if retain or not c.read(file.with_suffix(".json.gz"))["alarms"]:
                break
    if final:
        panel = d.visits(out, b.SCRIPTS, 0, "inspection")
        bundle = d.read_array(out / "inspection.npz")
        yield "inspection", b.SCRIPTS, panel, bundle["runs"], bundle["cross_population"][:, :, :, 0]
        for anchor in live.anchors():
            root = out / "feedback"
            weights = c.read(root / (anchor.name + ".json.gz"))["entries"][0]["weights"]
            data = d.read_array(root / (anchor.name + "-choices.npz"))
            panel = replay.panel(out, anchor, weights)
            yield "feedback", anchor.name, panel, data["runs"], data["score"]


def adaptation_rows(out, through, final):
    for split, collector, panel, runs, scores in choices(out, through, final):
        for run, score in zip(runs, scores, strict=True):
            for town, domain in ((False, "maps"), (True, "towns")):
                for label, restrict in (("all", False), ("distinct", True)):
                    yield dict(
                        split=split,
                        collector=collector,
                        run=run,
                        domain=domain,
                        menu=label,
                        **strategy(panel, town, score, distinct_only=restrict),
                    )
