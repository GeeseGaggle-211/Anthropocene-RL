"""Paired exposure to cattle orders. Independent of the main roll-ins and their checkpoints."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import dagger_inspect as ins
from . import dagger_market as market
from . import dagger_tables as tables

b, c, d, f, g, m, t = ins.b, ins.c, ins.d, ins.f, ins.g, ins.m, ins.t
control = ins.ctrl
BASE = "varied"
VERSION = "market-replay-v1"


def alternatives(style):
    if style not in market.STYLES:
        raise ValueError("unknown market examples")
    return list(range(13)) if style == "ordinary" else [*range(7), *range(13, 19)]


def count_targets(q):
    """Menu sampling is balanced. Valid cells per sampled menu need not be."""
    for style in market.STYLES:
        cols = alternatives(style)
        valid = d.unique(q.b["hashes"][:, cols])
        states = np.isfinite(q.b["y"][:, cols]) & valid[:, :, None, None]
        effects = states[:, 1:] & states[:, :1]
        for date in (1, 3, 4):
            rows = q.b["step"] == date
            yield dict(
                style=style,
                step=date,
                rows=int(rows.sum()),
                distinct=int(valid[rows].sum()),
                stateCells=int(states[rows].sum()),
                effectCells=int(effects[rows].sum()),
            )


def training(out, style):
    """Match openings, six alternative positions, age weights and sampling across conditions."""
    fixed = d.visits(out, b.SCRIPTS, 1)
    towns = market.load(out, "fit")
    maps = np.flatnonzero(~fixed.town)
    # One first visit and two paired visits at each of dates 3 and 4.
    ids = np.repeat(np.arange(towns.rows), 1 + (towns.b["step"] == 1))
    if style not in market.STYLES or len(maps) != 144 or towns.rows != 300:
        raise ValueError("unmatched exposure cohort")
    slots = alternatives(style)
    data = {}
    for k in ("key", "opening", "scheduled", "state", "request", "hashes", "y"):
        y = towns.b[k][ids]
        if k in ("request", "hashes", "y"):
            y = y[:, slots]
        data[k] = np.concatenate((fixed.b[k][maps], y))
    edges = [fixed.edges[i] for i in maps] + [towns.edges[i] for i in ids]
    fingerprint = b.SIGN([fixed.origin, towns.origin, maps.tolist(), ids.tolist(), slots])
    return d.Panel(data, edges, fingerprint, True).check("fit")


def jobs(retain):
    models = [(k, s) for k in d.KINDS for s in d.f.SEEDS]
    if not retain:
        models.extend((q.kind, q.seed) for q in control.runs(BASE))
    return models


def name(style, kind, seed, retain):
    return f"{style}{'75' if retain else ''}-{kind}-{seed}"


def location(path, key):
    folder = path / "market" / "fit"
    return folder / (key + ".npz"), folder / (key + ".json.gz")


def read(path, key):
    file, index = location(path, key)
    info = c.read(index)
    if info["key"] != key or info["version"] != VERSION or d.f.data.digest(file) != info["sha256"]:
        raise ValueError("changed market fit")
    return info


def learn(model, seed, old, extra, share):
    rng = np.random.default_rng(seed)
    left, right = (q.draw(rng, f.UPDATES, 8) for q in (old, extra))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=f.RATE, weight_decay=0.01)
    trace = []
    for i, j in zip(left, right, strict=True):
        opt.zero_grad(set_to_none=True)
        x = f.objective(model, old, i, 0)[0]
        y = f.objective(model, extra, j, 0)[0]
        loss = (1 - share) * x + share * y
        if not torch.isfinite(loss):
            raise ValueError("invalid forecast loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        trace.append([v.item() for v in (x, y, loss, norm)])
    return b.SIGN([left.tolist(), right.tolist()]), trace


def fit(path, out, retain, part, parts):
    base = d.old("fit")
    rms = d.scale(base)
    old = d.Library([base], rms)
    for style in market.STYLES:
        fresh = training(out, style)
        extra = d.Library([fresh], rms)
        batch = None
        for kind, seed in jobs(retain)[part::parts]:
            key = name(style, kind, seed, retain)
            file, meta = location(path, key)
            sources = [base.origin, fresh.origin]
            parent = f.Run(kind, seed, BASE, 0) if kind in d.KINDS else None
            parent_hash = f.restore(path, parent)[2]["sha256"] if parent else None
            share = 0.25 if retain else 0.5
            if meta.exists():
                saved = read(path, key)
                if (saved["sources"], saved["share"], saved["parent"]) != (
                    sources,
                    share,
                    parent_hash,
                ):
                    raise ValueError("changed exposure study")
                continue
            draw = trace = None
            if parent:
                torch.manual_seed(seed)
                model, old_rms, _ = f.restore(path, parent)
                np.testing.assert_equal(rms, old_rms)
                draw, trace = learn(model, seed, old, extra, share)
                weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
            else:
                if batch is None:
                    batch = control.data([base, fresh], rms)
                weights = control.control.estimate(*batch, kind, seed)[0]
            d.save_array(file, **weights, scale=rms)
            c.dump(
                meta,
                dict(
                    key=key,
                    version=VERSION,
                    parent=parent_hash,
                    draw=draw,
                    trace=trace,
                    share=share,
                    sources=sources,
                    sha256=d.f.data.digest(file),
                ),
            )
            print(key, flush=True)


def predictor(path, style, kind, seed, retain, rms):
    if style == BASE:
        infer, scale, info = ins.checkpoint(
            path,
            f.Run(kind, seed, BASE, 0) if kind in d.KINDS else control.Simple(BASE, kind, seed),
        )
        np.testing.assert_equal(scale, rms)
        return infer, info
    key = name(style, kind, seed, retain)
    info = read(path, key)
    arrays = d.read_array(location(path, key)[0])
    np.testing.assert_equal(arrays.pop("scale"), rms)
    if kind in d.KINDS:
        model = d.m.Network(kind, len(d.H))
        model.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()})
        model.eval()
        return lambda x, e: b.score(model, x, e), info
    return lambda x, e: control.control.predict(arrays, x), info


def conditions(retain):
    for stage in (False, True) if retain else (False,):
        for kind, seed in jobs(stage):
            for style in market.STYLES if stage else (BASE, *market.STYLES):
                yield style, kind, seed, stage


def validate(out, metadata, retain):
    old = d.old("fit")
    expected = {k: [old.origin, training(out, k).origin] for k in market.STYLES}
    for stage in (False, True) if retain else (False,):
        for kind, seed in jobs(stage):
            baseline = metadata[name(BASE, kind, seed, False)]["sha256"]
            draw = metadata[name("ordinary", kind, seed, False)]["draw"]
            for style in market.STYLES:
                record = metadata[name(style, kind, seed, stage)]
                if (
                    record["sources"] != expected[style]
                    or record["draw"] != draw
                    or record["share"] != (0.25 if stage else 0.5)
                ):
                    raise ValueError("unpaired market draws")
                if kind in d.KINDS and (
                    record["parent"] != baseline
                    or not draw
                    or len(record["trace"]) != f.UPDATES
                    or not np.isfinite(record["trace"]).all()
                ):
                    raise ValueError("incorrect market baseline or updates")


def guard(path, out, retain):
    panels, rms, inputs = g.references(out)
    parents = c.read(out / "monitor/wave-0.json.gz")["records"]
    records = {}
    alarms = []
    for kind, seed in jobs(retain):
        if kind not in d.KINDS:
            continue
        previous = parents[f.Run(kind, seed, BASE, 0).name]
        if previous["stamp"]["inputs"] != inputs:
            raise ValueError("different market development inputs")
        for style in market.STYLES:
            key = name(style, kind, seed, retain)
            predict, meta = predictor(path, style, kind, seed, retain, rms)
            if previous["stamp"]["weight"] != meta["parent"]:
                raise ValueError("wrong market parent")
            stats = {
                label: m.summarize(panels[label], rms, g.predict(predict, panels[label]))
                for label in g.PANELS
            }
            alarms.extend(dict(run=key, **z) for z in g.alerts(stats, previous["stats"]))
            records[key] = dict(sha256=meta["sha256"], stats=stats)
    c.dump(
        out / "market" / ("retention.json.gz" if retain else "guard.json.gz"),
        dict(inputs=inputs, alarms=alarms, records=records),
    )
    print(
        len(records), "market comparisons", len(alarms), "flags on", len({a["run"] for a in alarms})
    )


def differences(panel, values):
    ids = [t.INDEX[k] for k in market.TARGETS]
    choices = list(panel.b["names"][0])
    return np.stack(
        [
            np.take(values[:, choices.index(a), :2] - values[:, choices.index(b), :2], ids, -1)
            for a, b in market.CONTRASTS
        ],
        axis=1,
    )


def metrics(panel, delta):
    truth = differences(panel, panel.b["y"])
    if truth.shape != delta.shape or not np.isfinite(delta).all():
        raise ValueError("invalid livestock intervention forecast")
    step = panel.b["step"]
    low = panel.b["ask"] == min(panel.b["ask"])
    groups = dict(
        all=np.ones(panel.rows, bool),
        start=step == 1,
        switch=step == 3,
        later=step == 4,
        lower=low,
        higher=~low,
    )
    result = []
    for i, (plus, minus) in enumerate(market.CONTRASTS):
        for j, k in enumerate(market.TARGETS):
            for h in (0, 1):
                x = truth[:, i, h, j]
                y = delta[:, i, h, j]
                tol = 1e-6 if k == "traction" else 1.0
                common = dict(major=plus, minor=minus, target=k, horizon=h + 1)
                for domain, mask in groups.items():
                    result.append(dict(stage=domain, **common, **ins.contrast(x, y, mask, tol)))
                for date in (3, 4):
                    treated = (step == date) & panel.b["changed"]
                    fixed = (step == date) & ~panel.b["changed"]
                    left = x[treated] - x[fixed]
                    right = y[treated] - y[fixed]
                    result.append(
                        dict(
                            stage=f"repriced-minus-fixed-{date}",
                            **common,
                            **ins.contrast(left, right, np.ones(len(left), bool), tol),
                        )
                    )
                    # A signed mean across balanced upward and downward changes can cancel.
                    direction = np.where(low[treated], -1.0, 1.0)
                    if not np.array_equal(low[treated], ~low[fixed]):
                        raise ValueError("seller asks did not cross")
                    result.append(
                        dict(
                            stage=f"higher-minus-lower-{date}",
                            **common,
                            **ins.contrast(
                                left * direction, right * direction, np.ones(len(left), bool), tol
                            ),
                        )
                    )
    return result


def groups(panel):
    return {
        "all": np.ones(panel.rows, dtype=bool),
        **{f"step-{i}": panel.b["step"] == i for i in (1, 3, 4)},
    }


def repeated(panel):
    # A later decision is not necessarily informative about a price change.
    return [
        i
        for i in range(4, panel.rows, 5)
        if all(np.array_equal(panel.b[k][i], panel.b[k][i - 2]) for k in ("state", "request"))
        and np.array_equal(panel.edges[i].endpoints, panel.edges[i - 2].endpoints)
        and np.array_equal(panel.edges[i].recipients, panel.edges[i - 2].recipients)
    ]


def evaluate(path, out, inspection):
    retain = bool(c.read(out / "market/guard.json.gz")["alarms"])
    splits = ("inspection",) if inspection else ("fit", "dev")
    samples = {k: market.load(out, k) for k in splits}
    rms = d.scale(d.old("fit"))
    rows = {}
    results = {k: [] for k in splits}
    summaries = {k: {} for k in splits}
    repeats = {k: repeated(panel) for k, panel in samples.items()}
    for style, kind, seed, heavy in conditions(retain):
        key = name(style, kind, seed, heavy)
        predict, info = predictor(path, style, kind, seed, heavy, rms)
        rows[key] = dict(sha256=info["sha256"]) if style == BASE else info
        for k, q in samples.items():
            z = g.predict(predict, q)
            market.paired(q, z)
            if repeats[k]:
                idx = np.array(repeats[k])
                np.testing.assert_allclose(z[idx], z[idx - 2], atol=2e-5, rtol=2e-5)
            delta = differences(q, t.invert(z, q.b["opening"], q.units, rms))
            results[k].append(dict(delta=delta, **m.trace(q, rms, z)))
            summaries[k][key] = m.summarize(q, rms, z, groups(q))
    validate(out, rows, retain)
    if inspection:
        if rows != c.read(out / "market/fits.json.gz"):
            raise ValueError("changed market fits since development")
    else:
        c.dump(out / "market/fits.json.gz", rows)
        tables.write(out / "market/support.csv", count_targets(samples["fit"]))
    for k, q in samples.items():
        scores = {field: np.stack([v[field] for v in results[k]]) for field in results[k][0]}
        c.dump(
            out / "market" / (k + "-summary.json.gz"),
            dict(repeated=repeats[k], results=summaries[k]),
        )
        d.save_array(
            out / "market" / (k + "-scores.npz"),
            runs=list(rows),
            **scores,
            origin=q.origin,
            weights=[a["sha256"] for a in rows.values()],
        )
        tables.write(out / "market" / (k + ".csv"), score_rows(q, rows, scores["delta"]))
        print(k, len(rows), q.rows, flush=True)


def score_rows(panel, records, scores):
    for key, delta in zip(records, scores, strict=True):
        for row in metrics(panel, delta):
            yield dict(run=key, **row)


def verify(out, final=True, check=None):
    folder = out / "market"
    prior = c.read(out / "monitor/wave-0.json.gz")["records"]
    records = c.read(folder / "fits.json.gz")
    guardreport = c.read(folder / "guard.json.gz")
    flagged = bool(guardreport["alarms"])
    validate(out, records, flagged)
    if list(records) != [name(*key) for key in conditions(flagged)]:
        raise ValueError("incomplete cattle controls")
    for heavy in [False, True] if flagged else [False]:
        doc = c.read(folder / "retention.json.gz") if heavy else guardreport
        inputs = g.references(out)[2]
        if doc["inputs"] != inputs or any(v["stamp"]["inputs"] != inputs for v in prior.values()):
            raise ValueError("different market development inputs")
        ledger = []
        for kind, seed in jobs(heavy):
            if kind not in d.KINDS:
                continue
            before = prior[f.Run(kind, seed, BASE, 0).name]
            if before["stamp"]["weight"] != records[name(BASE, kind, seed, False)]["sha256"]:
                raise ValueError("changed initial market weights")
            for style in market.STYLES:
                key = name(style, kind, seed, heavy)
                rec = doc["records"][key]
                if rec["sha256"] != records[key]["sha256"]:
                    raise ValueError("changed guard weights")
                ledger.extend(dict(run=key, **a) for a in g.alerts(rec["stats"], before["stats"]))
        if ledger != doc["alarms"]:
            raise ValueError("different market alarms")
    for split in d.SPLITS if final else ("fit", "dev"):
        q = market.load(out, split)
        scores = d.read_array(folder / (split + "-scores.npz"))
        if (
            str(scores["origin"]) != q.origin
            or list(scores["runs"]) != list(records)
            or list(scores["weights"]) != [r["sha256"] for r in records.values()]
        ):
            raise ValueError("changed market selections")
        observed = c.read(folder / (split + "-summary.json.gz"))
        if observed["repeated"] != repeated(q) or list(observed["results"]) != list(records):
            raise ValueError("changed seller history comparisons")
        if check is not None:
            for i, stats in enumerate(observed["results"].values()):
                check(q, scores, i, stats, groups(q))
        with (folder / (split + ".csv")).open(newline="") as fp:
            for actual, expected in zip(
                csv.DictReader(fp), score_rows(q, records, scores["delta"]), strict=True
            ):
                for k, v in expected.items():
                    if isinstance(v, float):
                        if not np.isclose(float(actual[k]), v, rtol=1e-8, atol=1e-9):
                            raise ValueError("changed economic prediction metric")
                    elif actual[k] != ("" if v is None else str(v)):
                        raise ValueError("changed market evidence")
        print("verified market forecasts", split, q.rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("task", choices=("fit", "guard", "evaluate", "inspection", "verify"))
    p.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    p.add_argument("--retain", action="store_true")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    if (
        not 0 <= args.part < args.parts
        or (args.task != "fit" and args.parts != 1)
        or (args.task in ("evaluate", "inspection") and args.retain)
    ):
        p.error("invalid study setting")
    d.f.setup()
    if args.retain and not c.read(args.out / "market/guard.json.gz")["alarms"]:
        p.error("no market alarm")
    if args.task == "verify":
        verify(args.out, False)
    elif args.task == "fit":
        fit(args.path, args.out, args.retain, args.part, args.parts)
    elif args.task == "guard":
        guard(args.path, args.out, args.retain)
    else:
        evaluate(args.path, args.out, args.task == "inspection")


if __name__ == "__main__":
    main()
