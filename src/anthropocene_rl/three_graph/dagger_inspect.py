"""Frozen policy evaluation on common crossed menus, earlier histories and isolated labor shocks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import dagger_controls as ctrl
from . import dagger_guard as g
from . import dagger_mechanics as econ
from . import transition_steward_data as workers

b, c, d, f, m = g.b, g.c, g.d, g.fit, g.metrics
t = d.t
MEAN = "attention"
ZERO = "zero"
FINAL = max(d.WAVES)


@dataclass(frozen=True)
class Ticket:
    arm: str
    kind: str
    seed: int
    wave: int

    @property
    def name(self):
        return f"{self.arm}-{self.kind}-{self.seed}-{self.wave}"

    @property
    def members(self):
        if self.kind == ZERO:
            return ()
        if self.kind in ctrl.control.BASELINES:
            return (ctrl.Simple(self.arm, self.kind, self.seed),)
        kinds = ("graph", "transformer") if self.kind == MEAN else (self.kind,)
        return tuple(f.Run(kind, self.seed, self.arm, self.wave) for kind in kinds)


def tickets(retain=True):
    yield Ticket("reference", ZERO, 0, 0)
    stages = [(a, 0) for a in d.BASE] + [(a, FINAL) for a in d.all_arms(FINAL, retain)]
    for arm, wave in stages:
        for seed in d.f.SEEDS:
            for kind in (*d.KINDS, MEAN):
                yield Ticket(arm, kind, seed, wave)
    for stage in ctrl.STAGES:
        for job in ctrl.runs(stage):
            yield Ticket(stage, job.kind, job.seed, 0 if stage == "varied" else FINAL)


def checkpoint(path, job):
    if isinstance(job, ctrl.Simple):
        bundle, info = ctrl.load(path, job)
        return lambda x, links: ctrl.control.predict(bundle, x), bundle["scale"], info
    model, rms, info = f.restore(path, job)
    return lambda x, links: b.score(model, x, links), rms, info


def frozen(path, run, rms):
    members = [checkpoint(path, job) for job in run.members]
    for _, scale, _ in members:
        np.testing.assert_equal(scale, rms)

    def predict(x, links):
        if not members:
            return np.zeros((*x.shape[:2], len(d.H), t.D), dtype=np.float32)
        return np.mean([model(x, links) for model, _, _ in members], axis=0)

    return predict, [z[2]["sha256"] for z in members]


def isolated(source):
    """Reuse the public masks of the stewardship stress test. Padded columns alias hold."""
    w, doc = workers.load(d.f.DEFAULT_OUT, source)
    idx = w["index"]
    b = {
        name: source.data[name][idx]
        for name in ("key", "world", "owner", "state", "opening", "scheduled", "date")
    }
    n, k = w["active"].shape
    y = np.full((n, k, len(d.H), t.D), np.nan)
    y[:, :, 0] = w["y"]
    hashes = []
    for row in doc["records"]:
        items = [r["local"] for r in row["receipts"]]
        hashes.append(items + [items[0]] * (k - len(items)))
    b.update(y=y, names=np.tile(w["names"], (n, 1)), request=w["request"], hashes=np.array(hashes))
    panel = d.Panel(b, [source.edges[i] for i in idx], doc["sha256"], True).check("inspection")
    np.testing.assert_equal(panel.valid(), w["active"])
    return panel


def panels(out):
    source = d.f.Panel(d.f.DEFAULT_OUT, False, True)
    return dict(
        old=d.old("inspection", source=source),
        cross=d.visits(out, b.SCRIPTS, 0, "inspection"),
        labor=isolated(source),
    )


def groups(label, panel):
    b = panel.b
    town = panel.town
    if label == "labor":
        return dict(all=~town, herder=panel.valid()[:, -1])
    domains = dict(maps=~town, towns=town)
    if label == "old":
        domains.update(steady=town & ~b["switched"], changed=town & b["switched"])
    else:
        domains.update({f"step-{i}": town & (b["step"] == i) for i in (2, 4)})
    for v in np.unique(b["world"]):
        domains[str(v)] = b["world"] == v
    for age in c.visits.DATES:
        domains[f"age-{age}"] = np.char.find(b["key"], f"-{age}-") >= 0
    return domains


def quantity(panel, z, mask):
    valid = panel.valid()[mask]
    out = {}
    for h, k, tolerance in d.TASKS:
        y = panel.b["y"][mask, :, h, t.INDEX[k]]
        pred = z[mask, :, h, t.INDEX[k]]
        chosen = np.where(valid, pred, -np.inf).argmax(1)
        winner, complete = d.expert(y, valid, tolerance)
        active = complete & (valid & ~winner).any(1)
        optimum = np.where(valid, y, -np.inf).max(1)
        value = y[np.arange(len(y)), chosen]
        correct = winner[np.arange(len(y)), chosen]
        out[f"{k}-{d.H[h]}"] = dict(
            n=int(complete.sum()),
            active=int(active.sum()),
            hits=int((active & correct).sum()),
            stayHits=int((active & winner[:, 0]).sum()),
            regret=m.mean((optimum - value)[complete]),
            hold=m.mean((optimum - y[:, 0])[complete]),
            modelChange=m.mean((value - y[:, 0])[complete]),
        )
    return out


def contrast(y, pred, mask, threshold):
    x = y[mask]
    guess = pred[mask]
    valid = np.isfinite(x)
    active = valid & (np.abs(x) >= threshold)
    return dict(
        n=int(valid.sum()),
        active=int(active.sum()),
        sign=int((x[active] * guess[active] > 0).sum()),
        true=m.mean(x[valid]),
        predicted=m.mean(guess[valid]),
        error=m.mean(abs(guess[valid] - x[valid])),
        zero=m.mean(abs(x[valid])),
        activeMAE=m.mean(abs(guess[active] - x[active])),
        activeZero=m.mean(abs(x[active])),
        quiet=m.mean(abs(guess[valid & ~active])),
        positive=int((x[active] > 0).sum()),
    )


def comparisons(panel, z, rms, label):
    pred = t.invert(z, panel.b["opening"], panel.units, rms)
    actual = panel.b["y"]
    if label == "cross":
        tasks = [
            (name, 8, 7, mask, h, k, epsilon)
            for name, mask in (
                ("maps", ~panel.town),
                ("towns", panel.town),
                ("early", panel.town & (panel.b["step"] == 2)),
                ("late", panel.town & (panel.b["step"] == 4)),
            )
            for h in (0, 1)
            for k, epsilon in (("foodIn", 1.0), ("trades", 1.0), ("people", 1.0))
        ]
        if not (panel.b["names"][:, 7:9] == ["low-test", "high-test"]).all():
            raise ValueError("unexpected price contrast")
    elif label == "labor":
        tasks = [
            (label, j, i, panel.valid()[:, j], 0, k, epsilon)
            for label, j, i in (("farms", 4, 0), ("services", 8, 0), ("source", 16, 12))
            for k, epsilon in (("people", 1.0), ("coverage", 0.005), ("produced", 1.0))
        ]
    else:
        raise ValueError("unrecognized comparison")
    results = {}
    for name, major, minor, mask, h, k, epsilon in tasks:
        ix = t.INDEX[k]
        x = actual[:, major, h, ix] - actual[:, minor, h, ix]
        guess = pred[:, major, h, ix] - pred[:, minor, h, ix]
        results[f"{name}-{k}-{d.H[h]}"] = contrast(x, guess, mask, epsilon)
    return results


def deployed(panel, z, mask):
    # Evaluate the same first-step selector for all quantities. The preceding
    # quantity diagnostic instead asks how each output ranks the options.
    valid = panel.valid()[mask]
    idx = np.where(valid, z[mask, :, 0, 0], -np.inf).argmax(1)
    y = panel.b["y"][mask]
    first = y[:, :, 0, 0]
    winner, complete = d.expert(first, valid)
    extra = complete & ~winner[:, :7].any(1)
    out = dict(
        newChoices=int((idx >= 7).sum()),
        newRequired=int(extra.sum()),
        newHits=int(winner[np.arange(len(idx)), idx][extra].sum()),
    )
    for h, k in (
        (0, "welfare"),
        (0, "coverage"),
        (0, "people"),
        (1, "foodIn"),
        (1, "people"),
        (1, "welfare"),
    ):
        q = y[:, :, h, t.INDEX[k]]
        change = q[np.arange(len(idx)), idx] - q[:, 0]
        out[f"{k}-{d.H[h]}"] = dict(n=int(np.isfinite(change).sum()), gain=m.mean(change))
    return out


def split_effects(panel, z, rms, mask):
    # Hold stays first on both restricted menus. A duplicate of a core program
    # gives no new intervention and is masked in the crossed-only subset.
    raw = panel.b["y"][mask, :, 0]
    forecast = z[mask, :, 0]
    goals = panel.deltas()[mask, :, 0] / rms[0]
    result = {}
    for name, exclude in (("core", slice(7, None)), ("additional", slice(1, 7))):
        valid = panel.valid()[mask]
        valid[:, exclude] = False
        stats = m.errors(goals, forecast, valid, raw)
        stats.update(
            m.decisions(raw[:, :, 0], panel.b["opening"][mask, 0], valid, forecast[:, :, 0])
        )
        result[name] = stats
    return result


def crossed_topics(panel, z, rms, domain):
    mask = panel.town if domain == "towns" else ~panel.town
    return dict(
        targets=quantity(panel, z, mask),
        deployed=deployed(panel, z, mask),
        separate=split_effects(panel, z, rms, mask),
    )


def topics(path, out, wave, retain):
    """Use all fixed development price contrasts. Never alter or select a checkpoint."""
    _, rms, inputs = g.references(out)
    panel = d.visits(out, b.SCRIPTS, 0, "dev")
    marker = g.name(wave, retain)
    bundle = d.read_array(out / "monitor" / (marker + ".npz"))
    rows = {}
    for run in f.runs(wave, retain):
        forecast, weights = frozen(path, Ticket(run.arm, run.kind, run.seed, wave), rms)
        z = g.predict(forecast, panel)
        ix = list(bundle["runs"]).index(run.name)
        np.testing.assert_allclose(
            z[:, :, :, 0], bundle["cross_population"][ix], atol=2e-5, rtol=2e-5
        )
        rows[run.name] = dict(
            weights=weights,
            contrasts=comparisons(panel, z, rms, "cross"),
            maps=crossed_topics(panel, z, rms, "maps"),
            towns=crossed_topics(panel, z, rms, "towns"),
        )
    c.dump(out / "monitor" / (marker + "-topics.json.gz"), dict(inputs=inputs, records=rows))


def inspect(path, panels, rms, run, mechanics):
    predict, weights = frozen(path, run, rms)
    records = {}
    arrays = {}
    for label, panel in panels.items():
        z = g.predict(predict, panel)
        if label == "old":
            fixed = panel.town & ~panel.b["switched"]
            switched = panel.town & panel.b["switched"]
            np.testing.assert_equal(panel.b["key"][fixed], panel.b["key"][switched])
            np.testing.assert_allclose(z[fixed], z[switched], atol=2e-5, rtol=2e-5)
        if run.kind in ("mean", "blind", ZERO):
            np.testing.assert_allclose(z, np.broadcast_to(z[:, :1], z.shape), rtol=2e-5, atol=2e-5)
        record = dict(metrics=m.summarize(panel, rms, z, groups(label, panel)))
        if label != "old":
            record["contrasts"] = comparisons(panel, z, rms, label)
        if label == "cross":
            for domain, mask in (("maps", ~panel.town), ("towns", panel.town)):
                record[domain] = dict(
                    **crossed_topics(panel, z, rms, domain),
                    channels=m.slopes(panel, rms, z, mask),
                )
            arrays["questions"] = np.stack([z[:, :, h, t.INDEX[k]] for h, k, _ in d.TASKS], axis=-1)
        records[label] = record
        for k, x in m.trace(panel, rms, z).items():
            arrays[label + "_" + k] = x
    arrays.update(econ.forecasts(mechanics, predict, rms))
    records["mechanics"] = econ.measure(mechanics, arrays, contrast)
    return dict(weights=weights, **records), arrays


FILES = {
    "inspection.npz": ("cross_", "questions"),
    "inspection-old.npz": ("old_",),
    "inspection-labor.npz": ("labor_",),
    "inspection-mechanics.npz": ("mechanics_",),
}


def save_traces(out, runs, arrays):
    """Keep large inspection panels independently readable, in identical predictor order."""
    hashes = {}
    left = set(arrays)
    for file, prefixes in FILES.items():
        subset = {k: v for k, v in arrays.items() if k.startswith(prefixes)}
        if not subset or any(len(a) != len(runs) for a in subset.values()):
            raise ValueError("incomplete predictor trace")
        d.save_array(out / file, runs=runs, **subset)
        left.difference_update(subset)
        hashes[file] = d.f.data.digest(out / file)
    if left:
        raise ValueError("unexpected trace")
    return hashes


def read_traces(out, record):
    merged = {}
    for file in FILES:
        if record["sha256"][file] != d.f.data.digest(out / file):
            raise ValueError("changed inspection trace")
        part = d.read_array(out / file)
        if list(part.pop("runs")) != list(record["records"]) or set(merged).intersection(part):
            raise ValueError("inconsistent predictors")
        merged.update(part)
    return merged


def execute(path, out, retain, part, parts, publish):
    if not publish:
        fixed = panels(out)
        mechanics = econ.panels()
        rms = d.scale(d.old("fit"))
        inputs = {k: q.origin for k, q in fixed.items()}
        for run in list(tickets(retain))[part::parts]:
            rec, arrays = inspect(path, fixed, rms, run, mechanics)
            d.save_array(path / "inspection" / (run.name + ".npz"), **arrays)
            sha = d.f.data.digest(path / "inspection" / (run.name + ".npz"))
            c.dump(
                path / "inspection" / (run.name + ".json.gz"),
                dict(inputs=inputs, sha256=sha, **rec),
            )
            print(run.name, flush=True)
        return
    runs = [job.name for job in tickets(retain)]
    reports = {name: c.read(path / "inspection" / (name + ".json.gz")) for name in runs}
    if not all(rec["inputs"] == reports[runs[0]]["inputs"] for rec in reports.values()):
        raise ValueError("inspection inputs differ")
    inputs = {name: q.origin for name, q in panels(out).items()}
    scale = d.scale(d.old("fit"))
    for job in tickets(retain):
        record = reports[job.name]
        if (
            record["inputs"] != inputs
            or record["weights"] != frozen(path, job, scale)[1]
            or record["sha256"] != d.f.data.digest(path / "inspection" / (job.name + ".npz"))
        ):
            raise ValueError("inspection predictions do not match checkpoint or data")
    # One array per statistic, one row per predictor in the published order.
    names = d.read_array(path / "inspection" / (runs[0] + ".npz")).keys()
    arrays = {}
    for name in names:
        rows = []
        for run in runs:
            with np.load(path / "inspection" / (run + ".npz"), allow_pickle=False) as store:
                rows.append(store[name])
        arrays[name] = np.stack(rows)
    hashes = save_traces(out, runs, arrays)
    c.dump(
        out / "inspection.json.gz",
        dict(sha256=hashes, records=reports),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    parser.add_argument("--no-retain", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.part < args.parts or (args.publish and args.parts != 1):
        parser.error("invalid inspection shard")
    d.f.setup()
    execute(args.path, args.out, not args.no_retain, args.part, args.parts, args.publish)


if __name__ == "__main__":
    main()
