"""Online generalization and retention, including small- versus large-settlement influence."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from . import dagger_gradients as gradients
from . import dagger_guard as g
from . import dagger_inspect as ins

b, c, d, f, m = g.b, g.c, g.d, g.fit, g.metrics


def identities(panel):
    """Exact public opening overlap. A changed order alone cannot count as a new state."""
    for state, links in zip(panel.b["state"], panel.edges, strict=True):
        digest = hashlib.sha256(state.tobytes())
        digest.update(links.endpoints.tobytes())
        yield digest.hexdigest()


def subsets(panel, previous):
    unseen = np.array([value not in previous for value in identities(panel)])
    return {
        "maps": ~panel.town,
        "towns": panel.town,
        "newMaps": ~panel.town & unseen,
        "newTowns": panel.town & unseen,
    }


def signed_impact(population, reference, actual, keys):
    if not len(population):
        return None
    if len(population) != len(keys) or (population <= 0).any():
        raise ValueError("invalid resident weight")
    per = actual / population * 100
    gain = (reference - actual) / population * 100
    by = []
    for key in np.unique(keys):
        mask = keys == key
        by.append(
            dict(
                key=key,
                n=int(mask.sum()),
                gain=float(gain[mask].mean()),
                missed=float(actual[mask].sum()),
                before=float(reference[mask].sum()),
            )
        )
    return dict(
        n=len(keys),
        unweighted=float(per.mean()),
        pooled=float(100 * actual.sum() / population.sum()),
        pooledGain=float(100 * (reference - actual).sum() / population.sum()),
        alarmConcentration=float(np.max(abs(gain)) / max(1e-12, abs(gain).sum())),
        median=float(np.median(per)),
        rootWins=sum(q["gain"] > 0 for q in by),
        rootLosses=sum(q["gain"] < 0 for q in by),
        roots=by,
    )


def influence(panel, mask, scores, previous=None):
    valid = panel.valid()
    y = panel.b["y"][:, :, 0, 0]
    _, complete = d.expert(y, valid)
    best = np.where(valid, y, -np.inf).max(1)

    def cost(z):
        idx = np.where(valid, z, -np.inf).argmax(1)
        return best - y[np.arange(panel.rows), idx]

    actual = cost(scores)
    reference = best - y[:, 0] if previous is None else cost(previous)
    people = panel.b["opening"][:, 0]
    keys = panel.b["key"]
    return {
        k: signed_impact(people[rows], reference[rows], actual[rows], keys[rows])
        for k, part in (
            ("all", True),
            ("under50", people < 50),
            ("ordinary", people >= 50),
            ("large", people >= 1000),
        )
        for rows in [part & mask & complete]
    }


def inspect_guard(out, wave, retain):
    panels = {"old": d.old("dev"), "cross": d.visits(out, b.SCRIPTS, 0, "dev")}
    name = g.name(wave, retain)
    records = c.read(out / "monitor" / (name + ".json.gz"))
    bundle = d.read_array(out / "monitor" / (name + ".npz"))
    if records["sha256"] != d.f.data.digest(out / "monitor" / (name + ".npz")):
        raise ValueError("changed monitor")
    prev = d.read_array(out / "monitor" / (g.name(wave - 1, False) + ".npz")) if wave else None
    result = {}
    for run in f.runs(wave, retain):
        i = list(bundle["runs"]).index(run.name)
        j = list(prev["runs"]).index(run.parent.name) if wave else None
        report = {}
        for k, panel in panels.items():
            label = k + "_population"
            now = bundle[label][i, :, :, 0]
            before = prev[label][j, :, :, 0] if wave else None
            cohort = {}
            for domain, mask in (("maps", ~panel.town), ("towns", panel.town)):
                impact = influence(panel, mask, now, before)
                current = records["records"][run.name]["stats"][k][domain]["1"]
                np.testing.assert_allclose(impact["all"]["unweighted"], current["regret100"])
                cohort[domain] = impact
            report[k] = cohort
        result[run.name] = report
    c.dump(out / "monitor" / (name + "-influence.json.gz"), result)


def assess(path, out, wave, kind, seed, retain, base, scale):
    """Forecast the same visits from each fit, both before and after seeing the wave."""
    source = f"{kind}-{seed}"
    panels = {k: f.aggregate(path, out, k, wave) for k in f.incoming(source, wave)}
    seen = set(identities(base))
    primary, alternative = set(), set()
    for old in range(1, wave):
        for key in f.incoming(source, old):
            data = f.aggregate(path, out, key, old)
            if old == 1 or key == b.SCRIPTS:
                seen.update(identities(data))
            elif key == source:
                primary.update(identities(data))
            else:
                alternative.update(identities(data))
    cohorts = {
        k: subsets(q, seen | (alternative if k.startswith(d.MIRROR) else primary))
        for k, q in panels.items()
    }
    runs = [f.Run(kind, seed, arm, wave) for arm in d.all_arms(wave, retain)]
    unique = list(dict.fromkeys([r.parent for r in runs] + runs))
    output = {}
    for run in unique:
        model, rms, info = f.restore(path, run)
        np.testing.assert_equal(scale, rms)

        def score(x, edges, model=model):
            return b.score(model, x, edges)

        measurements = {}
        for key, q in panels.items():
            z = g.predict(score, q)
            if key != b.SCRIPTS and run == f.generator(key, wave):
                np.testing.assert_allclose(z[:, :, 0, 0], q.b["scores"], rtol=2e-5, atol=2e-5)
            estimates = m.summarize(q, scale, z, cohorts[key], horizons=(1, 2))
            measurements[
                {source: "visited", b.SCRIPTS: "rotation", d.MIRROR + source: "own"}[key]
            ] = estimates
        output[run.name] = dict(weight=info["sha256"], panels=measurements)
    local = gradients.probe(path, out, wave, kind, seed, base, scale)
    return dict(sources={k: q.origin for k, q in panels.items()}, checks=output, gradients=local)


def compare(path, out, wave, retain, part, parts):
    directory = path / "transfer"
    base = d.old("fit")
    rms = d.scale(base)
    for seed, kind in [(s, k) for s in d.f.SEEDS for k in d.KINDS][part::parts]:
        report = assess(path, out, wave, kind, seed, retain, base, rms)
        c.dump(directory / f"{kind}-{seed}-{wave}.json.gz", report)
        print(kind, seed, wave, flush=True)


def publish(path, out, wave, retain):
    inspect_guard(out, wave, False)
    ins.topics(path, out, wave, False)
    if not wave:
        return
    if retain:
        inspect_guard(out, wave, True)
        ins.topics(path, out, wave, True)
    reports = {}
    for seed in d.f.SEEDS:
        for kind in d.KINDS:
            key = f"{kind}-{seed}"
            data = c.read(path / "transfer" / f"{key}-{wave}.json.gz")
            if (f.Run(kind, seed, d.RETAIN, wave).name in data["checks"]) != retain:
                raise ValueError("unmatched retention study")
            expected = {
                source: f.aggregate(path, out, source, wave).origin
                for source in f.incoming(key, wave)
            }
            if expected != data["sources"]:
                raise ValueError("unexpected incoming distribution")
            group = [f.Run(kind, seed, a, wave) for a in d.all_arms(wave, retain)]
            required = set(group + [q.parent for q in group])
            if {r.name: f.restore(path, r)[2]["sha256"] for r in required} != {
                k: y["weight"] for k, y in data["checks"].items()
            }:
                raise ValueError("incorrect comparison weights")
            reports[key] = data
    c.dump(out / "monitor" / f"visits-{wave}.json.gz", reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("wave", type=int, choices=(0, *d.WAVES))
    parser.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    parser.add_argument("--no-retain", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if (
        not 0 <= args.part < args.parts
        or (not args.wave and not args.publish)
        or (args.publish and args.parts != 1)
    ):
        parser.error("invalid comparison")
    d.f.setup()
    if args.publish:
        publish(args.path, args.out, args.wave, not args.no_retain)
    else:
        compare(args.path, args.out, args.wave, not args.no_retain, args.part, args.parts)


if __name__ == "__main__":
    main()
