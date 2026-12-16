"""Compare each omitted style with its own reference. No cross-checkpoint ranking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import transition_matching as matching
from . import transition_omit as fit
from .transition_tables import table

f, d, c, p, t = fit.f, fit.d, fit.c, fit.p, fit.f.t
score = matching.scoring
ZERO = "common-persistence-full-0"
SCOPES = ("maps", "towns")
STYLES = fit.STYLES
ARCHIVE = "omission"


def keys(request):
    # Compare the entire actor proposal, including public forecasts, byte for byte.
    x = np.ascontiguousarray(request)
    token = np.dtype((np.void, x[0, 0].nbytes))
    return x.reshape(*x.shape[:2], -1).view(token).reshape(x.shape[:2])


def overlap(train, test):
    public = keys(train.data["request"])
    held = keys(test.data["request"])
    report = {}
    for j, style in enumerate(STYLES):
        kept = fit.columns(train.names, style)
        slot, probe = train.names.index(style), test.names.index(style)
        row = {}
        for name, x, y in (
            ("request", train.data["hashes"], test.data["hashes"]),
            ("public", public, held),
        ):
            pool = x[:, kept]
            omitted = x[:, slot]
            view = y[:, probe]
            seen = {q.tobytes() for q in pool.ravel()}
            row[name] = dict(
                equalsReplacement=int((omitted == pool[:, j + 1]).sum()),
                equalsRetained=int(
                    (omitted[:, None] == np.delete(pool, j + 1, axis=1)).any(1).sum()
                ),
                existsAnywhere=int(sum(q.tobytes() in seen for q in omitted)),
                inspectionMatches=int(sum(q.tobytes() in seen for q in view)),
                inspectionSameAsHold=int((view == y[:, test.names.index("hold")]).sum()),
                uniqueWithinFit=sum(len(set(q.tobytes() for q in entries)) for entries in pool),
            )
        report[style] = row
    return report


def pooled(items):
    """All row fields are sufficient totals. Pool cells before dividing."""
    initial = items[0]
    if any(q.keys() != initial.keys() for q in items):
        raise ValueError("different metric schema")
    return {k: sum(q[k] for q in items) for k in initial}


def ratio(x, y):
    return x / y if y else None


def summary(items):
    q = pooled(items)
    return dict(
        n=q["peopleN"],
        state=ratio(q["stateSum"], q["stateN"]),
        effect=ratio(q["effectSum"], q["effectN"]),
        size=ratio(q["sizeSum"], q["effectN"]),
        matched=ratio(q["matchedSum"], q["matchedN"]),
        swapped=ratio(q["swappedSum"], q["matchedN"]),
        people=ratio(q["peopleSum"], q["peopleN"]),
        regret=ratio(q["regretSum"], q["peopleN"]),
        continuity=ratio(q["holdSum"], q["peopleN"]),
        active=q["active"],
        correct=q["correct"],
        sign=ratio(q["correct"], q["active"]),
        chosen=q["chosen"],
        ties=q["ties"],
        beats=q["better"],
        loses=q["worse"],
    )


def binary(actual, delta):
    """Rank unrounded population outputs. Continuity wins every tie."""
    if actual.shape != delta.shape or not np.isfinite(delta).all():
        raise ValueError("missing or misaligned forecast")
    choose = delta > 0
    regret = np.maximum(actual, 0) - actual * choose
    return choose, regret


class Outcomes:
    def __init__(self, out, train, test):
        self.test = test
        self.scale = t.standardizer(train.deltas())
        self.ix = matching.slots(test)
        self.z = test.deltas()[:, self.ix] / self.scale
        self.y = test.data["y"][:, self.ix]
        self.truth = score.diff(self.z)
        self.population = score.diff(self.y[..., t.INDEX["people"]])
        self.rows, offsets = matching.offsets(out, test)
        self.cohorts = matching.groups(test.data["key"][self.rows], offsets)
        self.matched = self.rows[np.concatenate(self.cohorts)]

    def totals(self, value):
        if value.shape != self.z.shape or not np.isfinite(value).all():
            raise ValueError("invalid prediction dimensions")
        pred = value.astype(np.float64)
        err = np.abs(self.z[:, 1:] - pred[:, 1:])
        delta = score.diff(pred)
        effect = np.abs(self.truth - delta)
        selected, regret = binary(self.population, delta[..., t.INDEX["people"]])
        estimate = t.invert(pred, self.test.data["opening"], self.test.units, self.scale)
        change = score.diff(estimate[..., t.INDEX["people"]])
        active = np.abs(self.population) >= 1
        valid = np.isfinite(self.population)
        match, loss, swap = matching.errors(self.truth[self.rows], delta[self.rows], self.cohorts)
        np.testing.assert_equal(match, self.truth[self.matched])
        np.testing.assert_equal(loss, effect[self.matched])
        replacements = np.zeros_like(effect)
        replacements[self.matched] = swap
        paired = np.zeros(len(valid), bool)
        paired[self.matched] = True
        values = dict(
            stateN=np.isfinite(err).sum(-1),
            stateSum=np.nansum(err, axis=-1),
            effectN=np.isfinite(effect).sum(-1),
            effectSum=np.nansum(effect, axis=-1),
            sizeSum=np.nansum(np.abs(self.truth), axis=-1),
            matchedN=np.isfinite(effect).sum(-1) * paired[:, None, None],
            matchedSum=np.nansum(effect, axis=-1) * paired[:, None, None],
            swappedSum=np.nansum(replacements, axis=-1),
            peopleN=valid,
            peopleSum=np.abs(self.population - change),
            regretSum=regret,
            holdSum=np.maximum(self.population, 0),
            active=active,
            correct=active
            & (np.abs(change) > 1e-7)
            & (np.sign(change) == np.sign(self.population)),
            chosen=valid & selected,
            ties=valid & (delta[..., t.INDEX["people"]] == 0),
            better=(self.population > 0) & selected,
            worse=(self.population < 0) & selected,
        )
        results = {}
        for group, mask in zip(SCOPES, (~self.test.town, self.test.town), strict=True):
            total = {k: np.nansum(v[mask], axis=0) for k, v in values.items()}
            results[group] = [
                {
                    name: {k: q[j, h].item() for k, q in total.items()}
                    for j, name in enumerate(STYLES)
                }
                for h in range(len(self.test.horizons))
            ]
        return results, selected


def records(path, group, train, test, outcomes, meta):
    prior = group not in STYLES
    tag = Path("decision") if prior else Path(fit.TAG) / group
    sha = train.sha if prior else fit.fingerprint(train.sha, train.names, group)
    root = path / "fits" / tag
    folder = path / "predictions" / tag

    def read(job):
        if not f.complete(root, job, sha):
            raise ValueError("missing fit")
        info = json.loads((root / (job.name + ".json")).read_text())
        with np.load(folder / (job.name + ".npz"), allow_pickle=False) as record:
            np.testing.assert_equal(record["scale"], outcomes.scale)
            if record["inspection"] != test.sha or record["fit"] != info["sha256"]:
                raise ValueError("wrong forecast")
            meta[job.name] = info
            return record["z"][:, outcomes.ix]

    for job in fit.jobs(group):
        yield job.name, read(job)
    for seed in f.SEEDS:
        curriculum = "narrow" if group == "narrow" else "varied"
        left, right = (read(f.Run(k, curriculum, seed)) for k in ("graph", "transformer"))
        yield f.Run(fit.predict.MEAN, curriculum, seed).name, 0.5 * (left + right)


def compare(totals, name, scope, h, mode):
    """Omitted and retained are evaluations, never menus for a joint decision."""
    if mode in ("narrow", "varied", "zero"):
        k = name.replace("varied-", "narrow-") if mode == "narrow" else name
        return summary(list(totals[mode][k][scope][h].values()))
    if mode not in ("omitted", "retained"):
        raise ValueError("bad pooling group")
    return summary(
        [
            v
            for dropped in STYLES
            for style, v in totals[dropped][name][scope][h].items()
            if (dropped == style) == (mode == "omitted")
        ]
    )


def csv_rows(data):
    totals = data["totals"]
    for name in (*totals["varied"], ZERO):
        for corpus in SCOPES:
            for h, horizon in enumerate(data["horizons"]):
                for mode in (
                    ("zero",) if name == ZERO else ("narrow", "varied", "omitted", "retained")
                ):
                    row = compare(totals, name, corpus, h, mode)
                    yield dict(
                        model=name.removeprefix("varied-"),
                        panel=corpus,
                        decisions=horizon,
                        training=mode,
                        program="pooled",
                        **row,
                    )
                    for style in STYLES:
                        if mode == "retained":
                            cells = [
                                totals[k][name][corpus][h][style] for k in STYLES if k != style
                            ]
                        else:
                            group = style if mode == "omitted" else mode
                            cfg = name.replace("varied-", "narrow-") if group == "narrow" else name
                            cells = [totals[group][cfg][corpus][h][style]]
                        yield dict(
                            model=name.removeprefix("varied-"),
                            panel=corpus,
                            decisions=horizon,
                            training=mode,
                            program=style,
                            **summary(cells),
                        )


def evaluate(path, out):
    train = f.Panel(out, False, False)
    test = f.Panel(out, False, True)
    data = Outcomes(out, train, test)
    meta = {}
    totals = {}
    decisions = {}
    for group in fit.GROUPS:
        totals[group] = {}
        meta[group] = {}
        for name, z in records(path, group, train, test, data, meta[group]):
            totals[group][name], decisions[group + "/" + name] = data.totals(z)
        print(group, len(totals[group]), flush=True)
    stats, selection = data.totals(np.zeros_like(data.z))
    totals["zero"] = {ZERO: stats}
    decisions["zero/" + ZERO] = selection
    archive = out / (ARCHIVE + "-choices.npz")
    np.savez_compressed(archive, programs=STYLES, horizons=test.horizons, **decisions)
    result = dict(
        inputs=[train.sha, test.sha],
        strengths=d.digest(out / matching.STRENGTHS),
        choices=d.digest(archive),
        horizons=test.horizons,
        support=overlap(train, test),
        metadata=meta,
        totals=totals,
    )
    c.dump(out / (ARCHIVE + "-scores.json.gz"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    doc = (
        c.read(args.out / (ARCHIVE + "-scores.json.gz"))
        if args.archive
        else evaluate(args.path, args.out)
    )
    table(args.out / (ARCHIVE + ".csv"), list(csv_rows(doc)))
