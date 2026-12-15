"""Replay all continuations and quantify whether better household choices persist."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import household_follow as f
from . import reserve_report as v

d = f.d
c = d.c
m = f.m
J = m.J
DAYS = (1, 2, 4, 6)
BANDS = ("low", "middle", "ample")
METRICS = (
    "first_score",
    "first_missing",
    "first_retained",
    "years",
    "people",
    "population_share",
    "animals",
    "closing_food",
    "consumed",
    "missing",
    "imports",
    "exports",
    "deliveries",
    "births",
    "deaths",
    "daughters",
)
X = {n: i for i, n in enumerate(METRICS)}
TOL = 1.0e-7
DEST = "fresh-follow"


def check(a, z, raw):
    e = f.elections(a, z)
    target = np.concatenate([f.take(e, t) for t in range(c.N)])
    dims = (2, m.HORIZON, len(J))
    if (
        not np.array_equal(raw["ids"], target)
        or np.any(np.diff(target) <= 0)
        or raw["physical"].shape != (len(target), *dims)
        or raw["native"].shape != (c.N, *dims)
        or tuple(raw["fields"]) != m.FIELDS
        or tuple(raw["asks"]) != c.f.ASK
    ):
        raise ValueError("different interventions")
    cuts = a["sizes"].cumsum()
    for key, y, owner in (
        ("physical", a["by_ask"][target], np.searchsorted(cuts, target, side="right")),
        ("native", a["native_ask"], np.arange(c.N)),
    ):
        s = raw[key]
        if not np.isfinite(s).all() or (s < -1.0e-7).any() or (s[:, :, 0, J["years"]] <= 0).any():
            raise ValueError("invalid trajectory")
        np.testing.assert_allclose(s[:, 0, 0], s[:, 1, 0], atol=1e-7, rtol=0)
        np.testing.assert_allclose(
            s[..., J["starvation"]] + s[..., J["consumed"]],
            s[..., J["required"]],
            atol=1e-6,
            rtol=1e-7,
        )
        expected = (
            ("gap", "starvation", "need", 0),
            ("animals", "animals", "animals", 0),
            ("people", "people", "population", 0),
            ("second_animals", "animals", "animals", 1),
            ("second_people", "people", "population", 1),
            ("total_consumed", "consumed", "need", 1),
            ("total_gap", "starvation", "need", 1),
            ("imports", "imports", "need", 1),
            ("closing_food", "closingFood", "need", 1),
        )
        total = v.cumulative(s)
        for old, new, scale, t in expected:
            np.testing.assert_allclose(
                y[..., d.t.F[old]] * a[scale][owner, None],
                total[:, :, t, J[new]],
                rtol=1e-7,
                atol=1e-6,
            )
    return e


def events(a, z, raw):
    e = check(a, z, raw)
    w = e["weights"]
    ids = e["ids"]
    # A zero-weight untested slot must never affect the tie average.
    pos = np.searchsorted(raw["ids"], ids)
    pos = np.where(w > 0, pos, 0)
    np.testing.assert_array_equal(raw["ids"][pos][w > 0], ids[w > 0])
    ng = len(e["keys"])
    y = np.empty((c.N, ng, 2, m.HORIZON, len(J)))
    for t in range(c.N):
        y[t] = np.einsum("gk,gkphj->gphj", w[t], raw["physical"][pos[t]])
    y = np.concatenate([y, raw["native"][:, None]], axis=1)
    first = y[:, :, :, 0]
    gap = first[..., J["starvation"]] / a["need"][:, None, None]
    kept = first[..., J["animals"]] / a["animals"][:, None, None]
    score = 0.25 * kept - gap

    def summary(s):
        def get(k):
            return s[..., J[k]]

        return np.stack(
            [
                score,
                gap,
                kept,
                get("years"),
                get("people"),
                get("people") / a["population"][:, None, None],
                *(
                    get(k)
                    for k in (
                        "animals",
                        "closingFood",
                        "consumed",
                        "starvation",
                        "imports",
                        "exports",
                        "deliveries",
                        "births",
                        "deaths",
                        "daughters",
                    )
                ),
            ],
            -1,
        )

    cube = v.cumulative(y)
    data = np.stack([summary(cube[:, :, :, k - 1]) for k in DAYS], -2)
    return data, e["keys"]


def mean(x):
    return np.asarray(x).round(7).tolist()


def shifts(old, new):
    """Average tied actions and asks before measuring sign on a draw."""
    delta = new - old
    first = delta[..., 0, X["first_score"]]
    people = delta[..., -1, X["people"]]
    need = delta[..., -1, X["missing"]]
    herds = delta[..., -1, X["animals"]]
    better = first > TOL
    return dict(
        n=int(first.size),
        gain=mean(delta.mean((0, 1))),
        score_up=int(better.sum()),
        score_down=int((first < -TOL).sum()),
        score_up_lost_people=int((better & (people < -TOL)).sum()),
        score_up_more_missing=int((better & (need > TOL)).sum()),
        score_up_fewer_animals=int((better & (herds < -TOL)).sum()),
        added_people=int((people > TOL).sum()),
        lost_people=int((people < -TOL).sum()),
        more_missing=int((need > TOL).sum()),
        less_missing=int((need < -TOL).sum()),
        fewer_animals=int((herds < -TOL).sum()),
        more_animals=int((herds > TOL).sum()),
    )


def paired_effect(delta, same):
    """Root-balanced effects of the target intervention under a different ordinary choice."""
    # Axes are independent openings, paired runs, hidden quotes, steps, measurements.
    if delta.ndim != 5 or delta.shape[:2] != same.shape or len(delta) < 2:
        raise ValueError("missing opening or run")
    if not np.isfinite(delta).all() or np.any(abs(delta[same]) > 1e-9):
        raise ValueError("different effect at identical request")
    roots = delta.mean((1, 2))
    omit = (roots.sum(0) - roots) / (len(delta) - 1)
    return dict(
        overall=mean(roots.mean(0)),
        by_run=mean(delta.mean((0, 2))),
        by_ask=mean(delta.mean((0, 1))),
        positive=(roots > TOL).sum(0).tolist(),
        negative=(roots < -TOL).sum(0).tolist(),
        leave_one_min=mean(omit.min(0)),
        leave_one_max=mean(omit.max(0)),
    )


def interactions(a, data, keys):
    actors = list(a["actors"])
    index = {tuple(row): j for j, row in enumerate(keys)}
    if len(index) != len(keys):
        raise ValueError("duplicate program key")
    seeds = [str(s) for s in d.h.m.SEEDS]
    result = {}
    for arm in d.h.m.ARMS:
        pooled, linked = f"pooled_{arm}_joint", f"{arm}_linked"

        def lookup(name, actors=actors):
            js = [actors.index(f"{name}_{seed}") for seed in seeds]
            return a["slots"][:, js, 0]

        def get(name, policy, index=index):
            return data[:, [index[name, seed, policy] for seed in seeds]]

        start, end = lookup(pooled), lookup(linked)
        before, after = a["taken"][start], a["taken"][end]
        same = start == end
        base = get(linked, "original") - get(pooled, "original")
        if np.any(abs(base[same]) > 1e-9):
            raise ValueError("different original outcomes")
        changes = {
            policy: get(linked, policy) - get(pooled, policy) - base
            for policy in f.POLICIES
            if policy != "original"
        }
        stats = {}
        for j, group in enumerate(BANDS):
            pick = slice(j, None, len(BANDS))
            stats[group] = dict(
                openings=len(same[pick]),
                changed_on=int((after & ~before)[pick].sum()),
                changed_off=int((before & ~after)[pick].sum()),
                other=int(((before == after) & ~same)[pick].sum()),
                linked_original_minus_pooled=paired_effect(base[pick], same[pick]),
                interactions={
                    policy: paired_effect(delta[pick], same[pick])
                    for policy, delta in changes.items()
                },
            )
        result[arm] = stats
    return result


def report(a, z, raw):
    data, keys = events(a, z, raw)
    # Keep price-specific responses in data until after computing all physical measures.
    y = data.mean(2)
    group = dict(
        all=np.ones(len(a["sizes"]), bool),
        **{k: np.arange(c.N) % 3 == i for i, k in enumerate(BANDS)},
    )
    group["mixed_low"] = group["low"] & a["mixed"]
    results = {}
    for name, mask in group.items():
        if not mask.any():
            continue
        docs = {}
        for family in (*f.LEARNED, *f.SIMPLE):

            def get(k, family=family, mask=mask):
                take = np.where((keys[:, 0] == family) & (keys[:, 2] == k))[0]
                if list(keys[take, 1]) != ["73", "79"]:
                    raise ValueError("missing paired policy requests")
                return y[mask][:, take]

            rows = {}
            original = get("original")
            for policy in f.POLICIES if family in f.LEARNED else ("original",):
                values = get(policy)
                row = dict(mean=mean(values.mean((0, 1))), vs_original=shifts(original, values))
                if family in f.LEARNED:
                    row["vs_rough"] = shifts(get("rough"), values)
                rows[policy] = row
            docs[family] = rows
        results[name] = dict(
            starts=int(mask.sum()), native=mean(y[mask, -1].mean(0)), proposers=docs
        )
    return dict(
        metrics=list(METRICS),
        steps=list(DAYS),
        programs=len(raw["ids"]),
        submitted=len(keys),
        trajectories=2 * (len(raw["ids"]) + c.N),
        seeds=list(d.h.m.SEEDS),
        asks=list(c.f.ASK),
        ordinary_choice=interactions(a, data, keys),
        groups=results,
    )


def publish(path, out):
    a, z = d.arrays(path)
    for name, x in ((d.PRIMARY, a), (d.EXTRA, z)):
        saved = d.r.arrays(out / name)
        if set(saved) != set(x):
            raise ValueError("incompatible source")
        for k, u in x.items():
            np.testing.assert_array_equal(saved[k], u)
    raw = f.pack(path, a, z)
    doc = report(a, z, raw)
    reference = {k: d.s.checksum(out / k) for k in (d.PRIMARY, d.EXTRA)}
    with (out / f"{DEST}.npz").open("xb") as stream:
        np.savez_compressed(stream, **raw)
    d.r.write(out / f"{DEST}.json", dict(**doc, reference=reference))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=d.OUT)
    args = parser.parse_args()
    publish(args.path, args.out)
