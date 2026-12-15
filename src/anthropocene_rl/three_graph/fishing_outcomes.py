"""Resolve a Fish order into the intended party location, water target and first food sources."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import movement_report as prior

x, d = prior.x, prior.d
data = x.data
KEY = "fishing-outcomes"
SOURCE = (
    "first_food",
    "first_fishing",
    "first_terrestrial",
    "first_lake",
    "first_marine",
    "first_crop",
    "first_products",
    "forage",
    "hunt",
    "first_people",
    "first_missing",
    "people",
)


def details(path, raw):
    # Read physical results only after freezing all forecasts.
    starts = raw["held_sizes"].cumsum() - raw["held_sizes"]
    roots = {
        (k, int(t), int(p)): j
        for j, (k, t, p) in enumerate(zip(raw["panel"], raw["time"], raw["owner"], strict=True))
        if raw["groups"][j] != "{}"
    }
    rows = {}
    for seed, shape in data.m.ld.HELD:
        for v, trial, name in data.alternatives(path, seed, shape):
            opening = roots.pop((name, trial["t"], trial["owner"]))
            unit = d.measure(v)[0] * raw["population"][opening]
            locations = data.mf.Public(v).location
            record = json.loads(raw["groups"][opening])
            for submitted, bound in zip(trial["groups"], record["groups"], strict=True):
                who = bound["subject"]
                if submitted["subject"] != who:
                    raise ValueError("different fishing party")
                for a, b in zip(submitted["rows"], bound["rows"], strict=True):
                    if a["kind"] != b["kind"]:
                        raise ValueError("different order")
                    if a["kind"] != "Fish":
                        continue
                    i = a["index"]
                    pos = starts[opening] + b["index"]
                    program = trial["requests"][i]
                    if trial["aliases"].get(i, data.signature(program)) != raw["held_digest"][pos]:
                        raise ValueError("unknown fishing instruction")
                    (q,) = [
                        z
                        for z in program["orders"]
                        if z["Kind"] == "Fish" and "party:" + str(z["Entity"]) == who
                    ]
                    s = trial["sources"][i + 1][0]
                    if pos in rows or not np.isclose(
                        s["fishing"] / unit,
                        raw["held_truth"][pos, d.FIELDS.index("first_fishing")],
                        rtol=0,
                        atol=1e-8,
                    ):
                        raise ValueError("unmatched fish count")
                    rows[pos] = (
                        int(locations[who].split(":")[1]),
                        q.get("Destination", -1),
                        q["Target"],
                        s["forage"] / unit,
                        s["hunt"] / unit,
                    )
    if roots:
        raise ValueError("missing held owners")
    return rows


def compress(path, raw):
    held = data.read(path, "held")
    scores, codes = x.stack(path, "held", held)
    n = len(held["digest"])
    if not np.array_equal(held["digest"], raw["held_digest"]) or not np.array_equal(
        codes, raw["classes"][:, :n]
    ):
        raise ValueError("changed scores or held orders")
    manifest = json.loads(str(raw["manifest"]))
    for a, b in x.p.CELLS:
        f = x.p.folder(path, a, b) / "held.npz"
        if x.r.checksum(f) != manifest["source"][str(f.relative_to(path))]:
            raise ValueError("different movement predictions")
    _, groups = x.layout(raw)
    food, _ = x.precision.pool(scores[:, :, 1:2], groups[:, :n], held["sizes"])
    refs = details(path, raw)
    indices = np.concatenate([c.rows for c in x.cases(raw) if c.task == "fish"])
    origin, location, water, forage, hunt = zip(*(refs[j] for j in indices), strict=True)
    return dict(
        index=indices,
        origin=np.asarray(origin),
        location=np.asarray(location),
        water=np.asarray(water),
        forage=np.asarray(forage),
        hunt=np.asarray(hunt),
        scores=food[:, indices, 0],
        names=raw["names"],
        digest=held["digest"][indices],
    )


def observations(raw, extra):
    idx = extra["index"]
    scores = extra["scores"]
    if (
        not np.array_equal(raw["names"], extra["names"])
        or tuple(extra["names"]) != x.NAMES
        or not np.array_equal(raw["held_digest"][idx], extra["digest"])
        or scores.shape != (len(x.NAMES), len(idx))
        or not np.isfinite(scores).all()
        or any(
            extra[k].shape != idx.shape for k in ("water", "location", "origin", "forage", "hunt")
        )
        or min(extra["origin"]) < 0
        or min(extra["location"]) < -1
        or min(extra["water"]) < 0
    ):
        raise ValueError("misaligned party and targets")
    receipt = raw["held_truth"][idx]
    result = np.column_stack(
        [extra[k] if k in ("forage", "hunt") else receipt[:, d.FIELDS.index(k)] for k in SOURCE]
    )
    gross, other = receipt[:, [d.FIELDS.index(k) for k in ("first_gross", "first_non_slaughter")]].T
    if (
        not np.isfinite(result).all()
        or result.min() < -1e-7
        or not (
            np.allclose(other, result[:, 1:9].sum(1), rtol=0, atol=1e-7)
            and np.allclose(gross, other, rtol=0, atol=1e-7)
            and np.allclose(gross, result[:, 0], rtol=0, atol=1e-7)
        )
    ):
        raise ValueError("first receipt not explained by harvesting")
    tied = np.unpackbits(raw["top"][:, :, 1], axis=1)
    offset = local = 0
    owners = []
    for case in x.cases(raw):
        n = len(case.rows)
        if case.task == "fish":
            block = slice(local, local + n)
            z = scores[:, block]
            if not np.array_equal(idx[block], case.rows) or not np.array_equal(
                z == z.max(1, keepdims=True), tied[:, offset : offset + n]
            ):
                raise ValueError("different observed fish choice")
            owners.append((case.opening, np.arange(local, local + n)))
            local += n
        offset += n
    if local != len(idx) or len(owners) != 79:
        raise ValueError("missing fishing subject")
    return owners, result


def menus(rows, locations, water):
    if len(set(zip(locations[rows], water[rows], strict=True))) != len(rows):
        raise ValueError("duplicate fishing order")
    yield "joint", rows
    for question, keys in (("fixed_destination", locations), ("fixed_water", water)):
        for item in np.unique(keys[rows]):
            subset = rows[keys[rows] == item]
            if len(subset) > 1:
                yield question, subset


def aliases(rows, extra):
    """Pair no destination with a request to move to the current tile at the same target."""
    origin = extra["origin"][rows]
    if len(set(origin)) != 1:
        raise ValueError("changed initial position")
    water = extra["water"]
    locations = extra["location"]
    omitted = {water[i]: i for i in rows if locations[i] == -1}
    return [
        (omitted[water[i]], i) for i in rows if locations[i] == origin[0] and water[i] in omitted
    ]


def aggregate(rows, truth, z):
    data = []
    for _, _, idx in rows:
        actual = truth[idx]
        score = z[:, idx]
        best = score.max(1, keepdims=True)
        mass = score == best
        prob = np.exp(score[x.POLICY] - best[x.POLICY])
        data.append(
            dict(
                attained=mass @ actual / mass.sum(1, keepdims=True),
                sample=prob @ actual / prob.sum(1, keepdims=True),
                best_by_field=np.where(
                    np.asarray(SOURCE) == "first_missing", actual.min(0), actual.max(0)
                ),
                uniform=actual.mean(0),
                spread=np.ptp(actual, 0),
            )
        )
    opening, party, _ = zip(*rows, strict=True)
    ids, starts, n = np.unique(party, return_index=True, return_inverse=True, return_counts=False)
    party_weight = prior.weights(np.array(opening)[starts])
    weights = party_weight[n] / np.bincount(n)[n]
    if not np.isclose(weights.sum(), 1):
        raise ValueError("bad party weights")
    summary = {
        key: np.tensordot(weights, np.stack([v[key] for v in data]), axes=1).round(9).tolist()
        for key in data[0]
    }

    # Each decision has one vote divided equally across alternatives with
    # maximum predicted first food. Average comparisons within parties first.
    def by_opening(prefix):
        indices = [j for j, k in enumerate(x.NAMES) if k.startswith(prefix + "/") and x.POLICY[j]]
        outcomes = np.stack([record["attained"][indices].mean(0) for record in data])
        return np.stack(
            [
                np.average(outcomes[mask], axis=0, weights=weights[mask])
                for who in sorted(set(opening))
                for mask in [np.array(opening) == who]
            ]
        )

    return dict(
        openings=len(set(opening)),
        parties=len(ids),
        menus=len(rows),
        alternatives=sum(len(a) for _, _, a in rows),
        by_opening=(by_opening("extra/projected") - by_opening("same/prior")).round(9).tolist(),
        changing=(np.stack([v["spread"] for v in data]) > 1e-7).sum(0).tolist(),
        **summary,
    )


def replay(out):
    raw = data.read(out, x.KEY)
    extra = data.read(out, KEY)
    owners, truth = observations(raw, extra)
    panels = defaultdict(list)
    pairs = 0
    related = 0
    for party, (opening, rows) in enumerate(owners):
        matches = aliases(rows, extra)
        pairs += len(matches)
        related += int(bool(matches))
        for j, k in matches:
            if not np.allclose(
                raw["held_truth"][extra["index"][j]],
                raw["held_truth"][extra["index"][k]],
                atol=1e-7,
                rtol=0,
            ) or not np.allclose(truth[j], truth[k], atol=1e-7, rtol=0):
                raise ValueError("current-tile instructions changed receipts")
        for prefix, options in (
            ("", rows),
            ("omit_", np.setdiff1d(rows, [k for _, k in matches])),
            ("explicit_", np.setdiff1d(rows, [j for j, _ in matches])),
        ):
            for question, ids in menus(options, extra["location"], extra["water"]):
                panels[prefix + question].append((opening, party, ids))
    scores = extra["scores"]
    groups = {key: aggregate(rows, truth, scores) for key, rows in panels.items()}
    old = json.loads((out / (x.KEY + ".json")).read_text())["groups"]["fish"]["all"]
    sample = np.array(groups["joint"]["sample"])[:, 0]
    if not np.allclose(
        np.array(old["achieved"])[:, 1],
        np.array(groups["joint"]["attained"])[:, 0],
        rtol=0,
        atol=1e-8,
    ) or not np.allclose(np.array(old["sample"])[:, 1], sample, rtol=0, atol=1e-8):
        raise ValueError("different decision or weighting")
    paths = [x.KEY + ".npz", x.KEY + ".json", KEY + ".npz"]
    return dict(
        names=list(x.NAMES),
        policies=np.asarray(x.NAMES)[x.POLICY].tolist(),
        fields=list(SOURCE),
        choices=len(truth),
        same_tile_pairs=pairs,
        paired_parties=related,
        groups=groups,
        source={k: x.r.checksum(out / k) for k in paths},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=x.r.r.OUTPUT)
    args = parser.parse_args()
    data.save(args.out, KEY, compress(args.path, data.read(args.out, x.KEY)))
    x.r.r.write(args.out / (KEY + ".json"), replay(args.out))
