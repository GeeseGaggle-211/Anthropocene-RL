"""Audit return-guided choice on individual orders and transfer back to complete programs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import movement_choices as x

p, d, r = x.p, x.d, x.r
KEY = x.KEY
AUX = (
    "first_people",
    "first_food",
    "first_missing",
    "people",
    "first_terrestrial",
    "first_lake",
    "first_marine",
    "first_fishing",
    "first_gross",
    "first_non_slaughter",
    "first_crop",
    "first_products",
)
AUX_ID = tuple(d.FIELDS.index(k) for k in AUX)
COST = np.array(["_cost_" in k for k in x.NAMES])
VERSUS = (
    ("extra/projected", "same/prior"),
    ("same/local", "same/prior"),
    ("extra/local", "extra/prior"),
    ("same/projected", "same/local"),
    ("extra/projected", "extra/local"),
    ("extra/prior", "same/prior"),
    ("extra/projected", "same/projected"),
)


def check(raw):
    d.verify_ids(raw, True)
    if (
        tuple(raw["names"]) != x.NAMES
        or tuple(raw["questions"]) != p.FIELDS
        or tuple(raw["fields"]) != d.FIELDS
        or raw["native"].shape != (384, len(d.FIELDS))
    ):
        raise ValueError("changed question or method")
    for k in p.SPLITS:
        sizes = raw[k + "_sizes"]
        truth = raw[k + "_truth"]
        if (
            sizes.shape != (384,)
            or not (sizes > 0).all()
            or truth.shape != (sizes.sum(), len(d.FIELDS))
            or raw[k + "_rule"].shape != (len(truth), 4)
            or len(raw[k + "_digest"]) != len(truth)
            or not np.isfinite(truth).all()
            or not np.isfinite(raw[k + "_rule"]).all()
        ):
            raise ValueError("invalid inspection result")
        for n, start in zip(sizes, sizes.cumsum() - sizes, strict=True):
            if len(set(raw[k + "_digest"][start : start + n])) != n:
                raise ValueError("duplicate program")
    observed = x.inventory(
        dict(sizes=raw["held_sizes"], original=raw["held_original"], groups=raw["groups"])
    )
    manifest = json.loads(str(raw["manifest"]))
    if (
        observed != manifest["coverage"]["held"]
        or observed["economy"] + observed["unserved"] != 90
        or observed["unserved"] != 69
        or manifest["coverage"]["fit"]["unserved"] != 88
        or set(manifest["models"]) != {a + "/" + b for a, b in p.CELLS}
    ):
        raise ValueError("wrong menu coverage")
    for i, blob in enumerate(raw["groups"]):
        if (blob != "{}") != (
            raw["time"][i] in p.data.m.AGES and raw["panel"][i] in p.data.m.ld.SHAPES
        ):
            raise ValueError("different intervention panel")
    if (
        any(
            m["streams"] != list(p.p.SEEDS)
            or m["encoders"] != raw["source"].tolist()
            or len(m["methods"]) != 6
            for m in manifest["models"].values()
        )
        or len(
            {
                (z["width"], z["weights"], z["epochs"])
                for m in manifest["models"].values()
                for z in m["methods"].values()
            }
        )
        != 1
    ):
        raise ValueError("unmatched models")
    sizes = np.r_[raw["held_sizes"], raw["wide_sizes"]]
    codes = raw["classes"]
    if codes.shape != (int(x.POLICY.sum()), sizes.sum()) or codes.dtype.kind != "i":
        raise ValueError("missing equality classes")
    for start, n in zip(sizes.cumsum() - sizes, sizes, strict=True):
        block = codes[:, start : start + n]
        if (
            (block < 0).any()
            or (block[:, 0] != 0).any()
            or (block[:, 1:] > 1 + np.maximum.accumulate(block[:, :-1], axis=1)).any()
        ):
            raise ValueError("invalid equality classes")
    members = list(x.cases(raw))
    n = sum(len(c.rows) for c in members)
    if (
        raw["top"].shape != (len(x.NAMES), (n + 7) // 8, x.Q)
        or raw["top"].dtype != np.uint8
        or raw["expected"].shape != (len(members), int(x.POLICY.sum()), 4)
        or raw["mae"].shape != (len(members), int((~x.POLICY).sum()), x.Q)
        or not np.isfinite(raw["expected"]).all()
        or not np.isfinite(raw["mae"]).all()
        or np.any(raw["mae"] < 0)
    ):
        raise ValueError("bad top sets or errors")
    bits = np.unpackbits(raw["top"], axis=1)
    if bits[:, n:].any() or not bits[0, :, :][:n].all() or not bits[x.POLICY, :n, 4:].all():
        raise ValueError("invalid ties or unavailable choice head")
    return members, bits[:, :n]


def anchor(raw, out):
    old = r.r.arrays(out / "preview.npz")
    wide = r.r.arrays(out / "forecast-fresh.npz")
    for name, ref in [("held", old), ("wide", wide)]:
        sizes = raw[name + "_sizes"]
        offered = raw[name + "_original"]
        for field in ("owner", "population", "panel", "time"):
            source = "t" if field == "time" and name == "wide" else field
            if not np.array_equal(raw[field], ref[source]):
                raise ValueError("unmatched owner")
        idx = np.concatenate(
            [start + np.arange(n) for start, n in zip(sizes.cumsum() - sizes, offered, strict=True)]
        )
        truth = raw[name + "_truth"][idx]
        native = raw["native"]
        if name == "wide":
            truth = truth[:, d.TARGET]
            native = native[:, d.TARGET]
        if (
            not np.array_equal(ref["truth"], truth)
            or not np.array_equal(ref["native"], native)
            or not np.array_equal(ref["sizes"] if name == "held" else ref["limits"][:, -1], offered)
        ):
            raise ValueError("mismatched menus or outcomes")


def selected(candidates, targets):
    """Uniform mass on all exact ties. Last axis selects the physical question."""
    weights = candidates.astype(float)
    sizes = weights.sum(1, keepdims=True)
    if np.any(sizes == 0):
        raise ValueError("no maximizing program")
    weights /= sizes
    return (weights * targets[None]).sum(1), weights


def changes(support):
    first, second = [], []
    for high, low in VERSUS:
        for key in p.names():
            first.append(x.NAMES.index(high + "/" + key))
            second.append(x.NAMES.index(low + "/" + key))
    points = np.abs(support[first] - support[second]).sum(1) / 2
    return points.reshape(len(VERSUS), len(p.names()), x.Q)


def ceiling(codes, truth):
    """Best attainable menu mean within exact feature classes, one fit per row."""
    width = int(codes.max()) + 1
    at = (np.arange(len(codes))[:, None], codes)
    counts = np.zeros((len(codes), width), int)
    np.add.at(counts, at, 1)
    totals = np.zeros((*counts.shape, truth.shape[1]))
    np.add.at(totals, at, truth * x.SIGN)
    totals /= np.maximum(counts[..., None], 1)
    totals[counts == 0] = -np.inf
    return totals.max(1) * x.SIGN, (counts > 0).sum(1)


def contributions(raw, members, top):
    answers = np.vstack([raw[k + "_truth"] for k in p.SPLITS])
    rules = p.reference(np.vstack([raw[k + "_rule"] for k in p.SPLITS]))
    offset = 0
    result = []
    for i, c in enumerate(members):
        values = answers[c.rows]
        truth = values[:, p.INDEX]
        direct = rules[c.rows] * x.SIGN
        end = offset + len(truth)
        support = top[:, offset:end]
        if not np.array_equal(support[1], direct == direct.max(0)):
            raise ValueError("public comparator changed")
        achieved, weights = selected(support, truth)
        expected = raw["expected"][i]
        if np.any(expected > truth[:, :4].max(0) + 1e-7) or np.any(
            expected < truth[:, :4].min(0) - 1e-7
        ):
            raise ValueError("probability average outside the actual range")
        effects = values[:, AUX_ID]
        chosen = np.stack([weights[:, :, q] @ effects for q in (0, 1)], axis=1)
        upper, unique = ceiling(raw["classes"][:, c.rows], truth)
        higher = np.maximum(achieved[x.POLICY, :4], expected)
        if (higher > upper[:, :4] + 1e-6).any() or ((achieved[COST] - upper) * x.SIGN > 1e-6).any():
            raise ValueError("realized return exceeds equal-score bound")
        maximum = (truth * x.SIGN).max(0) * x.SIGN
        best = (np.abs(truth - maximum) <= 1e-7).astype(float)
        result.append(
            dict(
                best=maximum,
                span=np.ptp(truth, axis=0),
                native=raw["native"][c.opening, list(p.INDEX)],
                achieved=achieved,
                effects=chosen,
                ceiling=upper,
                separated=unique / len(truth),
                indistinguishable=(unique[:, None] == 1) & (np.ptp(truth, axis=0) > 1e-7),
                ties=(support.sum(1) > 1).astype(float),
                hit=(weights * best).sum(1),
                top_variation=changes(weights),
            )
        )
        offset = end
    if offset != top.shape[1]:
        raise ValueError("unbound scores")
    return dict(
        **{k: np.stack([v[k] for v in result]) for k in result[0]},
        mae=raw["mae"],
        sample=raw["expected"],
    )


def weights(openings):
    _, idx, counts = np.unique(openings, return_inverse=True, return_counts=True)
    if len(counts) == 0:
        raise ValueError("empty comparison")
    return 1 / counts[idx] / len(counts)


def aggregate(cases, terms, index, *, full=False):
    # Each question has a fixed denominator, including cases with no
    # outcome spread. Count distinguishable cases separately.
    rows = [cases[i] for i in index]
    opening = np.array([row.opening for row in rows])
    w = weights(opening)

    def average(value):
        return np.tensordot(w, value[index], axes=1).round(8).tolist()

    coverage = terms["span"][index] > 1e-7
    result = dict(
        openings=len(set(opening)),
        decisions=len(rows),
        alternatives=sum(len(z.rows) for z in rows),
        changing=coverage.sum(0).tolist(),
        changing_openings=[len(set(opening[column])) for column in coverage.T],
        **{
            k: average(terms[k])
            for k in ("best", "span", "native", "achieved", "sample", "mae", "ceiling", "separated")
        },
    )
    if full:
        result.update({k: average(terms[k]) for k in ("ties", "hit", "top_variation", "effects")})
        result["indistinguishable"] = terms["indistinguishable"][index].sum(0).tolist()
        active = []
        for q, mask in enumerate(coverage.T):
            if mask.any():
                mass = weights(opening[mask])
                active.append((mass @ terms["hit"][index[mask], :, q]).round(8).tolist())
            else:
                active.append(None)
        result["active_hit"] = active
    return result


def report(raw):
    cases, bits = check(raw)
    truth = np.vstack([raw[k + "_truth"][:, p.INDEX] for k in p.SPLITS])
    precision = x.precision.check(raw, cases, truth, x.layout(raw)[1], x.POLICY, x.SIGN)
    terms = contributions(raw, cases, bits)
    # Measure the contradiction which prompted the precision audit, using
    # the original scores' maximizing sets in the same restricted menus.
    uncoupled = np.unpackbits(raw["actual_top"][x.POLICY, :, :4], axis=1)
    offset = 0
    for row, bound in zip(cases, terms["ceiling"], strict=True):
        end = offset + len(row.rows)
        outcome, _ = selected(uncoupled[:, offset:end], truth[row.rows, :4])
        section = precision["tasks"][row.task]
        section["original_above_bound"] = section.get("original_above_bound", 0) + int(
            (outcome > bound[:, :4] + 1e-6).sum()
        )
        offset = end
    labels = np.array([row.task for row in cases])
    idx = np.array([row.opening for row in cases])
    keys = np.array([int(json.loads(v).get("economy", -1)) for v in raw["groups"]])
    panels = raw["panel"][idx]
    mobile = keys[idx] >= 0
    maps = np.isin(panels, p.data.m.ld.SHAPES)
    subgroups = dict(
        unserved=keys[idx] == 0,
        enabled=keys[idx] == 1,
        Archipelagos=panels == "Archipelagos",
    )
    groups = {}
    for task in sorted(set(labels)):
        all_rows = labels == task
        sections = dict(subgroups)
        if task in ("original", "wide"):
            sections.update(towns=~maps, maps=maps, later=maps & ~mobile, early=mobile)
        else:
            sections.update({f"at_{k}": raw["time"][idx] == k for k in p.data.m.AGES})
        groups[task] = dict(all=aggregate(cases, terms, np.flatnonzero(all_rows), full=True))
        for name, mask in sections.items():
            if (mask & all_rows).any():
                groups[task][name] = aggregate(cases, terms, np.flatnonzero(mask & all_rows))
    return dict(
        names=list(x.NAMES),
        forecasters=np.array(x.NAMES)[~x.POLICY].tolist(),
        policies=np.array(x.NAMES)[x.POLICY].tolist(),
        questions=list(p.FIELDS),
        effects=list(AUX),
        versus=[list(t) for t in VERSUS],
        paired_methods=list(p.names()),
        coverage=json.loads(str(raw["manifest"]))["coverage"],
        precision=precision,
        groups=groups,
    )


def replay(out):
    raw = p.data.read(out, KEY)
    anchor(raw, out)
    counts = report(raw)
    counts["source"] = {
        q: r.checksum(out / q) for q in (KEY + ".npz", "preview.npz", "forecast-fresh.npz")
    }
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=r.r.OUTPUT)
    args = parser.parse_args()
    r.r.write(args.out / (KEY + ".json"), replay(args.out))
