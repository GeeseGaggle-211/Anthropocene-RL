"""Measure which forecast outputs change the expected consequence of a policy draw."""

from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from . import forecast_decisions as f

p, fresh = f.study, f.fresh
d, r = p.d, f.q.r
KEY = "forecast-sources"
TERMS = ("own_level", "own_difference", "other_levels", "other_differences")
PATHS = tuple(permutations(range(4)))
MASK = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)
SOURCES = ("preview.npz", "forecast-fresh.npz", "forecast-decisions.json")
RUNS = tuple(f"{a}_linked_{s}" for a, s in f.PAIRS)


def split(level, cost, weights, targets):
    """Separate four contributions to each logit, using internal prediction units."""
    if (
        level.ndim != 2
        or level.shape != cost.shape
        or weights.shape != (len(targets), level.shape[1] * 2)
        or min(targets) < 0
        or max(targets) >= level.shape[1]
    ):
        raise ValueError("invalid physical forecast layout")
    own, remaining = [], []
    for features, part in zip((level, cost), weights.chunk(2, 1), strict=True):
        diagonal = features[:, targets] * part[torch.arange(len(targets)), targets]
        own.append(diagonal)
        remaining.append(features @ part.T - diagonal)
    return torch.stack([*own, *remaining])


def scores(raw, mode, head="policy"):
    lookup = raw["names"].tolist()
    return np.stack([raw["score"][lookup.index(f"{a}_{mode}_{head}_{s}")] for a, s in f.PAIRS])


@torch.inference_mode()
def extract(path, inputs, raw, take, capture=None):
    result, coefficients = [], []
    for j, ((arm, seed), key) in enumerate(zip(f.PAIRS, RUNS, strict=True)):
        model, _ = p.restore(path, key, inputs["source"])
        features, *_ = p.representations(inputs, p.key(arm, seed), "linked")
        a, b, linked = model(features)
        layer = model.returns.weight
        parts = split(a, b, layer, d.TARGET)
        model.use_link = False
        muted = model(features)[2]
        for variant, kind, check in (
            ("linked", "policy", linked),
            ("muted", "policy", muted),
            ("linked", "absolute", (a * model.scale + model.level)[:, d.TARGET]),
            ("linked", "cost", (b * model.cost_scale)[:, d.TARGET]),
        ):
            np.testing.assert_array_equal(check.numpy()[take], scores(raw, variant, kind)[j])
        own = torch.stack([w[torch.arange(len(d.TARGET)), d.TARGET] for w in layer.chunk(2, 1)])
        mu, sd = model.level[list(d.TARGET)], model.scale[list(d.TARGET)]
        coefficients.append(
            torch.stack(
                [own[0] / sd, -mu * own[0] / sd, own[1] / model.cost_scale[list(d.TARGET)]]
            ).numpy()
        )
        result.append(parts.numpy()[:, take])
        if capture is not None:
            capture.append((a.numpy()[take], b.numpy()[take], layer.numpy()))
    return np.stack(result), np.stack(coefficients)


def generate(path, out, edits, held, capture=None):
    root = path.parent / "reviewed"
    archives = [json.loads((out / (k + ".json")).read_text())["sha256"] for k in f.SOURCES]
    for file in [root / "held.npz", *(root / (k + ".pt") for k in RUNS)]:
        digest = fresh.checksum(file)
        if digest != archives[0][file.name] or (
            file.suffix == ".pt" and digest != archives[1][file.name]
        ):
            raise ValueError("different forecast adapter or evaluation inputs")
    rows = p.load(root, True)
    for k in ("panel", "time", "owner", "sizes", "truth"):
        np.testing.assert_array_equal(rows[k], edits[k])
    edit, factor = extract(root, rows, edits, slice(None), capture)
    print("verified edited programs", edit.shape, flush=True)
    del rows
    actors, spec = d.controllers(root)
    public, details = fresh.assemble(path, actors, spec)
    for k, v in details.items():
        np.testing.assert_array_equal(held[k], v)
    keep = np.concatenate(
        [np.arange(n) < m for n, m in zip(public["sizes"], held["limits"][:, -1], strict=True)]
    )
    wide, again = extract(root, public, held, keep, capture)
    np.testing.assert_array_equal(factor, again)
    print("verified fresh programs", wide.shape, flush=True)
    return dict(
        edits=edit,
        wide=wide,
        factors=factor,
        pairs=np.array(f.PAIR_NAMES),
        goals=np.array(f.GOALS),
        terms=np.array(TERMS),
    )


def rotations(n, random):
    perm = random.permutation(n)
    if n == 1:
        return perm[None, :]
    # Conjugate each cyclic shift by one permutation. Shapes are (n-1, n).
    shifts = np.arange(1, n)[:, None]
    return perm[(np.argsort(perm)[None, :] + shifts) % n]


def paths(values):
    if values.shape[0] != 16:
        raise ValueError("need all sixteen combinations")
    increments = np.zeros((4, *values.shape[1:]))
    for order in PATHS:
        before = 0
        for j in order:
            after = before + (1 << j)
            increments[j] += values[after] - values[before]
            before = after
    increments /= len(PATHS)
    np.testing.assert_allclose(increments.sum(0), values[-1] - values[0], atol=1e-10)
    return increments


def value(outcome, logits):
    return (f.softmax(logits.swapaxes(-1, -2)).swapaxes(-1, -2) * outcome).sum(-2)


def one(y, muted, full, parts, random):
    if (
        not len(y)
        or y.shape != muted.shape[1:]
        or full.shape != muted.shape
        or parts.shape != (len(muted), 4, *y.shape)
        or any(not np.isfinite(v).all() for v in (y, muted, full, parts))
    ):
        raise ValueError("incorrect components or programs")
    scores = np.einsum("st,btnq->sbnq", MASK, parts) + muted
    # The production of logits in float32 adds the two branches in one matmul.
    np.testing.assert_allclose(scores[-1], full, atol=2e-5, rtol=2e-5)
    scores[-1] = full
    results = value(y, scores)
    rotated = (full - muted)[:, rotations(len(y), random), :]
    mismatch = value(y, muted[:, None, :, :] + rotated).mean(1)
    return dict(
        gain=results[-1] - results[0],
        contribution=paths(results),
        own=results[3] - results[0],
        others=results[12] - results[0],
        level=results[5] - results[0],
        difference=results[10] - results[0],
        shuffled=mismatch - results[0],
    )


def verify(raw, parts, factors):
    if parts.shape != (len(f.PAIRS), 4, len(raw["truth"]), len(f.GOALS)) or factors.shape != (
        len(f.PAIRS),
        3,
        len(f.GOALS),
    ):
        raise ValueError("incorrect physical layout")
    level = scores(raw, "linked", "absolute") * factors[:, 0, None, :] + factors[:, 1, None, :]
    diff = scores(raw, "linked", "cost") * factors[:, 2, None, :]
    np.testing.assert_allclose(level, parts[:, 0], atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(diff, parts[:, 1], atol=2e-5, rtol=2e-5)
    return scores(raw, "muted").astype(float), scores(raw, "linked").astype(float)


def analyze(outcomes, logits, parts, sizes, groups, population, prior):
    if sum(sizes) != len(outcomes) or (sizes <= 0).any():
        raise ValueError("unexpected width")
    rng = np.random.default_rng(73)
    rows = []
    muted, full = logits
    i = 0
    for n in sizes:
        k = slice(i, i + n)
        rows.append(one(outcomes[k].astype(float), muted[:, k], full[:, k], parts[:, :, k], rng))
        i += n
    measures = {name: np.stack([v[name] for v in rows]) for name in rows[0]}
    result = {}
    for panel in (*f.PANELS, "weighted"):
        mask = groups["all" if panel == "weighted" else panel]
        weights = population[mask] if panel == "weighted" else None
        table = {
            k: np.average(v[mask], axis=0, weights=weights).round(10).tolist()
            for k, v in measures.items()
        }
        np.testing.assert_allclose(table["gain"], prior[panel]["gain"], atol=1e-9)
        result[panel] = table
    return result


def report(data, edits, fresh_data, prior):
    f.q.check(edits)
    fresh.validate(fresh_data)
    if (
        tuple(data["goals"]) != f.GOALS
        or tuple(data["terms"]) != TERMS
        or tuple(data["pairs"]) != f.PAIR_NAMES
        or tuple(prior["pairs"]) != f.PAIR_NAMES
        or tuple(prior["goals"]) != f.GOALS
    ):
        raise ValueError("incorrect term assignment")
    groups, pop = f.q.regimes(edits), edits["population"]
    for x, y in (
        ("panel", "panel"),
        ("time", "t"),
        ("owner", "owner"),
        ("population", "population"),
    ):
        np.testing.assert_array_equal(edits[x], fresh_data[y])
    old = prior["menus"]
    logits = verify(edits, data["edits"], data["factors"])
    results = {
        "edits": analyze(
            edits["truth"][:, d.TARGET],
            logits,
            data["edits"],
            edits["sizes"],
            groups,
            pop,
            old["edits"],
        )
    }
    logits = verify(fresh_data, data["wide"], data["factors"])
    width = fresh_data["limits"][:, -1]
    pos = np.arange(sum(width)) - np.repeat(width.cumsum() - width, width)
    for key, counts in zip(fresh.c.LEVELS, fresh_data["limits"].T, strict=True):
        take = pos < np.repeat(counts, width)
        results[key] = analyze(
            fresh_data["truth"][take],
            tuple(t[:, take] for t in logits),
            data["wide"][:, :, take],
            counts,
            groups,
            pop,
            old[key],
        )
    return dict(terms=list(TERMS), pairs=list(f.PAIR_NAMES), goals=list(f.GOALS), menus=results)


def run(path, out):
    files = [out / name for name in SOURCES]
    edits, held = [r.arrays(q) for q in files[:2]]
    data = generate(path, out, edits, held)
    save(data, edits, held, out)


def save(data, edits, held, out):
    files = [out / name for name in SOURCES]
    doc = report(data, edits, held, json.loads(files[-1].read_text()))
    with (out / (KEY + ".npz")).open("xb") as file:
        np.savez_compressed(file, **data)
    r.write(out / (KEY + ".json"), dict(**doc, sha256={k.name: fresh.checksum(k) for k in files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(a.path, a.out)
