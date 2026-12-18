"""Frozen program scores and public return interventions, with no model fitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("evidence/three-graph-elder/opportunity")
FILES = ("supplies", "priority", "services")
EPS = 1e-9
SCRIPTS = ("compete", "ahead", "divide")


def get(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def require(value, msg):
    if not value:
        raise ValueError(msg)


def summary(rows, labels, groups):
    # A fit makes its own decisions. Averaging the forecasts would create a new ensemble.
    require(len(set(labels)) == len(labels), "duplicate models")
    pooled = {}
    for i, name in enumerate(labels):
        stem, _, suffix = name.rpartition("_")
        pooled.setdefault(stem if suffix in ("73", "79") else name, []).append(i)
    for key, indices in pooled.items():
        expected = [key] if len(indices) == 1 else [key + "_73", key + "_79"]
        require(sorted(labels[j] for j in indices) == expected, "unmatched replicas")
    keys = list(rows[0])
    table = np.stack([[r[k] for k in keys] for r in rows]).astype(float)
    require(table.shape == (len(rows), len(keys), len(labels)), "wrong measurement shape")
    require(np.isfinite(table).all(), "invalid measurement")

    def entry(x):
        return dict(zip(keys, x.round(8).tolist(), strict=True))

    out = {}
    for name, (mask, weights) in groups.items():
        require(mask.any() and min(weights) > 0, "empty comparison")
        v = np.average(table[mask], axis=0, weights=weights[mask]).T
        out[name] = dict(
            n=int(mask.sum()),
            weight=int(weights[mask].sum()),
            mean={k: entry(v[ix].mean(0)) for k, ix in pooled.items()},
        )
        if name in ("all", "person"):
            out[name]["individual"] = {k: entry(v[i]) for i, k in enumerate(labels)}
    return out


def mixture(score):
    require(np.isfinite(score).all(), "invalid score")
    top = score >= score.max(-1, keepdims=True) - EPS
    return top / top.sum(-1, keepdims=True)


def material(q, rival, stock):
    require(min(q, rival) >= 0 and stock >= -1e-10, "invalid public quantity")
    return np.clip((rival - stock) / q, 0, 1) if q else 0.0


def corrected(s, indices, charge):
    # Relative to the same public order with the rival placed after the objective.
    # Preserve the learned difference when the alternative also changes employment.
    a, b, c = indices
    require(a != b and b != c, "invalid priority twins")
    answer = s.copy()
    answer[:, a] = s[:, b] - charge
    answer[:, c] = answer[:, a] + (s[:, c] - s[:, a])
    return answer


def growth(scores, y, slots):
    """Evaluate every union of five families after prediction on the full menu."""
    groups = [[8], [9], [10, 11], [12], [13, 14, 15]]
    loss, realized = [], []
    for mask in range(32):
        active = [j for k, family in enumerate(groups) if mask & 1 << k for j in family]
        ids = np.unique(slots[[*range(8), *active]])
        chosen = mixture(scores[:, ids]) @ y[ids]
        loss.append(y[ids].max() - chosen)
        realized.append(chosen)
    stats = dict(core=realized[0], core_loss=loss[0], full=realized[-1], gap=loss[-1])
    increments = []
    for i, k in enumerate(("reverse", "excess", "crew", "food", "rival")):
        bit = 1 << i
        delta = sum(
            (loss[m + bit] - loss[m]) / (5 * math.comb(4, m.bit_count()))
            for m in range(32)
            if not m & bit
        )
        increments.append(delta)
        stats["loss_" + k] = delta
        stats["alone_" + k] = realized[bit]
        stats["omit_" + k] = realized[31 - bit]
    np.testing.assert_allclose(sum(increments), loss[-1] - loss[0], atol=1e-8)
    return stats


def supply(raw, public):
    required = np.stack(
        [raw["panel"], raw["time"].astype(str), raw["owner"].astype(str), raw["focus"]], axis=1
    )
    np.testing.assert_array_equal(required, public["pairs"][:, :4])
    require(public["features"].shape == (len(required), 3), "wrong resource panel")
    require(np.isfinite(public["features"]).all(), "invalid exposure")
    slots = [f"cell{i}" for i in range(8)] + ["reversed", "excess", "low", "high", "food", *SCRIPTS]
    require(list(raw["slots"]) == slots, "supply schema mismatch")
    fields = list(raw["fields"])
    cols = [fields.index(k) for k in ("fill", "first_food", "people", "shortfall", "trades")]
    sizes = raw["sizes"]
    n, total = len(sizes), int(sizes.sum())
    labels = raw["policies"].tolist()
    require(raw["truth"].shape == (total, len(fields)), "supply shape")
    require(raw["forecasts"].shape == (len(labels), total, 3), "forecast shape")
    require(raw["action"].shape == (n, 16), "lost variants")
    rows, ledger = [], []
    methods = [*labels, "uniform"]
    for i, start in enumerate(sizes.cumsum() - sizes):
        ix = slice(start, start + sizes[i])
        slots = raw["action"][i]
        np.testing.assert_array_equal(np.unique(slots), np.arange(sizes[i]))
        a, b, c = slots[-3:]
        require(len({a, b, slots[7]}) == 3, "unmatched reference")
        scores = raw["forecasts"][:, ix, 0].astype(float)
        s = np.vstack([scores, np.zeros(sizes[i])])
        outcome = raw["truth"][ix][:, cols].astype(float)
        y = outcome[:, 0]
        original = mixture(s)
        result = growth(s, y, slots)
        fixed = np.ones(len(methods))
        result.update(
            rival_top=(s[:, slots[-3:]].max(1) > s[:, slots[:-3]].max(1) + EPS),
            rival_forecast=s[:, a] - s[:, slots[7]],
            rival_change=fixed * (y[a] - y[slots[7]]),
            swap_response=abs(s[:, b] - s[:, a]),
            fixed_ahead=fixed * y[b],
            fixed_high=fixed * y[slots[11]],
            best=fixed * y.max(),
            food_ahead=fixed * outcome[b, 1],
            food_high=fixed * outcome[slots[11], 1],
            ahead_effect=fixed * abs(y[b] - y[slots[7]]),
        )
        d = material(*public["features"][i])
        coarse = np.floor(4 * d + 0.5) / 4
        observed = y[b] - y[a]
        ledger.append((d, observed, y.max()))
        offers = dict(
            raw=s,
            zero=corrected(s, (a, b, c), 0),
            constant=corrected(s, (a, b, c), 1),
            positive=corrected(s, (a, b, c), float(coarse > 0)),
            rough=corrected(s, (a, b, c), coarse),
            continuous=corrected(s, (a, b, c), d),
            oracle_swap=corrected(s, (a, b, c), observed),
        )
        for k, score in offers.items():
            weights = mixture(score)
            value = weights @ outcome
            for j, name in enumerate(("fill", "first_food", "people", "shortfall", "trades")):
                result[f"{k}_{name}"] = value[:, j]
            result[k + "_near"] = weights @ (y >= 0.9 * y.max() - 1e-6)
        for k in ("raw", "zero", "positive", "constant"):
            before, after = mixture(offers[k]), mixture(offers["rough"])
            gain = (after - before) @ y
            result[k + "_improved"] = gain > 0.05
            result[k + "_worse"] = gain < -0.05
            result[k + "_changed"] = np.max(abs(after - before), 1) > EPS
            result[k + "_to_divide"] = after[:, c] > before[:, c] + EPS
            result[k + "_from_divide"] = after[:, c] < before[:, c] - EPS
            result[k + "_tie_to_win"] = ((before > 0).sum(1) > 1) & ((after > 0).sum(1) == 1)
        np.testing.assert_allclose(original @ y, result["full"])
        rows.append(result)
    d, change, best = np.array(ledger).T
    ones = np.ones(n)
    shared = (public["features"][:, :2] > 0).all(1)
    sub = dict(
        all=ones.astype(bool),
        reachable=best > 1e-6,
        shared=shared,
        other=~shared,
        material_change=change > 0.05,
        rest=change <= 0.05,
    )
    sub.update({k: raw["panel"] == k for k in np.unique(raw["panel"])})
    return dict(
        orders=total,
        material_mae=round(float(abs(change - d).mean()), 8),
        groups=summary(rows, methods, {k: (mask, ones) for k, mask in sub.items()}),
    )


def terms(value):
    """Balanced projection on staffing, sanitation and civic requests in script order."""
    x = value.reshape(-1, 5, 2, 2)
    center = x.mean((1, 2, 3), keepdims=True)
    effects = []
    for j in (1, 2, 3):
        axes = tuple(k for k in (1, 2, 3) if k != j)
        effects.append(x.mean(axes, keepdims=True) - center)
    main = center + sum(effects)
    residual = x - main
    np.testing.assert_allclose(main + residual, x, atol=1e-10)
    np.testing.assert_allclose((main * residual).mean((1, 2, 3)), 0, atol=1e-9)
    return tuple(np.broadcast_to(v, x.shape).reshape(-1, 20) for v in [*effects, main, residual])


def projection(y, z, slots):
    """Replace components in first-population units. The replacements use labels."""
    _, ix, inverse = np.unique(slots, return_index=True, return_inverse=True)

    def choose(a):
        np.testing.assert_allclose(a, a[:, ix][:, inverse], atol=EPS, rtol=0)
        return mixture(a[:, ix])

    def loss(a):
        return y.max() - choose(a) @ y[ix]

    staff, sanitation, civic, main, residual = terms(y - z)
    approx = terms(z)[-2]
    true_main = terms(y)[-2]
    np.testing.assert_allclose(loss(z + main + residual), 0, atol=EPS)
    return dict(
        gap=loss(z),
        additive_only=loss(approx),
        oracle_additive_only=np.broadcast_to(loss(true_main), (len(z),)),
        replace_staff=loss(z + staff),
        replace_sanitation=loss(z + sanitation),
        replace_civic=loss(z + civic),
        replace_additive=loss(z + main),
        replace_residual=loss(z + residual),
        error_staff=np.mean(staff**2, 1),
        error_sanitation=np.mean(sanitation**2, 1),
        error_civic=np.mean(civic**2, 1),
        error_residual=np.mean(residual**2, 1),
    )


def services(raw):
    sizes = raw["sizes"]
    n, total = len(sizes), int(sizes.sum())
    labels = raw["policies"].tolist()
    expected = [f"{s}-{k}" for s in ("keep", "withdraw", "add", "half", "some") for k in range(4)]
    require(list(raw["slots"]) == ["empty", *expected], "staffing script order")
    require(raw["fields"][0] == "first_people" and raw["fields"][1] == "first_food", "targets")
    require(
        raw["scripts"].shape == (n, 21) and raw["score"].shape == (len(labels), total),
        "missing interventions",
    )
    require((raw["n"] > 0).all() and np.isfinite(raw["truth"]).all(), "bad demographic data")
    rows, counts = [], []
    for i, start in enumerate(sizes.cumsum() - sizes):
        block = slice(start, start + sizes[i])
        slots = raw["scripts"][i, 1:]
        require((slots >= 0).all() and (slots < sizes[i]).all(), "out of menu")
        y = raw["truth"][block, 0].astype(float)
        z = raw["score"][:, block].astype(float)
        np.testing.assert_array_equal(z.argmax(1), raw["picks"][:, i, 0])
        s = np.vstack([z, np.zeros(len(y))])
        result = projection(y[slots], s[:, slots], slots)
        result["whole_menu"] = mixture(s) @ y
        result["first_choice"] = y[s.argmax(1)]
        fixed = np.ones(len(s))
        result["best"] = fixed * y.max()
        result["grid_best"] = fixed * y[slots].max()
        result["native"] = fixed * raw["native"][i, 0]
        result["restricted"] = result["grid_best"] - result["gap"]
        raw_advice = raw["advice"][block][slots]
        econ = raw["economic"][block][slots] > 0
        require(np.isfinite(raw_advice).all(), "invalid advice")
        _, ix = np.unique(slots, return_index=True)
        result["outlook"] = fixed * (mixture(raw_advice[ix]) @ y[slots[ix]])
        result["actual_food"] = fixed * (
            mixture(raw["truth"][block, 1][slots[ix]].astype(float)) @ y[slots[ix]]
        )
        counts.append([len(ix), np.ptp(y[slots]), np.ptp(raw_advice), econ.any(), econ.all()])
        rows.append(result)
    distinct, span, delta, available, complete = np.array(counts).T
    w = np.ones(n)
    pop = raw["n"].astype(float)
    groups = dict(
        all=(w.astype(bool), w),
        person=(w.astype(bool), pop),
        material_change=(span > 0.01, pop),
        distinct=(distinct == 20, pop),
        measured=(complete > 0, pop),
    )
    groups.update({k: (raw["panel"] == k, pop) for k in np.unique(raw["panel"])})
    return dict(
        orders=total,
        people=int(pop.sum()),
        with_plan=int(available.sum()),
        full_coverage=int(complete.sum()),
        changed_outlook=int((delta > EPS).sum()),
        distinct=int(distinct.sum()),
        groups=summary(rows, [*labels, "uniform"], groups),
    )


def report(folder):
    raw = {k: get(folder / (k + ".npz")) for k in FILES}
    return dict(
        sha256={k: hashlib.sha256((folder / (k + ".npz")).read_bytes()).hexdigest() for k in FILES},
        supply=supply(raw["supplies"], raw["priority"]),
        services=services(raw["services"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    result = report(args.out)
    with (args.out / "return-audit.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
