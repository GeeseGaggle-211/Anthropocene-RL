"""Replay equivalent forecasts at one editable head of a frozen direct action."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import target_data as d
from .landscape_report import checksum

r = d.r
c = d.c
F = r.J
Q = np.array(d.d.CHARGES)
PHYSICAL = (
    "missing_units",
    "retained_count",
    "missing_share",
    "retained_share",
    "imports",
    "wood_paid",
    "total_missing",
    "later_animals",
    "utility",
)
COMPARISON = (
    "gain",
    "loss",
    "better",
    "worse",
    "changed",
    "new_fraction",
    "coarse_loss",
    "expanded_gain",
)
NAMES = ("submitted", "unset", "best_coarse", "best_tested", "native")


def weights(bits, slots):
    win = (bits[..., None] & d.BITS[: slots.shape[-1]]) != 0
    n = win.sum(-1, keepdims=True)
    if (
        (n == 0).any()
        or (win & ~d.unique(slots)[..., None, :]).any()
        or (bits >= 2 ** slots.shape[-1]).any()
    ):
        raise ValueError("action outside its own choice set or duplicate tie")
    return win / n


def validate(x, n=c.f.ROOTS):
    starts = n * 3
    sizes = x["sizes"]
    where = x["slots"]
    total = sizes.sum()
    names = x["selectors"]
    h = len(x["actors"])
    expected = (len(names), starts, h, len(Q))
    if (
        tuple(x["actors"]) != c.ACTORS
        or tuple(x["targets"]) != c.TARGETS
        or tuple(x["fields"]) != d.d.FIELDS
        or not np.array_equal(x["charges"], Q)
        or sizes.shape != (starts,)
        or (sizes <= 0).any()
        or where.shape != (starts, h, len(c.TARGETS))
        or len(set(names)) != len(names)
        or any(x[k].shape != expected for k in ("fine", "coarse"))
        or x["by_ask"].shape != (total, 2, len(F))
        or x["native_ask"].shape != (starts, 2, len(F))
        or not np.isfinite(x["by_ask"]).all()
        or not np.isfinite(x["native_ask"]).all()
        or not np.allclose(x["stock"], np.tile(c.f.STOCK, n), atol=1e-6, rtol=1e-6)
        or not np.array_equal(x["which"] != -2, x["taken"])
        or not (x["need"] > 0).all()
        or not (x["animals"] >= 8).all()
    ):
        raise ValueError("invalid order comparison")
    for t, arr in enumerate(where):
        lower = sizes[:t].sum()
        if not np.array_equal(np.unique(arr), np.arange(lower, lower + sizes[t])):
            raise ValueError("crossed opening or incomplete alternatives")
        actual = x["which"][arr]
        active = x["taken"][arr[:, 0]]
        if (
            (actual[~active] != -2).any()
            or (actual[active, 1] != -1).any()
            or not (actual[active, 2:] == np.arange(9) * x["animals"][t] // 8).all()
        ):
            raise ValueError("changed herd grid")
    for side in ("by_ask", "native_ask"):
        y = x[side]
        if not np.array_equal(y[:, 0, :11], y[:, 1, :11]) or not np.array_equal(
            y[:, 0, 19:], y[:, 1, 19:]
        ):
            raise ValueError("anticipatory response")


def physical(y, need, animals, wood):
    gap = y[..., F["gap"]]
    retained = y[..., F["animals"]]
    return np.stack(
        (
            gap * need,
            retained * animals,
            gap,
            retained,
            y[..., F["imports"]] * need,
            y[..., F["wood"]] * wood,
            y[..., F["total_gap"]] * need,
            y[..., F["second_animals"]] * animals,
        ),
        -1,
    )


def value(x):
    return -x[..., 2] + Q * x[..., 3]


def format_stats(z):
    return np.asarray(z).round(7).tolist()


def table(x):
    ids = x["slots"].reshape(-1, len(c.TARGETS))
    short = ids[:, list(c.COARSE)]
    y = x["by_ask"].mean(1)
    owner = np.repeat(np.arange(len(x["sizes"])), x["sizes"])
    opening = np.repeat(np.arange(len(x["sizes"])), len(c.ACTORS))
    actors = np.tile(x["actors"], len(x["sizes"]))
    active = x["taken"][ids[:, 0]]

    def measures(data, who):
        return physical(data, *(x[k][who] for k in ("need", "animals", "wood")))

    full = measures(y, owner)
    tested = full[ids]
    exact = r.score(y)

    def choose(z, idx=ids):
        return np.einsum("bhk,bkm->bhm", z, full[idx])

    def replicate(v):
        return np.broadcast_to(v[:, None, :], (len(v), len(Q), v.shape[-1]))

    original = replicate(tested[:, 0])
    fixed = dict(
        submitted=original,
        unset=replicate(tested[:, 1]),
        best_coarse=choose(weights(d.pick(exact, short), short), short),
        best_tested=choose(weights(d.pick(exact, ids), ids)),
        native=replicate(measures(x["native_ask"].mean(1)[opening], opening)),
    )
    actual = value(original)
    ceiling = value(fixed["best_tested"])
    partial = value(fixed["best_coarse"])
    if (partial - actual < -1e-10).any() or (ceiling - partial < -1e-10).any():
        raise ValueError("lost a feasible target")
    stock = opening % 3
    mixed = x["mixed"][opening]
    masks = dict(
        all=np.ones(len(active), bool),
        active=active,
        low=stock == 0,
        middle=stock == 1,
        ample=stock == 2,
        mixed=mixed,
        mixed_low=mixed & (stock == 0),
        above=x["which"][ids[:, 0]] > x["animals"][opening],
        original_unset=x["which"][ids[:, 0]] == -1,
        within=active
        & (x["which"][ids[:, 0]] >= 0)
        & (x["which"][ids[:, 0]] <= x["animals"][opening]),
    )
    masks = {k: q for k, q in masks.items() if q.any()}
    extra = ~(ids[:, :, None] == short[:, None, :]).any(-1)
    food_only = tested[:, :, 2].min(1)

    def totals(mask):
        def minimum(include):
            return round(float(food_only[include].mean()), 7) if include.any() else None

        return dict(
            draws=int(mask.sum()),
            active=int(active[mask].sum()),
            least_missing=dict(
                all=minimum(mask),
                editable=minimum(mask & active),
                inactive=minimum(mask & ~active),
            ),
            above_opening=int(((x["which"][ids[:, 0]] > x["animals"][opening]) & mask).sum()),
            useful=int((((ceiling - actual) > 1e-7).any(1) & mask).sum()),
            fixed={
                name: format_stats(np.concatenate([v, value(v)[..., None]], -1)[mask].mean(0))
                for name, v in fixed.items()
            },
        )

    groups = {k: dict(**totals(mask), selected={}) for k, mask in masks.items()}

    def label(name):
        return name[:-3] if name.endswith(("_73", "_79")) else name

    families = {label(a) for a in actors}
    by_family = {k: np.array([label(a) == k for a in actors]) for k in sorted(families)}
    own = {
        k: {
            v: dict(**totals(mask & z), selected={})
            for v, z in masks.items()
            if v in ("all", "low", "ample") and (mask & z).any()
        }
        for k, mask in by_family.items()
    }
    selector_rows = {}
    for name, fine, coarse in zip(x["selectors"], x["fine"], x["coarse"], strict=True):
        selector_rows.setdefault(label(name), []).append(
            (str(name), fine.reshape(-1, len(Q)), coarse.reshape(-1, len(Q)))
        )

    def evaluate(fine, coarse):
        w = weights(fine, ids)
        z = choose(w)
        s = value(z)
        limited = value(choose(weights(coarse, short), short))
        if (s - ceiling > 1e-7).any() or (limited - partial > 1e-7).any():
            raise ValueError("impossible target gain")
        dif = s - actual
        interactions = np.stack(
            [
                dif,
                ceiling - s,
                dif > 1e-7,
                dif < -1e-7,
                1 - w[..., 0],
                np.einsum("bhk,bk->bh", w, extra),
                partial - limited,
                s - limited,
            ],
            -1,
        )
        return np.concatenate([z, s[..., None], interactions], -1)

    checks = {}
    for k, variants in selector_rows.items():
        if len(variants) == 2:
            pair = {name[-2:]: [a, b] for name, a, b in variants}
            if sorted(pair) != ["73", "79"]:
                raise ValueError("missing predictor seed")
            take = np.array([name.endswith("_73") for name in actors])[:, None]
            params = [np.where(take, u, v) for u, v in zip(pair["73"], pair["79"], strict=True)]
        elif len(variants) == 1 and variants[0][0] == k:
            params = variants[0][1:]
        else:
            raise ValueError("incomplete controller")
        z = evaluate(*params)
        if k.endswith(("_cost", "_policy")) or k in ("rough", "trees_preview"):
            # Average the charge-.25 gain by founding opening, keeping the
            # original draws coupled. Separate diagnostics for each start.
            gain = z[:, 1, len(PHYSICAL)].reshape(-1, 3, len(c.ACTORS))[:, 0]
            checks[k] = dict(
                starts=format_stats(gain.reshape(len(gain), -1, 2).mean((0, 1))),
                roots=[int((gain.mean(1) * sign > 1e-7).sum()) for sign in (1, -1)],
            )
        for g, mask in masks.items():
            groups[g]["selected"][k] = format_stats(z[mask].mean(0))
        for family, rows in own.items():
            for g, doc in rows.items():
                doc["selected"][k] = format_stats(z[by_family[family] & masks[g]].mean(0))
    return dict(
        questions=Q.tolist(),
        fields=list(PHYSICAL),
        extra=list(COMPARISON),
        quantities=len(y),
        openings=len(x["sizes"]),
        groups=groups,
        proposers=own,
        low_gain=checks,
    )


def report(x, n=c.f.ROOTS):
    validate(x, n)
    return table(x)


def summary(doc):
    """Archive the main comparisons. report(arrays(...)) expands every conditioning set."""
    return dict(
        **{k: doc[k] for k in doc if k not in ("groups", "proposers")},
        groups={
            k: v if k in ("low", "all") else {n: r for n, r in v.items() if n != "selected"}
            for k, v in doc["groups"].items()
        },
        proposers={
            k: dict(
                low=dict(
                    **{n: r for n, r in v["low"].items() if n != "selected"},
                    selected={
                        n: r
                        for n, r in v["low"]["selected"].items()
                        if n in ("rough", "trees_preview")
                        or (
                            n.endswith(("_preview_cost", "_outlook_cost"))
                            and not n.startswith("common_")
                        )
                    },
                )
            )
            for k, v in doc["proposers"].items()
        },
    )


def run(path, out):
    a = r.r.arrays(path / "selected.npz")
    if str(a["reference"]) != checksum(out / "relief.npz"):
        raise ValueError("changed herd benchmark")
    result = report(a)
    with (out / "target-transfer.npz").open("xb") as f:
        np.savez_compressed(f, **a)
    r.r.write(out / "target-transfer.json", summary(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
