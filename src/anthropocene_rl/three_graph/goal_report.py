"""Grade requested goals, hold-out mixtures and ranking away from the teacher catalog."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import goal_score as g
from . import opportunity_report as r

d = g.d
play = g.play
PRIMARY = (*d.TASKS, *g.SIDE)
META = ("panel", "regime", "time", "owner", "population", "view")
J = {name: i for i, name in enumerate((*PRIMARY, *g.LABOR, "staff_id"))}
TOL = 1e-7
CODES = np.stack([d.goal(k).numpy().astype(float) for k in d.QUERIES])
CODES /= CODES.sum(1, keepdims=True)
FRESH = (
    *(k + "/4" for k in g.redraw.q.KINDS),
    *g.redraw.q.PANELS,
    *(f"{k}_independent{i}" for k in g.redraw.q.PANELS for i in range(g.redraw.q.COUNT)),
)


def validate(menu, fresh, direct, old, repeat):
    for k in META:
        for item in (direct, fresh):
            np.testing.assert_array_equal(item[k], menu[k])
        if k != "view":
            np.testing.assert_array_equal(menu[k], old[k])
    np.testing.assert_array_equal(fresh["indices"], repeat["indices"])
    np.testing.assert_array_equal(fresh["counts"], repeat["counts"])
    np.testing.assert_array_equal(menu["counts"], old["sizes"])
    np.testing.assert_array_equal(fresh["training"], menu["training"])
    n = len(menu["panel"])
    if n != 384 or len(set(zip(menu["panel"], menu["time"], menu["owner"], strict=True))) != n:
        raise ValueError("wrong set of decisions")
    for raw in (menu, fresh, direct):
        total = raw["counts"].sum()
        if (
            raw["counts"].shape != (n,)
            or (raw["counts"] < 1).any()
            or tuple(raw["parts"]) != d.PARTS
            or not all(np.isfinite(t).all() for t in raw.values() if t.dtype.kind in "fiu")
        ):
            raise ValueError("invalid receipt")
        for i, k in enumerate(raw["counts"]):
            if set(raw["indices"][:, i].ravel()) != set(range(k)):
                raise ValueError("uncounted programs")
        if raw is direct:
            if (
                tuple(raw["methods"]) != g.DIRECT
                or tuple(raw["fields"]) != tuple(J)
                or raw["indices"].shape != (len(g.DIRECT), n)
                or raw["outputs"].shape != (total, len(J))
                or raw["ledger"].shape != (total, 2, len(d.PARTS))
                or raw["traces"].shape != (n, len(g.DIRECT), 2)
                or (raw["traces"][..., 1] < 0).any()
            ):
                raise ValueError("missing fresh order")
            continue
        np.testing.assert_array_equal(raw["native"], direct["native"][:, : len(d.TASKS)])
        if (
            tuple(raw["scorers"]) != g.RANKERS
            or tuple(raw["tasks"]) != d.TASKS
            or raw["forecasts"].shape != (len(g.RANKERS), total, len(d.TASKS))
            or raw["truth"].shape != (total, len(d.TASKS))
            or raw["ledger"].shape != (total + n, 2, len(d.PARTS))
        ):
            raise ValueError("missing source or priority")
        saved = old["truth"] if raw is menu else repeat["outputs"]
        for key, name in (
            ("residents", "first_people"),
            ("exchange", "trades"),
            ("fishing", "fish"),
            ("products", "products"),
        ):
            np.testing.assert_allclose(
                raw["truth"][:, J[key]], saved[:, g.redraw.u.J[name]], rtol=1e-6
            )
        np.testing.assert_allclose(
            raw["truth"][:, J["crop"]] + raw["truth"][:, J["terrestrial"]],
            saved[:, g.redraw.u.J["land"]],
            rtol=1e-6,
        )
    pos = direct["counts"].cumsum() - direct["counts"]
    before = old["counts"].cumsum() - old["counts"]
    for method in g.FIXED:
        v = direct["outputs"][pos + direct["indices"][g.DIRECT.index(method)]]
        z = old["outputs"][before + old["indices"][list(old["methods"]).index(method)]]
        for field in g.SIDE:
            np.testing.assert_allclose(v[:, J[field]], z[:, g.redraw.u.J[field]], rtol=1e-6)


def menus(y, z, counts):
    """Average over exact prediction ties separately per dimension and opening."""
    if (
        not np.isfinite(z).all()
        or (counts < 1).any()
        or y.shape != z.shape
        or len(y) != counts.sum()
    ):
        raise ValueError("invalid menu")
    first = counts.cumsum() - counts

    def mean(x):
        return np.add.reduceat(x, first, axis=0) / counts[:, None]

    def broadcast(x):
        return np.repeat(x, counts, axis=0)

    best = np.maximum.reduceat(y, first, axis=0)
    high = np.maximum.reduceat(z, first, axis=0)
    keep = z == broadcast(high)
    lost = broadcast(best) - y
    error = z - y
    return dict(
        maximum=best,
        uniform=mean(lost),
        regret=mean(keep * lost) / mean(keep),
        span=best - np.minimum.reduceat(y, first, axis=0),
        changed=(np.minimum.reduceat(z, first, axis=0) != high).astype(float),
        centered_mae=mean(abs(error - broadcast(mean(error)))),
    )


def vector(y):
    return [round(float(z), 8) for z in y]


def sets(raw):
    n = len(raw["panel"])
    yield "all", np.ones(n, dtype=bool)
    yield "towns", raw["panel"] == g.mix.u.TOWN
    yield "maps", raw["panel"] != g.mix.u.TOWN
    for name in np.unique(raw["regime"]):
        yield str(name), raw["regime"] == name


def sensitivity(regret, reference, population):
    """Use the two-start mean per opening before counting paired wins."""
    if (
        regret.shape != reference.shape
        or population.shape != (len(regret),)
        or np.any(population <= 0)
    ):
        raise ValueError("unpaired losses")
    delta = regret - reference
    return dict(
        weighted=vector(np.average(regret, weights=population, axis=0)),
        better=(delta < -TOL).sum(0).tolist(),
        worse=(delta > TOL).sum(0).tolist(),
        largest=vector(regret.max(0)),
    )


def forecasts(raw, idx=None):
    truth = raw["truth"]
    table = dict(zip(g.RANKERS, raw["forecasts"], strict=True))
    results = {}
    single = {}
    for method in g.KINDS:
        by_start = []
        for j, s in enumerate(play.STARTS):
            scorer = method if method in g.SIMPLE else f"{method}_{s}"
            z = table[scorer].astype(float)
            if idx is None:
                val = menus(truth, z, raw["counts"])
            else:
                rows = idx[j].ravel()
                counts = np.full(idx.shape[1], idx.shape[2], dtype=int)
                val = menus(truth[rows], z[rows], counts)
            by_start.append(val)
            single[f"{method}_{s}"] = vector(val["regret"].mean(0))
        results[method] = {k: np.mean([a[k] for a in by_start], axis=0) for k in by_start[0]}
    first = next(iter(results.values()))
    groups = {}
    for key, mask in sets(raw):
        groups[key] = dict(
            roots=int(mask.sum()),
            maximum=vector(first["maximum"][mask].mean(0)),
            uniform=vector(first["uniform"][mask].mean(0)),
            opportunity=vector((first["span"][mask] > TOL).mean(0)),
            regret={k: vector(z["regret"][mask].mean(0)) for k, z in results.items()},
        )
        if key == "all":
            groups[key]["uniform_weighted"] = vector(
                np.average(first["uniform"], axis=0, weights=raw["population"])
            )
            groups[key]["against_trees"] = {
                k: sensitivity(z["regret"], results["trees"]["regret"], raw["population"])
                for k, z in results.items()
            }
            for stat in ("centered_mae", "changed"):
                groups[key][stat] = {k: vector(z[stat].mean(0)) for k, z in results.items()}
    return dict(groups=groups, individual=single)


def gather(raw):
    pos = raw["counts"].cumsum() - raw["counts"]
    offsets = raw["indices"] + pos
    return {k: raw["outputs"][v] for k, v in zip(g.DIRECT, offsets, strict=True)}


def mixed_support(raw):
    """Check goal-code dependence and repeated orders in the four-source catalog."""
    indices = next(ix for name, ix in g.redraw.menus(raw) if name == "diverse")
    ordered = np.sort(indices, axis=-1)
    # Rows index distinct complete submissions within an opening.
    keep = np.ones_like(ordered, dtype=bool)
    keep[..., 1:] = np.diff(ordered, axis=-1) != 0
    y = raw["truth"][ordered]
    table = dict(zip(g.RANKERS, raw["forecasts"], strict=True))

    def leaders(name):
        z = np.stack(
            [
                table[name if name in g.SIMPLE else f"{name}_{seed}"][ix]
                for seed, ix in zip(play.STARTS, ordered, strict=True)
            ]
        )
        return z == z.max(-2, keepdims=True)

    def regret(top):
        gap = y.max(-2, keepdims=True) - y
        return ((gap * top).sum(-2) / top.sum(-2)).mean(0)

    names = (*g.SIMPLE, *(arm + "_conditional_cost" for arm in play.ARMS))
    choices = {name: leaders(name) for name in names}
    losses = {name: regret(v) for name, v in choices.items()}
    unique = {name: regret(v & keep[..., None]) for name, v in choices.items()}
    agree = {
        arm: (choices[arm + "_conditional_cost"] == leaders(arm + "_blind_cost")).all(-2)
        for arm in play.ARMS
    }
    groups = {}
    for key, mask in sets(raw):
        groups[key] = dict(
            draws=int(keep[:, mask].shape[0] * mask.sum()),
            repeated=int((~keep[:, mask].all(-1)).sum()),
            same_top={arm: v[:, mask].sum((0, 1)).tolist() for arm, v in agree.items()},
            distinct={name: vector(v[mask].mean(0)) for name, v in unique.items()},
            largest_ten={
                name: vector(np.sort((losses["trees"] - v)[mask], axis=0)[-10:].sum(0))
                for name, v in losses.items()
            },
        )
    return groups


def view(catalog, name, task):
    return np.stack([catalog[f"{name}_{task}_{s}"] for s in play.STARTS])


def compare(chosen, base, code, opportunity):
    """Pair by decision and start before summarizing. A base can be a lottery."""

    def utility(x):
        return (x[..., : len(code)] * code).sum(-1)

    y = utility(chosen)
    adv = y - utility(base)
    if adv.shape != (len(play.STARTS), len(opportunity)):
        raise ValueError("unpaired comparison")
    delta = chosen[..., : len(PRIMARY)] - base[..., : len(PRIMARY)]
    return dict(
        requested=round(float(y.mean()), 8),
        gain=round(float(adv.mean()), 8),
        individual=vector(adv.mean(1)),
        positive=int((adv > TOL).sum()),
        negative=int((adv < -TOL).sum()),
        where_variable=round(float(adv[:, opportunity].mean()), 8) if opportunity.any() else None,
        effects=vector(delta.mean((0, 1))),
    )


def orders(raw, menu):
    choices = gather(raw)
    reports = {}
    pos = menu["counts"].cumsum() - menu["counts"]
    v = menu["truth"] @ CODES.T
    best = np.maximum.reduceat(v, pos, axis=0)
    chance = np.add.reduceat(v, pos, axis=0) / menu["counts"][:, None]
    spread = best - np.minimum.reduceat(v, pos, axis=0)
    for panel, mask in sets(raw):
        n = int(mask.sum())
        plan = {k: x[mask] for k, x in choices.items()}
        fixed = {
            k: np.stack([plan[g.redraw.q.source(f"{k}_{s}")] for s in play.STARTS])
            for k in g.redraw.q.KINDS
        }
        for arm in play.ARMS:
            fixed[arm + "_blind"] = view(plan, arm + "_blind", "blind")
        table = {}
        for j, task in enumerate(d.QUERIES):
            code = CODES[j]
            variable = spread[mask, j] > TOL

            def score(x, code=code):
                return round(float(np.mean((x[..., : len(code)] * code).sum(-1))), 8)

            record = dict(
                native=score(raw["native"][mask]),
                fixed={k: score(x) for k, x in fixed.items()},
                available=int((best[mask, j] > TOL).sum()),
                variable=int(variable.sum()),
                best=round(float(best[mask, j].mean()), 8),
                uniform=round(float(chance[mask, j].mean()), 8),
                methods={},
            )
            for name in play.ASKED:
                tasks = d.EXTRA.get(task, tuple(k for k in d.TASKS if k != task))
                options = np.stack([view(plan, name, t) for t in tasks])
                base = options.mean(0)
                simple = name in g.SIMPLE
                if task in d.EXTRA and simple:
                    record["methods"][name] = dict(lottery=score(base))
                    continue
                chosen = view(plan, name, task)
                result = compare(chosen, base, code, variable)
                if task in d.EXTRA:
                    result["lottery"] = score(base)
                else:
                    own = np.stack(
                        [
                            raw["indices"][g.DIRECT.index(f"{name}_{task}_{s}"), mask]
                            for s in play.STARTS
                        ]
                    )
                    different = np.stack(
                        [
                            (raw["indices"][g.DIRECT.index(f"{name}_{t}_{s}"), mask] != own[h])
                            for t in tasks
                            for h, s in enumerate(play.STARTS)
                        ]
                    )
                    result["order_change"] = round(float(different.mean()), 8)
                    result["staff_change"] = round(
                        float((options[..., J["staff_id"]] != chosen[..., J["staff_id"]]).mean()), 8
                    )
                    result["staff_effects"] = vector(
                        (chosen[..., len(PRIMARY) : -1] - base[..., len(PRIMARY) : -1]).mean((0, 1))
                    )
                if not simple:
                    arm = name.split("_")[0]
                    other = fixed[arm + "_blind"]
                    result["blind"] = compare(chosen, other, code, variable)["gain"]
                    result["pooled"] = compare(chosen, fixed[arm + "_joint"], code, variable)[
                        "gain"
                    ]
                record["methods"][name] = result
            table[task] = record
        reports[panel] = dict(roots=n, tasks=table)
    return reports


def tables(menu, fresh, direct, old, repeat):
    validate(menu, fresh, direct, old, repeat)
    repeated = {k: forecasts(fresh, ix) for k, ix in g.redraw.menus(fresh) if k in FRESH}
    if set(repeated) != set(FRESH):
        raise ValueError("missing repeated sampler")
    return dict(
        tasks=d.TASKS,
        effects=PRIMARY,
        labor=g.LABOR,
        training=json.loads(str(menu["training"])),
        menu=forecasts(menu),
        fresh=repeated,
        mixed_support=mixed_support(fresh),
        orders=orders(direct, menu),
    )


def run(path, out):
    files = ["priorities-menu", "priorities-fresh", "priorities-direct", "union", "redraw"]
    report = tables(*(r.arrays(out / (k + ".npz")) for k in files))
    report["sha256"] = {f.name: g.lr.checksum(f) for f in (out / (k + ".npz") for k in files)}
    report["inputs"] = {
        str(f.relative_to(path.parent)): g.lr.checksum(f)
        for folder in (path, path.parent / "common", path.parent / "redraw")
        for f in sorted(folder.glob("*.gz"))
        if f.name.startswith(("menu-", "direct-"))
    }
    r.write(out / "priorities.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=g.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.path, args.out)
