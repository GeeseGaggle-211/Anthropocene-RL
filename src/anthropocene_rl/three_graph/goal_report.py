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
    "previous/4",
    "trees/4",
    "interaction/4",
    "graph_joint/4",
    "flat_joint/4",
    "combined_joint/4",
    "diverse",
    "simple",
    "diverse_independent0",
    "simple_independent0",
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
        if idx is not None and key not in ("all", "maps", "towns", "Archipelagos"):
            continue
        groups[key] = dict(
            roots=int(mask.sum()),
            maximum=vector(first["maximum"][mask].mean(0)),
            uniform=vector(first["uniform"][mask].mean(0)),
            opportunity=vector((first["span"][mask] > TOL).mean(0)),
            regret={k: vector(z["regret"][mask].mean(0)) for k, z in results.items()},
        )
        if key == "all":
            for stat in ("centered_mae", "changed"):
                groups[key][stat] = {k: vector(z[stat].mean(0)) for k, z in results.items()}
    return dict(groups=groups, individual=single)


def gather(raw):
    pos = raw["counts"].cumsum() - raw["counts"]
    offsets = raw["indices"] + pos
    return {k: raw["outputs"][v] for k, v in zip(g.DIRECT, offsets, strict=True)}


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
