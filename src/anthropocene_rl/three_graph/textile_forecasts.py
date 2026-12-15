"""Evaluate a public upstream estimate without any counterfactual result or receipt."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import time
from pathlib import Path

from . import textile_collect as t

c, w = t.c, t.w
STOCK = ("HandTools", "Tools", "PlantFood", "Cloth", "CopperTools")
STAFF = (*t.TARGETS, "Farmer", "Gatherer", "Builder")
BANDS = ("HandTools", "Tools", "ToolService", "PlantFood", "Food", "Cloth", "Clothing")
SCHEMA = (
    "population",
    "days",
    "weaver_enabled",
    *["stock/" + x for x in STOCK],
    *["workers/" + x for x in STAFF],
)
BOUND = ("ordered", "labor", "equipment", "plants", "optimistic")


def upper_limit(opening, work, bands):
    """Ignore competing claims. Estimated production remains fallible on every input."""

    def made(name):
        return 0.5 * sum(bands[name][:2])

    demand = work.get(t.GOOD, 0)
    textile_labor = (
        opening["workers/Weaver"] * opening["weaver_enabled"]
        + 0.25 * opening["workers/Craftsperson"]
    )
    labor = opening["days"] / 91.25 * textile_labor
    equipment = opening["stock/HandTools"] + 4 * opening["stock/Tools"] + made("ToolService")
    plants = opening["stock/PlantFood"] + made("PlantFood")
    optimistic = min(labor, demand, equipment, plants)
    return [demand, labor, equipment, plants, optimistic]


def summarize(v, body, index, outlook):
    plan = body["plans"][index]
    row = outlook[index]
    if plan["Camp"] != row["Camp"] or set(row) != {"Camp", "items"}:
        raise ValueError("unexpected public data")
    home = "settlement:" + str(plan["Camp"])

    def facts(name):
        return c.u.ld.d.measures(v.entities[home + name])

    labor = {x["Role"]: x["Population"] for x in plan["Intent"]["Assignments"]}
    stocks = {k: facts("/account/" + k)["balance"] for k in STOCK}
    history = dict(
        population=facts("")["population"],
        days=v.scheduled_days,
        weaver_enabled=int(facts("/role/Weaver")["enabled"]),
    )
    history.update({"stock/" + k: v for k, v in stocks.items()})
    history.update({"workers/" + k: labor.get(k, 0) for k in STAFF})
    work = {x["Good"]: x["Quantity"] for x in plan["Work"]}
    values = row["items"]
    requested = [work.get(k, 0) for k in t.d.GOODS]
    ranks = [list(work).index(k) + 1 if k in work else 0 for k in t.d.GOODS]
    estimates = [values[k] for k in BANDS]
    # The actor does not observe the achieved tool budget, even for its own plan.
    return dict(
        opening=[history[k] for k in SCHEMA],
        request=requested,
        rank=ranks,
        bands=estimates,
        capacity=upper_limit(history, work, values),
    )


def predict(view, base, held, proc):
    roles, full = t.planned(base)
    plans = full + (t.trial(base)["requests"][1:] if held and roles else [])
    # Keep the original owner sequence, including sites outside the contrast.
    forecasts = w.old.query(proc, plans or base["requests"][:1])
    return dict(
        roles=roles,
        orders=[c.p.signature(body) for body in plans],
        values=[
            summarize(view, body, base["plan"], f) for body, f in zip(plans, forecasts, strict=True)
        ]
        if plans
        else [],
    )


def filename(path, seed, shape):
    return path / f"bands-{seed}-{shape}.gz"


def project(path, probe, seed, shape, *, predictor=predict):
    if (seed, shape) not in (*c.FIT, *c.HELD):
        raise ValueError("unregistered openings")
    towns = shape == c.u.TOWN
    count = c.u.COUNT[seed] if towns else len(c.c.lc.AGES) * 10
    mode = (
        ["--union-outlook", str(seed), str(count)]
        if towns
        else ["--landscape-outlook", str(seed), shape, ",".join(map(str, c.c.lc.AGES)), "10"]
    )
    chosen = []
    start = time.monotonic()
    with subprocess.Popen(
        ["dotnet", str(probe), *mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            for i, raw in enumerate(c.original(path, seed, shape)):
                v = json.loads(proc.stdout.readline())
                if (
                    set(v) != {"owner", "t", "view"}
                    or any(v[k] != raw[k] for k in ("owner", "t"))
                    or c.p.signature(v["view"]) != raw["view_hash"]
                ):
                    raise ValueError("different public state")
                view = c.c.Observation.decode(v["view"])
                base = c.propose(view, v, raw, seed, shape)
                data = predictor(view, base, seed == 83, proc)
                chosen.append(dict(t=v["t"], owner=v["owner"], view_hash=raw["view_hash"], **data))
                if (i + 1) % 20 == 0 or i + 1 == count:
                    print(seed, shape, i + 1, round(time.monotonic() - start, 1), flush=True)
            if proc.wait() != 0 or len(chosen) != count:
                raise ValueError("incomplete projection")
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise
    with gzip.open(filename(path, seed, shape), "xt") as f:
        for x in chosen:
            f.write(json.dumps(x, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", choices=[73, 79, 83], type=int, required=True)
    parser.add_argument("--shapes", nargs="+", choices=c.PANEL)
    parser.add_argument("--probe", type=Path, required=True)
    a = parser.parse_args()
    for m in a.shapes or [m for seed, m in (*c.FIT, *c.HELD) if seed == a.seed]:
        project(a.path, a.probe, a.seed, m)
