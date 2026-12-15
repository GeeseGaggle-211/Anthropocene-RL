"""Native exchange and physical differences when slot eligibility changes."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import opportunity_report as r
from . import participation_probe as p
from . import wego_report as wr
from .landscape_report import checksum

V = {name: j for j, name in enumerate(p.MARKET)}
Q = {name: j for j, name in enumerate(p.TOWN)}


def extract(path):
    raw = dict(**p.markets(path), **p.towns(path), **p.maps(path), history=p.history(path))
    raw.update(
        market_fields=np.array(p.MARKET), town_fields=np.array(p.TOWN), tally=np.array(p.TALLY)
    )
    return raw


def compare(x, fields):
    if x.ndim != 3 or x.shape[1:] != (2, len(fields)) or not len(x) or not np.isfinite(x).all():
        raise ValueError("invalid paired values")
    changes = x[:, 1] - x[:, 0]

    def values(z):
        return dict(zip(fields, np.round(z, 8).tolist(), strict=True))

    return dict(
        n=len(x),
        old=values(x[:, 0].mean(0)),
        ordinary=values(x[:, 1].mean(0)),
        delta=values(changes.mean(0)),
        changed=values((abs(changes) > 1e-6).sum(0)),
        any=int((abs(changes) > 1e-6).any(1).sum()),
        max_change=values(abs(changes).max(0)),
    )


def split(raw, label):
    n = raw[label + "_counts"]
    x = raw[label + "_outcomes"]
    if len(x) != n.sum() or (n < 2).any() or x.shape[1:] != (2, len(Q)):
        raise ValueError("broken groups")
    auto = np.zeros(len(x), bool)
    auto[n.cumsum() - n] = True
    return x, auto


def deliveries(x):
    outcome = x[..., Q["deliveries"]]
    return dict(
        orders=len(x),
        total=outcome.sum(0).tolist(),
        active=(outcome > 0).sum(0).tolist(),
        changed=int((np.abs(outcome[:, 0] - outcome[:, 1]) > 1e-8).sum()),
    )


def validate(x, rolling):
    if (
        tuple(x["market_fields"]) != p.MARKET
        or tuple(x["town_fields"]) != p.TOWN
        or tuple(x["tally"]) != p.TALLY
        or len(x["town_counts"]) != sum(p.u.COUNT.values())
        or len(x["market_native"]) != sum(p.d.PARTITIONS.values())
        or any((x["panel"] == key).sum() != n for key, n in p.d.PARTITIONS.items())
        or any((x["town_seed"] == seed).sum() != n for seed, n in p.u.COUNT.items())
        or len(x["town_aux"]) != x["town_counts"].sum()
        or x["market_size"].sum() != len(x["market_direct"])
        or (x["market_unchanged"] > x["market_size"]).any()
        or not np.isfinite(x["town_aux"]).all()
    ):
        raise ValueError("invalid participation audit")
    a = x["history"]
    if a.shape != (p.live.PERIODS, p.live.OPENINGS, 2, 2, len(V)):
        raise ValueError("missing live interventions")
    np.testing.assert_array_equal(a[:2, :, 0], a[:2, :, 1])
    ref = rolling["history"][list(rolling["policies"]).index("native")]
    keys = list(rolling["keys"])
    for k in ("local", "received", "paid", "people", "animals", "food", "slaughter", "exchange"):
        np.testing.assert_allclose(
            a[..., 0, V[k]],
            ref[..., keys.index("value" if k == "exchange" else k)],
            atol=1e-9,
            rtol=0,
        )
    # In the paired synthetic towns the earlier schedules are closed at
    # opening. A direct request affects exchange at settlement only.
    outcomes, _ = split(x, "town")
    np.testing.assert_array_equal(x["town_aux"][:, :, 0], 0)
    np.testing.assert_array_equal(x["town_aux"][:, :, len(p.TALLY)], outcomes[..., Q["deliveries"]])
    np.testing.assert_array_equal(outcomes[:, 0, Q["deliveries"]], 0)
    if len(set(map(tuple, x["map_origins"]))) != len(x["map_counts"]):
        raise ValueError("duplicate origin")
    if set(map(tuple, x["map_origins"][:, :2])) != {
        (s, p.ld.SHAPES.index(shape)) for s, shape in (*p.ld.FIT, *p.ld.HELD)
    }:
        raise ValueError("missing map")


def report(raw, rolling):
    validate(raw, rolling)
    x, auto = split(raw, "town")
    y, heuristic = split(raw, "map")
    grouped = np.repeat(raw["town_good"], raw["town_counts"])
    markets = dict(
        repeated=compare(raw["history"].reshape(-1, 2, len(V)), p.MARKET),
        native=compare(raw["market_native"], p.MARKET),
        direct=compare(raw["market_direct"], p.MARKET),
        same_view=int(raw["same_view"].sum()),
        same_native=int(raw["same_native"].sum()),
        same_direct=int(raw["market_unchanged"].sum()),
    )
    z = raw["history"][-1]
    markets["final_population"] = z[..., V["people"]].sum((0, 1)).tolist()
    markets["periods_trading"] = (raw["history"][..., V["received"]] > 1e-6).sum((0, 1, 2)).tolist()
    markets["by_panel"] = {}
    for tag in p.d.PARTITIONS:
        keep = raw["panel"] == tag
        n = raw["market_native"][keep]
        markets["by_panel"][tag] = dict(
            native=compare(n, p.MARKET),
            published=int(raw["market_size"][keep].sum()),
            same_direct=int(raw["market_unchanged"][keep].sum()),
            trading=(n[..., V["received"]] > 1e-6).sum(0).tolist(),
        )
    markets["ending"] = compare(z.reshape(-1, 2, len(V)), p.MARKET)
    towns = dict(
        native=compare(x[auto], p.TOWN),
        direct=compare(x[~auto], p.TOWN),
        automatic_deliveries=deliveries(x[auto]),
        direct_deliveries=deliveries(x[~auto]),
        by_good={k: deliveries(x[(grouped == k) & ~auto]) for k in np.unique(grouped)},
        physical_by_good={
            k: compare(x[(grouped == k) & ~auto], p.TOWN) for k in np.unique(grouped)
        },
        companion=compare(raw["town_aux"][~auto], [f"{t}_{s}" for t in (1, 2) for s in p.TALLY]),
    )
    info = raw["map_origins"]
    test = np.repeat(info[:, 0] == 83, raw["map_counts"])
    maps = dict(
        native=compare(y[heuristic], p.TOWN),
        direct=compare(y[~heuristic], p.TOWN),
        same_view=int(raw["map_same"].sum()),
        native_deliveries=deliveries(y[heuristic]),
        direct_deliveries=deliveries(y[~heuristic]),
        held=int((info[:, 0] == 83).sum()),
        held_deliveries=deliveries(y[test & ~heuristic]),
    )
    return dict(markets=markets, towns=towns, maps=maps)


def native(records):
    if len(records) != len(wr.ORIGINS):
        raise ValueError("missing native worlds")
    rows = {}
    for (shape, age), pair in zip(wr.ORIGINS, records, strict=True):
        old, ordinary = pair
        if old["origin"]["initial"] != ordinary["origin"]["initial"]:
            raise ValueError("changed physical opening")
        for v in pair:
            wr.check(v, methods=["native"], menus=[])
            if v["failure"] or (v["origin"]["shape"], v["origin"]["t"]) != (shape, age):
                raise ValueError("mismatched native origin")
        facts = [wr.totals(x) for x in pair]
        rows[f"{shape}-{age}"] = {
            k: [q[k] for q in facts]
            for k in (
                "people",
                "first_pop_ratio",
                "coverage",
                "trades",
                "animals",
                "daughters",
                "work",
                "capital",
                "herd_size",
            )
        }
    return dict(
        origins=rows,
        totals={
            k: np.array([q[k] for q in rows.values()]).sum(0).tolist()
            for k in ("people", "trades", "animals", "daughters", "work", "capital")
        },
    )


def run(path, out):
    raw = extract(path)
    rolling = out / "rolling.npz"
    doc = report(raw, r.arrays(rolling))
    pairs = []
    for shape, age in wr.ORIGINS:
        name = f"{shape}-{age}-native.json"
        pairs.append(
            [
                json.loads((q / name).read_text())
                for q in (path.parent / "wego" / "runs", path / "auto")
            ]
        )
    files = [
        *path.glob("*.jsonl.gz"),
        *path.glob("[78]?-*.gz"),
        *(path.parent / "union").glob("menu-*.gz"),
        *(path.parent / "common").glob("menu-*.gz"),
    ]
    doc.update(
        wego=native(pairs),
        source=checksum(rolling),
        sha256={str(x.relative_to(path.parent)): checksum(x) for x in sorted(files)},
    )
    with (out / "participation.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    with gzip.open(out / "participation.json.gz", "xt") as f:
        for pair in pairs:
            print(json.dumps(pair, separators=(",", ":"), allow_nan=False), file=f)
    r.write(out / "participation.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
