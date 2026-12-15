"""One opening intervention, two continuations and four observation horizons."""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, replace

import torch

from . import herd_data as herd
from . import opportunity_data as d
from . import transfer_data as t

FIT = 48
HELD = 32
ORDERS = (*herd.CHOICES, "builders", "weir", "mixed4", "mixed5", "mixed6", "mixed7")
BIDS = 3
OPTIONS = len(ORDERS) * BIDS
CONTEXTS = ("land", "water")
TIMES = ("opening", "settled", "day1092", "day2184")
SOURCES = ("complete", "local", "lake", "marine", "fish", "products", "slaughter", "receipts")
LIVING = ("consumed", "required", "missing", "people", "populationDays", "livingDays")
TRADE = ("received", "paid", "purchase", "sold", "payment", "farmTools")
CAPITAL = ("stock", "wood", "animals", "construction", "weir", "traction", "grazing")
BIOLOGY = ("newborn", "starved", "dairy", "nets")
MEASURES = (*SOURCES, *LIVING, *TRADE, *CAPITAL, *BIOLOGY)
GROUPS = tuple(map(len, (SOURCES, LIVING, TRADE, CAPITAL, BIOLOGY)))
FIELDS = tuple(f"{time}/{outcome}" for time in TIMES for outcome in MEASURES)
MONOTONE = (
    *SOURCES,
    "required",
    "consumed",
    "missing",
    "populationDays",
    "livingDays",
    "received",
    "paid",
    "purchase",
    "sold",
    "farmTools",
    "construction",
    "traction",
    "grazing",
    "newborn",
    "starved",
)


@dataclass
class Case:
    # The previous market encoder expects the original single-herd aggregation.
    # Keep this public record intact to test its actual transfer.
    original: d.Example
    row: d.Example
    native: torch.Tensor
    truth: torch.Tensor
    opening_population: int
    kind: str


def rules(path):
    # Fixed game configuration only, from a training stream.
    with gzip.open(path.parent / "herds" / "73.jsonl.gz", "rt") as f:
        table = json.loads(next(f))["rules"]
    result = {q["name"]: {k: float(q[k]) for k in herd.RULES} for q in table}
    if set(result) != set(herd.SINGLE):
        raise ValueError("incompatible animal configuration")
    return result


def labels(branch, context, days):
    snapshots = [branch["opening"], *branch[context]]
    if len(snapshots) != len(TIMES):
        raise ValueError("missing projection date")
    expected = (days, 2 * days, 1092, 2184)
    for i, (q, day) in enumerate(zip(snapshots, expected, strict=True)):
        if q["days"] != day or set(q) != {"days", *MEASURES}:
            raise ValueError("different calendar or measure")
        for k, v in q.items():
            if not math.isfinite(v) or (k != "payment" and v < -1e-6):
                raise ValueError("invalid physical record")
        if not math.isclose(
            q["complete"], q["local"] + q["lake"] + q["marine"], abs_tol=1e-5, rel_tol=1e-6
        ):
            raise ValueError("unreconciled complete food")
        if (
            q["receipts"] > q["complete"] + q["slaughter"] + 1e-5
            or q["livingDays"] > day
            or q["missing"] + q["consumed"] + 1e-5 < q["required"]
        ):
            raise ValueError("unreconciled consumption")
        if i and any(q[k] + 1e-6 < snapshots[i - 1][k] for k in MONOTONE):
            raise ValueError("noncumulative measurement")
        if (not i and (q["received"] or q["paid"])) or (
            i > 1
            and context != "automatic"
            and any(q[k] != snapshots[1][k] for k in ("received", "paid"))
        ):
            raise ValueError("unexpected market settlement")
    return [[q[k] for k in MEASURES] for q in snapshots]


def verify_orders(row):
    x = torch.tensor(row.x).reshape(len(ORDERS), BIDS, -1)
    nonprice = [
        i
        for i, k in enumerate(d.ACTION_NAMES)
        if not k.startswith("value/") and k not in ("bid", "reserve")
    ]
    bids = x[:, :, d.ACTION_NAMES.index("bid")]
    if not (
        (bids == bids[:1]).all()
        and (bids.diff(dim=1) > 0).all()
        and (x[:, 1:, nonprice] == x[:, :1, nonprice]).all()
    ):
        raise ValueError("unpaired market")
    herd.check_moves(replace(row, x=row.x[: herd.N]))

    def changed(i, j):
        return {k for pos, k in enumerate(d.ACTION_NAMES) if x[i, 0, pos] != x[j, 0, pos]}

    movement = changed(0, 16)
    if (
        not {"assign/Farmer:1", "assign/Builder:1"}
        <= movement
        <= {"assign/Farmer:1", "Farmer", "assign/Builder:0", "assign/Builder:1"}
    ):
        raise ValueError(f"unmatched builders {movement}")
    work = changed(16, 17)
    if "craft/WeirConstruction:1" not in work or not all(
        k.startswith("craft/WeirConstruction:") or k == "build" for k in work
    ):
        raise ValueError(f"unexpected weir intervention {work}")


def decode(q, table):
    original = d.decode(q, labelled=False)
    days = original.view.scheduled_days
    if days not in (91, 182) or len(q["branches"]) != OPTIONS:
        raise ValueError("different horizon experiment")
    verify_orders(original)
    row = t.facility(replace(original, public=original.public.copy()))
    counts, stats = herd.knowledge(row.view, table)
    if set(counts) != set(q["species"].split("+")):
        raise ValueError("changed public herd")
    row.public["herd/count"] = math.log1p(sum(counts.values()))
    for k in herd.SINGLE:
        row.public["animal/" + k] = math.log1p(counts[k])
    for k, v in stats.items():
        row.public["rule/" + k] = math.log1p(v)
    n = round(math.expm1(row.public["village/population"]))
    if n <= 0:
        raise ValueError("empty opening")
    native = torch.tensor(
        [labels(q["native"], k, days) for k in (*CONTEXTS, "automatic")], dtype=torch.float32
    )
    truth = torch.tensor(
        [[labels(b, k, days) for b in q["branches"]] for k in CONTEXTS], dtype=torch.float32
    )
    grid = truth.reshape(len(CONTEXTS), len(ORDERS), BIDS, len(TIMES), len(MEASURES))
    if not (grid[:, :, :, 0] == grid[0:1, :, :1, 0]).all():
        raise ValueError("first-turn effect of a future price or continuation")
    return Case(original, row, native, truth, n, q["species"])


def read(path, seeds):
    table = rules(path)
    cases = []
    for seed in seeds:
        n = HELD if seed == 83 else FIT
        with gzip.open(path / f"{seed}.jsonl.gz", "rt") as f:
            for i in range(n):
                q = json.loads(next(f))
                if q["index"] != i or q["species"] != herd.HERDS[i % (8 if seed == 83 else 3)]:
                    raise ValueError("missing or different root")
                cases.append(decode(q, table))
            if f.read():
                raise ValueError("extra root")
    return cases


def examples(rows):
    """Condition only on intended follow-up. No future accepted action enters the query."""
    return [
        replace(q.row, common=[*q.row.common, sign], labels=q.truth[i].flatten(1))
        for q in rows
        for i, sign in enumerate((-1.0, 1.0))
    ]
