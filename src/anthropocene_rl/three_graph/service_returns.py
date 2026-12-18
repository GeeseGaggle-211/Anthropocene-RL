"""Estimate how a proposed staffing and capital plan might change existing public services."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from . import service_probe as p

EXTRA = ("requested", "projected", "shuffled")
SOURCES = ("both", *EXTRA)
WIDTH = 1 + 4 * len(p.PROJECT)
HEADER = ("institution", "sanitary_capital", "crowding_history", "disease_history")
COLUMNS = (
    "staff",
    "civic_stock",
    "civic",
    "sanitation",
    "water",
    "civic_change",
    "sanitation_change",
    "crowding_risk",
    "disease_risk",
    "crowding_saved",
    "disease_saved",
    "saved",
)
LENGTH = len(HEADER) + len(COLUMNS)
CREDIT = (
    "CivicMaintenance",
    "CivicConstruction",
    "SanitationMaintenance",
    "SanitationConstruction",
)


def rough(x):
    """Signed dyadic midpoint. Tiny effects below 1/1024 are reported as zero."""
    if not math.isfinite(x):
        raise ValueError("nonfinite estimate")
    if abs(x) < 2**-10:
        return 0.0
    return math.copysign(1.5 * 2 ** math.floor(math.log2(abs(x))), x)


def fraction(x, need):
    return min(1.0, max(0.0, x / need)) if need > 0 else 0.0


def standing(stock, years, decay, repair, build):
    lost = stock * -math.expm1(-years * decay)
    return stock - max(0.0, lost - repair) + build


def projected_pressure(before, after, alpha, years, rate):
    # This estimate holds all other causes fixed, including population at risk.
    baseline = years * rate
    pressure = baseline * ((1.0 - alpha * after) / (1.0 - alpha * before))
    return pressure, baseline - pressure


def estimates(local, civic, stock, years, staff, work):
    """Frozen AnnualLandFoodOpeningConfig, neutral alignment and no accounting discount."""
    n = local["population"]
    if min(n, years) <= 0 or min(staff, *stock.values(), *work.values()) < 0:
        raise ValueError("invalid public economic quantities")
    c = civic.get("complexity", 0.0)
    z = civic.get("stratification", 0.0)
    water = civic.get("sanitationWater", 0.0)
    u = (z + 1.0) / 2
    rate = (1 - u) * 0.045 + u * 0.105
    excess = (1 - u) * 1.60 + u * 0.15
    need = c * n * rate * (1.0 + (n / 3500.0) ** 2) ** (excess / 2)
    service_staff = fraction(staff, need)
    civic_stock = standing(
        stock.get("Civic", 0.0), years, 0.018, work["CivicMaintenance"], work["CivicConstruction"]
    )
    service_stock = fraction(civic_stock, n * c * (0.12 + 0.12 * u))
    coverage = min(service_staff, service_stock)
    hygienic_stock = standing(
        stock.get("Sanitation", 0.0),
        years,
        0.025,
        work["SanitationMaintenance"],
        work["SanitationConstruction"],
    )
    sanitation = fraction(hygienic_stock, n * 0.16) * water
    old = civic.get("coverage", 0.0)
    old_s = civic.get("sanitationCoverage", 0.0)
    alpha = min(0.95, (0.925 + 0.025 * z * c) * math.expm1(-5.8 * c**1.65) / math.expm1(-5.8))
    beta = min(0.85, (0.735 + 0.075 * z) * c * 1.6 / (c + 0.6))
    cr, cs = projected_pressure(old, coverage, alpha, years, local.get("crowding", 0))
    dr, ds = projected_pressure(old_s, sanitation, beta, years, local.get("disease", 0))
    levels = (
        service_staff,
        service_stock,
        coverage,
        sanitation,
        water,
        coverage - old,
        sanitation - old_s,
    )
    return [
        float(bool(civic)),
        float("Sanitation" in stock),
        float("crowding" in local),
        float("disease" in local),
        *(round(x * 8) / 8 for x in levels),
        *(rough(x) for x in (cr, dr, cs, ds, cs + ds)),
    ]


def one(v, plan, bands):
    if bands["Camp"] != plan["Camp"]:
        raise ValueError("outlook for different settlement")
    home = "settlement:" + str(plan["Camp"])

    def read(k):
        return p.d.measures(v.entities[home + k]) if home + k in v.entities else {}

    stock = {
        s: read("/account/" + s)["balance"]
        for s in ("Civic", "Sanitation")
        if home + "/account/" + s in v.entities
    }
    years = v.scheduled_days / v.days_per_year
    labor = {a["Role"]: a["Population"] for a in plan["Intent"]["Assignments"]}
    ordered = {a["Good"]: a["Quantity"] for a in plan["Work"]}
    requested = {k: ordered.get(k, 0.0) for k in CREDIT}
    forecast = {k: min(q, 0.5 * sum(bands["items"][k][:2])) for k, q in requested.items()}
    base = read(""), read("/civic"), stock, years, labor.get("Steward", 0.0)
    return estimates(*base, requested), estimates(*base, forecast)


def pad(rows):
    out = p.pool(rows, LENGTH)
    if len(out) > WIDTH:
        raise ValueError("insufficient reserved inputs")
    return out + [0.0] * (WIDTH - len(out))


def scramble(rows, gen):
    """Break plan correspondence without changing the count or public support."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row[0]].append(i)
    result = [None] * len(rows)
    for indices in groups.values():
        order = torch.randperm(len(indices), generator=gen).tolist()
        for i, k in zip(indices, order, strict=True):
            result[i] = rows[indices[k]]
    return result


def features(v, programs, outlook, gen):
    services, bands, food = p.features(v, programs, outlook)
    requested, projected = [], []
    for q, prediction in zip(programs, outlook, strict=True):
        rows = [one(v, plan, band) for plan, band in zip(q["plans"], prediction, strict=True)]
        requested.append(pad([x for x, _ in rows]))
        projected.append(pad([x for _, x in rows]))
    shuffled = scramble(projected, gen)
    combined = [
        a + b + c + d for a, b, c, d in zip(bands, requested, projected, shuffled, strict=True)
    ]
    return services, combined, food


def panel(path, pairs):
    gen = torch.Generator().manual_seed(73)

    def summarize(v, qs, bands):
        return features(v, qs, bands, gen)

    return p.panel(path, pairs, summarize=summarize)


def select(x, source):
    if source == "services":
        source = "both"
    if x.size(-1) != WIDTH * len(SOURCES):
        raise ValueError("wrong return width")
    return x.split(WIDTH, -1)[SOURCES.index(source)].contiguous()


def dedicated(setup, source):
    fit, spec, order = setup
    norms = {
        k: select(x, source) if k.startswith("estimates_") else x for k, x in spec["norms"].items()
    }
    return (
        [(replace(b, estimates=select(b.estimates, source)), y) for b, y in fit],
        dict(spec, norms=norms),
        order,
    )


def fit(path, seeds):
    setup = p.setup(panel(path.parent / "live", p.ld.FIT))
    for source in EXTRA:
        data = dedicated(setup, source)
        for seed in seeds:
            p.net.train(
                path,
                seed,
                data,
                "civic-" + source,
                [(arm, "both") for arm in p.net.base.ARMS],
                network=p.Network,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, choices=p.d.TRAINING, default=p.d.TRAINING)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.path.mkdir(exist_ok=True)
    fit(args.path, args.seeds)
