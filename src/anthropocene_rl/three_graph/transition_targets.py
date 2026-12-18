"""Outcome definitions, eligibility and opening-only physical scales for direct forecasts."""

from __future__ import annotations

import math

import numpy as np

from . import transition_calendar as calendar
from . import transition_ledger as book
from .transition_records import IX, RECIPE

STOCKS = (
    "people",
    "food",
    *book.FOODS,
    "Wood",
    "Clay",
    "Stone",
    "HousingMaterial",
    "HandTools",
    "FarmTools",
    "FishingTools",
    "HerdingTools",
    "Housing",
    "Civic",
    "Sanitation",
    "Kiln",
    "Weir",
    "area",
    "irrigation",
    "herd",
    "camps",
    "mastered",
)
FLOWS = (
    "produced",
    "consumed",
    "harvest",
    "pasture",
    "traction",
    "delivery",
    "expedition",
    "dairy",
    "animalsTraded",
)
EVENTS = ("trades", "foodIn", "foodOut", "births", "deaths", "splits", "yearsLived")
TARGETS = (*STOCKS, *book.WEIGHTED, *FLOWS, *EVENTS)
INDEX = {k: i for i, k in enumerate(TARGETS)}
MATERIAL = {
    "people": 1.0,
    "food": 1.0,
    "trades": 1.0,
    "welfare": 0.005,
    "foodIn": 1.0,
    "foodOut": 1.0,
    "herd": 1.0,
    "harvest": 1.0,
    "produced": 1.0,
}
MAPPING = {
    "people": "village",
    "food": "Food",
    "area": "land",
    "irrigation": "water",
    "herd": "herd",
    "camps": "village",
    "mastered": "skills",
    "nutrition": "health",
    "housing": "Housing",
    "welfare": "health",
    "stratification": "civic",
    "coverage": "civic",
    "complexity": "civic",
    "produced": "Food",
    "consumed": "Food",
    "harvest": "grounds",
    "pasture": "herd",
    "traction": "herd",
    "delivery": "water",
    "expedition": "parties",
    "dairy": "herd",
    "animalsTraded": "herd",
    "trades": "market",
    "foodIn": "market",
    "foodOut": "market",
    "births": "health",
    "deaths": "health",
    "splits": "village",
    "yearsLived": "time",
    **RECIPE,
}
TOKENS = tuple(IX[MAPPING.get(k, k)] for k in TARGETS)
D = len(TARGETS)


def previous(state):
    # A missing opening rate has a zero baseline for the future level. Its presence
    # indicator is in the actor's current observation. Flows always start at zero.
    return np.array(
        [state.get(k, 0.0) if k in (*STOCKS, *book.WEIGHTED) else 0.0 for k in TARGETS],
        dtype=np.float64,
    )


def present(x):
    # An extinct settlement can be missing from the new public receipt book.
    return x.get("foodRecords", 0) == x.get("demographics", 0) and math.isclose(
        x.get("yearsLived", 0), x.get("exposure", 0), abs_tol=1e-7, rel_tol=1e-8
    )


def future(log, owner, year, physical):
    h = calendar.YEARS if physical else calendar.c.HORIZONS
    values = np.full((len(h), D), np.nan)
    years = np.full(len(h), np.nan)
    if not log:
        return values, years
    through = np.zeros(len(FLOWS) + len(EVENTS), dtype=np.float64)
    covered = True
    pos = 0
    for index, row in enumerate(log, 1):
        last = row["state"][str(owner)]
        covered = covered and present(last)
        through += [last.get(k, 0.0) for k in (*FLOWS, *EVENTS)]
        elapsed = row["start"] + row["duration"] - log[0]["start"]
        while pos < len(h) and (elapsed >= year * h[pos] if physical else index >= h[pos]):
            years[pos] = elapsed / year
            y = previous(last)
            for k in book.WEIGHTED:
                if not last.get("people") or last.get("weight/" + k, 0) != last["people"]:
                    y[INDEX[k]] = np.nan
            y[-len(through) :] = through
            if not covered:
                y[INDEX[FLOWS[0]] : INDEX[EVENTS[0]]] = np.nan
            values[pos] = y
            pos += 1
    return values, years


def units(start, scheduled, horizons, physical):
    """All units are known at submission. Never normalize with realized person-years."""
    n = np.maximum(1, start[:, INDEX["people"]])[:, None]
    expected = np.broadcast_to(np.asarray(horizons), (len(start), len(horizons)))
    if not physical:
        expected = expected * scheduled[:, None]
    size = n * expected
    u = np.ones((*size.shape, D), dtype=np.float64)
    for k in TARGETS:
        if k == "people":
            scale = np.maximum(5, 0.25 * n)
        elif k in ("food", *book.FOODS):
            scale = n
        elif k in (
            "area",
            "irrigation",
            "camps",
            "mastered",
            "splits",
            "trades",
            "animalsTraded",
            *book.WEIGHTED,
        ):
            scale = 1
        elif k in ("produced", "consumed", "yearsLived"):
            scale = size
        elif k in (*FLOWS, "births", "deaths"):
            scale = 0.05 * size
        else:
            scale = 0.05 * n
        u[:, :, INDEX[k]] = np.maximum(1, scale)
    return u


def changes(y, opening, scale):
    return np.arcsinh(y / scale[:, None]) - np.arcsinh(opening[:, None, None] / scale[:, None])


def standardizer(delta):
    # Same hold arms, including their continuations, across every curriculum.
    hold = delta[:, 0]
    n = np.isfinite(hold).sum(0)
    rms = np.sqrt(np.nansum(hold**2, axis=0) / np.maximum(1, n))
    return np.maximum(0.1, rms)


def invert(z, opening, scale, rms):
    origin = np.arcsinh(opening[:, None, None] / scale[:, None])
    raw = np.sinh(np.clip(z * rms + origin, -30.0, 30.0)) * scale[:, None]
    for j, k in enumerate(TARGETS):
        lo = -1.0 if k == "stratification" else 0.0
        hi = 1.0 if k in book.WEIGHTED else np.inf
        raw[..., j] = np.clip(raw[..., j], lo, hi)
    return raw
