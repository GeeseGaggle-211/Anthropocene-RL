"""Additional actor-only decision programs. No scorer, achieved result or future supplier."""

from __future__ import annotations

import copy
import hashlib
from functools import lru_cache

from . import dagger_data as d
from . import transition_crafts as crafts

p = d.p
CORE = ("hold", *p.STYLES)
BLOCKS = ("donors", "prices", "production", "subsistence", "institutions", "investment")
CROSS = "cross"
M = 13
BIDS = {
    "prices": (
        ("low", 0.24, 0),
        ("high", 5.4, 0),
        ("floor", 1, 0.75),
        ("buyer", 3, 0.45),
        ("seller", 0.5, 0.45),
        ("lock", 1, 1),
    ),
    CROSS: (("low-test", 0.37, 0), ("high-test", 3.17, 0)),
}
# Each block offers six policies in addition to the old reference and six strategies.
MOVES = (
    ("Steward", "Farmer"),
    ("Steward", "Herder"),
    ("Farmer", "Steward"),
    ("Farmer", "Herder"),
    ("Gatherer", "Fisher"),
    ("Gatherer", "Steward"),
)


def rotation(key, purpose, count):
    """Control the research schedule outside the model. Never pass this to the scorer."""
    return (
        int.from_bytes(hashlib.sha256(f"agg/v1/{key}/{purpose}".encode()).digest()[:8], "big")
        % count
    )


def block(key, wave, turn):
    if wave == 0:
        return CROSS
    if wave not in d.WAVES:
        raise ValueError("invalid curriculum")
    return BLOCKS[(rotation(key, f"block-{wave}", 2 * wave) + turn - 1) % (2 * wave)]


def supplier(view, wave, turn, index, fixed=False):
    # Choices in the same frame are private. A changed quote takes effect later.
    pair = ((0.66, 2.61), (0.42, 6.0), (0.66, 1.93), (0.32, 4.4))[wave]
    change = (3, 2, 3, 2)[wave]
    flip = not fixed and (turn >= change) and (wave != 3 or turn < 4)
    start = rotation(index, f"supplier-{wave}", 2)
    plan, stock = p.base(view)
    p.quotes(plan, stock, pair[start ^ int(flip)])
    return plan


@lru_cache(maxsize=96)
def town_slots(split, wave, turn):
    """An exogenous assignment of scripts to fixtures. Never used by a learned scorer."""
    keys = [
        key
        for seed in (*d.f.SEEDS, d.c.visits.HELD)
        for i in range(36)
        for key in [f"{seed}-Towns-{i}"]
        if d.partition(key) == split
    ]
    if not keys or len(keys) % 12:
        raise ValueError("imbalanced script cohort")

    def salt(k):
        return rotation(k, f"scripts/{wave}/{turn}", 2**63)

    return {key: 1 + i % 12 for i, key in enumerate(sorted(keys, key=salt))}


def script(view, menu, wave, key, turn):
    """Alternate between core and additional behavior across actors and turns."""
    if len(menu) != M:
        raise ValueError("script menu width")
    if "-Towns-" in key:
        return town_slots(d.partition(key), wave, turn)[key]
    draw = p.schedule(view, f"aggregate-{wave}")
    return 1 + draw[1] % 6 if draw[0] % 2 else 7 + draw[1] % 6


def move(view, ref, source, targets, portion):
    proposal = ref
    for j, plan in enumerate(ref["plans"]):
        roles = p.q.crews.roles(view, plan["Camp"])
        target = next((a for a in targets if a in roles and a != source), None)
        free = p.q.crews.availability(plan).get(source, 0)
        if not free or target is None:
            continue
        count = min(free, max(1, round(free * portion)))
        proposal = p.q.crews.intervention(proposal, j, source, target, count, False)
        updated = proposal["plans"][j]
        if target == "Fisher" and not updated["Grounds"]:
            updated["Grounds"] = p.q.fishing(view, p.home(plan["Camp"]))
    return proposal


def jobs(view, ref, names):
    for name in names:
        ref = p.q.construction(view, ref, name)
    return ref


def quotes(ref, stock, price, reserve):
    proposal = copy.deepcopy(ref)
    p.quotes(proposal, stock, price, reserve)
    return proposal


def community(view, ref):
    result = {}
    for style in ("commons", "capital"):
        program = copy.deepcopy(ref)
        p.institutions(view, program, style)
        result["rules-" + style] = program
        staff = "Steward" if style == "commons" else "Builder"
        funded = p.workforce(view, copy.deepcopy(program), (staff,), 0.08)
        result["staff-" + style] = funded
        work = (
            ("CivicMaintenance", "SanitationMaintenance")
            if style == "commons"
            else ("HousingMaterial", "Housing")
        )
        result["fund-" + style] = jobs(view, funded, work)
    return result


def investment(view, ref):
    # Explicit tradeoffs between housing, kilns and irrigation, then a public combination.
    result = {}
    for name, staff in (
        ("CanalConstruction", "Farmer"),
        ("KilnConstruction", "Builder"),
        ("Housing", "Builder"),
    ):
        result[name] = jobs(view, ref, [name])
        crew = p.workforce(view, copy.deepcopy(ref), (staff,), 0.12)
        result[name + "-bundle"] = jobs(view, crew, ["HousingMaterial", name])
    return result


def subsistence(view, ref, stock):
    result = {}
    for style, role in (("water", "Fisher"), ("pastoral", "Herder"), ("fields", "Farmer")):
        program = copy.deepcopy(ref)
        p.resources(view, program, style, 0.11)
        result["rights-" + style] = program
        staff = p.workforce(view, copy.deepcopy(program), (role, "Gatherer"), 0.09)
        result["food-" + style] = quotes(staff, stock, 1.6, 0.2)
    return result


def crossed(view, ref, stock):
    result = {name: quotes(ref, stock, price, reserve) for name, price, reserve in BIDS[CROSS]}
    # New compositions or quantities, with fallback to public legal transfers.
    rescue = move(view, ref, "Farmer", ("Steward", "Gatherer"), 0.055)
    result["social-insurance"] = quotes(rescue, stock, 2.45, 0.33)
    redeploy = move(view, ref, "Steward", ("Fisher", "Herder", "Gatherer"), 0.7)
    result["coastal-shift"] = jobs(view, redeploy, ["FishingTools", "HerdingTools"])
    develop = crafts.programs(view, ref, True)["staff-materials"]
    result["waterworks"] = jobs(
        view, develop, ["CanalConstruction", "WeirConstruction", "HousingMaterial"]
    )
    exchange = p.choose(view, (ref, stock), "mixed", 0.155)
    p.institutions(view, exchange, "commons")
    result["cooperative"] = quotes(exchange, stock, 1.48, 0.55)
    return result


def menu(view, group):
    core = p.menu(view, CORE)
    ref = core["hold"]
    stock = p.q.prices.positions(view)
    if group == "donors":
        portion = (0.08, 0.25, 0.5, 1)[p.schedule(view, "donor-size")[0] % 4]
        more = {f"{a}-{b}": move(view, ref, a, [b], portion) for a, b in MOVES}
    elif group == "prices":
        more = {name: quotes(ref, stock, price, floor) for name, price, floor in BIDS[group]}
    elif group == "production":
        bundle = crafts.programs(view, ref, True)
        more = {k: v for k, v in bundle.items() if k not in ("hold", "staff-work")}
    elif group == "subsistence":
        more = subsistence(view, ref, stock)
    elif group == "institutions":
        more = community(view, ref)
    elif group == "investment":
        more = investment(view, ref)
    elif group == CROSS:
        more = crossed(view, ref, stock)
    else:
        raise ValueError("unknown block")
    full = core | more
    if len(full) != M or tuple(full)[: len(CORE)] != CORE:
        raise ValueError("unexpected curriculum")
    return full
