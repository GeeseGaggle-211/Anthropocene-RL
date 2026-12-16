"""Public rule programs for the state-prediction diagnostic. No learned scores or labels."""

from __future__ import annotations

import copy
import hashlib
import math
from collections import defaultdict

from . import movement_collect as mv
from . import preview_collect as q

K = q.c.d.K
R = q.c.Relation
values = q.c.d.measures
STYLES = ("fields", "pastoral", "water", "capital", "commons", "merchant")
LEVELS = (0.06, 0.10, 0.14, 0.18, 0.22, 0.26)
PROBES = ("Farmer", "Herder", "Fisher", "Gatherer", "cheap", "dear", "suspend", "mixed")
REPEAT = tuple(f"steady/{i}" for i in range(len(STYLES)))
HELD = ("hold", *STYLES, "steady/2", *PROBES)
FIT = ("hold", *STYLES, *REPEAT)
# Style, willingness to pay for food in units of wood, priority list, public work.
STRATEGIES = {
    "fields": (0.66, ("Farmer", "Gatherer"), ("FarmTools", "CanalConstruction")),
    "pastoral": (1.32, ("Herder", "Gatherer"), ("HerdingTools", "LightHousing")),
    "water": (0.52, ("Fisher", "Gatherer"), ("FishingTools", "WeirConstruction")),
    "capital": (
        1.93,
        ("Builder", "Craftsperson", "Toolmaker", "Gatherer"),
        ("HousingMaterial", "KilnConstruction", "Housing", "CanalConstruction"),
    ),
    "commons": (
        1.05,
        ("Steward", "Builder", "Gatherer"),
        (
            "CivicMaintenance",
            "SanitationMaintenance",
            "CivicConstruction",
            "SanitationConstruction",
        ),
    ),
    "merchant": (
        3.6,
        ("Woodcutter", "Stonecutter", "Craftsperson", "Gatherer"),
        ("HandTools", "Tools", "Pots"),
    ),
    "mixed": (
        2.61,
        ("Herder", "Fisher", "Farmer", "Gatherer"),
        ("HousingMaterial", "WeirConstruction", "CanalConstruction", "Housing"),
    ),
}


def home(camp):
    return f"settlement:{camp}"


def schedule(view, salt):
    """Randomization of collection only. IDs and this permutation are excluded from features."""
    key = sorted(c.subject for c in view.candidates if c.family in mv.ORDINARY)
    return hashlib.sha256(f"tx-v1/{salt}/{view.turn}/{key}".encode()).digest()


def held_work(view, subject, choices):
    e = values(view.entities[subject])
    jobs = {
        view.entities[c.target].concept: int(values(view.entities[c.target])["assigned"])
        for c in choices
        if c.family == "assign"
    }
    jobs["Gatherer"] = int(e["population"]) - sum(n for k, n in jobs.items() if k != "Gatherer")
    if min(jobs.values()) < 0:
        raise ValueError("invalid starting staff")
    plan = q.services.production_plan(view, subject, jobs, [])
    intent = plan["Intent"]
    if subject + "/policy/subsistence" in view.entities:
        intent["Subsistence"] = dict(
            FishHomePercent=60,
            PastureHomePercent=60,
            OveruseFish=False,
            OverusePasture=False,
            Automatic=False,
        )
    if subject + "/policy/expedition" in view.entities:
        intent["Expedition"] = dict(Mode="Off", MaxCrewPercent=0, AllowScouting=False)
    if e["husbandry"]:
        intent["ManagedBreedingIntensity"] = e["breeding"]
        if subject + "/policy/pasture" in view.entities:
            intent["Pasture"] = dict(Mode="Home")
        species = {view.entities[c.target].concept for c in choices if c.family == "livestock"}
        if species:
            existing = {
                e.concept
                for e in view.entities.values()
                if e.kind == K.HERD and e.provenance == "owned"
            }
            chosen = min(species, key=lambda x: (x not in existing, x != "cattle", x))
            intent["Livestock"] = dict(
                Automatic=False,
                Species=chosen,
                Buy=False,
                Sell=False,
                UseTraction=False,
                TargetAnimals=max(1, int(0.07 * e["population"])),
                MaximumSalePercent=10,
                MinimumFoodPerAnimal=20,
                MaximumFoodPerAnimal=45,
            )
    return plan


def base(view):
    candidates = defaultdict(list)
    for c in view.candidates:
        candidates[c.subject].append(c)
    orders, hunts, plans = [], {}, []
    for subject, choices in sorted(candidates.items()):
        by_kind = {c.family for c in choices}
        if "Economy" in by_kind:
            plans.append(held_work(view, subject, choices))
        elif mv.ORDINARY & by_kind:
            order, mode = next(
                z
                for c in choices
                if c.family == "NoOp"
                for z in mv.variants(c)
                if z[1] in (None, "Abstain")
            )
            orders.append(order)
            if mode:
                hunts[order["Entity"]] = mode
        for name in mv.POLICIES:
            if name not in by_kind:
                continue
            if name == "FissionPolicy":
                old = values(view.entities[subject])["fissionPolicy"]
            elif subject + "/civic" in view.entities:
                old = values(view.entities[subject + "/civic"])[
                    "focus" if name == "CivicFocus" else "admission"
                ]
            else:
                old = 0
            if old not in {c.fields[0].value for c in choices if c.family == name}:
                raise ValueError("unavailable prior institution")
            orders.append(dict(Entity=mv.address(subject), Kind=name, Target=int(old)))
    prior = dict(orders=orders, hunts=hunts, plans=plans)
    prior["plans"] = [p["keep-3"] for p in q.services.programs(view, prior)]
    stock = q.prices.positions(view)
    quotes(prior, stock, 1.0)
    return prior, stock


def quotes(program, stock, price, reserve=0.0):
    """Set the opening marginal price at visible stocks. Buy and sell remain voluntary."""
    for plan in program["plans"]:
        bids = []
        for name, n in sorted(stock.get(home(plan["Camp"]), {}).items()):
            denom = max(n + 1.0, {"Wood": 38.0, "Food": 1600.0}.get(name, 160.0))
            marginal = 1.0 if name == "Wood" else price if name == "Food" else math.sqrt(price)
            bids.append(
                dict(
                    Good=name,
                    Exponential=True,
                    K=1.0,
                    N=denom,
                    Floor=n * reserve,
                    V=marginal * math.exp(n / denom),
                )
            )
        plan["Intent"]["Labor"]["TradeValues"] = bids


def navigation(view, program, style, fraction):
    # Moving or dispatching the home in place of a plan is outside this particular test.
    # Parties and homes without a plan may still move, fish, hunt, prospect and return.
    by_entity = defaultdict(list)
    for c in view.candidates:
        if c.family in mv.ORDINARY and c.family not in {"Dispatch", "Economy"}:
            by_entity[mv.address(c.subject)].append(c)
    ranks = {
        "water": ("Fish", "Hunt", "Move"),
        "commons": ("Reintegrate", "Hunt", "Fish"),
        "fields": ("Reintegrate", "Fish", "Hunt"),
        "pastoral": ("Hunt", "Move", "Fish"),
        "merchant": ("Prospect", "Move", "Hunt"),
        "capital": ("Prospect", "Reintegrate", "Move"),
        "mixed": ("Fish", "Reintegrate", "Hunt", "Move"),
        "steady": ("Hunt", "Fish", "Reintegrate", "Move"),
    }[style]
    for j, order in enumerate(program["orders"]):
        if order["Kind"] != "NoOp":
            continue
        ix = order["Entity"]
        for k in ranks:
            options = sorted(
                (c for c in by_entity[ix] if c.family == k), key=lambda c: (c.target, c.route)
            )
            if not options:
                continue
            idx = min(len(options) - 1, int(len(options) * fraction * 3))
            row, mode = list(mv.variants(options[idx]))[-1]
            program["orders"][j] = row
            program["hunts"].pop(ix, None)
            if mode:
                program["hunts"][ix] = mode
            break
        else:
            if ix in program["hunts"]:
                program["hunts"][ix] = "Opportunistic"


def workforce(view, result, roles, fraction):
    # One real transfer, even when the recipient already holds the largest job share.
    for i, plan in enumerate(result["plans"]):
        offered = q.crews.roles(view, plan["Camp"])
        role = next((k for k in roles if k in offered), None)
        if role is None:
            continue
        free = q.crews.availability(plan)
        donor = min(
            (k for k, n in free.items() if n and k != role),
            key=lambda k: (-free[k], k),
            default=None,
        )
        if donor is None:
            continue
        staff = sum(x["Population"] for x in plan["Intent"]["Assignments"])
        size = min(free[donor], max(1, math.floor(staff * fraction)))
        result = q.crews.intervention(result, i, donor, role, size, False)
        dest = result["plans"][i]
        if role == "Fisher" and not dest["Grounds"]:
            dest["Grounds"] = q.fishing(view, home(plan["Camp"]))
        if role in ("Woodcutter", "Stonecutter"):
            # Refresh the requested worker-years on the original visible sources.
            refresh = next(q.services.programs(view, dict(plans=[dest])))["keep-3"]
            dest["Extraction"] = refresh["Extraction"]
    return result


def institutions(view, program, style):
    targets = {
        "commons": {"CivicFocus": 1, "ImmigrationPolicy": 1, "FissionPolicy": 2},
        "capital": {"CivicFocus": 2, "ImmigrationPolicy": 2, "FissionPolicy": 1},
        "merchant": {"ImmigrationPolicy": 1},
        "mixed": {"CivicFocus": 1, "ImmigrationPolicy": 2},
    }.get(style, {})
    for order in program["orders"]:
        if order["Kind"] in targets:
            value = targets[order["Kind"]]
            if any(
                c.subject == home(order["Entity"])
                and c.family == order["Kind"]
                and c.fields[0].value == value
                for c in view.candidates
            ):
                order["Target"] = value


def resources(view, program, style, fraction):
    for plan in program["plans"]:
        subject = home(plan["Camp"])
        intent = plan["Intent"]
        if "ManagedBreedingIntensity" in intent:
            if style in ("pastoral", "mixed"):
                intent["ManagedBreedingIntensity"] = min(1.0, 0.68 + fraction)
            if "Livestock" in intent:
                intent["Livestock"].update(
                    Buy=style in ("pastoral", "mixed"),
                    Sell=style == "merchant",
                    UseTraction=style in ("pastoral", "fields", "mixed"),
                )
            if "Pasture" in intent and style == "pastoral":
                sites = sorted(
                    c.target
                    for c in view.candidates
                    if c.family == "pasture" and c.subject == subject
                )
                if sites and fraction > 0.13:
                    intent["Pasture"] = dict(
                        Mode="Destination",
                        Destination=mv.address(sites[0]),
                        AwayPercent=round(fraction * 200),
                        AcceptPaidAccess=True,
                        MaximumFoodPerForage=0.18,
                    )
        if "Subsistence" in intent:
            if style == "water":
                intent["Subsistence"].update(FishHomePercent=85, OveruseFish=fraction >= 0.2)
            if style == "pastoral":
                intent["Subsistence"].update(PastureHomePercent=80, OverusePasture=fraction >= 0.2)
        if style == "merchant" and "Expedition" in intent:
            sites = sorted(
                (c for c in view.candidates if c.family == "expedition" and c.subject == subject),
                key=lambda c: (view.entities[c.target].concept != "Wood", c.target),
            )
            cap = int(values(view.entities[subject + "/policy/expedition"])["limit"])
            if sites and cap:
                chosen = sites[0].target
                at = next(e.target for e in view.edges if e.source == chosen and e.kind == R.AT)
                intent["Expedition"].update(
                    Mode="Target",
                    TargetTile=mv.address(at),
                    TargetMaterial=view.entities[chosen].concept,
                    MaxCrewPercent=min(cap, max(1, round(100 * fraction))),
                    AllowScouting=True,
                )


def choose(view, prepared, style, fraction):
    reference, stock = prepared
    if style == "hold":
        return reference
    if style in q.ROLES:
        return workforce(view, reference, [style], fraction)
    result = copy.deepcopy(reference)
    if style in ("cheap", "dear", "supplier", "shock"):
        quotes(result, stock, {"cheap": 0.23, "dear": 5.5, "supplier": 0.42, "shock": 6.0}[style])
        return result
    if style == "suspend":
        for plan in result["plans"]:
            plan["Work"] = []
        return result
    if style == "steady":
        # A single adaptive script at six strengths. Keep the same economic priorities.
        e = [values(view.entities[home(p["Camp"])]) for p in result["plans"]]
        hungry = any(x.get("deficit", 0) > 0 or x.get("nutrition", 1) < 0.95 for x in e)
        roles = ("Farmer", "Gatherer") if hungry else ("Builder", "Farmer", "Gatherer")
        price = (2.0 if hungry else 0.9) * (1 + fraction)
        projects = ("FarmTools",) if hungry else ("HousingMaterial", "Housing")
    else:
        price, roles, projects = STRATEGIES[style]
    quotes(result, stock, price)
    navigation(view, result, style, fraction)
    institutions(view, result, style)
    resources(view, result, style, fraction)
    result = workforce(view, result, roles, fraction)
    for project in projects:
        result = q.construction(view, result, project)
    return result


def menu(view, names):
    prepared = base(view)
    offset = schedule(view, "strength")[0] % len(LEVELS)
    options = {}
    for name in names:
        style = name
        if name.startswith("steady/") or name in STYLES:
            j = REPEAT.index(name) if name in REPEAT else STYLES.index(name)
            fraction = LEVELS[(offset + j) % len(LEVELS)]
            if name.startswith("steady/"):
                style = "steady"
        else:
            fraction = 0.115
        options[name] = choose(view, prepared, style, fraction)
    return options


def assignment(view, branches):
    # Independently cycle the action and intensity for each village, keeping paired doses.
    offset = schedule(view, "initiative")[0] % len(STYLES)
    return {
        b: group[(group.index(b) + offset) % len(group)] if group else b
        for b in branches
        for group in [
            STYLES if b in STYLES else REPEAT if b in REPEAT and "steady/0" in branches else ()
        ]
    }


def continue_policy(view, peer=False, switched=False, *, stream=0):
    if peer:
        style = "shock" if switched else "supplier"
        return choose(view, base(view), style, 0.1)
    draw = schedule(view, f"continuation/{stream}")
    style = (*STYLES, "steady", "hold")[draw[0] % 8]
    return choose(view, base(view), style, LEVELS[draw[1] % 6])
