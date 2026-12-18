"""Public alternatives, plan-conditional previews and separately audited physical labels."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import torch

from . import crew_collect as crews
from . import price_collect as prices
from . import service_collect as services

c = crews.c
SCRIPTS = ("keep-3", "empty", "keep-0", "withdraw-3", "add-3")
ROLES = ("Farmer", "Gatherer", "Herder", "Fisher", "Craftsperson", "Builder")
PROJECTS = (
    "CivicConstruction",
    "SanitationConstruction",
    "KilnConstruction",
    "WeirConstruction",
    "CanalConstruction",
    "Housing",
)
MARKETS = ("provisional", "low", "high")
REFERENCE = SCRIPTS[0]
PREFIX = ("Builder", "supplies")
JOINT = ("supplies", *(f"{basis}/{k}" for basis in PREFIX for k in PROJECTS))


def funding(view, subject, recipe):
    # A request size in public units. Labor, inputs, rights and route checks
    # still apply on the native engine, even when the forecast is positive.
    pop = c.d.measures(view.entities[subject])["population"]
    cap = next((t.value for t in recipe.fields if t.name == "remaining"), math.inf)
    return min(cap, max(1, pop * view.scheduled_days / view.days_per_year * 0.05))


def construction(view, reference, selected):
    result = copy.deepcopy(reference)
    for plan in result["plans"]:
        home = "settlement:" + str(plan["Camp"])
        if any(x["Good"] == selected for x in plan["Work"]):
            continue
        targets = [
            x
            for x in view.candidates
            if x.subject == home
            and (
                x.family == selected
                or (x.family == "craft" and view.entities[x.target].concept == selected)
            )
        ]
        if not targets:
            continue
        option = min(targets, key=lambda x: (len(x.route), x.target, x.route))
        size = funding(view, home, option)
        if size > 0:
            order = services.production_plan(view, home, {}, [(option, size)])
            plan["Work"].extend(order["Work"])
    return result


def fishing(view, home):
    locations = {e.source: e.target for e in view.edges if e.kind == c.Relation.AT}
    sites = [x for x in view.candidates if x.subject == home and x.family == "fish"]
    if not sites:
        return []
    site = min(sites, key=lambda x: (c.d.measures(view.entities[x.target])["distance"], x.target))
    tile = int(locations[site.target].split(":")[1])
    return [dict(Tile=tile, ToolRank=0, Effort=1.0, HarvestFraction=1.0)]


def labor(view, reference, role, fraction):
    result = reference
    for j, plan in enumerate(reference["plans"]):
        if role not in crews.roles(view, plan["Camp"]):
            continue
        free = crews.availability(plan)
        if not free or max(free.values()) < 1:
            continue
        source = min(free, key=lambda k: (-free[k], k))
        if source == role:
            continue
        pop = sum(x["Population"] for x in plan["Intent"]["Assignments"])
        shift = min(max(1, math.floor(fraction * pop)), free[source])
        result = crews.intervention(result, j, source, role, shift, False)
        dest = result["plans"][j]
        if role == "Fisher" and not dest["Grounds"]:
            dest["Grounds"] = fishing(view, "settlement:" + str(plan["Camp"]))
    return result


def prices_at(reference, stock, rule):
    if rule not in MARKETS:
        raise ValueError("unknown schedule")
    out = copy.deepcopy(reference)
    for plan in out["plans"]:
        visible = stock.get("settlement:" + str(plan["Camp"]), {})
        bids = []
        for key, size in sorted(visible.items()):
            if rule == "provisional":
                continue
            price = 1.0 if key == "Wood" else (0.5 if rule == "low" else 3.0)
            n = 1.0 + size
            bids.append(
                dict(
                    Good=key, Exponential=True, N=n, K=1.0, Floor=0.0, V=price * math.exp(size / n)
                )
            )
        plan["Intent"]["Labor"]["TradeValues"] = bids
    return out


def choices(view, original, seed, shape, t, owner):
    # No label, hidden availability test or supplier action enters this function.
    key = hashlib.sha256(f"services/v1/{seed}/{shape}/{t}/{owner}".encode()).digest()
    basis = services.frame(view, key)
    variants = list(services.programs(view, basis))
    scripts = {k: dict(basis, plans=[v[k] for v in variants]) for k in SCRIPTS}
    ref = scripts[REFERENCE]
    size = (0.05 if key[0] < 128 else 0.2) if seed == 83 else 0.1
    stock = prices.positions(view)
    scripts.update({k: labor(view, ref, k, size) for k in ROLES})
    scripts.update({k: construction(view, ref, k) for k in PROJECTS})
    scripts["supplies"] = construction(
        view, construction(view, scripts["Builder"], "HandTools"), "HousingMaterial"
    )
    for basis in PREFIX:
        scripts.update({basis + "/" + k: construction(view, scripts[basis], k) for k in PROJECTS})
    scripts.update({k: prices_at(ref, stock, k) for k in MARKETS})
    requests, lookup = [], {}
    if any(i != c.store(v, lookup, requests) for i, v in enumerate(original)):
        raise ValueError("duplicated original draws")
    slots = {k: c.store(z, lookup, requests) for k, z in scripts.items()}
    return requests, slots


def propose(view, root, raw, seed, shape):
    original = raw["requests"]
    proposals, slots = choices(view, original, seed, shape, root["t"], root["owner"])
    # JSON conversion unifies numeric hunt keys in new and replayed submissions.
    return dict(
        requests=json.loads(json.dumps(proposals, allow_nan=False)), slots=slots, old=len(original)
    )


def verify(menu, raw, result):
    services.verify(raw, result, menu["requests"])
    for y, ledger in zip([result["native"], *result["labels"]], result["ledgers"], strict=True):
        if (
            len(ledger["deals"]) not in (1, 2)
            or sum(map(len, ledger["deals"])) != y["deliveries"]
            or not 0 <= ledger["eligible"] <= ledger["residents"]
        ):
            raise ValueError("trade receipts and handoff differ")
    for comp, body, src in zip(
        result["comparison"], menu["requests"], result["sources"][1:], strict=True
    ):
        before = src[0]
        if (
            comp["camps"] != len(body["plans"])
            or comp["fishing"] > before["fishing"] + 1e-6
            or comp["plant"] > before["crop"] + before["terrestrial"] + 1e-6
            or comp["livestock"] > before["products"] + 1e-6
        ):
            raise ValueError("projected coverage and settlement differ")
    k = menu["old"]
    if (
        menu["requests"][:k] != raw["requests"]
        or result["execution"][:k] != raw["execution"]
        or set(range(k, len(menu["requests"]))) - set(menu["slots"].values())
    ):
        raise ValueError("inconsistent manual intervention")
    indices = menu["slots"]
    ref = indices[REFERENCE]
    prior = result["labels"][ref]
    for name in MARKETS:
        j = indices[name]
        if (
            result["ledgers"][j + 1]["deals"][0] != result["ledgers"][ref + 1]["deals"][0]
            or result["sources"][j + 1][0] != result["sources"][ref + 1][0]
            or result["comparison"][j] != result["comparison"][ref]
        ):
            raise ValueError("same-turn market or work mismatch")
        if result["outlook"][j] != result["outlook"][ref]:
            raise ValueError("price changed a blind outlook")
        if any(
            y != result["labels"][j][key] for key, y in prior.items() if key.startswith("first")
        ):
            raise ValueError("a new price changed first physical settlement")
        if result["observations"][j] != result["observations"][ref]:
            raise ValueError("anticipatory price effect")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", choices=crews.PANEL, default=crews.PANEL)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(73, 79, 83), default=(73, 79, 83))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for s, shape in (*crews.FIT, *crews.HELD):
        if s in args.seeds and shape in args.shapes:
            crews.collect(
                args.path,
                args.probe,
                s,
                shape,
                args.limit,
                proposer=propose,
                validator=verify,
                preview=True,
            )
