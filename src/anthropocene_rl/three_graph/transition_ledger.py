"""Count descendant stocks once, and interval flows against their native parties."""

from __future__ import annotations

import math
from collections import Counter

from .transition_policies import K, values

FOODS = ("PlantFood", "AnimalFood", "AquaticFood")
WEIGHTED = ("nutrition", "housing", "welfare", "stratification", "coverage", "complexity")
FLOW = (
    "produced",
    "consumed",
    "required",
    "received",
    "exposure",
    "harvest",
    "pasture",
    "traction",
    "delivery",
    "expedition",
    "dairy",
    "animalsTraded",
)
EXACT = (
    "births",
    "deaths",
    "migrants",
    "outgoing",
    "splits",
    "trades",
    "foodIn",
    "foodOut",
    "yearsLived",
    "welfareYears",
)


def camp_id(view):
    # The single-home condition is a checked property of this specific panel.
    homes = [
        int(k.split(":")[1])
        for k, e in view.entities.items()
        if e.kind == K.SETTLEMENT and e.provenance == "owned"
    ]
    if len(homes) != 1:
        raise ValueError(f"expected one primary settlement for these saves, got {homes}")
    return homes[0]


def founders(views):
    parents = {camp_id(v): i for i, v in views.items()}
    if len(parents) != len(views):
        raise ValueError("multiple controllers")
    return parents


def add_flow(x, c, m):
    if c == "demography":
        for k in ("produced", "consumed", "required", "received", "exposure"):
            x[k] += m[k]
        x["foodRecords"] += 1
    elif c == "subsistence.Fish":
        x["harvest"] += m["realized"]
    elif c == "subsistence.Pasture":
        x["pasture"] += m["realized"]
    elif c == "traction":
        x["traction"] += m["work"]
    elif c == "irrigation":
        x["delivery"] += m["delivery"]
    elif c.startswith("expedition."):
        x["expedition"] += m["delivered"]
    elif c.startswith("herding."):
        x["dairy"] += m["milk"]
    elif c.startswith("livestock."):
        x["animalsTraded"] += m["delivered"]


def state(views, parents):
    stocks = {i: Counter() for i in set(parents.values())}
    for v in views.values():
        camp = camp_id(v)
        x = stocks[parents[camp]]
        n = values(v.entities[f"settlement:{camp}"])["linked"]
        x["people"] += n
        x["camps"] += 1
        for e in v.entities.values():
            if e.provenance != "owned" and not (e.kind == K.FLOW and e.provenance == "receipt"):
                continue
            k, c = e.kind, e.concept
            if k in (K.ACCOUNT, K.FACILITY):
                x[c] += values(e)["balance"]
            elif k == K.HERD:
                x["herd"] += values(e)["count"]
            elif k == K.TECHNOLOGY:
                x["mastered"] += values(e)["mastered"]
            elif k == K.FIELD:
                m = values(e)
                x["area"] += m["cultivation"]
                if "soil" in m:
                    x["soilSum"] += m["soil"]
                    x["soilCount"] += 1
            elif k == K.SEGMENT:
                x["irrigation"] += values(e)["construction"]
            elif k == K.SETTLEMENT or (k == K.INSTITUTION and c == "governance"):
                m = values(e)
                for name in WEIGHTED:
                    if name in m:
                        x[name] += n * m[name]
                        x["weight/" + name] += n
            elif k == K.FLOW:
                add_flow(x, c, values(e))
    for x in stocks.values():
        x["food"] = sum(x[k] for k in FOODS)
        for name in WEIGHTED:
            if x["weight/" + name]:
                x[name] /= x["weight/" + name]
        if x["soilCount"]:
            x["soil"] = x["soilSum"] / x["soilCount"]
    return stocks


def close(before, views, parents, record):
    updated = parents.copy()
    flows = {i: Counter() for i in before}
    for row in record["Demographics"]:
        x = flows[parents[row["Camp"]]]
        x["births"] += row["GrossBirths"]
        x["deaths"] += row["GrossDeaths"]
        x["yearsLived"] += row["PersonYears"]
        x["welfareYears"] += row["PersonYears"] * row["QoL"]
        x["demographics"] += 1
    for row in record["Fissions"]:
        child = row["DaughterCamp"]
        if child in updated:
            raise ValueError("reused camp")
        founder = parents[row["ParentCamp"]]
        updated[child] = founder
        flows[founder]["splits"] += 1
    for row in record["Migrations"]:
        flows[updated[row["SourceCamp"]]]["outgoing"] += row["Migrants"]
        flows[updated[row["DestinationCamp"]]]["migrants"] += row["Migrants"]
    for row in record["Trades"]:
        for party, imports, exports in (
            ("Requester", "Want", "Give"),
            ("Responder", "Give", "Want"),
        ):
            x = flows[parents[row[party]]]
            x["trades"] += 1
            if row[imports] == "Food":
                x["foodIn"] += row[imports + "Quantity"]
            if row[exports] == "Food":
                x["foodOut"] += row[exports + "Quantity"]
    if (
        sum(x["births"] for x in flows.values()) != record["Growth"]
        or sum(x["deaths"] for x in flows.values()) != record["Deaths"]
    ):
        raise ValueError("incomplete demography")
    after = state(views, updated)
    for i, x in after.items():
        f = flows[i]
        x.update(f)
        expected = (
            before[i].get("people", 0) + f["births"] - f["deaths"] + f["migrants"] - f["outgoing"]
        )
        if expected != x["people"]:
            raise ValueError(
                f"founder {i} population discrepancy: expected {expected}, got {x['people']}"
            )
        if not all(math.isfinite(z) for z in x.values()):
            raise ValueError("nonfinite stock")
    return after, updated
