"""Compress one public observation, a request and its public bands into economic records.

The typed network is deliberately smaller than a production policy. Equivalent sites
of a given kind share a row. Keep compressed-input aliases in the evaluation.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from anthropocene_rl.decision_interface import Observation

from . import preview_data as prior
from . import transition_ledger as book
from . import transition_policies as p

K = p.K
R = p.R
ROLES = (
    "Builder",
    "Carpenter",
    "ClayMiner",
    "Craftsperson",
    "Farmer",
    "Fisher",
    "Gatherer",
    "Herder",
    "Potter",
    "Steward",
    "Stonecutter",
    "Toolmaker",
    "Weaver",
    "Woodcutter",
)
TECHS = (
    "AnimalHusbandry",
    "Carpentry",
    "Construction",
    "Cultivation",
    "Dairying",
    "FishWeirs",
    "Irrigation",
    "KilnFiring",
    "Netmaking",
    "Plough",
    "Pottery",
    "Sailing",
    "Toolmaking",
    "Watercraft",
    "Weaving",
)
METADATA = (
    "village",
    "health",
    "skills",
    "civic",
    "land",
    "water",
    "herd",
    "grounds",
    "market",
    "parties",
    "flows",
    "time",
)
ITEMS = prior.ITEMS
NODES = (*METADATA, *ROLES, *ITEMS)
N = len(NODES)
IX = {k: i for i, k in enumerate(NODES)}
STATIC = 26
ORDER = 16
BANDS = 10
INPUT = STATIC + ORDER + BANDS
RECIPE = {
    "Civic": "CivicConstruction",
    "Sanitation": "SanitationConstruction",
    "Kiln": "KilnConstruction",
    "Weir": "WeirConstruction",
    "KilnPots": "Pots",
}
ACTIVITY = {
    "administer": "Steward",
    "expand": "Farmer",
    "cultivate": "PlantFood",
    "herd": "herd",
    "fish": "AquaticFood",
    "gather": "Gatherer",
}
PRIORITIES = ("NoOp", "Move", "Hunt", "Fish", "Prospect", "Reintegrate", "Dispatch")
SITE = (
    "biomass",
    "condition",
    "cultivable",
    "cultivation",
    "food",
    "irrigated",
    "moisture",
    "productivity",
    "river",
    "water",
)
HEALTH = (
    "nutrition",
    "welfare",
    "housing",
    "clothing",
    "water",
    "mortality",
    "fertility",
    "deficit",
    "crowding",
    "disease",
    "exposure",
    "starvation",
)
RULES = (
    "complexity",
    "stratification",
    "coverage",
    "sanitationCoverage",
    "sanitationWater",
    "recentTrade",
    "focus",
    "admission",
)
STANDARDS = (
    "production",
    "extraction",
    "irrigation",
    "traction",
    "herding",
    "livestock",
    "expedition",
    "migration",
    "fission",
    "trade",
    "pasture",
    "subsistence",
)
SPECIES = ("antelope", "bison", "camel", "cattle", "goat", "horse")


def named(row, names, m, offset=0):
    for i, key in enumerate(names):
        row[offset + i] += m.get(key, 0)


def item(c):
    return RECIPE.get(c, ACTIVITY.get(c, c))


def route(e):
    k, c = e.kind, e.concept
    if k in (
        K.ACCOUNT,
        K.ACTIVITY,
        K.PROFESSION,
        K.FACILITY,
        K.COMMODITY,
        K.SOURCE,
        K.POOL,
        K.RECIPE,
    ):
        mapped = item(c)
        return mapped if mapped in IX else ("herd" if k == K.COMMODITY else "village")
    if k == K.INSTITUTION:
        if c.startswith("livestock") or c == "pasture":
            return "herd"
        return {"expedition": "parties", "subsistence": "grounds"}.get(c, "civic")
    if k == K.FLOW:
        top, _, what = c.partition(".")
        if top in ("extraction", "production", "expedition") and item(what) in IX:
            return item(what)
        return {
            "demography": "flows",
            "trade": "market",
            "irrigation": "water",
            "traction": "herd",
            "herding": "herd",
            "livestock": "herd",
        }.get(top, "flows")
    if k == K.SETTLEMENT and e.provenance != "owned":
        return "market"
    return {
        K.CONTACT: "market",
        K.AGREEMENT: "market",
        K.OBLIGATION: "market",
        K.PARTY: "parties",
        K.TECHNOLOGY: "skills",
        K.COHORT: "health",
        K.TILE: "land",
        K.FIELD: "land",
        K.GROUND: "grounds",
        K.CLAIM: "grounds" if c == "Fish" else "herd",
        K.HERD: "herd",
        K.SURVEY: "land",
        K.SEGMENT: "water",
        K.PROJECT: "water",
        K.EXPEDITION: "parties",
    }.get(k, "village")


def neighbors(v):
    # Collapse sites and like receipts. Keep native relation and direction, deduplicate
    # parallel edges. Explicit aggregation dependencies follow the published book.
    names = {key: route(entity) for key, entity in v.entities.items()}
    edges = set()

    def add(a, b, r):
        if a != b:
            edges.add((IX[a], IX[b], int(r)))
            edges.add((IX[b], IX[a], len(R) + int(r)))

    for edge in v.edges:
        if edge.kind != R.NEIGHBORS:
            add(names[edge.source], names[edge.target], edge.kind)
    for k in METADATA:
        add("village", k, R.OWNS)
    for k in ROLES:
        add("health", k, R.ASSIGNED)
    for k in book.FOODS:
        add("Food", k, R.DRAWS)
    for a, b in (
        ("Farmer", "PlantFood"),
        ("Fisher", "AquaticFood"),
        ("Herder", "herd"),
        ("herd", "AnimalFood"),
        ("Gatherer", "PlantFood"),
        ("parties", "AnimalFood"),
        ("grounds", "AquaticFood"),
        ("land", "PlantFood"),
        ("water", "land"),
        ("CanalConstruction", "water"),
        ("WeirConstruction", "grounds"),
        ("market", "Food"),
        ("Food", "health"),
        ("CivicConstruction", "civic"),
        ("SanitationConstruction", "civic"),
        ("CivicMaintenance", "civic"),
        ("SanitationMaintenance", "civic"),
    ):
        add(a, b, R.SUPPLIES)
    return np.asarray(sorted(edges), dtype=np.int16)


class Public:
    """Only the typed, owner-authorized view can enter the observation encoder."""

    def __init__(self, v):
        if type(v) is not Observation:
            raise TypeError("actor observation required")
        self.camp = book.camp_id(v)
        home = p.home(self.camp)
        e = p.values(v.entities[home])
        state = np.zeros((N, STATIC), dtype=np.float64)
        self.residents = e["population"]
        self.people = e["linked"]
        self.years = v.scheduled_days / v.days_per_year
        self.jobs = {}
        self.positions = p.q.prices.positions(v).get(home, {})
        self.stock = {}
        self.staff = {
            int(k.split(":")[1]): p.values(x)["population"]
            for k, x in v.entities.items()
            if x.kind == K.PARTY and x.provenance == "owned"
        }
        self.staff[self.camp] = self.residents
        self.links = neighbors(v)
        for a, b, _ in self.links:
            state[a, 24] += 1
            state[b, 25] += 1
        last = v.previous[1] / v.days_per_year if v.previous else 0.0
        state[IX["time"], :5] = [
            self.years,
            v.start_days / v.days_per_year,
            last,
            float(last > 0),
            self.years / last if last else 0,
        ]
        named(
            state[IX["village"]],
            (
                "population",
                "linked",
                "free",
                "stationary",
                "maturity",
                "breeding",
                "agriculture",
                "husbandry",
                "fishing",
                "steward",
                "newDaughter",
                "fissionPolicy",
            ),
            e,
        )
        state[IX["village"], 12] = self.residents / max(1.0, self.people)
        named(state[IX["health"]], HEALTH, e)
        state[IX["health"], 12:24] = [float(x in e) for x in HEALTH]
        history = Counter()
        at = {x.source: x.target for x in v.edges if x.kind == R.AT}
        for key, x in sorted(v.entities.items()):
            k, c = x.kind, x.concept
            m = p.values(x)
            token = route(x)
            dest = state[IX[token]]
            if k == K.SOCIETY:
                self.need = max(1.0, self.people * m["consumption"])
                state[IX["Food"], 18:20] = [self.need, m["consumption"]]
            if k == K.PROFESSION:
                if c not in ROLES:
                    raise ValueError("extend role vocabulary")
                n = m["assigned"]
                self.jobs[c] = n
                dest[:4] = [1, m["enabled"], n, n / max(1, self.residents)]
            elif k in (K.ACCOUNT, K.FACILITY) and x.provenance == "owned":
                if token not in ITEMS:
                    raise ValueError(f"extend good vocabulary for {c}")
                self.stock[c] = self.stock.get(c, 0) + m["balance"]
                dest[0] = 1
                dest[1] += m["balance"]
                dest[2] += m["balance"] / max(self.people, 1)
            elif k == K.ACTIVITY and token in (*ROLES, *ITEMS):
                named(dest, ("baseRate", "equipment", "specialistOnly"), m, 4)
            elif k == K.TECHNOLOGY:
                if c in TECHS:
                    dest[TECHS.index(c)] = m["mastered"]
                dest[15] += m["mastered"]
                dest[16] += m.get("craftPractice", 0)
            elif k == K.INSTITUTION:
                if c == "governance":
                    named(dest, RULES, m)
                    dest[8] = 1
                elif c == "subsistence":
                    named(dest, ("fish", "pasture", "overuseFish", "overusePasture"), m, 8)
                elif c.startswith("livestock."):
                    named(dest, ("buy", "sell", "target", "traction", "bid", "ask"), m, 12)
            elif k == K.HERD:
                if x.provenance == "owned":
                    n = m["count"]
                    dest[0] += n
                    dest[1] += m.get("nutrition", 0) * n
                    dest[2] += m.get("management", 0) * n
                    if c in SPECIES:
                        dest[4 + SPECIES.index(c)] += n
                else:
                    dest[3] += m.get("estimate", 0)
            elif k == K.GROUND:
                dest[0] += 1
                named(dest, ("surveyed", "operated", "distance"), m, 1)
                if key in at:
                    dest[4] += p.values(v.entities[at[key]]).get("aquatic", 0)
            elif k == K.SEGMENT:
                named(dest, ("construction", "condition", "funded", "commissioning"), m)
            elif k == K.CONTACT:
                dest[0] += 1
                named(dest, ("seen", "moved"), m, 1)
            elif k == K.FIELD:
                named(dest, ("cultivation", "area", "soil", "service"), m, 0)
                dest[4] += 1
                dest[5] += float("soil" in m)
            elif k == K.TILE:
                named(dest, SITE, m, 6)
                dest[16] += 1
                dest[17] += float(x.provenance == "visible")
                dest[18] = max(dest[18], m.get("biomass", 0))
                dest[19] = max(dest[19], m.get("productivity", 0))
            elif k == K.SURVEY:
                named(dest, ("forage", "wild", "surveyed"), m, 20)
            elif k == K.PARTY and x.provenance == "owned":
                dest[0] += 1
                named(dest, ("population", "carried", "connected", "recall"), m, 1)
            elif k == K.FLOW:
                head = c.partition(".")[0]
                if head in STANDARDS:
                    history[head] += 1
                if c == "demography":
                    named(
                        dest,
                        (
                            "required",
                            "consumed",
                            "produced",
                            "received",
                            "births",
                            "deaths",
                            "exposure",
                        ),
                        m,
                    )
                elif head in ("extraction", "production", "expedition") and token in ITEMS:
                    dest[7] += m.get("output", 0) + m.get("amount", 0) + m.get("delivered", 0)
                    dest[8] += m.get("labor", 0)
                elif head == "trade":
                    named(dest, ("want", "give", "requester"), m, 3)
                elif c == "traction":
                    dest[18] += m.get("work", 0)
                elif c == "subsistence.Fish":
                    state[IX["grounds"], 5] += m.get("realized", 0)
                elif c == "subsistence.Pasture":
                    state[IX["herd"], 19] += m.get("realized", 0)
        named(state[IX["flows"]], STANDARDS, history, 7)
        for e in v.edges:
            u, d = v.entities[e.source], v.entities[e.target]
            if (
                e.kind == R.TARGETS
                and u.kind == K.AGREEMENT
                and d.kind == K.COMMODITY
                and d.concept in ITEMS
            ):
                named(state[IX[d.concept]], ("V", "K", "N", "floor", "offset"), p.values(u), 9)
            if e.kind == R.CONSUMES and u.kind == K.ACTIVITY:
                fields = {f.name: f.value for f in e.fields}
                state[IX[route(u)], 14] += fields.get("coefficient", 0)
                state[IX[route(d)], 15] += fields.get("coefficient", 0)
        for candidate in v.candidates:
            subject = candidate.subject
            family = candidate.family
            if family in PRIORITIES:
                state[IX["parties"], 5 + PRIORITIES.index(family)] += 1
            if (
                family in ("assign", "craft", "value", "activity", "extract")
                and candidate.target in v.entities
            ):
                z = IX[route(v.entities[candidate.target])]
                state[z, 16 if family in ("assign", "craft", "activity") else 17] += 1
            if family in ("CanalConstruction", "WeirConstruction"):
                state[IX[family], 16] += 1
            if (
                family in ("fish", "pasture", "expedition", "livestock", "Economy")
                and subject == home
            ):
                state[
                    IX["village"],
                    13 + ("fish", "pasture", "expedition", "livestock", "Economy").index(family),
                ] += 1
        food = sum(self.stock.get(k, 0) for k in book.FOODS)
        state[IX["Food"], :4] = [1, food, food / max(1, self.people), food / self.need]
        for name, n in self.positions.items():
            state[IX[name], 20] = n
        self.state = state

    def request(self, order, outlook):
        u = np.zeros((N, ORDER + BANDS), dtype=np.float64)
        home = u[IX["village"]]
        for row in order["orders"]:
            k = row["Kind"]
            if k in p.mv.POLICIES:
                ix = p.mv.POLICIES.index(k)
                u[IX["civic"], 3 * ix + int(row["Target"])] += 1
            elif k in PRIORITIES:
                ix = PRIORITIES.index(k)
                z = u[IX["parties"]]
                z[ix] += 1
                z[ix + 7] += row.get("Population", self.staff[row["Entity"]])
            else:
                raise ValueError(f"unsupported ordinary action {k}")
        for k in order["hunts"].values():
            if k == "Opportunistic":
                u[IX["parties"], 14] += 1
            if k == "NamedOnly":
                u[IX["parties"], 15] += 1
        scale = max(1, self.residents)
        work = max(1, self.residents * self.years)
        if len(outlook) != len(order["plans"]) or len(outlook) > 1:
            raise ValueError("forecast coverage")
        for plan, preview in zip(order["plans"], outlook, strict=True):
            if preview["Camp"] != plan["Camp"] or plan["Camp"] != self.camp:
                raise ValueError("foreign request")
            intent = plan["Intent"]
            assignments = {x["Role"]: x["Population"] for x in intent["Assignments"]}
            if sum(assignments.values()) != self.residents:
                raise ValueError("unbalanced labor")
            home[:4] = [1, len(plan["Work"]), plan["Idle"], len(plan["Extraction"])]
            for role in ROLES:
                n = assignments.get(role, 0)
                diff = n - self.jobs.get(role, 0)
                u[IX[role], :6] = [
                    n,
                    n / scale,
                    diff,
                    diff / scale,
                    min(1, abs(diff)),
                    n * self.years,
                ]
                home[4] += abs(diff) / scale
            for rank, job in enumerate(plan["Work"], 1):
                z = u[IX[item(job["Good"])]]
                size = job["Quantity"]
                z[:5] = [1, size, size / work, 1 / rank, len(job.get("Route", ()))]
            for claim in plan["Extraction"]:
                u[IX[claim["Material"]], 5] += claim["WorkerYears"]
                u[IX[claim["Role"]], 6] += claim["WorkerYears"]
            for q in intent["Labor"]["TradeValues"]:
                tag = q["Good"]
                opening = self.positions[tag]
                bid = q["V"] * math.exp(-q["K"] * opening / q["N"])
                u[IX[tag], 6:12] = [1, q["N"], q["V"], q["K"], q["Floor"], bid]
                u[IX["market"], 0] += 1
                if tag in ("Wood", "Food"):
                    u[IX["market"], 1 + int(tag == "Food")] = bid
            if "Livestock" in intent:
                m = intent["Livestock"]
                named(
                    u[IX["herd"]],
                    (
                        "Buy",
                        "Sell",
                        "UseTraction",
                        "TargetAnimals",
                        "MaximumSalePercent",
                        "MinimumFoodPerAnimal",
                        "MaximumFoodPerAnimal",
                    ),
                    m,
                )
                if m["Species"] in SPECIES:
                    u[IX["herd"], 8 + SPECIES.index(m["Species"])] = 1.0
            u[IX["herd"], 7] = intent.get("ManagedBreedingIntensity", 0)
            dest = intent.get("Pasture", {})
            u[IX["land"], :4] = [
                dest.get("Mode") == "Destination",
                dest.get("AwayPercent", 0),
                dest.get("AcceptPaidAccess", False),
                dest.get("MaximumFoodPerForage", 0),
            ]
            named(
                u[IX["grounds"]],
                ("FishHomePercent", "PastureHomePercent", "OveruseFish", "OverusePasture"),
                intent.get("Subsistence", {}),
            )
            for ground in plan["Grounds"]:
                x = u[IX["grounds"]]
                x[4] += 1
                x[5] += ground["Effort"] * ground["HarvestFraction"]
            expedition = intent.get("Expedition", {})
            if expedition.get("Mode") == "Target":
                code = expedition["TargetMaterial"]
                u[IX[code], 12:15] = [1, expedition["MaxCrewPercent"], expedition["AllowScouting"]]
                home[5] = expedition["MaxCrewPercent"]
            for code, values in preview["items"].items():
                if code not in ITEMS or len(values) != 8:
                    raise ValueError("unknown forecast")
                z = u[IX[code], ORDER:]
                z[:8] = values
                z[8] = 1
                normal = self.need if code in (*book.FOODS, "Food") else work
                z[9] = (0.5 * (values[0] + values[1]) - 0.5 * (values[2] + values[3])) / normal
        return u

    def encode(self, orders, outlooks):
        u = np.stack([self.request(x, y) for x, y in zip(orders, outlooks, strict=True)])
        a = np.concatenate((np.broadcast_to(self.state, (len(u), N, STATIC)), u), axis=-1)
        if not np.isfinite(a).all():
            raise ValueError("bad actor input")
        return np.arcsinh(a).astype(np.float32), self.links
