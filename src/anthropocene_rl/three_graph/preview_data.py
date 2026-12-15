"""Read public decision ledgers before settlement. Build supervised responses separately."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from . import preview_collect as q
from . import service_probe as services
from . import union_probe as mix
from . import wego_probe as wego
from .landscape_report import checksum, matches

p = mix.p
d = p.d
K = p.ld.K
R = q.c.Relation
SLOTS = (*q.SCRIPTS, *q.ROLES, *q.PROJECTS, *q.JOINT, *q.MARKETS)
ITEMS = (
    "Food",
    "PlantFood",
    "AnimalFood",
    "AquaticFood",
    "Stone",
    "Clay",
    "Wood",
    "HandTools",
    "Pots",
    "Cloth",
    "FarmTools",
    "Housing",
    "Tools",
    "AnimalFabric",
    "LightHousing",
    "HerdingTools",
    "HousingMaterial",
    "FishingTools",
    "CanalConstruction",
    "CanalMaintenance",
    "CivicConstruction",
    "CivicMaintenance",
    "SanitationConstruction",
    "SanitationMaintenance",
    "KilnConstruction",
    "WeirConstruction",
    "CopperTools",
    "ToolService",
    "Clothing",
    "Shelter",
)
MAT = ("Clay", "Stone", "Wood", "HousingMaterial", "PlantFood", "AnimalFood", "AnimalFabric")
DEMOGRAPHY = ("required", "consumed", "produced", "received", "births", "deaths")
REGIMES = ("plain", "ledger", "outlook", "preview")
ROLES = (*services.FUNCTIONS, "Potter", "Carpenter", "Woodcutter", "Stonecutter", "ClayMiner")
LEDGER_ITEMS = (*ITEMS, "KilnPots")
ACTORS = mix.LEARNED
PROJECT = ("CivicMaintenance", "SanitationMaintenance", *q.PROJECTS)
SOURCES = ("crop", "terrestrial", "lake", "marine", "fishing", "products")
FIELDS = (
    *p.ld.FIELDS,
    "first_gross",
    *("first_" + k for k in SOURCES),
    *("work_" + k for k in PROJECT),
    "first_capital",
    "first_missing",
)
GOALS = ("first_people", "first_food", "first_capital", "trades")
TARGET = tuple(FIELDS.index(k) for k in GOALS)
PREVIEW = ("Food", "PlantFood", "AnimalFood", "AquaticFood", *PROJECT)
GOODS = q.prices.GOODS
PARTS = len(ITEMS) * 4


def measure(view):
    rate, residents, linked = None, {}, 0
    for key, ent in view.entities.items():
        x = d.measures(ent)
        if ent.kind == K.SOCIETY:
            rate = x["consumption"]
        if ent.kind == K.SETTLEMENT and ent.provenance == "owned":
            residents[key] = x["population"]
            linked += x["linked"]
    if rate is None or rate <= 0:
        raise ValueError("missing food units")
    return rate, residents, linked


class Ledger:
    """Current stocks, previous activity and proposed uses on the same public accounts."""

    def __init__(self, v):
        self.v = v
        self.rate, self.pop, self.linked = measure(v)
        self.stock = q.prices.positions(v)
        self.history = defaultdict(Counter)
        self.orders = defaultdict(Counter)
        self.balance = defaultdict(Counter)
        self.published = {}
        self.inputs = defaultdict(list)
        self.years = v.scheduled_days / v.days_per_year
        for e in v.edges:
            src, dest = v.entities[e.source], v.entities[e.target]
            if (
                e.kind == R.TARGETS
                and src.kind == K.AGREEMENT
                and src.concept == "valuation"
                and dest.kind == K.COMMODITY
            ):
                self.published[e.target] = d.measures(src)
            if e.source in self.pop:
                if e.kind == R.REALIZES:
                    x = d.measures(dest)
                    if dest.concept == "demography":
                        self.history[e.source].update(x)
                    if dest.concept.startswith("production."):
                        self.orders[e.source][dest.concept.split(".", 1)[1]] += x["output"]
                if e.kind in (R.OWNS, R.OPERATES) and dest.kind in (K.ACCOUNT, K.FACILITY):
                    x = d.measures(dest)
                    if "balance" in x:
                        self.balance[e.source][dest.concept] = x["balance"]
            if src.kind == K.ACTIVITY and e.kind == R.CONSUMES:
                values = {f.name: f.value for f in e.fields}
                self.inputs[e.source].append(
                    (dest.concept, values["coefficient"], values["alternativeGroup"])
                )
        self.units = max(1.0, self.linked, sum(self.pop.values()))

    def opening(self):
        # Every resident camp, including camps about to move. No supplied plan
        # determines whether an account or an earlier receipt can be seen.
        out = np.zeros(
            3 + len(DEMOGRAPHY) + 3 * len(LEDGER_ITEMS) + 2 * len(ROLES) + 6 * len(GOODS) + 12
        )
        for home, n in self.pop.items():
            if n <= 0:
                continue
            x = [math.log1p(n), float(bool(self.history[home])), n / self.units]
            x.extend(math.log1p(self.history[home][k] / n) for k in DEMOGRAPHY)
            values = d.measures(self.v.entities[home])
            if home + "/civic" in self.v.entities:
                values.update(d.measures(self.v.entities[home + "/civic"]))
            for name in (
                "coverage",
                "sanitationCoverage",
                "nutrition",
                "clothing",
                "housing",
                "deficit",
            ):
                x.extend([float(name in values), values.get(name, 0)])
            for item in LEDGER_ITEMS:
                x.extend(
                    [
                        float(item in self.balance[home]),
                        math.log1p(max(0, self.balance[home][item]) / n),
                        math.log1p(self.orders[home][item] / n),
                    ]
                )
            for role in ROLES:
                ent = self.v.entities.get(home + "/role/" + role)
                f = d.measures(ent) if ent is not None else {}
                x.extend([f.get("enabled", 0), f.get("assigned", 0) / n])
            for good in GOODS:
                terms = self.published.get(home + "/trade/" + good, {})
                x.extend([float(bool(terms)), terms.get("exponential", 0)])
                # V, N and K are defined only on exponential schedules. No
                # attempt to infer a missing counterparty schedule or price.
                x.extend(math.log1p(max(0, terms.get(k, 0))) for k in ("floor", "V", "N", "K"))
            out += np.array(x) * n / self.units
        return out

    def local(self, plan):
        home = "settlement:" + str(plan["Camp"])
        n = self.pop[home]
        if n <= 0:
            raise ValueError("no resident population")
        # Shared numerical path, kept outside the frozen flat/graph encoders.
        x = services.service_terms(self.v, plan)
        h = self.history[home]
        x.extend(
            [float(bool(h)), (self.v.previous[1] / self.v.scheduled_days if self.v.previous else 0)]
        )
        x.extend(math.log1p(h[k] / n) for k in DEMOGRAPHY)
        orders = {w["Good"]: w["Quantity"] for w in plan["Work"]}
        supplies = self.balance[home]
        jobs = {x["Role"]: x["Population"] for x in plan["Intent"]["Assignments"]}
        x.extend(jobs.get(k, 0) / n for k in ROLES)
        for item in LEDGER_ITEMS:
            x.extend(
                [
                    float(item in supplies),
                    math.log1p(max(0, supplies[item]) / n),
                    math.log1p(self.orders[home][item] / n),
                    math.log1p(orders.get(item, 0) / n),
                ]
            )
        # Construction material can use either clay or wood. Keep that
        # demand in its own column so the same units are never spent twice.
        requested = Counter()
        for item, size in orders.items():
            for name, amount, group in self.inputs[home + "/craft/" + item]:
                if not group:
                    requested[name] += amount * size
                elif name == "Wood":
                    requested["either"] += amount * size
        for name in (*MAT, "either"):
            stock = (
                supplies[name]
                if name != "either"
                else sum(max(0, supplies[m] - requested[m]) for m in ("Clay", "Wood"))
            )
            x.extend(
                [math.log1p(requested[name] / n), math.log1p(max(0, requested[name] - stock) / n)]
            )
        by_good = {a["Good"]: a for a in plan["Intent"]["Labor"].get("TradeValues", ())}
        for good in GOODS:
            price = by_good.get(good)
            if price is None:
                x.extend([0.0] * 4)
                continue
            if (
                not price["Exponential"]
                or price["K"] != 1
                or price.get("Offset", 0)
                or price["N"] <= 0
            ):
                raise ValueError("unsupported price curve")
            amount = self.stock[home][good]
            slope = amount / price["N"]
            x.extend(
                [
                    1.0,
                    math.log1p(price["V"] * math.exp(-slope)),
                    math.log1p(slope),
                    float(amount > price["Floor"]),
                ]
            )
        x.extend(
            [
                plan["Idle"] / n,
                len(plan["Grounds"]),
                len(plan["Work"]),
                sum(a["WorkerYears"] for a in plan["Extraction"]) / (n * self.years),
            ]
        )
        return np.array(x, dtype=np.float64), n / self.units

    def plans(self, proposals):
        size = 2 + 2 * 12 + 5 * len(services.FUNCTIONS) + 5 * 2 + 2 + len(DEMOGRAPHY)
        size += 4 * len(LEDGER_ITEMS) + len(ROLES) + 2 * (len(MAT) + 1) + 4 * len(GOODS) + 4
        public = np.zeros((len(proposals), size + 2))
        for i, body in enumerate(proposals):
            for plan in body["plans"]:
                terms, weight = self.local(plan)
                public[i, :size] += weight * terms
                public[i, size] += weight
                public[i, size + 1] += 1
        if not np.isfinite(public).all():
            raise ValueError("invalid plan ledger")
        opening = self.opening()
        if not np.isfinite(opening).all():
            raise ValueError("invalid opening ledger")
        return np.hstack([np.broadcast_to(opening, (len(proposals), len(opening))), public])


def estimates(proposals, outlook, ledger):
    """Band centers as actor inputs. Keep endpoints only for calibration."""
    raw = np.zeros((len(proposals), len(ITEMS), 4, 2))
    count = np.zeros((len(proposals), 1))
    for i, (body, estimates) in enumerate(zip(proposals, outlook, strict=True)):
        for plan, rows in zip(body["plans"], estimates, strict=True):
            items = rows["items"]
            if set(items) != set(ITEMS) or plan["Camp"] != rows["Camp"]:
                raise ValueError("incomplete or mismatched projection")
            z = np.array([items[k] for k in ITEMS], dtype=float)
            if (
                z.shape != (len(ITEMS), 8)
                or not np.isfinite(z).all()
                or (z < 0).any()
                or (z[:, 1::2] < z[:, ::2]).any()
            ):
                raise ValueError("invalid projected band")
            raw[i] += z.reshape(len(ITEMS), 4, 2)
            count[i] += 1
    mid = np.log1p(raw.mean(-1).reshape(len(proposals), PARTS) / ledger.units)
    return np.hstack([count, mid]), raw[:, [ITEMS.index(k) for k in PREVIEW], 0]


def outcomes(v, y, receipts, sources):
    q.c.audit_food(y, sources)
    n = y["initial"]
    need = measure(v)[0] * n
    first = sources[0]
    production = receipts["production"]
    # Count a project with a positive output once by product for this
    # owner. Maintenance is a service. The new-capital question excludes it.
    capital = sum(float(production.get(k, 0) > 0) for k in q.PROJECTS)
    return [
        *p.ld.target(y, v),
        y["firstHarvest"] / need,
        *(first[k] / need for k in SOURCES),
        *(production.get(k, 0) / n for k in PROJECT),
        capital,
        receipts["missing"] / need,
    ]


def targets(v, raw):
    measured = np.array(
        [
            outcomes(v, y, demo, src)
            for y, demo, src in zip(
                [raw["native"], *raw["labels"]],
                [raw["benchmark"], *raw["observations"]],
                raw["sources"],
                strict=True,
            )
        ]
    )
    if measured.shape != (len(raw["requests"]) + 1, len(FIELDS)) or not np.isfinite(measured).all():
        raise ValueError("invalid outcomes")
    return measured


def controllers(path):
    actors = {}
    spec = None
    root = path.parent / "common" / "pooled"
    for k in ACTORS:
        actor, raw = p.restore(root, k)
        if spec is not None and not matches(raw["spec"], spec):
            raise ValueError("different pooled definitions")
        actors[k] = actor.requires_grad_(False)
        spec = raw["spec"]
    return actors, spec


@torch.no_grad()
def public(examples, actors, spec):
    base = [wego.example(view, orders, spec) for view, orders, _ in examples]
    b = d.compile_batch(base, d.Registry(spec["names"]), spec["columns"])
    result = dict(x=b.x.numpy(), state=torch.cat([b.state, b.common], 1).numpy())
    ledgers, estimates_, bounds = [], [], []
    for v, orders, rows in examples:
        ledger = Ledger(v)
        ledgers.append(ledger.plans(orders))
        estimate, endpoints = estimates(orders, rows, ledger)
        estimates_.append(estimate)
        bounds.append(endpoints)
    for k, actor in actors.items():
        state, request = actor.encode(b)
        result[k] = torch.cat([state[b.owner], request], 1).numpy()
    return dict(
        **result,
        ledger=np.vstack(ledgers),
        preview=np.vstack(estimates_),
        bounds=np.concatenate(bounds),
        sizes=np.array([len(o) for _, o, _ in examples]),
    )


def panel(path, seed, shape, *, limit=None):
    data = q.crews.filename(path, seed, shape)
    views = p.ld.read(path.parent / "live", seed, shape) if shape != mix.u.TOWN else None
    with gzip.open(data, "rt") as src:
        for i, (raw, record) in enumerate(
            zip(q.crews.original(path, seed, shape), map(json.loads, src), strict=limit is None)
        ):
            if limit is not None and i >= limit:
                break
            body = raw if views is None else views[i]
            if (body["t"], body["owner"], q.crews.p.signature(body["view"])) != (
                record["t"],
                record["owner"],
                record["view_hash"],
            ):
                raise ValueError("misaligned public view")
            v = q.c.Observation.decode(body["view"])
            # The initial collector called an empty price list "closed".
            # It leaves room for provisional bids. Check that the actual
            # schedules match the regenerated requests before accepting it.
            if "closed" in record["slots"] and "provisional" not in record["slots"]:
                record["slots"]["provisional"] = record["slots"].pop("closed")
            menu = q.propose(v, body, raw, seed, shape)
            if any(record[k] != value for k, value in menu.items()):
                raise ValueError("public alternatives differ from the stored menu")
            q.verify(menu, raw, record)
            if set(record["slots"]) != set(SLOTS):
                raise ValueError("preview slots differ")
            yield v, dict(record, stream=seed), raw.get("panel", shape)


def assemble(rows, actors, spec):
    result = public([(v, r["requests"], r["outlook"]) for v, r, _ in rows], actors, spec)
    y = [targets(v, r) for v, r, _ in rows]
    native = [r["native"] for _, r, _ in rows]
    info = [measure(v) for v, _, _ in rows]
    if any(x["initial"] != m[2] for x, m in zip(native, info, strict=True)):
        raise ValueError("linked population and receipt differ")
    return dict(
        **result,
        **evaluator(rows),
        truth=np.concatenate([a[1:] for a in y]),
        native=np.stack([a[0] for a in y]),
        population=np.array([x["initial"] for x in native]),
        rate=np.array([x[0] for x in info]),
        panel=np.array([tag for _, _, tag in rows]),
        time=np.array([r["t"] for _, r, _ in rows]),
        owner=np.array([r["owner"] for _, r, _ in rows]),
        old=np.array([r["old"] for _, r, _ in rows]),
        stream=np.array([r["stream"] for _, r, _ in rows]),
        slots=np.array([[r["slots"][tag] for tag in SLOTS] for _, r, _ in rows]),
    )


def evaluator(rows):
    """Instrumentation that no controller receives."""
    actual, coverage, industries, trading, staff = [], [], [], [], []
    for v, r, _ in rows:
        _, pop, _ = measure(v)
        for order, c, market in zip(r["requests"], r["comparison"], r["ledgers"][1:], strict=True):
            active = sum(pop["settlement:" + str(plan["Camp"])] for plan in order["plans"])
            coverage.append(
                [sum(n > 0 for n in pop.values()), c["camps"], sum(pop.values()), active]
            )
            components = [c[k] for k in ("plant", "livestock", "fishing")]
            actual.append([sum(components), *components, *(c["made"].get(k, 0) for k in PROJECT)])
            industries.append([c["work"].get(k, 0) for k in PROJECT])
            audit = Counter()
            for plan in order["plans"]:
                for entry in plan["Intent"]["Assignments"]:
                    audit[entry["Role"]] += entry["Population"]
            staff.append([audit[k] for k in ROLES])
            deals = market["deals"]
            first = deals[0]
            second = deals[1] if len(deals) == 2 else []
            trading.append(
                [
                    market["eligible"],
                    market["residents"],
                    len(first),
                    len(second),
                    sum(x["quantity"] for x in second if x["received"] == "Food"),
                    sum(x["cost"] for x in second if x["paid"] == "Wood"),
                ]
            )
    return dict(
        actual=np.array(actual),
        coverage=np.array(coverage),
        work=np.array(industries),
        trading=np.array(trading),
        staff=np.array(staff),
    )


def source(path):
    return np.array([checksum(path.parent / "common" / "pooled" / f"{k}.pt") for k in ACTORS])


def materialize(path, held):
    actors, spec = controllers(path)
    panels = q.crews.HELD if held else q.crews.FIT
    segments = []
    for seed, shape in panels:
        chunk = []
        for item in panel(path, seed, shape):
            chunk.append(item)
            if len(chunk) == 8:
                segments.append(assemble(chunk, actors, spec))
                chunk = []
        if chunk:
            raise ValueError("misaligned block")
        print("encoded", seed, shape, len(segments) * 8, flush=True)
    table = {k: np.concatenate([row[k] for row in segments]) for k in segments[0]}
    verify_ids(table, held)
    if len(table["native"]) != (384 if held else 640) or not (table["sizes"] > 0).all():
        raise ValueError("incomplete proposals")
    filename = path / ("held.npz" if held else "fit.npz")
    with filename.open("xb") as f:
        np.savez_compressed(
            f,
            **table,
            source=source(path),
            fields=np.array(FIELDS),
            menu=np.array(SLOTS),
            raw=np.array([checksum(q.crews.filename(path, *split)) for split in panels]),
        )


def verify_ids(table, held):
    keys = list(zip(*(table[k] for k in ("stream", "panel", "time", "owner")), strict=True))
    if len(keys) != len(set(keys)) or set(table["stream"]) != ({83} if held else set(d.TRAINING)):
        raise ValueError("mixed or duplicated inspection and training streams")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--held", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    materialize(args.path, args.held)
