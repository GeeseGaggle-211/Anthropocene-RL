"""Conditional direct-control profile. No native staffing fallback or resampling."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from anthropocene_rl.decision_interface import (
    Candidate,
    Draw,
    Observation,
    Relation,
    apportion,
    production_plan,
)
from anthropocene_rl.decision_interface.actions import _address

from .graph import Batch
from .model import CONTROLS
from .sampling import Path

POLICIES = ("FissionPolicy", "ImmigrationPolicy", "CivicFocus")
ORDINARY = {"NoOp", "Economy", "Move", "Dispatch", "Hunt", "Fish", "Reintegrate", "Prospect"}
WORK = {"craft", "CanalConstruction", "WeirConstruction"}


@dataclass(frozen=True)
class Request:
    orders: list[dict[str, Any]]
    plans: list[dict[str, Any]]
    draws: tuple[Draw, ...]
    log_prob: Tensor
    entropy: Tensor


def control(row: Tensor, name: str) -> Tensor:
    start = 3 * (1 + CONTROLS.index(name))
    return row[:3] + row[start : start + 3]


def allocation(path: Path, home: str, roles: dict[str, Tensor], population: int):
    # Gatherer is the residual child. Sorted semantic names define ties, never row order.
    names = sorted(roles)
    if "Gatherer" not in roles:
        raise ValueError("missing free labor pool")
    z = [
        0.0
        if name == "Gatherer"
        else path.normal(f"{home}/worker/{name}", roles[name], ("reference=Gatherer", *names))
        for name in names
    ]
    share = torch.tensor(z, dtype=torch.float64).softmax(0).tolist()
    counts = apportion(population, dict(enumerate(share)), free=names.index("Gatherer"))
    return {name: counts[i] for i, name in enumerate(names)}


class Decoder:
    def __init__(self, view: Observation, rows: dict[Candidate, Tensor], path: Path):
        self.view = view
        self.rows = rows
        self.path = path
        self.by_subject = defaultdict(list)
        for c in sorted(rows):
            self.by_subject[c.subject].append(c)
        self.at = {e.source: e.target for e in view.edges if e.kind == Relation.AT}
        self.enabled = defaultdict(dict)
        for e in view.edges:
            if e.kind == Relation.GOVERNS:
                n = view.entities[e.source]
                self.enabled[e.target][n.concept] = n

    def pick(self, slot, choices):
        i = self.path.choose(
            slot, tuple(map(repr, choices)), torch.stack([self.rows[c][0] for c in choices])
        )
        return choices[i]

    def orders(self, subject, actions):
        entity = _address(subject, subject.split(":")[0])
        for family in POLICIES:
            policy = [c for c in actions if c.family == family]
            if policy:
                c = self.pick(f"{subject}/{family}", policy)
                yield {"Kind": family, "Entity": entity, "Target": int(c.fields[0].value)}
        ordinary = [c for c in actions if c.family in ORDINARY]
        if any(c.family == "Economy" for c in ordinary):
            ordinary = [c for c in ordinary if c.family != "NoOp"]
        if not ordinary:
            return
        # Normalize within a mode so adding legal destinations does not by itself
        # make movement more likely than staying.
        modes = defaultdict(list)
        for choice in ordinary:
            modes[choice.family].append(choice)
        labels = tuple(sorted(modes))
        logits = torch.stack(
            [
                torch.logsumexp(torch.stack([self.rows[c][0] for c in modes[label]]), 0)
                - math.log(len(modes[label]))
                for label in labels
            ]
        )
        selected = self.path.choose(f"{subject}/ordinary", labels, logits)
        c = self.pick(f"{subject}/target", modes[labels[selected]])
        if c.family == "Economy":
            yield self.economy(c, actions)
            return
        order = {"Entity": entity, "Kind": c.family}
        if c.family == "Move":
            order["Destination"] = _address(c.target, "tile")
        if c.route:
            order["Destination"] = _address(c.route[0], "tile")
        if c.family in ("Hunt", "Fish", "Reintegrate"):
            order["Target"] = _address(c.target, c.target.split(":")[0])
        if c.family == "Dispatch":
            bounds = {f.name: int(f.value) for f in c.fields}
            lo, hi = bounds["min"], bounds["max"]
            order["Population"] = (
                lo
                if lo == hi
                else lo + round(self.path.fraction(f"{subject}/crew", self.rows[c]) * (hi - lo))
            )
        yield order

    def good(self, c):
        return self.view.entities[c.target].concept if c.family == "craft" else c.family

    def ranked(self, slot, options, stop, unique, *, limit=None):
        remaining = list(options)
        rank = 0
        mode = slot.split("/")[1]
        while (
            remaining
            and (limit is None or rank < limit)
            and self.path.gate(f"{slot}/{rank}/continue", control(self.rows[stop], mode))
        ):
            chosen = self.pick(f"{slot}/{rank}/target", remaining)
            yield rank, chosen
            remaining = [x for x in remaining if unique(x) != unique(chosen)]
            rank += 1

    def economy(self, economy, actions):
        home = economy.subject
        pop = int(self.view.entities[home].feature("population", "people")[0])
        rows = self.rows
        path = self.path

        def family(name):
            return [c for c in actions if c.family == name]

        roles = {self.view.entities[c.target].concept: rows[c] for c in family("assign")}
        # A hold request is still an explicit complete workforce. Free residents
        # stay gatherers, and discretionary work from the last turn has expired.
        if path.gate(home + "/keep-staff", control(rows[economy], "keep-staff")):
            staff = {
                self.view.entities[c.target].concept: int(
                    self.view.entities[c.target].feature("assigned", "people")[0]
                )
                for c in family("assign")
            }
            staff["Gatherer"] = pop - sum(n for role, n in staff.items() if role != "Gatherer")
        else:
            staff = allocation(path, home, roles, pop)
        idle = 0
        if staff["Gatherer"] and path.gate(home + "/idle", control(rows[economy], "idle")):
            idle = (
                1
                + int(
                    path.fraction(home + "/idle-share", control(roles["Gatherer"], "idle-share"))
                    * (staff["Gatherer"] - 1)
                    + 0.5
                )
                if staff["Gatherer"] > 1
                else 1
            )
        work = []
        for rank, c in self.ranked(
            home + "/work", [c for c in actions if c.family in WORK], economy, self.good
        ):
            cap = next((f.value for f in c.fields if f.name == "remaining"), None)
            if cap is not None:
                quantity = cap * path.fraction(f"{home}/cap/{rank}", rows[c])
            else:
                quantity = float(
                    torch.nn.functional.softplus(
                        torch.tensor(
                            path.normal(f"{home}/quantity/{rank}", rows[c], ("softplus",)),
                            dtype=torch.double,
                        )
                    )
                )
            work.append((c, quantity))
        plan = production_plan(self.view, home, staff, work, idle=idle)
        intent = plan["Intent"]
        labor = intent["Labor"]
        if staff.get("Farmer", 0):
            expand = next(
                c for c in family("activity") if self.view.entities[c.target].concept == "expand"
            )
            if path.gate(home + "/expand", rows[expand]):
                labor["ExpansionFarmers"] = staff["Farmer"] * path.fraction(
                    home + "/expansion", rows[expand]
                )
        if staff.get("Fisher", 0):
            remaining = 1.0
            # ElderForaging.PreparePlan permits three distinct grounds. The
            # entire known support competes for each free slot. At capacity
            # stopping is forced, so there is no extra gate in the likelihood.
            for rank, c in self.ranked(
                home + "/fish", family("fish"), economy, lambda c: c.target, limit=3
            ):
                effort = remaining * path.fraction(f"{home}/fish/{rank}/effort", rows[c])
                remaining -= effort
                plan["Grounds"].append(
                    dict(
                        Tile=_address(self.at[c.target], "tile"),
                        ToolRank=rank,
                        Effort=effort,
                        HarvestFraction=path.fraction(
                            f"{home}/fish/{rank}/harvest", control(rows[c], "harvest")
                        ),
                    )
                )
        for role, n in staff.items():
            available = n - idle if role == "Gatherer" else n
            if available <= 0:
                continue
            eligible = {
                e.target
                for e in self.view.edges
                if e.kind == Relation.ELIGIBLE and self.view.entities[e.source].concept == role
            }
            sources = [c for c in family("extract") if c.target in eligible]
            slot = f"{home}/extract/{role}"
            remaining = float(available)
            for rank, c in self.ranked(slot, sources, economy, lambda c: c.target):
                amount = remaining * path.fraction(f"{slot}/{rank}/amount", rows[c])
                remaining -= amount
                if role == "Gatherer":
                    labor["MaterialGatherers"] = available - remaining
                plan["Extraction"].append(
                    dict(
                        Material=self.view.entities[c.target].concept,
                        Role=role,
                        Source=c.target.split("/source/", 1)[1].split("/", 1)[1],
                        Tile=_address(self.at[c.target], "tile"),
                        WorkerYears=amount * self.view.scheduled_days / self.view.days_per_year,
                    )
                )
        self.policies(home, intent, economy, family)
        return plan

    def policies(self, home, intent, economy, family):
        rows = self.rows
        path = self.path
        flags = self.enabled[home]
        # A single curve prices both substitutes. Publish one exponential curve per key.
        schedules = []
        for c in family("value"):
            good = self.view.entities[c.target].concept
            if good == "AnimalFabric":
                continue
            slot = f"{home}/value/{good}"
            if path.gate(slot, rows[c]):
                schedules.append(
                    dict(
                        Good=good,
                        Exponential=True,
                        N=math.exp(
                            min(
                                30.0,
                                max(
                                    -30.0,
                                    path.normal(
                                        slot + "/quantity-scale",
                                        control(rows[c], "quantity-scale"),
                                        ("log",),
                                    ),
                                ),
                            )
                        ),
                        K=1.0,
                        Floor=math.exp(
                            min(
                                30.0,
                                path.normal(slot + "/floor", control(rows[c], "floor"), ("log",)),
                            )
                        )
                        if path.gate(slot + "/protect", control(rows[c], "floor"))
                        else 0.0,
                        V=math.log1p(
                            math.exp(min(700, path.normal(slot + "/price", rows[c], ("softplus",))))
                        ),
                    )
                )
        if schedules:
            intent["Labor"]["TradeValues"] = schedules

        def gate(name, c=economy):
            return path.gate(home + "/" + name, control(rows[c], name))

        def fraction(name, c=economy):
            return path.fraction(home + "/" + name, control(rows[c], name))

        def amount(name, c=economy, limit=None):
            x = path.normal(home + "/" + name, control(rows[c], name), ("log-count",))
            return min(limit or 2**31 - 1, round(math.exp(min(x, 30.0))))

        if "subsistence" in flags:
            intent["Subsistence"] = dict(
                FishHomePercent=round(100 * fraction("fish-home")),
                PastureHomePercent=round(100 * fraction("pasture-home")),
                OveruseFish=gate("overfish"),
                OverusePasture=gate("overgraze"),
                Automatic=False,
            )
        if "expedition" in flags:
            sites = family("expedition")
            policy = {"Mode": "Off", "MaxCrewPercent": 0, "AllowScouting": False}
            maximum = int(flags["expedition"].feature("limit", "percent")[0])
            if sites and maximum and gate("send"):
                site = self.pick(home + "/site", sites)
                policy.update(
                    Mode="Target",
                    TargetTile=_address(self.at[site.target], "tile"),
                    TargetMaterial=self.view.entities[site.target].concept,
                    MaxCrewPercent=1 + round((maximum - 1) * fraction("crew-share", site))
                    if maximum > 1
                    else 1,
                    AllowScouting=gate("scout", site),
                )
            intent["Expedition"] = policy
        if self.view.entities[home].feature("husbandry", "bool")[0]:
            intent["ManagedBreedingIntensity"] = fraction("breeding")
            if gate("cull"):
                intent.update(HerdTargetSet=True, HerdTarget=amount("herd-target"))
            if family("livestock"):
                animal = self.pick(home + "/species", family("livestock"))
                intent["Livestock"] = dict(
                    Automatic=False,
                    Species=self.view.entities[animal.target].concept,
                    Buy=gate("buy", animal),
                    Sell=gate("sell", animal),
                    UseTraction=gate("traction", animal),
                    TargetAnimals=amount("animal-target", animal, 1000000),
                    MaximumSalePercent=round(100 * fraction("sale-limit", animal)),
                    MinimumFoodPerAnimal=amount("ask", animal),
                    MaximumFoodPerAnimal=amount("bid", animal),
                )
            if "pasture" in flags:
                intent["Pasture"] = {"Mode": "Home"}
                if family("pasture") and gate("away"):
                    site = self.pick(home + "/pasture", family("pasture"))
                    intent["Pasture"] = dict(
                        Mode="Destination",
                        Destination=_address(site.target, "tile"),
                        AwayPercent=1 + round(79 * fraction("away-share", site)),
                        AcceptPaidAccess=gate("paid", site),
                    )
                    if intent["Pasture"]["AcceptPaidAccess"]:
                        intent["Pasture"]["MaximumFoodPerForage"] = fraction("forage-bid", site)


def decode(
    view: Observation,
    g: Batch,
    b: int,
    scores: Tensor,
    key: bytes,
    replay: Sequence[Draw] | None = None,
) -> Request:
    if scores.shape != (len(g.candidates), 3 * (1 + len(CONTROLS))):
        raise ValueError("incompatible candidate scores")
    if not 0 <= b < g.size or g.views[b] is not view:
        raise ValueError("catalog mismatch")
    begin, end = g.action_offsets[b : b + 2]
    rows = {g.candidates[i][1]: scores[i] for i in range(begin, end)}
    path = Path(key, replay)
    decoder = Decoder(view, rows, path)
    orders = []
    plans = []
    for subject, actions in decoder.by_subject.items():
        for item in decoder.orders(subject, actions):
            (plans if "Intent" in item else orders).append(item)
    logp, entropy = path.finish(scores)
    return Request(orders, plans, tuple(path.draws), logp, entropy)
