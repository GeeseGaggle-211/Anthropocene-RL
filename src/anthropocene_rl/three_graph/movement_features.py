"""Public terrain and rough returns for a proposed move, dispatch or party order."""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import movement_collect as collect

d, c = collect.d, collect.c
# AnnualLandFoodOpeningConfig and Agents.TileObservation, in base intervals.
BANDS = (0.0, 0.03, 0.25, 0.5, 0.8, 1.0)
TERRAIN = ("food", "productivity", "biomass", "water", "condition", "moisture")
CHANNELS = ("land", "lake", "marine")
MODES = ("NoOp", "Economy", "Dispatch", "Move", "Fish", "Hunt", "Reintegrate", "Prospect")
R = d.R
K = d.K


def midpoint(x):
    k = int(x)
    if not 0 <= k < len(BANDS) - 1 or k != x:
        raise ValueError("unexpected public band")
    return (BANDS[k] + BANDS[k + 1]) * 0.5


def channel(fields, concept):
    if not fields or concept == "Ocean" or fields["level"] >= 10:
        return -1
    if fields["waterBody"] == 2:
        return 2
    return int(fields["aquatic"])


def usable(info, intervals):
    if not info:
        return 0.0
    return 70 * midpoint(info["food"]) + 30 * intervals * midpoint(info["productivity"])


def gathering(sources, n, intervals):
    # Approximate the next interval. Visibility, occupation of the site and
    # marginal production after depletion can all change in native play.
    requested = np.asarray(sources) * min(1.0, (1 - 0.78**intervals) * n / 24)
    return requested * min(1.0, 1.8 * intervals * n / max(1e-12, requested.sum()))


def distance(src, target, edges):
    if src is None or target is None:
        return None
    pending = [(0.0, src)]
    seen = set()
    while pending:
        cost, node = heapq.heappop(pending)
        if node in seen:
            continue
        seen.add(node)
        if node == target:
            return cost
        for k, x in edges.get(node, {}).items():
            if k not in seen:
                heapq.heappush(pending, (cost + x, k))
    return None


class Public:
    """One owner, one decision. No world, seed, historical label or future account."""

    def __init__(self, view):
        self.v = view
        self.intervals = view.scheduled_days / view.base_days
        self.rate, self.residents, self.n = d.measure(view)
        if self.n <= 0:
            raise ValueError("missing people")
        self.need = self.rate * self.n
        self.values = {k: d.d.measures(e) for k, e in view.entities.items()}
        self.parties = {
            k for k, e in view.entities.items() if e.kind == K.PARTY and e.provenance == "owned"
        }
        self.tiles = {
            k: self.values[k]
            for k, e in view.entities.items()
            if e.kind == K.TILE and e.provenance == "visible"
        }
        self.location, self.origin, self.edges = {}, {}, defaultdict(dict)
        self.nearby = Counter()
        self.stock = 0.0
        for edge in view.edges:
            if edge.kind == R.AT:
                self.location[edge.source] = edge.target
                if (
                    view.entities[edge.source].kind == K.SETTLEMENT
                    and edge.source not in self.residents
                ):
                    self.nearby[edge.target] += 1
            if edge.kind == R.NEIGHBORS and edge.source in self.tiles and edge.target in self.tiles:
                cost = next(x.value for x in edge.fields if x.name == "hunterCost")
                self.edges[edge.source][edge.target] = cost
            if edge.kind == R.RESIDES and edge.source in self.parties:
                self.origin[edge.source] = edge.target
            if (
                edge.kind == R.OWNS
                and edge.source in self.residents
                and view.entities[edge.target].kind == K.ACCOUNT
                and view.entities[edge.target].concept in ("PlantFood", "AnimalFood", "AquaticFood")
            ):
                self.stock += self.values[edge.target]["balance"]
        if set(self.origin) != self.parties:
            raise ValueError("no origin for party")
        # Local caches are discarded before the next observation, including on a fork.
        self.point = lru_cache(None)(self._point)
        self.reach = lru_cache(None)(self._reach)
        self.distance = lru_cache(None)(lambda a, b: distance(a, b, self.edges))

    def _point(self, key):
        z = self.tiles.get(key)
        if z is None:
            return np.zeros(1 + len(TERRAIN) + 5)
        return np.array(
            [
                1.0,
                *(z[k] / 4 for k in TERRAIN),
                z["aquatic"],
                z["waterBody"] == 2,
                z["cultivable"],
                z["river"],
                self.nearby[key],
            ],
            float,
        )

    def _reach(self, key):
        observed = np.zeros((len(CHANNELS), len(self.point(None))))
        available = np.zeros(len(CHANNELS))
        if key in self.tiles:
            for k in [key, *sorted(self.edges.get(key, {}))]:
                data = self.tiles[k]
                j = channel(data, self.v.entities[k].concept)
                if j >= 0:
                    observed[j] += self.point(k)
                    available[j] += usable(data, self.intervals)
        return observed.ravel(), available

    def order(self, request):
        # Find the actual subject of each ordinary order. Exclude civic choices
        # here because the underlying encoder already receives them.
        decisions = {}
        for x in request["orders"]:
            if x["Kind"] in collect.POLICIES:
                continue
            key = f"party:{x['Entity']}"
            if key not in self.parties:
                key = f"settlement:{x['Entity']}"
            if key in decisions or key not in self.values:
                raise ValueError("unexpected mobile subject")
            decisions[key] = x
        for plan in request["plans"]:
            k = f"settlement:{plan['Camp']}"
            if k in decisions or k not in self.residents:
                raise ValueError("two decisions at home")
            decisions[k] = dict(Kind="Economy", Entity=plan["Camp"])
        return decisions

    def describe(self, request, outlook):
        decisions = self.order(request)
        homes = {}
        for who, x in decisions.items():
            if who not in self.parties:
                homes[who] = (
                    f"tile:{x['Destination']}" if x["Kind"] == "Move" else self.location.get(who)
                )
        returned = Counter()
        for who, x in decisions.items():
            if x["Kind"] == "Reintegrate":
                home = f"settlement:{x['Target']}"
                if homes.get(home) == self.location.get(home):
                    returned[home] += self.values[who]["population"]
        forecasts = np.zeros(12)
        rows = []
        for who, x in sorted(decisions.items()):
            party = who in self.parties
            kind = x["Kind"]
            src = self.location.get(who)
            target = f"tile:{x['Destination']}" if "Destination" in x else src
            if kind == "Reintegrate":
                target = homes.get(f"settlement:{x['Target']}")
            site = f"tile:{x['Target']}" if kind == "Fish" else None
            herd = self.values.get("herd:" + str(x.get("Target"))) if kind == "Hunt" else None
            info = self.values[who]
            pop = info["population"]
            # Dispatch precedes production. Reintegration follows production
            # and trade. Report intended returns but never spend their labor.
            n = pop - x.get("Population", 0)
            if n < 0:
                raise ValueError("negative residents")
            weight = pop / self.n
            home = homes.get(self.origin.get(who)) if party else target
            travel = self.distance(target, home)
            path = self.distance(src, target)
            near, available = self.reach(target)
            hunts = request["hunts"]
            flag = hunts.get(str(x["Entity"]), hunts.get(x["Entity"]))
            row = np.concatenate(
                [
                    np.array(
                        [
                            1,
                            math.log1p(pop),
                            weight,
                            x.get("Population", 0) / self.n,
                            returned[who] / self.n,
                            info.get("connected", 0),
                            info.get("recall", 0),
                            math.log1p(info.get("carried", 0)),
                            flag == "Opportunistic",
                            flag == "NamedOnly",
                            path is not None,
                            path or 0,
                            travel is not None,
                            travel or 0,
                            herd is not None,
                            math.log1p(
                                0 if not herd else herd.get("estimate", herd.get("count", 0))
                            ),
                            *(k == kind for k in MODES),
                        ],
                        float,
                    ),
                    self.point(src),
                    self.point(target),
                    self.point(site),
                    near,
                ]
            )
            rows.append((int(party), weight, row))
            if not party:
                # For managed camps keep the native estimate already supplied.
                if kind != "Economy":
                    forecasts[:3] += gathering(available, n, self.intervals)
                    forecasts[3:6] += available
            elif kind != "Reintegrate":
                # The distance is only a public approximation to connectivity.
                supply = travel is not None and travel <= 3
                capacity = max(0.0, 2.5 * pop * self.rate - info["carried"])
                if kind == "Fish":
                    raw = usable(self.tiles.get(site), self.intervals)
                    forecasts[6] += min(
                        raw, 2.6 * pop * self.intervals, math.inf if supply else capacity
                    )
                    forecasts[7] += raw
                if not supply:
                    carried = info.get("carried", 0)
                    gross = usable(self.tiles.get(target), self.intervals)
                    forecasts[8] += min(
                        gross, pop * self.intervals, max(0, pop * self.rate - carried)
                    )
                    forecasts[9] += pop * self.rate
                forecasts[10] += info.get("carried", 0)
                if kind == "Hunt" or flag == "Opportunistic":
                    # No public estimate of prey movement or a successful hunt.
                    forecasts[11] += pop * self.rate

        managed = sum(sum(k["items"]["Food"][:2]) / 2 for k in outlook)
        income = forecasts[:3].sum() + managed + forecasts[6] + forecasts[8]
        short = max(0, self.need - self.stock - forecasts[10] - income)
        projection = np.log1p(np.r_[forecasts, managed, income, short] / self.need)
        effects = np.array([0.0, income / self.need, income / self.need, short / self.need], float)
        width = (3 + len(CHANNELS)) * len(self.point(None)) + 16 + len(MODES)
        fields = np.zeros((2, width))
        for k, weight, row in rows:
            fields[k] += weight * row
        return fields.ravel(), projection, effects

    def encode(self, orders, estimates):
        rows = [self.describe(x, y) for x, y in zip(orders, estimates, strict=True)]
        return tuple(np.stack(v) for v in zip(*rows, strict=True))
