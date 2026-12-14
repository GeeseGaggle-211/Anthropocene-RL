"""Critic-only Privileged v2 layout, actor isolation guard, and overflow aggregation.

Implements ``PrivilegedSchemaVersion = 2`` (``9`` families, ``71`` total rows =
``63`` base + ``8`` overflow rows) aligned 1-to-1 with Section 2.5 and IF-4 of
``ELDER_R6_ARCHITECTURE_AND_PLUMBING.md``.

Per locked decision Q1, PR #59 second-tier technologies (``Sailing`` and
``FoodPreservation``) are active first-class features inside ``unlocks[2x54]``
from day one.

Strict asymmetric actor/critic isolation is enforced via
:func:`assert_actor_batch_isolated`, which raises :class:`ValueError` if any
``privileged__*``, ``priv_*``, or ``privileged*`` key appears in an actor batch.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, overload

import numpy as np
import numpy.typing as npt
import torch

from .r6_contracts import (
    CIVIC_PRECEDENT_IDS,
    CONVERGENCE_TECH_IDS,
    CRAFT_GOOD_IDS,
    PRIVILEGED_BASE_ROWS,
    PRIVILEGED_FAMILY_COUNT,
    PRIVILEGED_OVERFLOW_ROWS,
    PRIVILEGED_SCHEMA_VERSION,
    PRIVILEGED_TOTAL_ROWS,
    ROLE_IDS,
    ROW_SCHEMA_VERSION,
    SECOND_TIER_TECH_IDS,
)

PRIVILEGED_LAYOUT_SEMANTICS_V2: Final[str] = "model9-r6-critic-only-privileged-view-v2"

# Canonical prefix conventions for shard storage vs normalized critic batches.
PRIVILEGED_SHARD_PREFIX: Final[str] = "priv_"
PRIVILEGED_CRITIC_PREFIX: Final[str] = "privileged__"
PRIVILEGED_SCHEMA_KEY: Final[str] = "privileged_schema_version"
FORBIDDEN_ACTOR_PREFIXES: Final[tuple[str, ...]] = (
    "privileged__",
    "priv_",
    "privileged_",
    "privileged",
)

OverflowAggregation = Literal["sum", "weighted_mean"]

_DOMAINS: Final[tuple[str, ...]] = ("hunting", "gathering", "fishing")
_TECHNOLOGIES: Final[tuple[str, ...]] = ("husbandry", "cultivation", "watercraft")
# Second-tier tech order in Privileged.unlocks[54] (all 8 active from day one, Q1).
_UNLOCKS_SECOND_TIER_ORDER: Final[tuple[str, ...]] = (
    "Plough",
    "Irrigation",
    "KilnFiring",
    "Netmaking",
    "Dairying",
    "FishWeirs",
    "Sailing",
    "FoodPreservation",
)
assert set(_UNLOCKS_SECOND_TIER_ORDER) == set(SECOND_TIER_TECH_IDS)


@dataclass(frozen=True)
class PrivilegedFamilyV2:
    """One critic-only privileged token family with explicit overflow aggregation rules."""

    name: str
    cap: int
    overflow: bool
    features: tuple[str, ...]
    aggregations: tuple[OverflowAggregation, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name.isidentifier()
            or self.name != self.name.lower()
        ):
            raise ValueError(
                f"privileged family name must be a lowercase identifier: {self.name!r}"
            )
        if isinstance(self.cap, bool) or not isinstance(self.cap, int) or self.cap < 1:
            raise ValueError(f"privileged family {self.name!r} cap must be a positive integer")
        if not isinstance(self.overflow, bool):
            raise ValueError(f"privileged family {self.name!r} overflow must be a bool")
        if not self.features or any(not isinstance(f, str) or not f for f in self.features):
            raise ValueError(f"privileged family {self.name!r} requires non-empty feature names")
        if len(set(self.features)) != len(self.features):
            raise ValueError(f"privileged family {self.name!r} repeats a feature name")
        if len(self.aggregations) != len(self.features):
            raise ValueError(
                f"privileged family {self.name!r} aggregations length ({len(self.aggregations)}) "
                f"!= features length ({len(self.features)})"
            )
        if any(rule not in ("sum", "weighted_mean") for rule in self.aggregations):
            raise ValueError(f"privileged family {self.name!r} has an unsupported aggregation rule")

    @property
    def rows(self) -> int:
        return self.cap + (1 if self.overflow else 0)

    @property
    def width(self) -> int:
        return len(self.features)

    @property
    def sum_column_indices(self) -> tuple[int, ...]:
        return tuple(idx for idx, rule in enumerate(self.aggregations) if rule == "sum")

    @property
    def weighted_mean_column_indices(self) -> tuple[int, ...]:
        return tuple(idx for idx, rule in enumerate(self.aggregations) if rule == "weighted_mean")

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "cap": self.cap,
            "overflowRow": self.overflow,
            "rows": self.rows,
            "width": self.width,
            "features": list(self.features),
            "aggregations": list(self.aggregations),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> PrivilegedFamilyV2:
        required = {"name", "cap", "overflowRow", "rows", "width", "features", "aggregations"}
        if not isinstance(state, Mapping) or set(state) != required:
            raise ValueError("privileged v2 family state fields are malformed")
        family = cls(
            name=str(state["name"]),
            cap=state["cap"],
            overflow=state["overflowRow"],
            features=tuple(state["features"]),
            aggregations=tuple(state["aggregations"]),
        )
        if family.rows != state["rows"] or family.width != state["width"]:
            raise ValueError(f"privileged v2 family {family.name!r} rows/width disagree")
        return family


@dataclass(frozen=True)
class PrivilegedLayoutV2:
    """Versioned Privileged v2 layout manifest (9 families, 71 rows = 63 base + 8 overflow)."""

    schema_version: int
    row_schema_version: int
    families: tuple[PrivilegedFamilyV2, ...]

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version < 1
        ):
            raise ValueError("privileged schema_version must be a positive integer")
        if (
            isinstance(self.row_schema_version, bool)
            or not isinstance(self.row_schema_version, int)
            or self.row_schema_version < 1
        ):
            raise ValueError("privileged row_schema_version must be a positive integer")
        if not self.families:
            raise ValueError("privileged layout requires at least one family")
        if len({f.name for f in self.families}) != len(self.families):
            raise ValueError("privileged layout repeats a family name")

    @property
    def family_count(self) -> int:
        return len(self.families)

    @property
    def base_rows(self) -> int:
        return sum(f.cap for f in self.families)

    @property
    def overflow_rows(self) -> int:
        return sum(1 for f in self.families if f.overflow)

    @property
    def total_rows(self) -> int:
        return sum(f.rows for f in self.families)

    @property
    def total_scalars(self) -> int:
        return sum(f.rows * f.width for f in self.families)

    def family(self, name: str) -> PrivilegedFamilyV2:
        for fam in self.families:
            if fam.name == name:
                return fam
        raise KeyError(f"unknown privileged v2 family: {name!r}")

    def family_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.families)

    def state_dict(self) -> dict[str, Any]:
        return {
            "semantics": PRIVILEGED_LAYOUT_SEMANTICS_V2,
            "schemaVersion": self.schema_version,
            "rowSchemaVersion": self.row_schema_version,
            "baseRows": self.base_rows,
            "overflowRows": self.overflow_rows,
            "totalRows": self.total_rows,
            "families": [f.state_dict() for f in self.families],
        }

    def digest(self) -> str:
        payload = json.dumps(self.state_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> PrivilegedLayoutV2:
        required = {
            "semantics",
            "schemaVersion",
            "rowSchemaVersion",
            "baseRows",
            "overflowRows",
            "totalRows",
            "families",
        }
        if not isinstance(state, Mapping) or set(state) != required:
            raise ValueError("privileged v2 layout state fields are malformed")
        if state["semantics"] != PRIVILEGED_LAYOUT_SEMANTICS_V2:
            raise ValueError(f"unsupported privileged layout semantics: {state['semantics']!r}")
        layout = cls(
            schema_version=state["schemaVersion"],
            row_schema_version=state["rowSchemaVersion"],
            families=tuple(PrivilegedFamilyV2.from_state(f) for f in state["families"]),
        )
        if (
            layout.base_rows != state["baseRows"]
            or layout.overflow_rows != state["overflowRows"]
            or layout.total_rows != state["totalRows"]
        ):
            raise ValueError("privileged v2 layout row summary counts disagree")
        layout.require_supported()
        return layout

    def require_supported(self) -> None:
        if self.schema_version != PRIVILEGED_SCHEMA_VERSION:
            raise ValueError(
                f"privileged schema version {self.schema_version} != {PRIVILEGED_SCHEMA_VERSION}"
            )
        if self.row_schema_version != ROW_SCHEMA_VERSION:
            raise ValueError(
                f"privileged row schema version {self.row_schema_version} != {ROW_SCHEMA_VERSION}"
            )
        if self != PRIVILEGED_LAYOUT_V2:
            raise ValueError("privileged layout differs from canonical PRIVILEGED_LAYOUT_V2")


def _rules_from_sums(
    features: tuple[str, ...], sum_features: frozenset[str]
) -> tuple[OverflowAggregation, ...]:
    unknown = sum_features - set(features)
    if unknown:
        raise ValueError(f"sum_features references unknown columns: {sorted(unknown)}")
    return tuple("sum" if name in sum_features else "weighted_mean" for name in features)


# ---------------------------------------------------------------------------
# Canonical PRIVILEGED_LAYOUT_V2 Definition (9 Families / 71 Rows)
# ---------------------------------------------------------------------------

_CORE_FEATURES: Final[tuple[str, ...]] = (
    # Original 10 (Privileged v1)
    "log-population",
    "episode-age-turns",
    "site-food-over-meals",
    "footprint-potential-food-over-meals",
    "footprint-food-over-meals",
    "sustainable-herd-over-animals",
    "absolute-herd-over-animals",
    "last-growth",
    "daughters",
    "fixed-housing-per-resident",
    # Added 8 (Privileged v2)
    "elapsed_episode_years",
    "dt_next_years",
    "smooth_calendar_phase",
    "total_world_camps",
    "incoming_migration_pressure",
    "outgoing_fission_pressure",
    "hidden_rival_food_pressure_radius2",
    "total_camp_civic_sanit_capital",
)

_FIELDS_FEATURES: Final[tuple[str, ...]] = (
    # Original 19 (Privileged v1)
    "row-count",
    "distance-hex",
    "operated-by-camp",
    "foreign-operated",
    "access",
    "capital-E",
    "intensity-q",
    "operating-fraction",
    "food-stock",
    "biomass-stock",
    "land-condition",
    "vegetation-tier",
    "mean-soil-moisture",
    "mean-max-food",
    "mean-food-recovery-per-day",
    "crop-suitability",
    "expansion-available",
    "maintenance-farmers",
    "farm-tool-demand",
    # Added 4 (Privileged v2)
    "is_irrigated",
    "irrigated_soil",
    "irrigated_water_service",
    "canal_construction_frac",
)
_FIELDS_SUM: Final[frozenset[str]] = frozenset(
    {
        "row-count",
        "capital-E",
        "food-stock",
        "biomass-stock",
        "maintenance-farmers",
        "farm-tool-demand",
    }
)

_HERDS_FEATURES: Final[tuple[str, ...]] = (
    # Original 24 (Privileged v1)
    "row-count",
    "animals",
    "species-index",
    "growth-rate-per-year",
    "food-per-animal-interval",
    "water-per-animal-interval",
    "starvation-mortality",
    "growth-remainder",
    "death-remainder",
    "food-nutrition",
    "water-nutrition",
    "nutrition",
    "unmet-forage",
    "unmet-water",
    "deficit-turns",
    "deficit-severity",
    "managed",
    "management-fulfilment",
    "breeding-intensity",
    "shared-zero-displacement-forage-capacity",
    "shared-absolute-forage-capacity",
    "shared-water-capacity",
    "animal-food-potential",
    "animal-food-produced",
    # Added 4 (Privileged v2)
    "is_dairy_species",
    "is_cattle",
    "draft_animal_fraction",
    "seasonal_pasture_away_frac",
)
_HERDS_SUM: Final[frozenset[str]] = frozenset(
    {
        "row-count",
        "animals",
        "growth-remainder",
        "death-remainder",
        "unmet-forage",
        "unmet-water",
        "shared-zero-displacement-forage-capacity",
        "shared-absolute-forage-capacity",
        "shared-water-capacity",
        "animal-food-potential",
        "animal-food-produced",
    }
)

_UNLOCKS_FEATURES: Final[tuple[str, ...]] = (
    # Original 28 (Privileged v1)
    "row-count",
    "era-neolithic",
    *(f"first-technology-{t}" for t in _TECHNOLOGIES),
    *(f"acquired-{t}" for t in _TECHNOLOGIES),
    *(f"lifetime-practice-{d}" for d in _DOMAINS),
    *(f"neolithic-practice-{d}" for d in _DOMAINS),
    *(f"exposure-{d}" for d in _DOMAINS),
    *(f"progress-over-threshold-{d}" for d in _DOMAINS),
    *(f"withheld-{t}" for t in _TECHNOLOGIES),
    "forced-transition",
    "secondary-domain-plus-one",
    "era-elapsed-years",
    "neolithic-technologies",
    "unlocked-specialists",
    # Added 16: 8 active 2nd-tier tech flags & progress (incl. Sailing & FoodPreservation, Q1)
    *(f"acquired-second-tier-{t}" for t in _UNLOCKS_SECOND_TIER_ORDER),
    *(f"progress-second-tier-{t}" for t in _UNLOCKS_SECOND_TIER_ORDER),
    # Added 4: civic precedent flags
    *(f"precedent-flag-{p}" for p in CIVIC_PRECEDENT_IDS),
    # Added 4: civic precedent experience ratios
    *(f"precedent-exp-{p}" for p in CIVIC_PRECEDENT_IDS),
    # Added 2: convergence tech flags
    *(f"acquired-convergence-{c}" for c in CONVERGENCE_TECH_IDS),
)
_UNLOCKS_SUM: Final[frozenset[str]] = frozenset({"row-count"})

_ECONOMY_FEATURES: Final[tuple[str, ...]] = (
    "row-count",
    "residents",
    "linked-population",
    "food",
    "plant-food",
    "animal-food",
    "aquatic-food",
    *(f"stock-{g}" for g in CRAFT_GOOD_IDS),
    "stone",
    "clay",
    "wood",
    *(f"recipe-available-{g}" for g in CRAFT_GOOD_IDS),
    "farm-tool-farmer-years",
    "meals-per-turn",
    "clothing-need-units",
    "housing-capacity-people",
    "cloth-per-capita",
    "housing-per-capita",
    *(f"workers-{r}" for r in ROLE_IDS),
    "trade-partners",
    "partner-food",
    *(f"partner-stock-{g}" for g in CRAFT_GOOD_IDS),
    # Added 10 (Privileged v2)
    "plant_food_savings_target",
    "kiln_capacity",
    "total_weir_capacity",
    "civic_capital",
    "sanitation_capital",
    "sanitation_water_ratio",
    "civic_complexity",
    "civic_stratification",
    "last_circumscription",
    "recent_trade_volume",
)
_ECONOMY_SUM: Final[frozenset[str]] = frozenset(
    {
        "row-count",
        "residents",
        "linked-population",
        "food",
        "plant-food",
        "animal-food",
        "aquatic-food",
        *(f"stock-{g}" for g in CRAFT_GOOD_IDS),
        "stone",
        "clay",
        "wood",
        "farm-tool-farmer-years",
        "meals-per-turn",
        "clothing-need-units",
        "housing-capacity-people",
        *(f"workers-{r}" for r in ROLE_IDS),
        "trade-partners",
        "partner-food",
        *(f"partner-stock-{g}" for g in CRAFT_GOOD_IDS),
        "plant_food_savings_target",
        "kiln_capacity",
        "total_weir_capacity",
        "civic_capital",
        "sanitation_capital",
        "recent_trade_volume",
    }
)

_NEIGHBORS_INFLOW_FEATURES: Final[tuple[str, ...]] = (
    "distance",
    "same_society",
    "is_kin",
    "rival_population",
    "rival_qol",
    "rival_crowding_mortality",
    "rival_food_needs_met",
    "rival_immigration_policy",
    "rival_stratification",
    "rival_surplus_food_ratio",
    "shared_tile_overlap_count",
    "shared_pasture_claim_pct",
    "shared_fish_claim_pct",
    "migration_attractiveness_delta",
)
_NEIGHBORS_INFLOW_SUM: Final[frozenset[str]] = frozenset(
    {"rival_population", "shared_tile_overlap_count"}
)

_CANALS_INFRA_FEATURES: Final[tuple[str, ...]] = (
    "kind_id",
    "distance",
    "construction",
    "condition",
    "funded_years",
    "commissioning_years",
    "throughput",
    "source_water_stock",
    "rival_water_claim_ratio",
    "active_flag",
)
_CANALS_INFRA_SUM: Final[frozenset[str]] = frozenset(
    {"funded_years", "throughput", "source_water_stock"}
)

_DEPOSITS_HIDDEN_FEATURES: Final[tuple[str, ...]] = (
    "material_id",
    "distance",
    "exposed_remaining",
    "buried_remaining",
    "deep_remaining",
    "society_known",
    "observed_band",
    "survey_age_years",
    "competing_camps_within_range",
    "rugged_effective_dist",
)
_DEPOSITS_HIDDEN_SUM: Final[frozenset[str]] = frozenset(
    {
        "exposed_remaining",
        "buried_remaining",
        "deep_remaining",
        "competing_camps_within_range",
    }
)

_CONTRACTS_WILD_FEATURES: Final[tuple[str, ...]] = (
    "entry_kind_id",
    "distance",
    "pasture_host_spare_allowance",
    "pasture_remaining_years",
    "livestock_seller_surplus_cattle",
    "livestock_offer_price",
    "wild_herd_animals",
    "wild_herd_species_id",
    "domestication_contact_streak",
    "active_flag",
)
_CONTRACTS_WILD_SUM: Final[frozenset[str]] = frozenset(
    {
        "pasture_host_spare_allowance",
        "livestock_seller_surplus_cattle",
        "wild_herd_animals",
    }
)

PRIVILEGED_LAYOUT_V2: Final[PrivilegedLayoutV2] = PrivilegedLayoutV2(
    schema_version=PRIVILEGED_SCHEMA_VERSION,
    row_schema_version=ROW_SCHEMA_VERSION,
    families=(
        PrivilegedFamilyV2(
            name="core",
            cap=1,
            overflow=False,
            features=_CORE_FEATURES,
            aggregations=_rules_from_sums(
                _CORE_FEATURES,
                frozenset({"daughters", "total_world_camps", "total_camp_civic_sanit_capital"}),
            ),
        ),
        PrivilegedFamilyV2(
            name="fields",
            cap=16,
            overflow=True,
            features=_FIELDS_FEATURES,
            aggregations=_rules_from_sums(_FIELDS_FEATURES, _FIELDS_SUM),
        ),
        PrivilegedFamilyV2(
            name="herds",
            cap=8,
            overflow=True,
            features=_HERDS_FEATURES,
            aggregations=_rules_from_sums(_HERDS_FEATURES, _HERDS_SUM),
        ),
        PrivilegedFamilyV2(
            name="unlocks",
            cap=1,
            overflow=True,
            features=_UNLOCKS_FEATURES,
            aggregations=_rules_from_sums(_UNLOCKS_FEATURES, _UNLOCKS_SUM),
        ),
        PrivilegedFamilyV2(
            name="economy",
            cap=1,
            overflow=True,
            features=_ECONOMY_FEATURES,
            aggregations=_rules_from_sums(_ECONOMY_FEATURES, _ECONOMY_SUM),
        ),
        PrivilegedFamilyV2(
            name="neighbors_inflow",
            cap=8,
            overflow=True,
            features=_NEIGHBORS_INFLOW_FEATURES,
            aggregations=_rules_from_sums(_NEIGHBORS_INFLOW_FEATURES, _NEIGHBORS_INFLOW_SUM),
        ),
        PrivilegedFamilyV2(
            name="canals_infra",
            cap=8,
            overflow=True,
            features=_CANALS_INFRA_FEATURES,
            aggregations=_rules_from_sums(_CANALS_INFRA_FEATURES, _CANALS_INFRA_SUM),
        ),
        PrivilegedFamilyV2(
            name="deposits_hidden",
            cap=12,
            overflow=True,
            features=_DEPOSITS_HIDDEN_FEATURES,
            aggregations=_rules_from_sums(_DEPOSITS_HIDDEN_FEATURES, _DEPOSITS_HIDDEN_SUM),
        ),
        PrivilegedFamilyV2(
            name="contracts_wild",
            cap=8,
            overflow=True,
            features=_CONTRACTS_WILD_FEATURES,
            aggregations=_rules_from_sums(_CONTRACTS_WILD_FEATURES, _CONTRACTS_WILD_SUM),
        ),
    ),
)

PRIVILEGED_LAYOUT_V2_DIGEST: Final[str] = PRIVILEGED_LAYOUT_V2.digest()

# ---------------------------------------------------------------------------
# Strict Actor / Critic Isolation Guards
# ---------------------------------------------------------------------------


def is_privileged_key(key: str) -> bool:
    """Return True if ``key`` names a critic-only privileged tensor or field."""
    if not isinstance(key, str):
        return False
    lowered = key.lower()
    return any(lowered.startswith(prefix) for prefix in FORBIDDEN_ACTOR_PREFIXES)


def assert_actor_batch_isolated(batch: Mapping[str, Any]) -> None:
    """Fail closed with :class:`ValueError` if any privileged key enters an actor batch.

    Rejects keys starting with ``privileged__``, ``priv_``, ``privileged_``, or
    ``privileged`` (case-insensitive) to enforce strict asymmetric actor/critic
    isolation.
    """
    if not isinstance(batch, Mapping):
        raise ValueError("actor batch must be a mapping")
    leaked = sorted(key for key in batch if isinstance(key, str) and is_privileged_key(key))
    if leaked:
        raise ValueError(
            f"strict actor/critic isolation violated: privileged keys in actor batch: {leaked}"
        )


def strip_privileged_keys(batch: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``batch`` with all critic-only privileged keys removed."""
    return {
        key: value
        for key, value in batch.items()
        if not (isinstance(key, str) and is_privileged_key(key))
    }


def privileged_shard_keys(
    layout: PrivilegedLayoutV2 = PRIVILEGED_LAYOUT_V2,
) -> tuple[str, ...]:
    """Canonical raw shard array names (``priv_<family>`` / ``priv_<family>_present``)."""
    keys = [PRIVILEGED_SCHEMA_KEY]
    for fam in layout.families:
        keys.extend(
            (
                f"{PRIVILEGED_SHARD_PREFIX}{fam.name}",
                f"{PRIVILEGED_SHARD_PREFIX}{fam.name}_present",
            )
        )
    return tuple(keys)


def privileged_critic_keys(
    layout: PrivilegedLayoutV2 = PRIVILEGED_LAYOUT_V2,
) -> tuple[str, ...]:
    """Canonical critic batch tensor names (``privileged__<family>`` + ``_present``)."""
    keys: list[str] = []
    for fam in layout.families:
        keys.extend(
            (
                f"{PRIVILEGED_CRITIC_PREFIX}{fam.name}",
                f"{PRIVILEGED_CRITIC_PREFIX}{fam.name}_present",
            )
        )
    return tuple(keys)


# ---------------------------------------------------------------------------
# Overflow Row Aggregation Helpers (Weighted Mean for Rates, Sum for Stocks)
# ---------------------------------------------------------------------------


def _resolve_family(
    family: PrivilegedFamilyV2 | str, layout: PrivilegedLayoutV2 = PRIVILEGED_LAYOUT_V2
) -> PrivilegedFamilyV2:
    if isinstance(family, PrivilegedFamilyV2):
        return family
    return layout.family(family)


@overload
def aggregate_privileged_overflow(
    family: PrivilegedFamilyV2 | str,
    overflow_rows: npt.NDArray[Any],
    *,
    weights: npt.NDArray[Any] | Sequence[float] | None = None,
    layout: PrivilegedLayoutV2 = PRIVILEGED_LAYOUT_V2,
) -> npt.NDArray[np.float32]: ...


@overload
def aggregate_privileged_overflow(
    family: PrivilegedFamilyV2 | str,
    overflow_rows: torch.Tensor,
    *,
    weights: torch.Tensor | Sequence[float] | None = None,
    layout: PrivilegedLayoutV2 = PRIVILEGED_LAYOUT_V2,
) -> torch.Tensor: ...


def aggregate_privileged_overflow(
    family: PrivilegedFamilyV2 | str,
    overflow_rows: npt.NDArray[Any] | torch.Tensor,
    *,
    weights: npt.NDArray[Any] | torch.Tensor | Sequence[float] | None = None,
    layout: PrivilegedLayoutV2 = PRIVILEGED_LAYOUT_V2,
) -> npt.NDArray[np.float32] | torch.Tensor:
    """Aggregate excess rows into a family's ``+1`` overflow slot.

    Uses float64 accumulation with **weighted mean** for rate/ratio/flag columns
    and **sum** for additive stock/count/capacity columns (Section 2.5).

    Args:
        family: :class:`PrivilegedFamilyV2` or family name (must have ``overflow=True``).
        overflow_rows: 2D array/tensor of shape ``[K, width]`` (or 1D ``[width]``).
        weights: Optional nonnegative weights of shape ``[K]``. When ``None`` or
            all-zero, uniform positive weights ``1.0`` are used for weighted-mean
            columns.
        layout: Privileged layout used when resolving ``family`` by name.

    Returns:
        1D float32 array or tensor of shape ``[width]`` matching input container type.
    """
    fam = _resolve_family(family, layout)
    if not fam.overflow:
        raise ValueError(f"privileged family {fam.name!r} does not have an overflow row")

    if isinstance(overflow_rows, torch.Tensor):
        is_torch = True
        device: torch.device | None = overflow_rows.device
        arr = np.asarray(overflow_rows.detach().cpu().numpy(), dtype=np.float64)
    else:
        is_torch = False
        device = None
        arr = np.asarray(overflow_rows, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != fam.width:
        raise ValueError(
            f"overflow_rows for {fam.name!r} must have shape [K, {fam.width}], got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"overflow_rows for {fam.name!r} must be finite")

    count = arr.shape[0]
    if count == 0:
        zeros = np.zeros((fam.width,), dtype=np.float32)
        return torch.from_numpy(zeros).to(device=device) if is_torch else zeros

    if weights is None:
        w = np.ones((count,), dtype=np.float64)
    else:
        w_raw = (
            weights.detach().cpu().numpy()
            if isinstance(weights, torch.Tensor)
            else np.asarray(weights, dtype=np.float64)
        )
        w = np.asarray(w_raw, dtype=np.float64)
        if w.ndim != 1 or w.shape[0] != count:
            raise ValueError(f"weights must have shape [{count}], got {w.shape}")
        if not np.isfinite(w).all() or (w < 0.0).any():
            raise ValueError("overflow aggregation weights must be finite and nonnegative")
        if float(w.sum()) <= 0.0:
            w = np.ones((count,), dtype=np.float64)

    w_norm = w / float(w.sum())
    result = np.empty((fam.width,), dtype=np.float64)

    sum_indices = fam.sum_column_indices
    mean_indices = fam.weighted_mean_column_indices
    if sum_indices:
        result[list(sum_indices)] = arr[:, list(sum_indices)].sum(axis=0)
    if mean_indices:
        result[list(mean_indices)] = w_norm @ arr[:, list(mean_indices)]

    out = result.astype(np.float32)
    if is_torch:
        return torch.from_numpy(out).to(device=device)
    return out


def pack_privileged_family_rows(
    family: PrivilegedFamilyV2 | str,
    rows: npt.NDArray[Any],
    *,
    weights: npt.NDArray[Any] | Sequence[float] | None = None,
    layout: PrivilegedLayoutV2 = PRIVILEGED_LAYOUT_V2,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """Pack ``N`` raw entity rows into ``[family.rows, family.width]`` + presence mask.

    Keeps the first ``family.cap`` rows verbatim; when ``N > family.cap`` and
    ``family.overflow`` is True, aggregates ``rows[family.cap:]`` into the final
    overflow slot via :func:`aggregate_privileged_overflow`.
    """
    fam = _resolve_family(family, layout)
    arr = np.asarray(rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != fam.width:
        raise ValueError(
            f"raw rows for {fam.name!r} must have shape [N, {fam.width}], got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"raw rows for {fam.name!r} must be finite")

    packed = np.zeros((fam.rows, fam.width), dtype=np.float32)
    present = np.zeros((fam.rows,), dtype=np.bool_)
    n = arr.shape[0]
    if n == 0:
        return packed, present

    head_count = min(n, fam.cap)
    packed[:head_count] = arr[:head_count].astype(np.float32)
    present[:head_count] = True

    if n > fam.cap:
        if not fam.overflow:
            raise ValueError(
                f"privileged family {fam.name!r} received {n} rows but cap={fam.cap} "
                "with overflow=False"
            )
        tail_weights: npt.NDArray[np.float64] | None = None
        if weights is not None:
            w_arr = np.asarray(weights, dtype=np.float64)
            if w_arr.ndim != 1 or w_arr.shape[0] != n:
                raise ValueError(f"weights length {w_arr.shape} != row count {n}")
            tail_weights = w_arr[fam.cap :]
        packed[fam.cap] = aggregate_privileged_overflow(
            fam, arr[fam.cap :], weights=tail_weights, layout=layout
        )
        present[fam.cap] = True

    return packed, present


# ---------------------------------------------------------------------------
# Module-Load Structural Self-Checks (Fail-Closed Contract Guarantees)
# ---------------------------------------------------------------------------

assert PRIVILEGED_LAYOUT_V2.family_count == PRIVILEGED_FAMILY_COUNT == 9
assert PRIVILEGED_LAYOUT_V2.base_rows == PRIVILEGED_BASE_ROWS == 63
assert PRIVILEGED_LAYOUT_V2.overflow_rows == PRIVILEGED_OVERFLOW_ROWS == 8
assert PRIVILEGED_LAYOUT_V2.total_rows == PRIVILEGED_TOTAL_ROWS == 71
assert tuple((f.name, f.rows, f.width) for f in PRIVILEGED_LAYOUT_V2.families) == (
    ("core", 1, 18),
    ("fields", 17, 23),
    ("herds", 9, 28),
    ("unlocks", 2, 54),
    ("economy", 2, 102),
    ("neighbors_inflow", 9, 14),
    ("canals_infra", 9, 10),
    ("deposits_hidden", 13, 10),
    ("contracts_wild", 9, 10),
)
assert "acquired-second-tier-Sailing" in PRIVILEGED_LAYOUT_V2.family("unlocks").features
assert "acquired-second-tier-FoodPreservation" in PRIVILEGED_LAYOUT_V2.family("unlocks").features
assert "workers-Steward" in PRIVILEGED_LAYOUT_V2.family("economy").features
