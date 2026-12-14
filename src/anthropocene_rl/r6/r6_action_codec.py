"""Action Schema 13 codec, vectorized apportionment, conditional masks, and entity annotations.

Implements all four stages of Action Schema 13 aligned 1-to-1 with Sections 4.1-4.3,
5.2, and IF-5 of ``ELDER_R6_ARCHITECTURE_AND_PLUMBING.md``:

* Canonical head inventory and ``RETRY_FROZEN_HEADS`` / ``RETRY_RESAMPLED_HEADS`` split.
* Vectorized float64/int64 largest-remainder apportionment
  (:func:`apportion_largest_remainder_torch`) matching C#
  ``ElderActorLaborLedger`` / ``AutonomousElderCompiler.Apportion`` bitwise with
  stable ordinal tie-breaking and ``AllowScouting`` ``ScoutDispatchPopulation``
  subtraction, plus straight-through differentiable wrapper
  (:func:`apportion_straight_through`).
* Pure deterministic conditional downstream mask derivation
  (:func:`compute_conditional_action_masks`) shared across 4-stage autoregressive
  sampling and Causal Stage-by-Stage Q-Prop counterfactuals.
* Safe masked log-prob & entropy functions guaranteeing exact ``0.0`` forward
  and backward contributions on inactive or all-masked heads with zero ``0 * -inf``
  NaN hazards (and ONNX-safe explicit ops without ``torch.distributions``).
* Wire serialization (:func:`encode_directive_v13`) and executed-action memory
  summarization (:func:`decode_executed_action_summary` -> ``float32[64]``).
* Entity-aligned action annotator (:func:`build_entity_action_annotations`) for
  ``ElderActionAdvantageV2`` (including unstaffed-role activity neutralization).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import torch
import torch.nn.functional as F

from .r6_contracts import (
    ACTION_SCHEMA_VERSION,
    ACTIVITY_IDS,
    ACTIVITY_ROWS,
    LIVESTOCK_SPECIES_IDS,
    LIVESTOCK_SPECIES_ROWS,
    LOCAL_SITE_CODE_BASE,
    MOVEMENT_KEEP_INTENT_CODE,
    MOVEMENT_STAY_CODE,
    REGIONAL_CODE_BASE,
    ROLE_ROWS,
    SPECIALTY_ROWS,
    TRADE_GROUP_ROWS,
    TRADE_VALUE_RANGE,
)

# ---------------------------------------------------------------------------
# Action Schema 13 Constants, Ordinals & Head Specifications (IF-5)
# ---------------------------------------------------------------------------

DistributionKind = Literal["categorical", "bernoulli", "aln", "beta", "log_gaussian"]

MOVEMENT_MODE_STAY: Final[int] = 0
MOVEMENT_MODE_LOCAL_SITE: Final[int] = 1
MOVEMENT_MODE_REGIONAL_INTENT: Final[int] = 2
MOVEMENT_MODE_KEEP_INTENT: Final[int] = 3
MOVEMENT_MODE_COUNT: Final[int] = 4

FISSION_POLICY_COUNT: Final[int] = 3
IMMIGRATION_POLICY_COUNT: Final[int] = 3
CIVIC_FOCUS_COUNT: Final[int] = 3

PASTURE_MODE_HOME: Final[int] = 0
PASTURE_MODE_AUTOMATIC: Final[int] = 1
PASTURE_MODE_DESTINATION: Final[int] = 2
PASTURE_MODE_COUNT: Final[int] = 3

EXPEDITION_MODE_OFF: Final[int] = 0
EXPEDITION_MODE_AUTOMATIC: Final[int] = 1
EXPEDITION_MODE_TARGET: Final[int] = 2
EXPEDITION_MODE_COUNT: Final[int] = 3

TRADE_GATE_WITHHOLD: Final[int] = 0
TRADE_GATE_OFFER_STOCK: Final[int] = 1
TRADE_GATE_OFFER_AND_MAKE: Final[int] = 2
TRADE_GATE_COUNT: Final[int] = 3

LOCAL_SITE_SLOTS: Final[int] = 7
REGIONAL_SLOTS: Final[int] = 12
FISHING_GROUND_SLOTS: Final[int] = 8
WEIR_TARGET_NONE: Final[int] = FISHING_GROUND_SLOTS  # sentinel index 8
WEIR_TARGET_SLOTS: Final[int] = FISHING_GROUND_SLOTS + 1  # 8 + NONE = 9
IRRIGATION_CANDIDATE_SLOTS: Final[int] = 7
IRRIGATION_TARGET_NONE: Final[int] = IRRIGATION_CANDIDATE_SLOTS  # sentinel index 7
IRRIGATION_TARGET_SLOTS: Final[int] = IRRIGATION_CANDIDATE_SLOTS + 1  # 7 + NONE = 8
PASTURE_DESTINATION_SLOTS: Final[int] = 8
EXPEDITION_SITE_SLOTS: Final[int] = 12

IDLE_ACTIVITY_IDX: Final[int] = ACTIVITY_IDS.index("idle")
CANAL_CONSTRUCTION_ACTIVITY_IDX: Final[int] = ACTIVITY_IDS.index("infra.canal-construction")
WEIR_CONSTRUCTION_ACTIVITY_IDX: Final[int] = ACTIVITY_IDS.index("infra.weir-construction")

DEFAULT_MAX_EXPEDITION_CREW_CAP: Final[float] = 25.0
PASTURE_AWAY_MAX_PERCENT: Final[float] = 80.0
LIVESTOCK_TARGET_ANIMALS_MAX: Final[float] = 1_000_000.0
SIMPLEX_TOLERANCE: Final[float] = 1e-8

_LOG_2PI: Final[float] = math.log(2.0 * math.pi)
_LOG_TRADE_HIGH: Final[float] = math.log(TRADE_VALUE_RANGE[1])
_MASK_LOGIT_FILL: Final[float] = -1.0e9

BINARY_TOGGLE_HEADS: Final[tuple[str, ...]] = (
    "subsistence_overuse_fish",
    "subsistence_overuse_pasture",
    "pasture_accept_paid",
    "livestock_use_traction",
    "livestock_buy",
    "livestock_sell",
    "allow_scouting",
)

POINTER_HEADS: Final[tuple[str, ...]] = (
    "local_site_ptr",
    "regional_ptr",
    "weir_target_row",
    "irrigation_target_row",
    "pasture_destination_row",
    "expedition_site_row",
)

BETA_LEVER_HEADS: Final[tuple[str, ...]] = (
    "trade_export_share",
    "fish_home_percent",
    "pasture_home_percent",
    "pasture_away_percent",
    "livestock_max_sale_percent",
    "expedition_max_crew_fraction",
    "protected_clothing_fraction",
    "livestock_savings_fraction",
)

LOG_GAUSSIAN_LEVER_HEADS: Final[tuple[str, ...]] = (
    "pasture_max_price",
    "livestock_min_price",
    "livestock_max_price",
    "livestock_target_animals",
)


@dataclass(frozen=True)
class ActionHeadSpec:
    """Canonical specification for one head in Action Schema 13."""

    name: str
    stage: Literal[1, 2, 3, 4]
    distribution: DistributionKind
    shape: tuple[int, ...]
    retry_resampled: bool
    wire_key: str


ACTION_SCHEMA_13_HEADS: Final[tuple[ActionHeadSpec, ...]] = (
    # Stage 1: Macro posture & discrete policies (6 categoricals + 7 binary toggles)
    ActionHeadSpec("movement_mode", 1, "categorical", (MOVEMENT_MODE_COUNT,), False, "movement"),
    ActionHeadSpec(
        "fission_policy", 1, "categorical", (FISSION_POLICY_COUNT,), False, "fissionPolicy"
    ),
    ActionHeadSpec(
        "immigration_policy",
        1,
        "categorical",
        (IMMIGRATION_POLICY_COUNT,),
        False,
        "immigrationPolicy",
    ),
    ActionHeadSpec("civic_focus", 1, "categorical", (CIVIC_FOCUS_COUNT,), False, "civicFocus"),
    ActionHeadSpec("pasture_mode", 1, "categorical", (PASTURE_MODE_COUNT,), False, "pastureMode"),
    ActionHeadSpec(
        "expedition_mode", 1, "categorical", (EXPEDITION_MODE_COUNT,), False, "expeditionMode"
    ),
    ActionHeadSpec(
        "subsistence_overuse_fish", 1, "bernoulli", (), False, "subsistenceOveruseFish"
    ),
    ActionHeadSpec(
        "subsistence_overuse_pasture", 1, "bernoulli", (), False, "subsistenceOverusePasture"
    ),
    ActionHeadSpec("pasture_accept_paid", 1, "bernoulli", (), False, "pastureAcceptPaid"),
    ActionHeadSpec("livestock_use_traction", 1, "bernoulli", (), False, "livestockUseTraction"),
    ActionHeadSpec("livestock_buy", 1, "bernoulli", (), False, "livestockBuy"),
    ActionHeadSpec("livestock_sell", 1, "bernoulli", (), False, "livestockSell"),
    ActionHeadSpec("allow_scouting", 1, "bernoulli", (), False, "allowScouting"),
    # Stage 2: Entity pointers, livestock species, and 7-group trade gates
    ActionHeadSpec("local_site_ptr", 2, "categorical", (LOCAL_SITE_SLOTS,), False, "movement"),
    ActionHeadSpec("regional_ptr", 2, "categorical", (REGIONAL_SLOTS,), False, "movement"),
    ActionHeadSpec(
        "weir_target_row", 2, "categorical", (WEIR_TARGET_SLOTS,), False, "weirTargetRow"
    ),
    ActionHeadSpec(
        "irrigation_target_row",
        2,
        "categorical",
        (IRRIGATION_TARGET_SLOTS,),
        False,
        "irrigationTargetRow",
    ),
    ActionHeadSpec(
        "pasture_destination_row",
        2,
        "categorical",
        (PASTURE_DESTINATION_SLOTS,),
        False,
        "pastureDestinationRow",
    ),
    ActionHeadSpec(
        "expedition_site_row",
        2,
        "categorical",
        (EXPEDITION_SITE_SLOTS,),
        False,
        "expeditionSiteRow",
    ),
    ActionHeadSpec(
        "livestock_species_index",
        2,
        "categorical",
        (LIVESTOCK_SPECIES_ROWS,),
        False,
        "livestockSpeciesIndex",
    ),
    ActionHeadSpec(
        "trade_gate", 2, "categorical", (TRADE_GROUP_ROWS, TRADE_GATE_COUNT), False, "tradeGate"
    ),
    # Stage 3: Workforce specialty simplex (retryResampled)
    ActionHeadSpec(
        "labor_specialty_allocation",
        3,
        "aln",
        (SPECIALTY_ROWS,),
        True,
        "laborSpecialtyAllocation",
    ),
    # Stage 4: Within-specialty activities (retryResampled) + continuous levers (retryFrozen)
    ActionHeadSpec(
        "labor_activity_allocation",
        4,
        "aln",
        (ROLE_ROWS, ACTIVITY_ROWS),
        True,
        "laborActivityAllocation",
    ),
    ActionHeadSpec("trade_value", 4, "log_gaussian", (TRADE_GROUP_ROWS,), False, "tradeValue"),
    ActionHeadSpec("trade_export_share", 4, "beta", (), False, "tradeExportShare"),
    ActionHeadSpec("fish_home_percent", 4, "beta", (), False, "subsistenceFishHomePercent"),
    ActionHeadSpec("pasture_home_percent", 4, "beta", (), False, "subsistencePastureHomePercent"),
    ActionHeadSpec("pasture_away_percent", 4, "beta", (), False, "pastureAwayPercent"),
    ActionHeadSpec("livestock_max_sale_percent", 4, "beta", (), False, "livestockMaxSalePercent"),
    ActionHeadSpec(
        "expedition_max_crew_fraction", 4, "beta", (), False, "expeditionMaxCrewPercent"
    ),
    ActionHeadSpec(
        "protected_clothing_fraction", 4, "beta", (), False, "protectedClothingFraction"
    ),
    ActionHeadSpec("livestock_savings_fraction", 4, "beta", (), False, "livestockSavingsFraction"),
    ActionHeadSpec("pasture_max_price", 4, "log_gaussian", (), False, "pastureMaxPrice"),
    ActionHeadSpec("livestock_min_price", 4, "log_gaussian", (), False, "livestockMinPrice"),
    ActionHeadSpec("livestock_max_price", 4, "log_gaussian", (), False, "livestockMaxPrice"),
    ActionHeadSpec(
        "livestock_target_animals", 4, "log_gaussian", (), False, "livestockTargetAnimals"
    ),
)

ACTION_SCHEMA_13_HEADS_BY_NAME: Final[Mapping[str, ActionHeadSpec]] = {
    head.name: head for head in ACTION_SCHEMA_13_HEADS
}

STAGE_1_HEADS: Final[tuple[str, ...]] = tuple(
    head.name for head in ACTION_SCHEMA_13_HEADS if head.stage == 1
)
STAGE_2_HEADS: Final[tuple[str, ...]] = tuple(
    head.name for head in ACTION_SCHEMA_13_HEADS if head.stage == 2
)
STAGE_3_HEADS: Final[tuple[str, ...]] = tuple(
    head.name for head in ACTION_SCHEMA_13_HEADS if head.stage == 3
)
STAGE_4_HEADS: Final[tuple[str, ...]] = tuple(
    head.name for head in ACTION_SCHEMA_13_HEADS if head.stage == 4
)
RETRY_RESAMPLED_HEADS: Final[tuple[str, ...]] = tuple(
    head.name for head in ACTION_SCHEMA_13_HEADS if head.retry_resampled
)
RETRY_FROZEN_HEADS: Final[tuple[str, ...]] = tuple(
    head.name for head in ACTION_SCHEMA_13_HEADS if not head.retry_resampled
)


@dataclass(frozen=True)
class ActionSchema13Sample:
    """Typed container for a complete Action Schema 13 decision (single or batched)."""

    # Stage 1
    movement_mode: torch.Tensor
    fission_policy: torch.Tensor
    immigration_policy: torch.Tensor
    civic_focus: torch.Tensor
    pasture_mode: torch.Tensor
    expedition_mode: torch.Tensor
    subsistence_overuse_fish: torch.Tensor
    subsistence_overuse_pasture: torch.Tensor
    pasture_accept_paid: torch.Tensor
    livestock_use_traction: torch.Tensor
    livestock_buy: torch.Tensor
    livestock_sell: torch.Tensor
    allow_scouting: torch.Tensor
    # Stage 2
    local_site_ptr: torch.Tensor
    regional_ptr: torch.Tensor
    weir_target_row: torch.Tensor
    irrigation_target_row: torch.Tensor
    pasture_destination_row: torch.Tensor
    expedition_site_row: torch.Tensor
    livestock_species_index: torch.Tensor
    trade_gate: torch.Tensor
    # Stage 3
    labor_specialty_allocation: torch.Tensor
    # Stage 4
    labor_activity_allocation: torch.Tensor
    trade_value: torch.Tensor
    trade_export_share: torch.Tensor
    fish_home_percent: torch.Tensor
    pasture_home_percent: torch.Tensor
    pasture_away_percent: torch.Tensor
    livestock_max_sale_percent: torch.Tensor
    expedition_max_crew_fraction: torch.Tensor
    protected_clothing_fraction: torch.Tensor
    livestock_savings_fraction: torch.Tensor
    pasture_max_price: torch.Tensor
    livestock_min_price: torch.Tensor
    livestock_max_price: torch.Tensor
    livestock_target_animals: torch.Tensor

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {head.name: getattr(self, head.name) for head in ACTION_SCHEMA_13_HEADS}

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ActionSchema13Sample:
        kwargs: dict[str, torch.Tensor] = {}
        for head in ACTION_SCHEMA_13_HEADS:
            if head.name not in data:
                raise ValueError(f"ActionSchema13Sample missing required field {head.name!r}")
            raw = data[head.name]
            kwargs[head.name] = raw if isinstance(raw, torch.Tensor) else torch.as_tensor(raw)
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Vectorized Differentiable PyTorch Apportionment (Q4 / IF-5)
# ---------------------------------------------------------------------------


def compute_effective_population(
    population: torch.Tensor | int,
    *,
    allow_scouting: torch.Tensor | bool | None = None,
    scout_dispatch_population: torch.Tensor | int | None = None,
) -> torch.Tensor:
    """Compute resident population available for specialty apportionment.

    Exact C# formula (Q4):
    ``N_eff = max(0, population - (scout_dispatch_population if allow_scouting else 0))``.
    """
    pop = (
        population.to(dtype=torch.int64)
        if isinstance(population, torch.Tensor)
        else torch.tensor(population, dtype=torch.int64)
    )
    if (pop < 0).any():
        raise ValueError("population must be nonnegative")

    if scout_dispatch_population is None:
        return pop
    if allow_scouting is None:
        raise ValueError("allow_scouting must be provided when scout_dispatch_population is set")

    scouts = (
        scout_dispatch_population.to(dtype=torch.int64, device=pop.device)
        if isinstance(scout_dispatch_population, torch.Tensor)
        else torch.tensor(scout_dispatch_population, dtype=torch.int64, device=pop.device)
    )
    if (scouts < 0).any():
        raise ValueError("scout_dispatch_population must be nonnegative")

    allow = (
        allow_scouting.to(dtype=torch.bool, device=pop.device)
        if isinstance(allow_scouting, torch.Tensor)
        else torch.tensor(bool(allow_scouting), dtype=torch.bool, device=pop.device)
    )
    subtracted = torch.where(allow, scouts, torch.zeros_like(scouts))
    return torch.clamp(pop - subtracted, min=0)


def apportion_largest_remainder_torch(
    shares: torch.Tensor,
    population: torch.Tensor | int,
    *,
    allow_scouting: torch.Tensor | bool | None = None,
    scout_dispatch_population: torch.Tensor | int | None = None,
    legal_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized float64/int64 largest-remainder apportionment matching C# bitwise.

    Matches ``ElderActorLaborLedger.PopulateAccepted`` /
    ``AutonomousElderCompiler.Apportion`` and ``labor_bridge.apportion_largest_remainder``
    with exact IEEE-754 float64 remainders and stable ascending ordinal tie-breaking
    via ``torch.sort(..., descending=True, stable=True)``.

    Args:
        shares: Nonnegative simplex weights of shape ``[..., K]``.
        population: Nonnegative integer resident count of shape ``[...]`` (or scalar).
        allow_scouting: Optional boolean mask of shape ``[...]`` (or scalar).
        scout_dispatch_population: Optional nonnegative scout count subtracted when
            ``allow_scouting`` is True.
        legal_mask: Optional boolean legality mask of shape ``[..., K]``.

    Returns:
        ``torch.int64`` apportioned integer counts of shape ``[..., K]`` summing to
        ``effective_population`` along the last dimension.
    """
    if not isinstance(shares, torch.Tensor) or shares.ndim < 1:
        raise ValueError("shares must be a tensor with at least 1 dimension")
    if not torch.isfinite(shares).all():
        raise ValueError("apportionment shares must be finite")
    if (shares < 0).any():
        raise ValueError("apportionment shares must be nonnegative")

    batch_shape = shares.shape[:-1]
    num_slots = shares.shape[-1]
    if num_slots < 1:
        raise ValueError("apportionment shares last dimension must be >= 1")

    shares_64 = shares.detach().to(dtype=torch.float64)
    mask_bool: torch.Tensor | None = None
    if legal_mask is not None:
        if legal_mask.shape != shares.shape:
            raise ValueError(f"legal_mask shape {legal_mask.shape} != shares shape {shares.shape}")
        mask_bool = legal_mask.to(dtype=torch.bool, device=shares_64.device)
        shares_64 = torch.where(mask_bool, shares_64, torch.zeros_like(shares_64))

    effective_pop = compute_effective_population(
        population,
        allow_scouting=allow_scouting,
        scout_dispatch_population=scout_dispatch_population,
    ).to(device=shares_64.device)
    if effective_pop.shape != batch_shape:
        effective_pop = torch.broadcast_to(effective_pop, batch_shape)

    total = shares_64.sum(dim=-1, keepdim=True)
    if ((total.squeeze(-1) <= 0.0) & (effective_pop > 0)).any():
        raise ValueError("apportionment shares must have positive sum when effective_pop > 0")

    safe_total = torch.where(total > 0.0, total, torch.ones_like(total))
    exact = (shares_64 / safe_total) * effective_pop.unsqueeze(-1).to(dtype=torch.float64)
    floored = torch.floor(exact).to(dtype=torch.int64)
    frac = exact - floored.to(dtype=torch.float64)
    if mask_bool is not None:
        # Ensure illegal slots never win tie-breaks even if remainder > legal positive count.
        frac = torch.where(mask_bool, frac, torch.full_like(frac, -1.0))

    remainder = effective_pop - floored.sum(dim=-1)
    if (remainder < 0).any() or (remainder > num_slots).any():
        raise ValueError(f"unexpected apportionment remainder bounds: {remainder}")

    # Stable descending sort preserves ascending slot index order (0, 1, ..., K-1) on ties.
    _, order = torch.sort(frac, dim=-1, descending=True, stable=True)
    ranks = torch.arange(num_slots, device=shares_64.device, dtype=torch.int64)
    add_sorted = (ranks < remainder.unsqueeze(-1)).to(dtype=torch.int64)
    additions = torch.zeros_like(floored)
    additions.scatter_(-1, order, add_sorted)
    counts = floored + additions
    return torch.where(effective_pop.unsqueeze(-1) > 0, counts, torch.zeros_like(counts))


def apportion_straight_through_with_counts(
    shares: torch.Tensor,
    population: torch.Tensor | int,
    *,
    allow_scouting: torch.Tensor | bool | None = None,
    scout_dispatch_population: torch.Tensor | int | None = None,
    legal_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Straight-through differentiable apportionment returning ``(st_shares, counts)``.

    Forward values equal exact ``counts / effective_population`` (or ``0.0`` where
    ``effective_population == 0``), while backward gradients pass smoothly through
    normalized continuous ``shares``.
    """
    counts = apportion_largest_remainder_torch(
        shares,
        population,
        allow_scouting=allow_scouting,
        scout_dispatch_population=scout_dispatch_population,
        legal_mask=legal_mask,
    )
    effective_pop = compute_effective_population(
        population,
        allow_scouting=allow_scouting,
        scout_dispatch_population=scout_dispatch_population,
    ).to(device=shares.device)
    if effective_pop.shape != shares.shape[:-1]:
        effective_pop = torch.broadcast_to(effective_pop, shares.shape[:-1])

    positive_pop = effective_pop.unsqueeze(-1) > 0
    denom_pop = effective_pop.clamp(min=1).unsqueeze(-1).to(dtype=shares.dtype)
    hard_shares = torch.where(
        positive_pop, counts.to(dtype=shares.dtype) / denom_pop, torch.zeros_like(shares)
    )

    masked_shares = (
        torch.where(
            legal_mask.to(dtype=torch.bool, device=shares.device),
            shares,
            torch.zeros_like(shares),
        )
        if legal_mask is not None
        else shares
    )
    soft_total = masked_shares.sum(dim=-1, keepdim=True)
    soft_shares = torch.where(
        positive_pop & (soft_total > 0),
        masked_shares / soft_total.clamp(min=1e-12),
        torch.zeros_like(masked_shares),
    )
    st_shares = soft_shares + (hard_shares - soft_shares).detach()
    return st_shares, counts


def apportion_straight_through(
    shares: torch.Tensor,
    population: torch.Tensor | int,
    *,
    allow_scouting: torch.Tensor | bool | None = None,
    scout_dispatch_population: torch.Tensor | int | None = None,
    legal_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Straight-through differentiable apportioned shares ``[..., K]``."""
    st_shares, _ = apportion_straight_through_with_counts(
        shares,
        population,
        allow_scouting=allow_scouting,
        scout_dispatch_population=scout_dispatch_population,
        legal_mask=legal_mask,
    )
    return st_shares


# ---------------------------------------------------------------------------
# Conditional Downstream Mask Derivation (4-Stage Sampling & Causal Q-Prop)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservationActionMasks:
    """Base legality & capability masks supplied by Schema-33 observations."""

    # Stage 1 base capability & option masks
    movement_mode_mask: torch.Tensor  # [..., 4] bool
    fission_policy_mask: torch.Tensor  # [..., 3] bool
    civic_enabled: torch.Tensor  # [...] bool
    subsistence_enabled: torch.Tensor  # [...] bool
    pasture_enabled: torch.Tensor  # [...] bool
    livestock_enabled: torch.Tensor  # [...] bool
    expeditions_enabled: torch.Tensor  # [...] bool
    scouting_enabled: torch.Tensor  # [...] bool
    clothing_protection_enabled: torch.Tensor  # [...] bool
    # Stage 2 base entity legality masks
    local_site_mask: torch.Tensor  # [..., 7] bool
    regional_mask: torch.Tensor  # [..., 12] bool
    weir_target_mask: torch.Tensor  # [..., 9] bool (8 fishing grounds + NONE)
    irrigation_target_mask: torch.Tensor  # [..., 8] bool (7 candidates + NONE)
    pasture_destination_mask: torch.Tensor  # [..., 8] bool
    expedition_site_mask: torch.Tensor  # [..., 12] bool
    livestock_species_mask: torch.Tensor  # [..., 6] bool
    trade_eligible: torch.Tensor  # [...] bool
    trade_group_mask: torch.Tensor  # [..., 7] bool
    # Stage 3 & 4 base labor masks & resident counts
    specialty_mask: torch.Tensor  # [..., 15] bool
    activity_mask: torch.Tensor  # [..., 14, 32] bool
    population: torch.Tensor  # [...] int64
    # Optional overrides
    trade_gate_option_mask: torch.Tensor | None = None  # [..., 7, 3] bool
    scout_dispatch_population: torch.Tensor | None = None  # [...] int64

    @classmethod
    def from_mapping(cls, data: Mapping[str, torch.Tensor]) -> ObservationActionMasks:
        required = (
            "movement_mode_mask",
            "fission_policy_mask",
            "civic_enabled",
            "subsistence_enabled",
            "pasture_enabled",
            "livestock_enabled",
            "expeditions_enabled",
            "local_site_mask",
            "regional_mask",
            "weir_target_mask",
            "irrigation_target_mask",
            "pasture_destination_mask",
            "expedition_site_mask",
            "livestock_species_mask",
            "trade_eligible",
            "trade_group_mask",
            "specialty_mask",
            "activity_mask",
            "population",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"ObservationActionMasks missing keys: {missing}")
        expeditions = data["expeditions_enabled"].to(dtype=torch.bool)
        scouting = data.get("scouting_enabled", expeditions).to(dtype=torch.bool)
        clothing = data.get(
            "clothing_protection_enabled",
            (data["population"].to(dtype=torch.int64) > 0),
        ).to(dtype=torch.bool)
        return cls(
            movement_mode_mask=data["movement_mode_mask"].to(dtype=torch.bool),
            fission_policy_mask=data["fission_policy_mask"].to(dtype=torch.bool),
            civic_enabled=data["civic_enabled"].to(dtype=torch.bool),
            subsistence_enabled=data["subsistence_enabled"].to(dtype=torch.bool),
            pasture_enabled=data["pasture_enabled"].to(dtype=torch.bool),
            livestock_enabled=data["livestock_enabled"].to(dtype=torch.bool),
            expeditions_enabled=expeditions,
            scouting_enabled=scouting,
            clothing_protection_enabled=clothing,
            local_site_mask=data["local_site_mask"].to(dtype=torch.bool),
            regional_mask=data["regional_mask"].to(dtype=torch.bool),
            weir_target_mask=data["weir_target_mask"].to(dtype=torch.bool),
            irrigation_target_mask=data["irrigation_target_mask"].to(dtype=torch.bool),
            pasture_destination_mask=data["pasture_destination_mask"].to(dtype=torch.bool),
            expedition_site_mask=data["expedition_site_mask"].to(dtype=torch.bool),
            livestock_species_mask=data["livestock_species_mask"].to(dtype=torch.bool),
            trade_eligible=data["trade_eligible"].to(dtype=torch.bool),
            trade_group_mask=data["trade_group_mask"].to(dtype=torch.bool),
            trade_gate_option_mask=(
                data["trade_gate_option_mask"].to(dtype=torch.bool)
                if data.get("trade_gate_option_mask") is not None
                else None
            ),
            specialty_mask=data["specialty_mask"].to(dtype=torch.bool),
            activity_mask=data["activity_mask"].to(dtype=torch.bool),
            population=data["population"].to(dtype=torch.int64),
            scout_dispatch_population=(
                data["scout_dispatch_population"].to(dtype=torch.int64)
                if data.get("scout_dispatch_population") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class ConditionalActionMasks:
    """Deterministic conditional masks for every Action Schema 13 head."""

    # Stage 1
    movement_mode: torch.Tensor  # [..., 4]
    fission_policy: torch.Tensor  # [..., 3]
    immigration_policy: torch.Tensor  # [..., 3]
    civic_focus: torch.Tensor  # [..., 3]
    pasture_mode: torch.Tensor  # [..., 3]
    expedition_mode: torch.Tensor  # [..., 3]
    subsistence_overuse_fish: torch.Tensor  # [...]
    subsistence_overuse_pasture: torch.Tensor  # [...]
    pasture_accept_paid: torch.Tensor  # [...]
    livestock_use_traction: torch.Tensor  # [...]
    livestock_buy: torch.Tensor  # [...]
    livestock_sell: torch.Tensor  # [...]
    allow_scouting: torch.Tensor  # [...]
    # Stage 2
    local_site_ptr: torch.Tensor  # [..., 7]
    regional_ptr: torch.Tensor  # [..., 12]
    weir_target_row: torch.Tensor  # [..., 9]
    irrigation_target_row: torch.Tensor  # [..., 8]
    pasture_destination_row: torch.Tensor  # [..., 8]
    expedition_site_row: torch.Tensor  # [..., 12]
    livestock_species_index: torch.Tensor  # [..., 6]
    trade_gate: torch.Tensor  # [..., 7, 3]
    # Stage 3
    labor_specialty_allocation: torch.Tensor  # [..., 15]
    effective_population: torch.Tensor  # [...] int64
    specialty_counts: torch.Tensor | None  # [..., 15] int64 when Stage 3 provided
    role_staffed: torch.Tensor  # [..., 14] bool
    # Stage 4
    labor_activity_allocation: torch.Tensor  # [..., 14, 32]
    trade_value: torch.Tensor  # [..., 7]
    trade_export_share: torch.Tensor  # [...]
    fish_home_percent: torch.Tensor  # [...]
    pasture_home_percent: torch.Tensor  # [...]
    pasture_away_percent: torch.Tensor  # [...]
    livestock_max_sale_percent: torch.Tensor  # [...]
    expedition_max_crew_fraction: torch.Tensor  # [...]
    protected_clothing_fraction: torch.Tensor  # [...]
    livestock_savings_fraction: torch.Tensor  # [...]
    pasture_max_price: torch.Tensor  # [...]
    livestock_min_price: torch.Tensor  # [...]
    livestock_max_price: torch.Tensor  # [...]
    livestock_target_animals: torch.Tensor  # [...]


def _stage_get(
    stage: Mapping[str, Any] | ActionSchema13Sample | None,
    key: str,
    *,
    batch_shape: tuple[int, ...],
    event_ndim: int,
    device: torch.device,
) -> torch.Tensor | None:
    if stage is None:
        return None
    val = stage.get(key) if isinstance(stage, Mapping) else getattr(stage, key, None)
    if val is None:
        return None
    tensor = (
        val.to(device=device)
        if isinstance(val, torch.Tensor)
        else torch.as_tensor(val, device=device)
    )
    if tensor.ndim == event_ndim and batch_shape:
        for _ in batch_shape:
            tensor = tensor.unsqueeze(0)
        tensor = tensor.expand(*batch_shape, *tensor.shape[len(batch_shape) :])
    return tensor


def compute_conditional_action_masks(
    obs_masks: ObservationActionMasks | Mapping[str, torch.Tensor],
    *,
    stage1: Mapping[str, Any] | ActionSchema13Sample | None = None,
    stage2: Mapping[str, Any] | ActionSchema13Sample | None = None,
    stage3: Mapping[str, Any] | ActionSchema13Sample | None = None,
    mask_layer_c_from_pointers: bool = True,
) -> ConditionalActionMasks:
    """Derive exact conditional masks for all 4 stages given observation + upstream choices.

    Pure and deterministic with zero mutation of input tensors. Shared identically
    by 4-stage autoregressive sampling and Causal Stage-by-Stage Q-Prop counterfactuals.
    """
    obs = (
        obs_masks
        if isinstance(obs_masks, ObservationActionMasks)
        else ObservationActionMasks.from_mapping(obs_masks)
    )
    device = obs.population.device
    batch_shape = tuple(obs.population.shape)

    local_site_mask = obs.local_site_mask.to(device=device, dtype=torch.bool)
    regional_mask = obs.regional_mask.to(device=device, dtype=torch.bool)
    pasture_dest_base = obs.pasture_destination_mask.to(device=device, dtype=torch.bool)
    expedition_site_base = obs.expedition_site_mask.to(device=device, dtype=torch.bool)
    weir_base = obs.weir_target_mask.to(device=device, dtype=torch.bool)
    irrigation_base = obs.irrigation_target_mask.to(device=device, dtype=torch.bool)
    species_base = obs.livestock_species_mask.to(device=device, dtype=torch.bool)

    civic_enabled = obs.civic_enabled.to(device=device, dtype=torch.bool)
    subsistence_enabled = obs.subsistence_enabled.to(device=device, dtype=torch.bool)
    pasture_enabled = obs.pasture_enabled.to(device=device, dtype=torch.bool)
    livestock_enabled = obs.livestock_enabled.to(device=device, dtype=torch.bool)
    expeditions_enabled = obs.expeditions_enabled.to(device=device, dtype=torch.bool)
    scouting_enabled = obs.scouting_enabled.to(device=device, dtype=torch.bool)
    clothing_enabled = obs.clothing_protection_enabled.to(device=device, dtype=torch.bool)
    trade_eligible = obs.trade_eligible.to(device=device, dtype=torch.bool)
    trade_group_mask = obs.trade_group_mask.to(device=device, dtype=torch.bool)
    specialty_base = obs.specialty_mask.to(device=device, dtype=torch.bool)
    activity_base = obs.activity_mask.to(device=device, dtype=torch.bool)

    # --- Stage 1 masks ---
    movement_mode_mask = obs.movement_mode_mask.to(device=device, dtype=torch.bool).clone()
    movement_mode_mask[..., MOVEMENT_MODE_LOCAL_SITE] &= local_site_mask.any(dim=-1)
    movement_mode_mask[..., MOVEMENT_MODE_REGIONAL_INTENT] &= regional_mask.any(dim=-1)

    fission_policy_mask = obs.fission_policy_mask.to(device=device, dtype=torch.bool)
    immigration_policy_mask = civic_enabled.unsqueeze(-1).expand(
        *batch_shape, IMMIGRATION_POLICY_COUNT
    )
    civic_focus_mask = civic_enabled.unsqueeze(-1).expand(*batch_shape, CIVIC_FOCUS_COUNT)

    pasture_mode_mask = (
        pasture_enabled.unsqueeze(-1).expand(*batch_shape, PASTURE_MODE_COUNT).clone()
    )
    pasture_mode_mask[..., PASTURE_MODE_DESTINATION] &= pasture_dest_base.any(dim=-1)

    expedition_mode_mask = (
        expeditions_enabled.unsqueeze(-1).expand(*batch_shape, EXPEDITION_MODE_COUNT).clone()
    )
    expedition_mode_mask[..., EXPEDITION_MODE_TARGET] &= expedition_site_base.any(dim=-1)

    # Read Stage-1 choices if supplied.
    def _s1(key: str) -> torch.Tensor | None:
        return _stage_get(stage1, key, batch_shape=batch_shape, event_ndim=0, device=device)

    s1_movement = _s1("movement_mode")
    s1_pasture_mode = _s1("pasture_mode")
    s1_expedition_mode = _s1("expedition_mode")
    s1_pasture_accept_paid = _s1("pasture_accept_paid")
    s1_livestock_traction = _s1("livestock_use_traction")
    s1_livestock_buy = _s1("livestock_buy")
    s1_livestock_sell = _s1("livestock_sell")
    s1_allow_scouting = _s1("allow_scouting")

    pasture_non_home = (
        pasture_enabled
        & (s1_pasture_mode.to(device=device, dtype=torch.int64) != PASTURE_MODE_HOME)
        if s1_pasture_mode is not None
        else pasture_enabled
    )
    expedition_active = (
        expeditions_enabled
        & (s1_expedition_mode.to(device=device, dtype=torch.int64) != EXPEDITION_MODE_OFF)
        if s1_expedition_mode is not None
        else expeditions_enabled
    )

    pasture_accept_paid_mask = pasture_non_home
    pasture_accept_paid_on = (
        pasture_accept_paid_mask & s1_pasture_accept_paid.to(device=device, dtype=torch.bool)
        if s1_pasture_accept_paid is not None
        else pasture_accept_paid_mask
    )

    livestock_buy_on = (
        livestock_enabled & s1_livestock_buy.to(device=device, dtype=torch.bool)
        if s1_livestock_buy is not None
        else livestock_enabled
    )
    livestock_sell_on = (
        livestock_enabled & s1_livestock_sell.to(device=device, dtype=torch.bool)
        if s1_livestock_sell is not None
        else livestock_enabled
    )
    livestock_traction_on = (
        livestock_enabled & s1_livestock_traction.to(device=device, dtype=torch.bool)
        if s1_livestock_traction is not None
        else livestock_enabled
    )

    # --- Stage 2 masks (conditioned on Stage 1) ---
    local_site_active = (
        s1_movement.to(device=device, dtype=torch.int64) == MOVEMENT_MODE_LOCAL_SITE
        if s1_movement is not None
        else movement_mode_mask[..., MOVEMENT_MODE_LOCAL_SITE]
    )
    regional_active = (
        s1_movement.to(device=device, dtype=torch.int64) == MOVEMENT_MODE_REGIONAL_INTENT
        if s1_movement is not None
        else movement_mode_mask[..., MOVEMENT_MODE_REGIONAL_INTENT]
    )
    local_site_ptr_mask = local_site_mask & local_site_active.unsqueeze(-1)
    regional_ptr_mask = regional_mask & regional_active.unsqueeze(-1)

    # Weir & Irrigation pointers are active iff at least one non-NONE candidate row is legal.
    weir_has_candidate = weir_base[..., :FISHING_GROUND_SLOTS].any(dim=-1)
    weir_target_mask = weir_base & weir_has_candidate.unsqueeze(-1)
    weir_target_mask[..., WEIR_TARGET_NONE] = weir_has_candidate

    irrigation_has_candidate = irrigation_base[..., :IRRIGATION_CANDIDATE_SLOTS].any(dim=-1)
    irrigation_target_mask = irrigation_base & irrigation_has_candidate.unsqueeze(-1)
    irrigation_target_mask[..., IRRIGATION_TARGET_NONE] = irrigation_has_candidate

    pasture_dest_active = (
        pasture_enabled
        & (s1_pasture_mode.to(device=device, dtype=torch.int64) == PASTURE_MODE_DESTINATION)
        if s1_pasture_mode is not None
        else pasture_mode_mask[..., PASTURE_MODE_DESTINATION]
    )
    pasture_destination_row_mask = pasture_dest_base & pasture_dest_active.unsqueeze(-1)

    expedition_target_active = (
        expeditions_enabled
        & (s1_expedition_mode.to(device=device, dtype=torch.int64) == EXPEDITION_MODE_TARGET)
        if s1_expedition_mode is not None
        else expedition_mode_mask[..., EXPEDITION_MODE_TARGET]
    )
    expedition_site_row_mask = expedition_site_base & expedition_target_active.unsqueeze(-1)

    livestock_any_active = livestock_buy_on | livestock_sell_on | livestock_traction_on
    livestock_species_mask = species_base & livestock_any_active.unsqueeze(-1)

    trade_group_active = trade_eligible.unsqueeze(-1) & trade_group_mask
    if obs.trade_gate_option_mask is not None:
        trade_gate_mask = (
            obs.trade_gate_option_mask.to(device=device, dtype=torch.bool)
            & trade_group_active.unsqueeze(-1)
        )
    else:
        trade_gate_mask = trade_group_active.unsqueeze(-1).expand(
            *batch_shape, TRADE_GROUP_ROWS, TRADE_GATE_COUNT
        )

    # --- Stage 3 masks (conditioned on Stage 1 allow_scouting + scout dispatch) ---
    allow_scouting_effective = (
        scouting_enabled & s1_allow_scouting.to(device=device, dtype=torch.bool)
        if s1_allow_scouting is not None
        else torch.zeros(batch_shape, dtype=torch.bool, device=device)
    )
    scouts = (
        obs.scout_dispatch_population.to(device=device, dtype=torch.int64)
        if obs.scout_dispatch_population is not None
        else torch.zeros(batch_shape, dtype=torch.int64, device=device)
    )
    effective_population = compute_effective_population(
        obs.population,
        allow_scouting=allow_scouting_effective,
        scout_dispatch_population=scouts,
    )
    labor_specialty_mask = specialty_base & (effective_population > 0).unsqueeze(-1)

    # --- Stage 4 masks (conditioned on Stage 1, Stage 2, and Stage 3 apportionment) ---
    s3_counts = _stage_get(
        stage3, "specialty_counts", batch_shape=batch_shape, event_ndim=1, device=device
    )
    s3_alloc = _stage_get(
        stage3, "labor_specialty_allocation", batch_shape=batch_shape, event_ndim=1, device=device
    )
    specialty_counts: torch.Tensor | None = None
    if s3_counts is not None:
        specialty_counts = s3_counts.to(device=device, dtype=torch.int64)
        role_staffed = specialty_counts[..., 1:] > 0
    elif s3_alloc is not None:
        specialty_counts = apportion_largest_remainder_torch(
            s3_alloc.to(device=device),
            effective_population,
            legal_mask=labor_specialty_mask,
        )
        role_staffed = specialty_counts[..., 1:] > 0
    else:
        # Before Stage 3 is chosen (or in non-autoregressive mode), any legal role
        # with positive effective population is eligible.
        role_staffed = labor_specialty_mask[..., 1:]

    labor_activity_mask = (
        activity_base & specialty_base[..., 1:].unsqueeze(-1) & role_staffed.unsqueeze(-1)
    )

    s2_weir = _stage_get(
        stage2, "weir_target_row", batch_shape=batch_shape, event_ndim=0, device=device
    )
    s2_irrigation = _stage_get(
        stage2, "irrigation_target_row", batch_shape=batch_shape, event_ndim=0, device=device
    )
    if mask_layer_c_from_pointers:
        if s2_weir is not None:
            weir_selected = weir_has_candidate & (
                s2_weir.to(device=device, dtype=torch.int64) != WEIR_TARGET_NONE
            )
            labor_activity_mask = labor_activity_mask.clone()
            labor_activity_mask[..., WEIR_CONSTRUCTION_ACTIVITY_IDX] &= weir_selected.unsqueeze(-1)
        if s2_irrigation is not None:
            irrigation_selected = irrigation_has_candidate & (
                s2_irrigation.to(device=device, dtype=torch.int64) != IRRIGATION_TARGET_NONE
            )
            labor_activity_mask = labor_activity_mask.clone()
            labor_activity_mask[..., CANAL_CONSTRUCTION_ACTIVITY_IDX] &= (
                irrigation_selected.unsqueeze(-1)
            )

    s2_trade_gate = _stage_get(
        stage2, "trade_gate", batch_shape=batch_shape, event_ndim=1, device=device
    )
    if s2_trade_gate is not None:
        gate_int = s2_trade_gate.to(device=device, dtype=torch.int64)
        trade_value_mask = trade_group_active & (gate_int != TRADE_GATE_WITHHOLD)
        trade_export_share_mask = (
            trade_group_active & (gate_int == TRADE_GATE_OFFER_AND_MAKE)
        ).any(dim=-1)
    else:
        trade_value_mask = trade_group_active
        trade_export_share_mask = trade_group_active.any(dim=-1)

    return ConditionalActionMasks(
        movement_mode=movement_mode_mask,
        fission_policy=fission_policy_mask,
        immigration_policy=immigration_policy_mask,
        civic_focus=civic_focus_mask,
        pasture_mode=pasture_mode_mask,
        expedition_mode=expedition_mode_mask,
        subsistence_overuse_fish=subsistence_enabled,
        subsistence_overuse_pasture=subsistence_enabled,
        pasture_accept_paid=pasture_accept_paid_mask,
        livestock_use_traction=livestock_enabled,
        livestock_buy=livestock_enabled,
        livestock_sell=livestock_enabled,
        allow_scouting=scouting_enabled,
        local_site_ptr=local_site_ptr_mask,
        regional_ptr=regional_ptr_mask,
        weir_target_row=weir_target_mask,
        irrigation_target_row=irrigation_target_mask,
        pasture_destination_row=pasture_destination_row_mask,
        expedition_site_row=expedition_site_row_mask,
        livestock_species_index=livestock_species_mask,
        trade_gate=trade_gate_mask,
        labor_specialty_allocation=labor_specialty_mask,
        effective_population=effective_population,
        specialty_counts=specialty_counts,
        role_staffed=role_staffed,
        labor_activity_allocation=labor_activity_mask,
        trade_value=trade_value_mask,
        trade_export_share=trade_export_share_mask,
        fish_home_percent=subsistence_enabled,
        pasture_home_percent=subsistence_enabled,
        pasture_away_percent=pasture_non_home,
        livestock_max_sale_percent=livestock_sell_on,
        expedition_max_crew_fraction=expedition_active,
        protected_clothing_fraction=clothing_enabled,
        livestock_savings_fraction=livestock_buy_on,
        pasture_max_price=pasture_accept_paid_on,
        livestock_min_price=livestock_sell_on,
        livestock_max_price=livestock_buy_on,
        livestock_target_animals=livestock_buy_on | livestock_sell_on,
    )


# ---------------------------------------------------------------------------
# Safe Masked Log-Prob & Entropy Functions (Zero 0 * -inf NaN Guarantee)
# ---------------------------------------------------------------------------


def masked_categorical_log_prob_and_entropy(
    logits: torch.Tensor,
    actions: torch.Tensor,
    legal_mask: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Safe masked categorical log-prob and entropy with exact ``0.0`` when inactive.

    Masks illegal logits to ``-1e9`` (relative to the max legal logit) before
    ``log_softmax`` and masks out all-False / inactive / single-option rows
    without ever multiplying ``0 * -inf`` in forward or backward passes.
    """
    if logits.shape != legal_mask.shape:
        raise ValueError(f"logits shape {logits.shape} != legal_mask shape {legal_mask.shape}")
    if actions.shape != logits.shape[:-1]:
        raise ValueError(f"actions shape {actions.shape} != logits batch shape {logits.shape[:-1]}")

    mask_bool = legal_mask.to(dtype=torch.bool, device=logits.device)
    has_any = mask_bool.any(dim=-1)
    num_legal = mask_bool.sum(dim=-1)
    row_active = has_any
    if active_mask is not None:
        row_active = row_active & active_mask.to(dtype=torch.bool, device=logits.device)

    actions_long = actions.to(dtype=torch.int64, device=logits.device)
    num_classes = logits.shape[-1]
    if row_active.any():
        active_acts = actions_long[row_active]
        if (active_acts < 0).any() or (active_acts >= num_classes).any():
            raise ValueError("categorical action index out of range on active row")
        clamped_acts = actions_long.clamp(0, num_classes - 1).unsqueeze(-1)
        chosen_legal = mask_bool.gather(-1, clamped_acts).squeeze(-1)
        if (~chosen_legal[row_active]).any():
            raise ValueError("categorical action selects an illegal option on an active row")

    # Guarantee at least one True slot per row before log_softmax so all-False rows stay finite.
    safe_mask = torch.where(has_any.unsqueeze(-1), mask_bool, torch.ones_like(mask_bool))
    legal_max = (
        torch.where(
            safe_mask,
            logits.detach(),
            torch.full_like(logits, float("-inf")),
        )
        .max(dim=-1, keepdim=True)
        .values
    )
    shifted = logits - legal_max
    safe_logits = torch.where(safe_mask, shifted, torch.full_like(shifted, _MASK_LOGIT_FILL))

    log_probs = torch.log_softmax(safe_logits, dim=-1)
    probs = torch.where(
        safe_mask, torch.softmax(safe_logits, dim=-1), torch.zeros_like(safe_logits)
    )
    ent_terms = torch.where(safe_mask, probs * log_probs, torch.zeros_like(probs))
    raw_entropy = (-ent_terms.sum(dim=-1)).clamp(min=0.0)

    safe_actions = torch.where(
        row_active, actions_long.clamp(0, num_classes - 1), torch.zeros_like(actions_long)
    )
    gathered_logp = log_probs.gather(-1, safe_actions.unsqueeze(-1)).squeeze(-1)

    active_choice = row_active & (num_legal > 1)
    log_prob = torch.where(active_choice, gathered_logp, torch.zeros_like(gathered_logp))
    entropy = torch.where(active_choice, raw_entropy, torch.zeros_like(raw_entropy))
    return log_prob, entropy


def masked_bernoulli_log_prob_and_entropy(
    logits: torch.Tensor,
    actions: torch.Tensor,
    active_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Safe masked Bernoulli log-prob and entropy with exact ``0.0`` on inactive entries."""
    if logits.shape != actions.shape or logits.shape != active_mask.shape:
        raise ValueError(
            f"bernoulli shape mismatch: logits={logits.shape}, "
            f"actions={actions.shape}, active_mask={active_mask.shape}"
        )

    mask_bool = active_mask.to(dtype=torch.bool, device=logits.device)
    y = actions.to(dtype=logits.dtype, device=logits.device)
    if mask_bool.any():
        active_y = y[mask_bool]
        if ((active_y < 0.0) | (active_y > 1.0)).any():
            raise ValueError("bernoulli action must be in [0, 1] on active entries")

    safe_logits = torch.where(mask_bool, logits, torch.zeros_like(logits))
    safe_y = torch.where(mask_bool, y, torch.zeros_like(y))
    log_p1 = F.logsigmoid(safe_logits)
    log_p0 = F.logsigmoid(-safe_logits)
    raw_log_prob = safe_y * log_p1 + (1.0 - safe_y) * log_p0

    p1 = torch.sigmoid(safe_logits)
    p0 = torch.sigmoid(-safe_logits)
    term1 = torch.where(p1 > 0.0, p1 * log_p1, torch.zeros_like(p1))
    term0 = torch.where(p0 > 0.0, p0 * log_p0, torch.zeros_like(p0))
    raw_entropy = (-(term1 + term0)).clamp(min=0.0)

    log_prob = torch.where(mask_bool, raw_log_prob, torch.zeros_like(raw_log_prob))
    entropy = torch.where(mask_bool, raw_entropy, torch.zeros_like(raw_entropy))
    return log_prob, entropy


def aln_simplex_from_latent(latent: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Convert zero-reference-gauge ALN latents ``[..., K]`` to masked simplex shares."""
    if latent.shape != legal_mask.shape:
        raise ValueError(f"latent shape {latent.shape} != legal_mask shape {legal_mask.shape}")
    mask_bool = legal_mask.to(dtype=torch.bool, device=latent.device)
    has_any = mask_bool.any(dim=-1)
    safe_mask = torch.where(has_any.unsqueeze(-1), mask_bool, torch.ones_like(mask_bool))
    zero_ref_latent = latent.clone()
    zero_ref_latent[..., 0] = 0.0
    legal_max = (
        torch.where(
            safe_mask,
            zero_ref_latent.detach(),
            torch.full_like(zero_ref_latent, float("-inf")),
        )
        .max(dim=-1, keepdim=True)
        .values
    )
    shifted = torch.where(
        safe_mask,
        zero_ref_latent - legal_max,
        torch.full_like(zero_ref_latent, _MASK_LOGIT_FILL),
    )
    probs = torch.softmax(shifted, dim=-1)
    return torch.where(mask_bool & has_any.unsqueeze(-1), probs, torch.zeros_like(probs))


def masked_aln_log_prob_and_entropy(
    logits: torch.Tensor,
    log_std: torch.Tensor,
    latent: torch.Tensor,
    legal_mask: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Safe masked Additive Logistic-Normal (ALN) log-prob and entropy (``idle = 0`` gauge).

    All-masked rows, inactive rows, and single-option (``idle``-only) rows produce
    exact ``0.0`` log-prob, exact ``0.0`` entropy, and exact ``0.0`` gradients.
    """
    if (
        logits.shape != log_std.shape
        or logits.shape != latent.shape
        or logits.shape != legal_mask.shape
    ):
        raise ValueError("ALN logits, log_std, latent, and legal_mask must share identical shapes")

    mask_bool = legal_mask.to(dtype=torch.bool, device=logits.device)
    row_active = mask_bool.any(dim=-1)
    if active_mask is not None:
        row_active = row_active & active_mask.to(dtype=torch.bool, device=logits.device)

    non_idle_legal = mask_bool[..., 1:].any(dim=-1)
    if (row_active & non_idle_legal & ~mask_bool[..., 0]).any():
        raise ValueError("ALN requires explicit idle slot (index 0) to be legal whenever active")

    non_ref_mask = mask_bool.clone()
    non_ref_mask[..., 0] = False
    non_ref_mask = non_ref_mask & row_active.unsqueeze(-1)

    mean = logits - logits[..., :1]
    safe_mean = torch.where(non_ref_mask, mean, torch.zeros_like(mean))
    safe_log_std = torch.where(non_ref_mask, log_std, torch.zeros_like(log_std))
    safe_latent = torch.where(non_ref_mask, latent, torch.zeros_like(latent))

    std = safe_log_std.exp()
    raw_logp = -0.5 * ((safe_latent - safe_mean) / std) ** 2 - safe_log_std - 0.5 * _LOG_2PI
    raw_ent = safe_log_std + 0.5 * (1.0 + _LOG_2PI)

    log_prob = torch.where(non_ref_mask, raw_logp, torch.zeros_like(raw_logp)).sum(dim=-1)
    entropy = torch.where(non_ref_mask, raw_ent, torch.zeros_like(raw_ent)).sum(dim=-1)
    return log_prob, entropy


def beta_concentration_from_logits(
    alpha_logit: torch.Tensor,
    beta_logit: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map unconstrained logits to ``Beta(alpha >= 1, beta >= 1)`` concentrations.

    Supports P3 concentration tempering: ``alpha' = 1 + (alpha - 1) / T``.
    """
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"beta temperature must be positive and finite, got {temperature!r}")
    alpha = 1.0 + F.softplus(alpha_logit) / temperature
    beta = 1.0 + F.softplus(beta_logit) / temperature
    return alpha, beta


def masked_beta_log_prob_and_entropy(
    alpha_logit: torch.Tensor,
    beta_logit: torch.Tensor,
    value: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Safe masked ``Beta(alpha >= 1, beta >= 1)`` log-prob and differential entropy.

    ONNX-safe explicit ``lgamma`` / ``digamma`` implementation without
    ``torch.distributions``. Inactive entries yield exact ``0.0`` forward and grad.
    """
    if (
        alpha_logit.shape != beta_logit.shape
        or alpha_logit.shape != value.shape
        or alpha_logit.shape != active_mask.shape
    ):
        raise ValueError("beta alpha_logit, beta_logit, value, and active_mask shapes must match")

    mask_bool = active_mask.to(dtype=torch.bool, device=alpha_logit.device)
    safe_a = torch.where(mask_bool, alpha_logit, torch.zeros_like(alpha_logit))
    safe_b = torch.where(mask_bool, beta_logit, torch.zeros_like(beta_logit))
    alpha, beta = beta_concentration_from_logits(safe_a, safe_b)

    clamped = value.to(dtype=alpha_logit.dtype, device=alpha_logit.device).clamp(eps, 1.0 - eps)
    safe_val = torch.where(mask_bool, clamped, torch.full_like(clamped, 0.5))

    log_beta = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)
    raw_log_prob = (
        (alpha - 1.0) * torch.log(safe_val)
        + (beta - 1.0) * torch.log(1.0 - safe_val)
        - log_beta
    )
    raw_entropy = (
        log_beta
        - (alpha - 1.0) * torch.digamma(alpha)
        - (beta - 1.0) * torch.digamma(beta)
        + (alpha + beta - 2.0) * torch.digamma(alpha + beta)
    )

    log_prob = torch.where(mask_bool, raw_log_prob, torch.zeros_like(raw_log_prob))
    entropy = torch.where(mask_bool, raw_entropy, torch.zeros_like(raw_entropy))
    return log_prob, entropy


def masked_log_gaussian_log_prob_and_entropy(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    latent: torch.Tensor,
    active_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Safe masked Gaussian-latent log-prob and entropy for trade_value & log1p levers."""
    if (
        mean.shape != log_std.shape
        or mean.shape != latent.shape
        or mean.shape != active_mask.shape
    ):
        raise ValueError("log-Gaussian mean, log_std, latent, and active_mask shapes must match")

    mask_bool = active_mask.to(dtype=torch.bool, device=mean.device)
    safe_mean = torch.where(mask_bool, mean, torch.zeros_like(mean))
    safe_log_std = torch.where(mask_bool, log_std, torch.zeros_like(log_std))
    safe_latent = torch.where(mask_bool, latent, torch.zeros_like(latent))

    std = safe_log_std.exp()
    raw_log_prob = -0.5 * ((safe_latent - safe_mean) / std) ** 2 - safe_log_std - 0.5 * _LOG_2PI
    raw_entropy = safe_log_std + 0.5 * (1.0 + _LOG_2PI)

    log_prob = torch.where(mask_bool, raw_log_prob, torch.zeros_like(raw_log_prob))
    entropy = torch.where(mask_bool, raw_entropy, torch.zeros_like(raw_entropy))
    return log_prob, entropy


def decode_trade_value(latent: torch.Tensor) -> torch.Tensor:
    """Decode Gaussian trade-value latents via ``exp(z).clamp(0.25, 4.0)``."""
    low, high = TRADE_VALUE_RANGE
    return torch.exp(latent.clamp(math.log(low), math.log(high))).clamp(low, high)


def decode_log1p_nonnegative(
    latent: torch.Tensor, *, max_value: float = LIVESTOCK_TARGET_ANIMALS_MAX
) -> torch.Tensor:
    """Decode bounded log1p-Gaussian latents via ``expm1(z).clamp(0, max_value)``."""
    max_z = math.log1p(max_value)
    return torch.expm1(latent.clamp(0.0, max_z)).clamp(0.0, max_value)


# ---------------------------------------------------------------------------
# Wire Serialization (ElderDirective v13) & Executed Action Summary [64]
# ---------------------------------------------------------------------------


def _scalar_int(value: Any, name: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be scalar, got shape {tuple(value.shape)}")
        return int(value.detach().cpu().item())
    if isinstance(value, bool):
        return int(value)
    return int(value)


def _scalar_bool(value: Any, name: str) -> bool:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be scalar, got shape {tuple(value.shape)}")
        return bool(value.detach().cpu().item())
    return bool(value)


def _scalar_float(value: Any, name: str) -> float:
    out = (
        float(value.detach().cpu().item())
        if isinstance(value, torch.Tensor)
        else float(value)
    )
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out!r}")
    return out


def _canonical_simplex_list(values: Sequence[float], name: str) -> list[float]:
    result = [float(v) for v in values]
    if not result or any(not math.isfinite(v) or v < 0.0 for v in result):
        raise ValueError(f"{name} must contain finite nonnegative entries")
    total = math.fsum(result)
    if total <= 0.0:
        # All-zero inactive row (e.g. unstaffed role) serializes cleanly as 100% idle.
        out = [0.0] * len(result)
        out[0] = 1.0
        return out
    result = [v / total for v in result]
    nonzero = [idx for idx, item in enumerate(result) if item > 0.0]
    ref = nonzero[-1]
    ref_val = 1.0 - math.fsum(item for idx, item in enumerate(result) if idx != ref)
    if ref_val < 0.0:
        ref = max(nonzero, key=lambda idx: result[idx])
        ref_val = 1.0 - math.fsum(item for idx, item in enumerate(result) if idx != ref)
    result[ref] = max(0.0, ref_val)
    if not math.isclose(math.fsum(result), 1.0, rel_tol=0.0, abs_tol=SIMPLEX_TOLERANCE):
        raise ValueError(f"{name} cannot be canonicalized to sum to 1.0")
    return result


def _as_1d_float_list(value: Any, expected_len: int, name: str) -> list[float]:
    arr = value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else list(value)
    if not isinstance(arr, list) or len(arr) != expected_len:
        raise ValueError(f"{name} must have length {expected_len}")
    return [float(x) for x in arr]


def _as_2d_float_list(
    value: Any, expected_rows: int, expected_cols: int, name: str
) -> list[list[float]]:
    arr = (
        value.detach().cpu().tolist()
        if isinstance(value, torch.Tensor)
        else [list(row) for row in value]
    )
    if not isinstance(arr, list) or len(arr) != expected_rows:
        raise ValueError(f"{name} must have {expected_rows} rows")
    out: list[list[float]] = []
    for idx, row in enumerate(arr):
        if not isinstance(row, list) or len(row) != expected_cols:
            raise ValueError(f"{name}[{idx}] must have length {expected_cols}")
        out.append([float(x) for x in row])
    return out


def encode_movement_code(movement_mode: int, local_site_ptr: int, regional_ptr: int) -> int:
    """Resolve Stage-1 ``movement_mode`` + Stage-2 pointer into C# ElderMovement code."""
    if movement_mode == MOVEMENT_MODE_STAY:
        return MOVEMENT_STAY_CODE
    if movement_mode == MOVEMENT_MODE_LOCAL_SITE:
        if not 0 <= local_site_ptr < LOCAL_SITE_SLOTS:
            raise ValueError(f"local_site_ptr out of range: {local_site_ptr}")
        return LOCAL_SITE_CODE_BASE + local_site_ptr
    if movement_mode == MOVEMENT_MODE_REGIONAL_INTENT:
        if not 0 <= regional_ptr < REGIONAL_SLOTS:
            raise ValueError(f"regional_ptr out of range: {regional_ptr}")
        return REGIONAL_CODE_BASE + regional_ptr
    if movement_mode == MOVEMENT_MODE_KEEP_INTENT:
        return MOVEMENT_KEEP_INTENT_CODE
    raise ValueError(f"unsupported movement_mode: {movement_mode}")


def decode_movement_code(code: int) -> tuple[int, int, int]:
    """Inverse of :func:`encode_movement_code`: ``(movement_mode, local_ptr, regional_ptr)``."""
    if code == MOVEMENT_STAY_CODE:
        return MOVEMENT_MODE_STAY, 0, 0
    if code == MOVEMENT_KEEP_INTENT_CODE:
        return MOVEMENT_MODE_KEEP_INTENT, 0, 0
    if LOCAL_SITE_CODE_BASE <= code < LOCAL_SITE_CODE_BASE + LOCAL_SITE_SLOTS:
        return MOVEMENT_MODE_LOCAL_SITE, code - LOCAL_SITE_CODE_BASE, 0
    if REGIONAL_CODE_BASE <= code < REGIONAL_CODE_BASE + REGIONAL_SLOTS:
        return MOVEMENT_MODE_REGIONAL_INTENT, 0, code - REGIONAL_CODE_BASE
    raise ValueError(f"unsupported ElderMovement wire code: {code}")


def encode_directive_v13(
    action: ActionSchema13Sample | Mapping[str, Any],
    *,
    max_expedition_crew_cap: float = DEFAULT_MAX_EXPEDITION_CREW_CAP,
    retry_only: bool = False,
) -> dict[str, Any]:
    """Serialize a sampled Action Schema 13 decision into camelCase ``ElderDirective`` v13 JSON.

    Explicitly enforces:
    * ``subsistenceAutomatic = False`` and ``livestockAutomatic = False`` (Q5)
    * ``expeditionMaxCrewPercent = frac * max_expedition_crew_cap``
    * ``pastureAwayPercent = frac * 80.0``
    * ``livestockMaxPrice >= livestockMinPrice``
    * Canonical simplex rows summing to ``1.0`` within ``1e-8``.
    """
    if not math.isfinite(max_expedition_crew_cap) or max_expedition_crew_cap < 0.0:
        raise ValueError(
            f"max_expedition_crew_cap must be finite and nonnegative, got {max_expedition_crew_cap}"
        )

    data: Mapping[str, Any] = (
        action.as_dict() if isinstance(action, ActionSchema13Sample) else action
    )

    spec_list = _canonical_simplex_list(
        _as_1d_float_list(
            data["labor_specialty_allocation"], SPECIALTY_ROWS, "labor_specialty_allocation"
        ),
        "laborSpecialtyAllocation",
    )
    act_rows_raw = _as_2d_float_list(
        data["labor_activity_allocation"], ROLE_ROWS, ACTIVITY_ROWS, "labor_activity_allocation"
    )
    act_list = [
        _canonical_simplex_list(row, f"laborActivityAllocation[{idx}]")
        for idx, row in enumerate(act_rows_raw)
    ]

    if retry_only:
        return {
            "laborSpecialtyAllocation": spec_list,
            "laborActivityAllocation": act_list,
        }

    movement_mode = _scalar_int(data["movement_mode"], "movement_mode")
    local_site_ptr = _scalar_int(data["local_site_ptr"], "local_site_ptr")
    regional_ptr = _scalar_int(data["regional_ptr"], "regional_ptr")
    movement_code = encode_movement_code(movement_mode, local_site_ptr, regional_ptr)

    fission_policy = _scalar_int(data["fission_policy"], "fission_policy")
    immigration_policy = _scalar_int(data["immigration_policy"], "immigration_policy")
    civic_focus = _scalar_int(data["civic_focus"], "civic_focus")
    pasture_mode = _scalar_int(data["pasture_mode"], "pasture_mode")
    expedition_mode = _scalar_int(data["expedition_mode"], "expedition_mode")

    overuse_fish = _scalar_bool(data["subsistence_overuse_fish"], "subsistence_overuse_fish")
    overuse_pasture = _scalar_bool(
        data["subsistence_overuse_pasture"], "subsistence_overuse_pasture"
    )
    pasture_accept_paid = (
        False
        if pasture_mode == PASTURE_MODE_HOME
        else _scalar_bool(data["pasture_accept_paid"], "pasture_accept_paid")
    )
    livestock_use_traction = _scalar_bool(data["livestock_use_traction"], "livestock_use_traction")
    livestock_buy = _scalar_bool(data["livestock_buy"], "livestock_buy")
    livestock_sell = _scalar_bool(data["livestock_sell"], "livestock_sell")
    allow_scouting = _scalar_bool(data["allow_scouting"], "allow_scouting")

    weir_raw = _scalar_int(data["weir_target_row"], "weir_target_row")
    if not 0 <= weir_raw < WEIR_TARGET_SLOTS:
        raise ValueError(f"weir_target_row out of range: {weir_raw}")
    weir_wire = -1 if weir_raw == WEIR_TARGET_NONE else weir_raw

    irrigation_raw = _scalar_int(data["irrigation_target_row"], "irrigation_target_row")
    if not 0 <= irrigation_raw < IRRIGATION_TARGET_SLOTS:
        raise ValueError(f"irrigation_target_row out of range: {irrigation_raw}")
    irrigation_wire = -1 if irrigation_raw == IRRIGATION_TARGET_NONE else irrigation_raw

    pasture_dest_raw = _scalar_int(data["pasture_destination_row"], "pasture_destination_row")
    if not 0 <= pasture_dest_raw < PASTURE_DESTINATION_SLOTS:
        raise ValueError(f"pasture_destination_row out of range: {pasture_dest_raw}")
    pasture_dest_wire = pasture_dest_raw if pasture_mode == PASTURE_MODE_DESTINATION else -1

    expedition_site_raw = _scalar_int(data["expedition_site_row"], "expedition_site_row")
    if not 0 <= expedition_site_raw < EXPEDITION_SITE_SLOTS:
        raise ValueError(f"expedition_site_row out of range: {expedition_site_raw}")
    expedition_site_wire = expedition_site_raw if expedition_mode == EXPEDITION_MODE_TARGET else -1

    species_idx = _scalar_int(data["livestock_species_index"], "livestock_species_index")
    if not 0 <= species_idx < LIVESTOCK_SPECIES_ROWS:
        raise ValueError(f"livestock_species_index out of range: {species_idx}")

    raw_gates = data["trade_gate"]
    gate_list_raw = (
        raw_gates.detach().cpu().tolist()
        if isinstance(raw_gates, torch.Tensor)
        else list(raw_gates)
    )
    if len(gate_list_raw) != TRADE_GROUP_ROWS:
        raise ValueError(f"trade_gate must have length {TRADE_GROUP_ROWS}")
    trade_gate = [int(g) for g in gate_list_raw]
    if any(not 0 <= g < TRADE_GATE_COUNT for g in trade_gate):
        raise ValueError(f"trade_gate entries must be in 0..{TRADE_GATE_COUNT - 1}: {trade_gate}")

    val_low, val_high = TRADE_VALUE_RANGE
    trade_value_raw = _as_1d_float_list(data["trade_value"], TRADE_GROUP_ROWS, "trade_value")
    trade_value = [min(max(v, val_low), val_high) for v in trade_value_raw]

    def _unit(key: str) -> float:
        return min(max(_scalar_float(data[key], key), 0.0), 1.0)

    trade_export_share = _unit("trade_export_share")
    fish_home_frac = _unit("fish_home_percent")
    pasture_home_frac = _unit("pasture_home_percent")
    pasture_away_frac = _unit("pasture_away_percent")
    livestock_max_sale_frac = _unit("livestock_max_sale_percent")
    expedition_crew_frac = _unit("expedition_max_crew_fraction")
    protected_clothing_frac = _unit("protected_clothing_fraction")
    livestock_savings_frac = _unit("livestock_savings_fraction")

    pasture_max_price = max(0.0, _scalar_float(data["pasture_max_price"], "pasture_max_price"))
    livestock_min_price = max(
        0.0, _scalar_float(data["livestock_min_price"], "livestock_min_price")
    )
    livestock_max_price = max(
        livestock_min_price, _scalar_float(data["livestock_max_price"], "livestock_max_price")
    )
    livestock_target_animals = round(
        min(
            max(
                0.0,
                _scalar_float(data["livestock_target_animals"], "livestock_target_animals"),
            ),
            LIVESTOCK_TARGET_ANIMALS_MAX,
        )
    )

    return {
        "schemaVersion": ACTION_SCHEMA_VERSION,
        "movement": movement_code,
        "fissionPolicy": fission_policy,
        "immigrationPolicy": immigration_policy,
        "civicFocus": civic_focus,
        "subsistenceAutomatic": False,
        "subsistenceFishHomePercent": fish_home_frac * 100.0,
        "subsistencePastureHomePercent": pasture_home_frac * 100.0,
        "subsistenceOveruseFish": overuse_fish,
        "subsistenceOverusePasture": overuse_pasture,
        "pastureMode": pasture_mode,
        "pastureDestinationRow": pasture_dest_wire,
        "pastureAwayPercent": pasture_away_frac * PASTURE_AWAY_MAX_PERCENT,
        "pastureAcceptPaid": pasture_accept_paid,
        "pastureMaxPrice": pasture_max_price,
        "livestockAutomatic": False,
        "livestockBuy": livestock_buy,
        "livestockSell": livestock_sell,
        "livestockUseTraction": livestock_use_traction,
        "livestockSpecies": LIVESTOCK_SPECIES_IDS[species_idx],
        "livestockSpeciesIndex": species_idx,
        "livestockTargetAnimals": livestock_target_animals,
        "livestockMaxSalePercent": livestock_max_sale_frac * 100.0,
        "livestockMinPrice": livestock_min_price,
        "livestockMaxPrice": livestock_max_price,
        "livestockSavingsFraction": livestock_savings_frac,
        "expeditionMode": expedition_mode,
        "expeditionSiteRow": expedition_site_wire,
        "expeditionMaxCrewPercent": expedition_crew_frac * max_expedition_crew_cap,
        "allowScouting": allow_scouting,
        "weirTargetRow": weir_wire,
        "irrigationTargetRow": irrigation_wire,
        "protectedClothingFraction": protected_clothing_frac,
        "tradeGate": trade_gate,
        "tradeValue": trade_value,
        "tradeExportShare": trade_export_share,
        "laborSpecialtyAllocation": spec_list,
        "laborActivityAllocation": act_list,
    }


# Exact 64-float layout for ElderMemoryState.prev_executed_action (Section 3.3).
EXECUTED_ACTION_SUMMARY_FIELDS: Final[tuple[str, ...]] = (
    # [0..3] movement_mode one-hot (4)
    "movement_mode_stay",
    "movement_mode_local_site",
    "movement_mode_regional_intent",
    "movement_mode_keep_intent",
    # [4] normalized movement pointer index (1)
    "movement_ptr_norm",
    # [5..7] fission_policy one-hot (3)
    "fission_neutral",
    "fission_discourage",
    "fission_encourage",
    # [8..10] immigration_policy one-hot (3)
    "immigration_neutral",
    "immigration_open",
    "immigration_restricted",
    # [11..13] civic_focus one-hot (3)
    "civic_focus_auto",
    "civic_focus_communal",
    "civic_focus_centralized",
    # [14..16] pasture_mode one-hot (3)
    "pasture_mode_home",
    "pasture_mode_automatic",
    "pasture_mode_destination",
    # [17..19] expedition_mode one-hot (3)
    "expedition_mode_off",
    "expedition_mode_automatic",
    "expedition_mode_target",
    # [20..26] 7 binary toggles (7)
    "toggle_subsistence_overuse_fish",
    "toggle_subsistence_overuse_pasture",
    "toggle_pasture_accept_paid",
    "toggle_livestock_use_traction",
    "toggle_livestock_buy",
    "toggle_livestock_sell",
    "toggle_allow_scouting",
    # [27..30] Layer B/C pointer active indicators (4)
    "ptr_weir_active",
    "ptr_irrigation_active",
    "ptr_pasture_dest_active",
    "ptr_expedition_site_active",
    # [31] normalized livestock species index (1)
    "livestock_species_norm",
    # [32..38] trade_gate normalized in {0, 0.5, 1.0} (7)
    *(f"trade_gate_{idx}" for idx in range(TRADE_GROUP_ROWS)),
    # [39..45] trade_value log-normalized in [-1, 1] (7)
    *(f"trade_value_log_{idx}" for idx in range(TRADE_GROUP_ROWS)),
    # [46..53] 8 Beta [0, 1] levers (8)
    "lever_trade_export_share",
    "lever_fish_home_frac",
    "lever_pasture_home_frac",
    "lever_pasture_away_frac",
    "lever_livestock_max_sale_frac",
    "lever_expedition_max_crew_frac",
    "lever_protected_clothing_frac",
    "lever_livestock_savings_frac",
    # [54..57] 4 positive log1p/10 price & animal levers (4)
    "lever_pasture_max_price_log",
    "lever_livestock_min_price_log",
    "lever_livestock_max_price_log",
    "lever_livestock_target_animals_log",
    # [58..63] 6 compact labor specialty & Layer-C activity summary features (6)
    "labor_idle_share",
    "labor_primary_subsistence_share",
    "labor_craft_share",
    "labor_builder_extraction_share",
    "labor_steward_share",
    "labor_layer_c_activity_share",
)
EXECUTED_ACTION_SUMMARY_WIDTH: Final[int] = len(EXECUTED_ACTION_SUMMARY_FIELDS)


def decode_executed_action_summary(
    executed_action: Mapping[str, Any] | None,
    *,
    max_expedition_crew_cap: float = DEFAULT_MAX_EXPEDITION_CREW_CAP,
) -> torch.Tensor:
    """Summarize a camelCase ``executedAction`` / ``ElderDirective`` v13 dict into ``float32[64]``.

    Returns an all-zero ``float32[64]`` vector when ``executed_action`` is ``None``
    (e.g. at ``episodeStart == True``).
    """
    summary = torch.zeros((EXECUTED_ACTION_SUMMARY_WIDTH,), dtype=torch.float32)
    if executed_action is None:
        return summary
    if not isinstance(executed_action, Mapping):
        raise ValueError("executed_action must be a mapping or None")

    # Movement mode & normalized pointer
    move_code = int(executed_action.get("movement", MOVEMENT_STAY_CODE))
    move_mode, local_ptr, regional_ptr = decode_movement_code(move_code)
    summary[move_mode] = 1.0
    if move_mode == MOVEMENT_MODE_LOCAL_SITE:
        summary[4] = float(local_ptr) / float(LOCAL_SITE_SLOTS - 1)
    elif move_mode == MOVEMENT_MODE_REGIONAL_INTENT:
        summary[4] = float(regional_ptr) / float(REGIONAL_SLOTS - 1)

    def _set_onehot(offset: int, value: int, count: int, name: str) -> None:
        if not 0 <= value < count:
            raise ValueError(f"executed_action {name} out of range: {value}")
        summary[offset + value] = 1.0

    _set_onehot(
        5, int(executed_action.get("fissionPolicy", 0)), FISSION_POLICY_COUNT, "fissionPolicy"
    )
    _set_onehot(
        8,
        int(executed_action.get("immigrationPolicy", 0)),
        IMMIGRATION_POLICY_COUNT,
        "immigrationPolicy",
    )
    _set_onehot(11, int(executed_action.get("civicFocus", 0)), CIVIC_FOCUS_COUNT, "civicFocus")
    _set_onehot(14, int(executed_action.get("pastureMode", 0)), PASTURE_MODE_COUNT, "pastureMode")
    _set_onehot(
        17, int(executed_action.get("expeditionMode", 0)), EXPEDITION_MODE_COUNT, "expeditionMode"
    )

    toggle_keys = (
        "subsistenceOveruseFish",
        "subsistenceOverusePasture",
        "pastureAcceptPaid",
        "livestockUseTraction",
        "livestockBuy",
        "livestockSell",
        "allowScouting",
    )
    for idx, key in enumerate(toggle_keys):
        summary[20 + idx] = 1.0 if bool(executed_action.get(key, False)) else 0.0

    summary[27] = 1.0 if int(executed_action.get("weirTargetRow", -1)) >= 0 else 0.0
    summary[28] = 1.0 if int(executed_action.get("irrigationTargetRow", -1)) >= 0 else 0.0
    summary[29] = 1.0 if int(executed_action.get("pastureDestinationRow", -1)) >= 0 else 0.0
    summary[30] = 1.0 if int(executed_action.get("expeditionSiteRow", -1)) >= 0 else 0.0

    if "livestockSpeciesIndex" in executed_action:
        species_idx = int(executed_action["livestockSpeciesIndex"])
    elif "livestockSpecies" in executed_action:
        species_name = str(executed_action["livestockSpecies"])
        if species_name not in LIVESTOCK_SPECIES_IDS:
            raise ValueError(f"unknown livestockSpecies: {species_name!r}")
        species_idx = LIVESTOCK_SPECIES_IDS.index(species_name)
    else:
        species_idx = 0
    if not 0 <= species_idx < LIVESTOCK_SPECIES_ROWS:
        raise ValueError(f"livestockSpeciesIndex out of range: {species_idx}")
    summary[31] = float(species_idx) / float(LIVESTOCK_SPECIES_ROWS - 1)

    raw_gates = executed_action.get("tradeGate", [0] * TRADE_GROUP_ROWS)
    raw_values = executed_action.get("tradeValue", [1.0] * TRADE_GROUP_ROWS)
    if len(raw_gates) != TRADE_GROUP_ROWS or len(raw_values) != TRADE_GROUP_ROWS:
        raise ValueError(f"tradeGate and tradeValue must have length {TRADE_GROUP_ROWS}")
    val_low, val_high = TRADE_VALUE_RANGE
    for g in range(TRADE_GROUP_ROWS):
        gate_val = int(raw_gates[g])
        summary[32 + g] = float(gate_val) / float(TRADE_GATE_COUNT - 1)
        if gate_val != TRADE_GATE_WITHHOLD:
            clamped_v = min(max(float(raw_values[g]), val_low), val_high)
            summary[39 + g] = math.log(clamped_v) / _LOG_TRADE_HIGH

    crew_denom = max(float(max_expedition_crew_cap), 1e-6)
    summary[46] = min(max(float(executed_action.get("tradeExportShare", 0.0)), 0.0), 1.0)
    summary[47] = min(
        max(float(executed_action.get("subsistenceFishHomePercent", 0.0)) / 100.0, 0.0), 1.0
    )
    summary[48] = min(
        max(float(executed_action.get("subsistencePastureHomePercent", 0.0)) / 100.0, 0.0), 1.0
    )
    summary[49] = min(
        max(
            float(executed_action.get("pastureAwayPercent", 0.0)) / PASTURE_AWAY_MAX_PERCENT,
            0.0,
        ),
        1.0,
    )
    summary[50] = min(
        max(float(executed_action.get("livestockMaxSalePercent", 0.0)) / 100.0, 0.0), 1.0
    )
    summary[51] = min(
        max(float(executed_action.get("expeditionMaxCrewPercent", 0.0)) / crew_denom, 0.0), 1.0
    )
    summary[52] = min(max(float(executed_action.get("protectedClothingFraction", 0.0)), 0.0), 1.0)
    summary[53] = min(max(float(executed_action.get("livestockSavingsFraction", 0.0)), 0.0), 1.0)

    summary[54] = math.log1p(max(0.0, float(executed_action.get("pastureMaxPrice", 0.0)))) / 10.0
    summary[55] = math.log1p(max(0.0, float(executed_action.get("livestockMinPrice", 0.0)))) / 10.0
    summary[56] = math.log1p(max(0.0, float(executed_action.get("livestockMaxPrice", 0.0)))) / 10.0
    summary[57] = (
        math.log1p(max(0.0, float(executed_action.get("livestockTargetAnimals", 0.0)))) / 10.0
    )

    raw_spec = executed_action.get("laborSpecialtyAllocation")
    if raw_spec is not None:
        if len(raw_spec) != SPECIALTY_ROWS:
            raise ValueError(f"laborSpecialtyAllocation must have length {SPECIALTY_ROWS}")
        spec = [float(x) for x in raw_spec]
        summary[58] = spec[0]
        summary[59] = sum(spec[1:5])  # Gatherer, Farmer, Herder, Fisher
        summary[60] = sum(spec[5:10])  # Craftsperson, Toolmaker, Potter, Weaver, Carpenter
        summary[61] = sum(spec[10:14])  # Builder, Woodcutter, Stonecutter, ClayMiner
        summary[62] = spec[14]  # Steward

        raw_act = executed_action.get("laborActivityAllocation")
        if raw_act is not None:
            if len(raw_act) != ROLE_ROWS:
                raise ValueError(f"laborActivityAllocation must have {ROLE_ROWS} rows")
            layer_c_share = 0.0
            for r in range(ROLE_ROWS):
                row = raw_act[r]
                if len(row) != ACTIVITY_ROWS:
                    raise ValueError(f"laborActivityAllocation[{r}] must have {ACTIVITY_ROWS} cols")
                layer_c_share += spec[1 + r] * sum(float(x) for x in row[22:32])
            summary[63] = layer_c_share

    return summary


def decode_executed_action_summary_batch(
    executed_actions: Sequence[Mapping[str, Any] | None],
    *,
    max_expedition_crew_cap: float = DEFAULT_MAX_EXPEDITION_CREW_CAP,
) -> torch.Tensor:
    """Batch version of :func:`decode_executed_action_summary` -> ``float32[B, 64]``."""
    if not executed_actions:
        return torch.zeros((0, EXECUTED_ACTION_SUMMARY_WIDTH), dtype=torch.float32)
    return torch.stack(
        [
            decode_executed_action_summary(
                item, max_expedition_crew_cap=max_expedition_crew_cap
            )
            for item in executed_actions
        ],
        dim=0,
    )


# ---------------------------------------------------------------------------
# Entity-Aligned Action Annotator for ElderActionAdvantageV2 (Section 5.2)
# ---------------------------------------------------------------------------

CONTINUATION_POLICY_IDS: Final[tuple[str, ...]] = (
    "teacher_H12",
    "actor_pi",
    "perturbed_H12",
)
BRANCH_STREAM_TYPE_IDS: Final[tuple[str, ...]] = (
    "teacher",
    "dagger",
    "search",
    "continuation",
    "ppo",
    "wpb",
)

# Exact annotation channel widths (Section 5.2):
SPECIALTY_ANNOTATION_WIDTH: Final[int] = 3  # [apportioned_share, requested_share, is_active]
ACTIVITY_ANNOTATION_WIDTH: Final[int] = 2  # [apportioned_act_share, is_active]
POINTER_ANNOTATION_WIDTH: Final[int] = 1  # [is_selected_by_candidate]
TRADE_GROUP_ANNOTATION_WIDTH: Final[int] = 5  # [gate_onehot(3), norm_log_val, is_active]
CAND_MACRO_WIDTH: Final[int] = (
    MOVEMENT_MODE_COUNT
    + FISSION_POLICY_COUNT
    + IMMIGRATION_POLICY_COUNT
    + CIVIC_FOCUS_COUNT
    + PASTURE_MODE_COUNT
    + EXPEDITION_MODE_COUNT
    + len(BINARY_TOGGLE_HEADS)
    + LIVESTOCK_SPECIES_ROWS
    + 2  # [weir_is_none, irrigation_is_none]
    + len(BETA_LEVER_HEADS)
    + len(LOG_GAUSSIAN_LEVER_HEADS)
)  # 19 + 7 + 6 + 2 + 8 + 4 = 46
HORIZON_CONT_WIDTH: Final[int] = (
    2 + len(CONTINUATION_POLICY_IDS) + len(BRANCH_STREAM_TYPE_IDS)
)  # 2 + 3 + 6 = 11


@dataclass(frozen=True)
class EntityActionAnnotations:
    """Entity-aligned candidate action annotations consumed by ``ElderActionAdvantageV2``."""

    specialties: torch.Tensor  # [B, 15, 3]
    activities: torch.Tensor  # [B, 14, 32, 2] (neutralized to idle when n_r == 0)
    local_sites: torch.Tensor  # [B, 7, 1]
    regional_prospects: torch.Tensor  # [B, 12, 1]
    fishing_grounds: torch.Tensor  # [B, 8, 1]
    irrigation_candidates: torch.Tensor  # [B, 7, 1]
    pasture_candidates: torch.Tensor  # [B, 8, 1]
    expedition_sites: torch.Tensor  # [B, 12, 1]
    trade_groups: torch.Tensor  # [B, 7, 5]
    cand_macro: torch.Tensor  # [B, 46] ([CAND_MACRO])
    horizon_cont: torch.Tensor  # [B, 11] ([HORIZON_CONT])
    specialty_counts: torch.Tensor  # [B, 15] int64
    effective_population: torch.Tensor  # [B] int64

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {
            "specialties": self.specialties,
            "activities": self.activities,
            "local_sites": self.local_sites,
            "regional_prospects": self.regional_prospects,
            "fishing_grounds": self.fishing_grounds,
            "irrigation_candidates": self.irrigation_candidates,
            "pasture_candidates": self.pasture_candidates,
            "expedition_sites": self.expedition_sites,
            "trade_groups": self.trade_groups,
            "cand_macro": self.cand_macro,
            "horizon_cont": self.horizon_cont,
        }


def _ensure_batched(
    tensor: torch.Tensor, expected_event_ndim: int, batch_size: int
) -> torch.Tensor:
    if tensor.ndim == expected_event_ndim:
        return tensor.unsqueeze(0).expand(batch_size, *tensor.shape)
    if tensor.ndim == expected_event_ndim + 1 and tensor.shape[0] == batch_size:
        return tensor
    raise ValueError(
        f"expected tensor with event_ndim={expected_event_ndim} and batch={batch_size}, "
        f"got shape {tuple(tensor.shape)}"
    )


def _pointer_onehot(
    indices: torch.Tensor, num_slots: int, active: torch.Tensor
) -> torch.Tensor:
    clamped = indices.clamp(0, num_slots - 1)
    onehot = F.one_hot(clamped, num_classes=num_slots).to(dtype=torch.float32)
    valid = active & (indices >= 0) & (indices < num_slots)
    return torch.where(valid.unsqueeze(-1), onehot, torch.zeros_like(onehot)).unsqueeze(-1)


def build_entity_action_annotations(
    action: ActionSchema13Sample | Mapping[str, Any],
    *,
    population: torch.Tensor,
    conditional_masks: ConditionalActionMasks | None = None,
    scout_dispatch_population: torch.Tensor | None = None,
    horizon_years: torch.Tensor | float = 400.0,
    continuation_policy: torch.Tensor | int = 0,
    branch_stream_type: torch.Tensor | int = 0,
) -> EntityActionAnnotations:
    """Build entity-aligned candidate action annotations for ``ElderActionAdvantageV2``.

    Key invariants (Section 5.2):
    * ``specialties[B, 15, 3]`` binds ``[apportioned_share, requested_share, is_active]``
      after exact ``ScoutDispatchPopulation``-subtracted largest-remainder apportionment.
    * ``activities[B, 14, 32, 2]`` binds ``[apportioned_act_share, is_active]`` and
      **neutralizes every unstaffed role (``n_r == 0``) to idle**
      (``[1, 0, ..., 0]``, ``is_active = 0``), ensuring unstaffed activity perturbations
      cannot affect advantage predictions.
    * Pointer sets carry ``[is_selected_by_candidate]`` zeroed whenever inactive.
    * ``trade_groups[B, 7, 5]`` carries ``[gate_onehot(3), norm_log_val, is_active]``.
    * ``[CAND_MACRO]`` and ``[HORIZON_CONT]`` pack macro levers and horizon/continuation
      metadata cleanly.
    """
    sample = (
        action
        if isinstance(action, ActionSchema13Sample)
        else ActionSchema13Sample.from_mapping(action)
    )
    pop_1d = population.reshape(-1).to(dtype=torch.int64)
    batch = pop_1d.shape[0]
    device = pop_1d.device

    def _b(t: torch.Tensor, event_ndim: int, dtype: torch.dtype | None = None) -> torch.Tensor:
        out = _ensure_batched(t.to(device=device), event_ndim, batch)
        return out if dtype is None else out.to(dtype=dtype)

    movement_mode = _b(sample.movement_mode, 0, torch.int64)
    fission_policy = _b(sample.fission_policy, 0, torch.int64)
    immigration_policy = _b(sample.immigration_policy, 0, torch.int64)
    civic_focus = _b(sample.civic_focus, 0, torch.int64)
    pasture_mode = _b(sample.pasture_mode, 0, torch.int64)
    expedition_mode = _b(sample.expedition_mode, 0, torch.int64)

    allow_scouting = _b(sample.allow_scouting, 0, torch.bool)
    scouts = (
        _b(scout_dispatch_population, 0, torch.int64)
        if scout_dispatch_population is not None
        else torch.zeros((batch,), dtype=torch.int64, device=device)
    )

    if conditional_masks is not None:
        effective_pop = _b(conditional_masks.effective_population, 0, torch.int64)
        spec_legal = _b(conditional_masks.labor_specialty_allocation, 1, torch.bool)
        if conditional_masks.specialty_counts is not None:
            specialty_counts = _b(conditional_masks.specialty_counts, 1, torch.int64)
        else:
            specialty_counts = apportion_largest_remainder_torch(
                _b(sample.labor_specialty_allocation, 1, torch.float32),
                effective_pop,
                legal_mask=spec_legal,
            )
    else:
        effective_pop = compute_effective_population(
            pop_1d, allow_scouting=allow_scouting, scout_dispatch_population=scouts
        )
        specialty_counts = apportion_largest_remainder_torch(
            _b(sample.labor_specialty_allocation, 1, torch.float32),
            effective_pop,
        )

    # 1. Specialties [B, 15, 3]: [apportioned_share, requested_share, is_active]
    req_spec = _b(sample.labor_specialty_allocation, 1, torch.float32)
    denom = effective_pop.clamp(min=1).unsqueeze(-1).to(dtype=torch.float32)
    app_spec = torch.where(
        (effective_pop > 0).unsqueeze(-1),
        specialty_counts.to(dtype=torch.float32) / denom,
        torch.zeros_like(req_spec),
    )
    spec_active = (specialty_counts > 0).to(dtype=torch.float32)
    specialties_ann = torch.stack((app_spec, req_spec, spec_active), dim=-1)

    # 2. Activities [B, 14, 32, 2]: neutralized to idle when n_r == 0!
    raw_act = _b(sample.labor_activity_allocation, 2, torch.float32)
    role_staffed = specialty_counts[:, 1:] > 0  # [B, 14]
    neutral_act = torch.zeros_like(raw_act)
    neutral_act[:, :, IDLE_ACTIVITY_IDX] = 1.0
    apportioned_act = torch.where(role_staffed.unsqueeze(-1), raw_act, neutral_act)
    act_active = torch.where(
        role_staffed.unsqueeze(-1),
        (raw_act > 0.0).to(dtype=torch.float32),
        torch.zeros_like(raw_act),
    )
    activities_ann = torch.stack((apportioned_act, act_active), dim=-1)

    # 3. Pointer sets [B, M, 1]
    local_ptr = _b(sample.local_site_ptr, 0, torch.int64)
    regional_ptr = _b(sample.regional_ptr, 0, torch.int64)
    weir_ptr = _b(sample.weir_target_row, 0, torch.int64)
    irrigation_ptr = _b(sample.irrigation_target_row, 0, torch.int64)
    pasture_ptr = _b(sample.pasture_destination_row, 0, torch.int64)
    expedition_ptr = _b(sample.expedition_site_row, 0, torch.int64)

    if conditional_masks is not None:
        local_active = _b(conditional_masks.local_site_ptr, 1, torch.bool).any(dim=-1)
        regional_active = _b(conditional_masks.regional_ptr, 1, torch.bool).any(dim=-1)
        weir_active = _b(conditional_masks.weir_target_row, 1, torch.bool).any(dim=-1)
        irrigation_active = _b(conditional_masks.irrigation_target_row, 1, torch.bool).any(dim=-1)
        pasture_ptr_active = _b(
            conditional_masks.pasture_destination_row, 1, torch.bool
        ).any(dim=-1)
        expedition_ptr_active = _b(conditional_masks.expedition_site_row, 1, torch.bool).any(dim=-1)
    else:
        local_active = movement_mode == MOVEMENT_MODE_LOCAL_SITE
        regional_active = movement_mode == MOVEMENT_MODE_REGIONAL_INTENT
        weir_active = weir_ptr != WEIR_TARGET_NONE
        irrigation_active = irrigation_ptr != IRRIGATION_TARGET_NONE
        pasture_ptr_active = pasture_mode == PASTURE_MODE_DESTINATION
        expedition_ptr_active = expedition_mode == EXPEDITION_MODE_TARGET

    local_sites_ann = _pointer_onehot(local_ptr, LOCAL_SITE_SLOTS, local_active)
    regional_ann = _pointer_onehot(regional_ptr, REGIONAL_SLOTS, regional_active)
    fishing_ann = _pointer_onehot(
        weir_ptr, FISHING_GROUND_SLOTS, weir_active & (weir_ptr < WEIR_TARGET_NONE)
    )
    irrigation_ann = _pointer_onehot(
        irrigation_ptr,
        IRRIGATION_CANDIDATE_SLOTS,
        irrigation_active & (irrigation_ptr < IRRIGATION_TARGET_NONE),
    )
    pasture_ann = _pointer_onehot(pasture_ptr, PASTURE_DESTINATION_SLOTS, pasture_ptr_active)
    expedition_ann = _pointer_onehot(expedition_ptr, EXPEDITION_SITE_SLOTS, expedition_ptr_active)

    # 4. Trade groups [B, 7, 5]: [gate_onehot(3), norm_log_val, is_active]
    trade_gate = _b(sample.trade_gate, 1, torch.int64)
    trade_val = _b(sample.trade_value, 1, torch.float32)
    val_low, val_high = TRADE_VALUE_RANGE
    norm_log_val = torch.log(trade_val.clamp(val_low, val_high)) / _LOG_TRADE_HIGH
    gate_onehot = F.one_hot(
        trade_gate.clamp(0, TRADE_GATE_COUNT - 1), num_classes=TRADE_GATE_COUNT
    ).to(dtype=torch.float32)
    if conditional_masks is not None:
        gate_group_active = _b(conditional_masks.trade_gate, 2, torch.bool).any(dim=-1)
        val_active = _b(conditional_masks.trade_value, 1, torch.bool)
    else:
        gate_group_active = torch.ones((batch, TRADE_GROUP_ROWS), dtype=torch.bool, device=device)
        val_active = trade_gate != TRADE_GATE_WITHHOLD
    gate_onehot = torch.where(
        gate_group_active.unsqueeze(-1), gate_onehot, torch.zeros_like(gate_onehot)
    )
    norm_log_val = torch.where(val_active, norm_log_val, torch.zeros_like(norm_log_val))
    trade_groups_ann = torch.cat(
        (
            gate_onehot,
            norm_log_val.unsqueeze(-1),
            val_active.to(dtype=torch.float32).unsqueeze(-1),
        ),
        dim=-1,
    )

    # 5. [CAND_MACRO] [B, 46]
    def _masked_onehot(
        idx: torch.Tensor, count: int, active_t: torch.Tensor | None
    ) -> torch.Tensor:
        oh = F.one_hot(idx.clamp(0, count - 1), num_classes=count).to(dtype=torch.float32)
        if active_t is None:
            return oh
        return torch.where(active_t.unsqueeze(-1), oh, torch.zeros_like(oh))

    imm_active = (
        _b(conditional_masks.immigration_policy, 1, torch.bool).any(dim=-1)
        if conditional_masks is not None
        else None
    )
    civic_active = (
        _b(conditional_masks.civic_focus, 1, torch.bool).any(dim=-1)
        if conditional_masks is not None
        else None
    )
    pasture_m_active = (
        _b(conditional_masks.pasture_mode, 1, torch.bool).any(dim=-1)
        if conditional_masks is not None
        else None
    )
    exp_m_active = (
        _b(conditional_masks.expedition_mode, 1, torch.bool).any(dim=-1)
        if conditional_masks is not None
        else None
    )
    species_active = (
        _b(conditional_masks.livestock_species_index, 1, torch.bool).any(dim=-1)
        if conditional_masks is not None
        else None
    )

    toggles: list[torch.Tensor] = []
    for name in BINARY_TOGGLE_HEADS:
        val = _b(getattr(sample, name), 0, torch.float32)
        if conditional_masks is not None:
            t_mask = _b(getattr(conditional_masks, name), 0, torch.bool)
            val = torch.where(t_mask, val, torch.zeros_like(val))
        toggles.append(val)

    betas: list[torch.Tensor] = []
    for name in BETA_LEVER_HEADS:
        val = _b(getattr(sample, name), 0, torch.float32).clamp(0.0, 1.0)
        if conditional_masks is not None:
            b_mask = _b(getattr(conditional_masks, name), 0, torch.bool)
            val = torch.where(b_mask, val, torch.zeros_like(val))
        betas.append(val)

    log_levers: list[torch.Tensor] = []
    for name in LOG_GAUSSIAN_LEVER_HEADS:
        val = torch.log1p(_b(getattr(sample, name), 0, torch.float32).clamp(min=0.0)) / 10.0
        if conditional_masks is not None:
            l_mask = _b(getattr(conditional_masks, name), 0, torch.bool)
            val = torch.where(l_mask, val, torch.zeros_like(val))
        log_levers.append(val)

    weir_is_none = (weir_active & (weir_ptr == WEIR_TARGET_NONE)).to(dtype=torch.float32)
    irrigation_is_none = (irrigation_active & (irrigation_ptr == IRRIGATION_TARGET_NONE)).to(
        dtype=torch.float32
    )

    cand_macro = torch.cat(
        (
            _masked_onehot(movement_mode, MOVEMENT_MODE_COUNT, None),
            _masked_onehot(fission_policy, FISSION_POLICY_COUNT, None),
            _masked_onehot(immigration_policy, IMMIGRATION_POLICY_COUNT, imm_active),
            _masked_onehot(civic_focus, CIVIC_FOCUS_COUNT, civic_active),
            _masked_onehot(pasture_mode, PASTURE_MODE_COUNT, pasture_m_active),
            _masked_onehot(expedition_mode, EXPEDITION_MODE_COUNT, exp_m_active),
            torch.stack(toggles, dim=-1),
            _masked_onehot(
                _b(sample.livestock_species_index, 0, torch.int64),
                LIVESTOCK_SPECIES_ROWS,
                species_active,
            ),
            torch.stack((weir_is_none, irrigation_is_none), dim=-1),
            torch.stack(betas, dim=-1),
            torch.stack(log_levers, dim=-1),
        ),
        dim=-1,
    )

    # 6. [HORIZON_CONT] [B, 11]
    h_years = (
        _b(horizon_years, 0, torch.float32)
        if isinstance(horizon_years, torch.Tensor)
        else torch.full((batch,), float(horizon_years), dtype=torch.float32, device=device)
    ).clamp(min=0.0)
    cont_idx = (
        _b(continuation_policy, 0, torch.int64)
        if isinstance(continuation_policy, torch.Tensor)
        else torch.full((batch,), int(continuation_policy), dtype=torch.int64, device=device)
    )
    stream_idx = (
        _b(branch_stream_type, 0, torch.int64)
        if isinstance(branch_stream_type, torch.Tensor)
        else torch.full((batch,), int(branch_stream_type), dtype=torch.int64, device=device)
    )
    horizon_cont = torch.cat(
        (
            torch.log1p(h_years / 20.0).unsqueeze(-1),
            (h_years / 400.0).clamp(0.0, 4.0).unsqueeze(-1),
            F.one_hot(
                cont_idx.clamp(0, len(CONTINUATION_POLICY_IDS) - 1),
                num_classes=len(CONTINUATION_POLICY_IDS),
            ).to(dtype=torch.float32),
            F.one_hot(
                stream_idx.clamp(0, len(BRANCH_STREAM_TYPE_IDS) - 1),
                num_classes=len(BRANCH_STREAM_TYPE_IDS),
            ).to(dtype=torch.float32),
        ),
        dim=-1,
    )

    return EntityActionAnnotations(
        specialties=specialties_ann,
        activities=activities_ann,
        local_sites=local_sites_ann,
        regional_prospects=regional_ann,
        fishing_grounds=fishing_ann,
        irrigation_candidates=irrigation_ann,
        pasture_candidates=pasture_ann,
        expedition_sites=expedition_ann,
        trade_groups=trade_groups_ann,
        cand_macro=cand_macro,
        horizon_cont=horizon_cont,
        specialty_counts=specialty_counts,
        effective_population=effective_pop,
    )


# ---------------------------------------------------------------------------
# Module-Load Structural Self-Checks (Fail-Closed Contract Guarantees)
# ---------------------------------------------------------------------------

assert len(ACTION_SCHEMA_13_HEADS) == 36
assert len(BINARY_TOGGLE_HEADS) == 7
assert len(POINTER_HEADS) == 6
assert len(BETA_LEVER_HEADS) == 8
assert len(LOG_GAUSSIAN_LEVER_HEADS) == 4
assert RETRY_RESAMPLED_HEADS == ("labor_specialty_allocation", "labor_activity_allocation")
assert set(RETRY_FROZEN_HEADS).isdisjoint(RETRY_RESAMPLED_HEADS)
assert len(RETRY_FROZEN_HEADS) + len(RETRY_RESAMPLED_HEADS) == len(ACTION_SCHEMA_13_HEADS)
assert EXECUTED_ACTION_SUMMARY_WIDTH == 64
assert CAND_MACRO_WIDTH == 46
assert HORIZON_CONT_WIDTH == 11
