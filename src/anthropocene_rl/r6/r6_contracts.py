"""Authoritative Round-6 (r6) Contract 14 / Schema 33 wire & registry definitions.

Locks every version constant, canonical registry, Core[138] feature layout,
actor wire entity set layout (Sets 0..15 -> 208 wire rows / 189 global tokens /
260 critic tokens), fail-closed schema handshake validation, and the Contract-13
(r5 frozen simulator) compatibility adapter spec for parallel M1/M2 bring-up.

Per locked decision Q1, PR #59 features (``Sailing`` and ``FoodPreservation``)
are active first-class entries from day one across ``CAPABILITY_IDS[22]``,
``CORE_FEATURES[138]``, and ``R6_FEATURE_FLAGS``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

# ---------------------------------------------------------------------------
# Locked Contract 14 / Schema 33 / Transport Constants (IF-1)
# ---------------------------------------------------------------------------

NATIVE_CONTRACT_VERSION: Final[int] = 14
ACTION_SCHEMA_VERSION: Final[int] = 13
OBSERVATION_SCHEMA_VERSION: Final[int] = 14
ENVIRONMENT_SCHEMA_VERSION: Final[int] = 14
REPLAY_SCHEMA_VERSION: Final[int] = 14
AGENT_OBSERVATION_SCHEMA_VERSION: Final[int] = 33
PRIVILEGED_SCHEMA_VERSION: Final[int] = 2
ROW_SCHEMA_VERSION: Final[int] = 2
REGISTRY_VERSION: Final[int] = 2
CATALOG_SCHEMA_VERSION: Final[int] = 2
ATTEMPT_SCHEMA_VERSION: Final[int] = 2
FEEDBACK_SCHEMA_VERSION: Final[int] = 2
REASON_REGISTRY_VERSION: Final[int] = 2

SAVE_CODEC_MAGIC: Final[str] = "ANTHROPOCENE-16"
RESUME_CONTINUATION_VERSION: Final[int] = 4

BINARY_TRANSPORT_NAME: Final[str] = "binary-v1"
JSON_TRANSPORT_NAME: Final[str] = "json"
SUPPORTED_TRANSPORTS: Final[tuple[str, ...]] = (JSON_TRANSPORT_NAME, BINARY_TRANSPORT_NAME)
BINARY_SLAB_MAGIC: Final[int] = 0x414E5436  # Little-endian ASCII "ANT6"

# Canonical schema.elderR6.featureFlags (all active first-class booleans, Q1).
R6_FEATURE_FLAGS: Final[tuple[str, ...]] = (
    "smoothCalendar",
    "plough",
    "irrigation",
    "civic",
    "sanitation",
    "annualLandFood",
    "civicFeedback",
    "subsistence",
    "kilns",
    "weirs",
    "pastures",
    "livestock",
    "expeditions",
    "sailing",
    "foodPreservation",
)

# ---------------------------------------------------------------------------
# Canonical camelCase Step, Fork/Restore & Village Envelope Keys (IF-2)
# ---------------------------------------------------------------------------

STEP_ENVELOPE_FIELDS: Final[tuple[str, ...]] = (
    "turn",
    "worldDays",
    "nextIntervalYears",
    "season",
    "seasonPhase",
    "smoothCalendarActive",
    "cumulativeEpisodeYears",
    "horizonTruncated",
    "fingerprint",
)

FORK_RESTORE_ENVELOPE_FIELDS: Final[tuple[str, ...]] = (
    "forkDigest",
    "activeCampIds",
    "dormantCampIds",
)

VILLAGE_ENVELOPE_FIELDS: Final[tuple[str, ...]] = (
    "campId",
    "parentCampId",
    "isDormant",
    "episodeStart",
    "dtPrevYears",
    "dtNextYears",
    "isZeroTimeRetry",
    "executedAction",
)

# Individual camelCase wire key constants for bridge/rollout consumers.
KEY_TURN: Final[str] = "turn"
KEY_WORLD_DAYS: Final[str] = "worldDays"
KEY_NEXT_INTERVAL_YEARS: Final[str] = "nextIntervalYears"
KEY_SEASON: Final[str] = "season"
KEY_SEASON_PHASE: Final[str] = "seasonPhase"
KEY_SMOOTH_CALENDAR_ACTIVE: Final[str] = "smoothCalendarActive"
KEY_CUMULATIVE_EPISODE_YEARS: Final[str] = "cumulativeEpisodeYears"
KEY_HORIZON_TRUNCATED: Final[str] = "horizonTruncated"
KEY_FINGERPRINT: Final[str] = "fingerprint"
KEY_FORK_DIGEST: Final[str] = "forkDigest"
KEY_ACTIVE_CAMP_IDS: Final[str] = "activeCampIds"
KEY_DORMANT_CAMP_IDS: Final[str] = "dormantCampIds"
KEY_CAMP_ID: Final[str] = "campId"
KEY_PARENT_CAMP_ID: Final[str] = "parentCampId"
KEY_IS_DORMANT: Final[str] = "isDormant"
KEY_EPISODE_START: Final[str] = "episodeStart"
KEY_DT_PREV_YEARS: Final[str] = "dtPrevYears"
KEY_DT_NEXT_YEARS: Final[str] = "dtNextYears"
KEY_IS_ZERO_TIME_RETRY: Final[str] = "isZeroTimeRetry"
KEY_EXECUTED_ACTION: Final[str] = "executedAction"

# ---------------------------------------------------------------------------
# Canonical Registries (RegistryVersion = 2, Q1/Q4/IF-4/IF-5)
# ---------------------------------------------------------------------------

# 14 WorkforceRoles (WorkforceRoles.All in C# Workforce.cs, adding Steward).
ROLE_IDS: Final[tuple[str, ...]] = (
    "Gatherer",
    "Farmer",
    "Herder",
    "Fisher",
    "Craftsperson",
    "Toolmaker",
    "Potter",
    "Weaver",
    "Carpenter",
    "Builder",
    "Woodcutter",
    "Stonecutter",
    "ClayMiner",
    "Steward",
)

# 15 Specialty slots: explicit "idle" reference gauge + 14 WorkforceRoles.
SPECIALTY_IDS: Final[tuple[str, ...]] = ("idle", *ROLE_IDS)
SPECIALTY_ROWS: Final[int] = len(SPECIALTY_IDS)
ROLE_ROWS: Final[int] = len(ROLE_IDS)

# 20 CraftGood enum entries in exact C# NeolithicProduction.CraftGood ordinal order.
CRAFT_GOOD_IDS: Final[tuple[str, ...]] = (
    # 0..10: preserved base CraftGoods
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
    # 11..19: PR #49-#61 CraftGoods
    "CanalConstruction",
    "CanalMaintenance",
    "CivicConstruction",
    "CivicMaintenance",
    "SanitationConstruction",
    "SanitationMaintenance",
    "KilnConstruction",
    "KilnPots",
    "WeirConstruction",
)
CRAFT_GOOD_ROWS: Final[int] = len(CRAFT_GOOD_IDS)

# 32 canonical per-role activities (14 x 32 = 448 total cells).
# Conflicting activities ("expedition.haul", "pasture.seasonal-herding") are
# permanently excluded because they are controlled by ExpeditionMaxCrewFraction
# and PastureAwayPercent respectively.
ACTIVITY_IDS: Final[tuple[str, ...]] = (
    # 0..10: preserved base subsistence/extraction/field/herd/fishing activities
    "idle",
    "food.gather",
    "stock.stone",
    "stock.clay",
    "stock.wood",
    "field.operation",
    "field.expansion",
    "herd.management",
    "herd.expansion",
    "fishing.harvest",
    "fishing.development",
    # 11..21: preserved 11 base CraftGood activities
    "goods.hand-tools",
    "goods.pots",
    "goods.cloth",
    "goods.farm-tools",
    "goods.housing",
    "goods.tools",
    "goods.animal-fabric",
    "goods.light-housing",
    "goods.herding-tools",
    "goods.housing-material",
    "goods.fishing-tools",
    # 22..30: 9 PR #49-#61 CraftGood activities
    "infra.canal-construction",
    "infra.canal-maintenance",
    "infra.civic-construction",
    "infra.civic-maintenance",
    "infra.sanitation-construction",
    "infra.sanitation-maintenance",
    "infra.kiln-construction",
    "goods.kiln-pots",
    "infra.weir-construction",
    # 31: PR #51 non-recipe Steward role activity
    "civic.stewardship",
)
ACTIVITY_ROWS: Final[int] = len(ACTIVITY_IDS)
TOTAL_ACTIVITY_CELLS: Final[int] = ROLE_ROWS * ACTIVITY_ROWS
EXCLUDED_ACTIVITY_IDS: Final[frozenset[str]] = frozenset(
    {"expedition.haul", "pasture.seasonal-herding"}
)

# 28 canonical resources (0..19 preserved from r5 + 20..27 r6 resources).
RESOURCE_IDS: Final[tuple[str, ...]] = (
    "resident-work",
    "stone",
    "clay",
    "wood",
    "plant-food",
    "animal-food",
    "animal-fabric",
    "housing-material",
    "cloth",
    "hand-tools",
    "tools",
    "farm-tools",
    "herding-tools",
    "fishing-tools",
    "terrestrial-food",
    "aquatic-food",
    "pasture-food",
    "freshwater",
    "cultivable-capital",
    "food-room",
    "aquatic-food-store",
    "irrigation-water",
    "sanitation-water",
    "civic-capital",
    "sanitation-capital",
    "kiln-service",
    "weir-capacity",
    "expedition-haul-capacity",
)
RESOURCE_ROWS: Final[int] = len(RESOURCE_IDS)

# 7 canonical Trade.Registry groups ONLY (NO "livestock" trade group!).
TRADE_GROUP_IDS: Final[tuple[str, ...]] = (
    "clothing",
    "housing",
    "tents",
    "pots",
    "tools",
    "materials",
    "food",
)
TRADE_GROUP_ROWS: Final[int] = len(TRADE_GROUP_IDS)
TRADE_VALUE_RANGE: Final[tuple[float, float]] = (0.25, 4.0)

# 6 livestock species in canonical species_onehot[6] order.
LIVESTOCK_SPECIES_IDS: Final[tuple[str, ...]] = (
    "antelope",
    "goat",
    "bison",
    "cattle",
    "camel",
    "horse",
)
LIVESTOCK_SPECIES_ROWS: Final[int] = len(LIVESTOCK_SPECIES_IDS)

# 22 active capability rows (Q1: Sailing and FoodPreservation active day one).
DOMAIN_TECHNOLOGY_IDS: Final[tuple[str, ...]] = (
    "AnimalHusbandry",
    "Cultivation",
    "Watercraft",
)
FIRST_TIER_TECH_IDS: Final[tuple[str, ...]] = (
    "Toolmaking",
    "Pottery",
    "Weaving",
    "Carpentry",
    "Construction",
)
SECOND_TIER_TECH_IDS: Final[tuple[str, ...]] = (
    "KilnFiring",
    "Plough",
    "Irrigation",
    "Sailing",
    "Netmaking",
    "Dairying",
    "FishWeirs",
    "FoodPreservation",
)
CONVERGENCE_TECH_IDS: Final[tuple[str, ...]] = (
    "WheelAndAxle",
    "CopperWorking",
)
CIVIC_PRECEDENT_IDS: Final[tuple[str, ...]] = (
    "CeremonialIntegration",
    "CivicOrganization",
    "TokensAndAccounting",
    "PlannedQuartersAndDrainage",
)
CAPABILITY_IDS: Final[tuple[str, ...]] = (
    *DOMAIN_TECHNOLOGY_IDS,
    *FIRST_TIER_TECH_IDS,
    *SECOND_TIER_TECH_IDS,
    *CONVERGENCE_TECH_IDS,
    *CIVIC_PRECEDENT_IDS,
)
CAPABILITY_ROWS: Final[int] = len(CAPABILITY_IDS)

# Canonical policy enum registries (matching C# ordinals 1-to-1).
MOVEMENT_MODE_IDS: Final[tuple[str, ...]] = (
    "Stay",
    "LocalSite",
    "RegionalIntent",
    "KeepIntent",
)
FISSION_POLICY_IDS: Final[tuple[str, ...]] = ("Neutral", "Discourage", "Encourage")
IMMIGRATION_POLICY_IDS: Final[tuple[str, ...]] = ("Neutral", "Open", "Restricted")
CIVIC_FOCUS_IDS: Final[tuple[str, ...]] = ("Auto", "Communal", "Centralized")
PASTURE_MODE_IDS: Final[tuple[str, ...]] = ("Home", "Automatic", "Destination")
EXPEDITION_MODE_IDS: Final[tuple[str, ...]] = ("Off", "Automatic", "Target")
TRADE_GATE_IDS: Final[tuple[str, ...]] = ("Withhold", "OfferStock", "OfferAndMake")

# Movement wire codes matching C# ElderMovement.
MOVEMENT_STAY_CODE: Final[int] = -1
MOVEMENT_KEEP_INTENT_CODE: Final[int] = -3
LOCAL_SITE_CODE_BASE: Final[int] = 0
REGIONAL_CODE_BASE: Final[int] = 100

# Validation/rejection reason registry (ReasonRegistryVersion = 2).
REASON_IDS: Final[tuple[str, ...]] = (
    "none",
    "catalog-unavailable",
    "unsupported-action-schema",
    "specialty-row-count",
    "specialty-nonfinite",
    "specialty-negative",
    "specialty-masked-nonzero",
    "specialty-sum",
    "activity-specialty-row-count",
    "activity-row-count",
    "activity-nonfinite",
    "activity-negative",
    "activity-masked-nonzero",
    "activity-sum",
    "fallback-after-retry",
    "actual-work-unavailable",
    "planned-output-unavailable",
    "realized-output-unavailable",
    "resource-receipt-unavailable",
    "camp-vanished",
)

# ---------------------------------------------------------------------------
# Canonical Actor village_core Vector: Exact 138 Floats (IF-4)
# ---------------------------------------------------------------------------

FORBIDDEN_CORE_TIME_FEATURES: Final[frozenset[str]] = frozenset(
    {
        "days",
        "world_days",
        "worlddays",
        "raw_days",
        "rawdays",
        "absolute_year",
        "absoluteyear",
        "turn",
        "turn_index",
        "turn_count",
        "elapsed_episode_years",
    }
)


@dataclass(frozen=True)
class CoreSubBlockSpec:
    """One contiguous semantic sub-block inside the actor Core[138] vector."""

    name: str
    features: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name or not self.name.isidentifier():
            raise ValueError(f"core sub-block name must be an identifier: {self.name!r}")
        if not self.features:
            raise ValueError(f"core sub-block {self.name!r} must define at least one feature")
        if len(set(self.features)) != len(self.features):
            raise ValueError(f"core sub-block {self.name!r} contains duplicate feature names")

    @property
    def width(self) -> int:
        return len(self.features)


CORE_SUBBLOCKS: Final[tuple[CoreSubBlockSpec, ...]] = (
    # 1. time (9 floats) - cyclical seasonal phase and interval deltas ONLY; NO raw Days.
    CoreSubBlockSpec(
        name="time",
        features=(
            "dt_prev_years",
            "dt_next_years",
            "sin_season",
            "cos_season",
            "sin_2season",
            "cos_2season",
            "smooth_calendar_active",
            "has_prev_interval",
            "elapsed_age_flag",
        ),
    ),
    # 2. demography_welfare (28 floats) - includes scout_dispatch_population (Q4).
    CoreSubBlockSpec(
        name="demography_welfare",
        features=(
            "population",
            "connected_consumers",
            "gatherers",
            "is_village",
            "recently_moved",
            "qol",
            "food_needs_met",
            "water_needs_met",
            "clothing_coverage",
            "housing_coverage",
            "food_reserve_years",
            "plant_food_share",
            "animal_food_share",
            "aquatic_food_share",
            "food_deficit_years",
            "deficit_age_years",
            "movement_age_years",
            "fission_age_years",
            "birth_rate",
            "mortality_rate",
            "exposure_rate",
            "crowding_rate",
            "disease_rate",
            "starvation_rate",
            "birth_funding_fraction",
            "surplus_funded_births",
            "pottery_coverage",
            "scout_dispatch_population",
        ),
    ),
    # 3. civic_governance (28 floats = 15 scalars + 9 policy one-hots + 4 precedent flags).
    CoreSubBlockSpec(
        name="civic_governance",
        features=(
            "civic_enabled",
            "sanitation_enabled",
            "steward_enabled",
            "civic_complexity",
            "civic_stratification",
            "last_env_complexity",
            "last_env_stratification",
            "civic_capital",
            "civic_coverage",
            "sanitation_capital",
            "sanitation_coverage",
            "sanitation_water_ratio",
            "coop_activity",
            "coop_diversity",
            "coop_signal",
            "immigration_policy_neutral",
            "immigration_policy_open",
            "immigration_policy_restricted",
            "civic_focus_auto",
            "civic_focus_communal",
            "civic_focus_centralized",
            "fission_policy_neutral",
            "fission_policy_discourage",
            "fission_policy_encourage",
            "precedent_ceremonial_integration",
            "precedent_civic_organization",
            "precedent_tokens_and_accounting",
            "precedent_planned_quarters_and_drainage",
        ),
    ),
    # 4. subsistence_capital_policies (33 floats = 25 + 6 one-hots + 2 caps/mults).
    # Includes max_expedition_crew_cap and active food_preservation_pot_mult (Q1).
    CoreSubBlockSpec(
        name="subsistence_capital_policies",
        features=(
            "kiln_capacity",
            "dairy_food_ratio",
            "milking_worker_share",
            "subsistence_enabled",
            "fish_home_pct",
            "pasture_home_pct",
            "overuse_fish",
            "overuse_pasture",
            "pasture_enabled",
            "pasture_mode_home",
            "pasture_mode_automatic",
            "pasture_mode_destination",
            "pasture_away_pct",
            "pasture_accept_paid",
            "pasture_max_price",
            "livestock_enabled",
            "livestock_buy",
            "livestock_sell",
            "livestock_use_traction",
            "livestock_target_animals",
            "livestock_max_sale_pct",
            "livestock_min_price",
            "livestock_max_price",
            "livestock_savings_target",
            "expeditions_enabled",
            "expedition_mode_off",
            "expedition_mode_automatic",
            "expedition_mode_target",
            "expedition_max_crew_pct",
            "expedition_allow_scouting",
            "effective_expedition_range",
            "max_expedition_crew_cap",
            "food_preservation_pot_mult",
        ),
    ),
    # 5. fields_herd_fission_summary (28 floats = 8 field + 13 herd + 7 fission).
    CoreSubBlockSpec(
        name="fields_herd_fission_summary",
        features=(
            # ElderFieldObservation (8)
            "field_count",
            "field_capital",
            "field_intensity",
            "field_operating_fraction",
            "field_food_stock",
            "field_biomass_stock",
            "field_land_condition",
            "field_expansion_potential",
            # ElderHerdObservation (13)
            "herd_count",
            "herd_total_animals",
            "herd_managed_animals",
            "herd_mean_nutrition",
            "herd_mean_management_fulfillment",
            "herd_food_per_animal",
            "herd_water_per_animal",
            "herd_product_per_animal",
            "herd_birth_rate",
            "herd_mortality_rate",
            "herd_zero_displacement_capacity",
            "herd_absolute_capacity",
            "herd_water_capacity",
            # ElderFissionObservation (7)
            "fission_eligible",
            "fission_pressure",
            "fission_daughter_count",
            "fission_recent_daughters",
            "fission_crowding_pressure",
            "fission_site_availability",
            "fission_kin_support",
        ),
    ),
    # 6. previous_execution_summary (12 floats).
    CoreSubBlockSpec(
        name="previous_execution_summary",
        features=(
            "has_previous",
            "movement_accepted",
            "intervention_count",
            "realized_migration_per_capita_yr",
            "realized_trade_utility_per_capita_yr",
            "realized_specialist_share",
            "pasture_forage_realized",
            "traction_farmer_years",
            "expedition_delivered_total",
            "expedition_crew_committed",
            "commitment_active",
            "commitment_remaining_years",
        ),
    ),
)

CORE_FEATURES: Final[tuple[str, ...]] = tuple(
    feature for block in CORE_SUBBLOCKS for feature in block.features
)
CORE_WIDTH: Final[int] = len(CORE_FEATURES)


def _build_core_slices() -> dict[str, slice]:
    slices: dict[str, slice] = {}
    cursor = 0
    for block in CORE_SUBBLOCKS:
        slices[block.name] = slice(cursor, cursor + block.width)
        cursor += block.width
    return slices


CORE_SUBBLOCK_SLICES: Final[Mapping[str, slice]] = _build_core_slices()
CORE_FEATURE_INDEX: Final[Mapping[str, int]] = {
    name: idx for idx, name in enumerate(CORE_FEATURES)
}

# ---------------------------------------------------------------------------
# Canonical Actor Wire Sets (Sets 0..15) & Token Sequence Caps (IF-4)
# ---------------------------------------------------------------------------

EntityScope = Literal["global", "joined_onto_resources", "local_only"]

GLOBAL_REGISTER_TOKENS: Final[tuple[str, ...]] = (
    "[VILLAGE_CORE]",
    "[ECON_LABOR]",
    "[DEMO_QOL]",
    "[SPATIAL_CIVIC]",
)
GLOBAL_REGISTER_COUNT: Final[int] = len(GLOBAL_REGISTER_TOKENS)

SPECIALTY_BASE_WIDTH: Final[int] = 14
SPECIALTY_HISTORY_WIDTH: Final[int] = 12
SPECIALTY_RETRY_WIDTH: Final[int] = 10
SPECIALTY_FEATURE_WIDTH: Final[int] = (
    SPECIALTY_BASE_WIDTH + SPECIALTY_HISTORY_WIDTH + SPECIALTY_RETRY_WIDTH
)  # 36

ACTIVITY_BASE_WIDTH: Final[int] = 54
ACTIVITY_HISTORY_WIDTH: Final[int] = 18
ACTIVITY_RETRY_WIDTH: Final[int] = 12
ACTIVITY_FEATURE_WIDTH: Final[int] = (
    ACTIVITY_BASE_WIDTH + ACTIVITY_HISTORY_WIDTH + ACTIVITY_RETRY_WIDTH
)  # 84

RESOURCE_WIRE_WIDTH: Final[int] = 10
COMMODITY_WIRE_WIDTH: Final[int] = 10
RESOURCE_JOIN_HISTORY_WIDTH: Final[int] = 6
JOINED_RESOURCE_WIDTH: Final[int] = (
    RESOURCE_WIRE_WIDTH + COMMODITY_WIRE_WIDTH + RESOURCE_JOIN_HISTORY_WIDTH
)  # 26

# Privileged v2 cross-module row count constants (verified against PRIVILEGED_LAYOUT_V2).
PRIVILEGED_FAMILY_COUNT: Final[int] = 9
PRIVILEGED_BASE_ROWS: Final[int] = 63
PRIVILEGED_OVERFLOW_ROWS: Final[int] = 8
PRIVILEGED_TOTAL_ROWS: Final[int] = PRIVILEGED_BASE_ROWS + PRIVILEGED_OVERFLOW_ROWS  # 71


@dataclass(frozen=True)
class EntitySetSpec:
    """Schema specification for one variable-length entity token set."""

    set_id: str
    name: str
    max_rows: int
    width: int
    scope: EntityScope
    pointer_head: str | None = None
    joined_target: str | None = None
    joined_width: int | None = None
    csr_packed: bool = False
    read_only: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.name.isidentifier():
            raise ValueError(f"entity set name must be an identifier: {self.name!r}")
        if self.max_rows < 1 or self.width < 1:
            raise ValueError(f"entity set {self.name!r} requires positive max_rows and width")


# All 18 wire entries corresponding to Sets 0..14 + Set 15a/15c/15b.
# Unjoined non-local wire rows: 1 Core + 207 set rows = 208 wire rows.
# Joined global model rows: 4 global registers + 1 Core + 184 entity rows = 189 tokens.
ACTOR_WIRE_SETS: Final[tuple[EntitySetSpec, ...]] = (
    EntitySetSpec(
        set_id="set_0",
        name="local_sites",
        max_rows=7,
        width=16,
        scope="global",
        pointer_head="local_site_ptr",
    ),
    EntitySetSpec(
        set_id="set_1",
        name="regional_prospects",
        max_rows=12,
        width=28,
        scope="global",
        pointer_head="regional_ptr",
    ),
    EntitySetSpec(
        set_id="set_2",
        name="fishing_grounds",
        max_rows=8,
        width=18,
        scope="global",
        pointer_head="weir_target_row",
    ),
    EntitySetSpec(
        set_id="set_3",
        name="herds",
        max_rows=12,
        width=16,
        scope="global",
    ),
    EntitySetSpec(
        set_id="set_4",
        name="commodities",
        max_rows=23,
        width=COMMODITY_WIRE_WIDTH,
        scope="joined_onto_resources",
        joined_target="resources_commodities",
        joined_width=JOINED_RESOURCE_WIDTH,
    ),
    EntitySetSpec(
        set_id="set_5",
        name="contacts",
        max_rows=12,
        width=14,
        scope="global",
    ),
    EntitySetSpec(
        set_id="set_6",
        name="trade_groups",
        max_rows=TRADE_GROUP_ROWS,
        width=10,
        scope="global",
        pointer_head="trade_gate",
    ),
    EntitySetSpec(
        set_id="set_7",
        name="capabilities",
        max_rows=CAPABILITY_ROWS,
        width=5,
        scope="global",
    ),
    EntitySetSpec(
        set_id="set_8",
        name="civic_policy_options",
        max_rows=9,
        width=10,
        scope="global",
        read_only=True,
    ),
    EntitySetSpec(
        set_id="set_9",
        name="irrigation_candidates",
        max_rows=7,
        width=14,
        scope="global",
        pointer_head="irrigation_target_row",
    ),
    EntitySetSpec(
        set_id="set_10",
        name="subsistence_claims",
        max_rows=12,
        width=12,
        scope="global",
    ),
    EntitySetSpec(
        set_id="set_11",
        name="pasture_candidates",
        max_rows=8,
        width=14,
        scope="global",
        pointer_head="pasture_destination_row",
    ),
    EntitySetSpec(
        set_id="set_12",
        name="expedition_sites",
        max_rows=12,
        width=14,
        scope="global",
        pointer_head="expedition_site_row",
    ),
    EntitySetSpec(
        set_id="set_13",
        name="information_needs",
        max_rows=7,
        width=9,
        scope="global",
    ),
    EntitySetSpec(
        set_id="set_14",
        name="own_scouts_hunters",
        max_rows=6,
        width=12,
        scope="global",
    ),
    EntitySetSpec(
        set_id="set_15a",
        name="specialties",
        max_rows=SPECIALTY_ROWS,
        width=SPECIALTY_FEATURE_WIDTH,
        scope="global",
        pointer_head="labor_specialty_allocation",
    ),
    EntitySetSpec(
        set_id="set_15c",
        name="labor_resources",
        max_rows=RESOURCE_ROWS,
        width=RESOURCE_WIRE_WIDTH,
        scope="global",
        joined_target="resources_commodities",
        joined_width=JOINED_RESOURCE_WIDTH,
    ),
    EntitySetSpec(
        set_id="set_15b",
        name="activities",
        max_rows=TOTAL_ACTIVITY_CELLS,
        width=ACTIVITY_FEATURE_WIDTH,
        scope="local_only",
        pointer_head="labor_activity_allocation",
        csr_packed=True,
    ),
)

ACTOR_WIRE_SETS_BY_NAME: Final[Mapping[str, EntitySetSpec]] = {
    spec.name: spec for spec in ACTOR_WIRE_SETS
}

RESOURCES_COMMODITIES_SET_SPEC: Final[EntitySetSpec] = EntitySetSpec(
    set_id="set_15c_4_joined",
    name="resources_commodities",
    max_rows=RESOURCE_ROWS,
    width=JOINED_RESOURCE_WIDTH,
    scope="global",
)

LOCAL_ACTIVITIES_SET_SPEC: Final[EntitySetSpec] = ACTOR_WIRE_SETS_BY_NAME["activities"]

# The 16 global entity token families entering Global Entity Attention after
# joining commodities[23x10] onto labor_resources[28x10] -> resources_commodities[28x26].
ACTOR_MODEL_GLOBAL_SETS: Final[tuple[EntitySetSpec, ...]] = tuple(
    RESOURCES_COMMODITIES_SET_SPEC if spec.name == "labor_resources" else spec
    for spec in ACTOR_WIRE_SETS
    if spec.scope == "global"
)

ACTOR_UNJOINED_WIRE_ROWS: Final[int] = 1 + sum(
    spec.max_rows for spec in ACTOR_WIRE_SETS if spec.scope != "local_only"
)  # 1 Core + 207 = 208
ACTOR_JOINED_ENTITY_ROWS: Final[int] = sum(
    spec.max_rows for spec in ACTOR_MODEL_GLOBAL_SETS
)  # 184
ACTOR_GLOBAL_TOKEN_CAP: Final[int] = (
    GLOBAL_REGISTER_COUNT + 1 + ACTOR_JOINED_ENTITY_ROWS
)  # 4 + 1 + 184 = 189
CRITIC_GLOBAL_TOKEN_CAP: Final[int] = (
    ACTOR_GLOBAL_TOKEN_CAP + PRIVILEGED_TOTAL_ROWS
)  # 189 + 71 = 260


# ---------------------------------------------------------------------------
# Content-Addressed Registry Digests
# ---------------------------------------------------------------------------


def compute_registry_digest(
    *,
    registry_version: int = REGISTRY_VERSION,
    specialties: Sequence[str] = SPECIALTY_IDS,
    activities: Sequence[str] = ACTIVITY_IDS,
    resources: Sequence[str] = RESOURCE_IDS,
    craft_goods: Sequence[str] = CRAFT_GOOD_IDS,
    trade_groups: Sequence[str] = TRADE_GROUP_IDS,
    livestock_species: Sequence[str] = LIVESTOCK_SPECIES_IDS,
    capabilities: Sequence[str] = CAPABILITY_IDS,
    core_width: int = CORE_WIDTH,
    specialty_width: int = SPECIALTY_FEATURE_WIDTH,
    activity_width: int = ACTIVITY_FEATURE_WIDTH,
    joined_resource_width: int = JOINED_RESOURCE_WIDTH,
) -> str:
    """Content-addressed SHA-256 digest over all semantic IDs and feature widths."""
    canonical = (
        f"r6-registry-v{registry_version}|"
        f"{core_width}|{specialty_width}|{activity_width}|{joined_resource_width}|"
        + "specialties="
        + ",".join(specialties)
        + "|activities="
        + ",".join(activities)
        + "|resources="
        + ",".join(resources)
        + "|craft_goods="
        + ",".join(craft_goods)
        + "|trade_groups="
        + ",".join(trade_groups)
        + "|livestock_species="
        + ",".join(livestock_species)
        + "|capabilities="
        + ",".join(capabilities)
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_reason_registry_digest(
    *,
    reason_registry_version: int = REASON_REGISTRY_VERSION,
    reason_ids: Sequence[str] = REASON_IDS,
) -> str:
    """Content-addressed SHA-256 digest over rejection/validation reason codes."""
    canonical = f"r6-reason-v{reason_registry_version}|" + "|".join(reason_ids)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


R6_REGISTRY_DIGEST: Final[str] = compute_registry_digest()
R6_REASON_REGISTRY_DIGEST: Final[str] = compute_reason_registry_digest()


# ---------------------------------------------------------------------------
# Fail-Closed Schema Handshake Validation (IF-1 / IF-2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class R6SchemaHandshake:
    """Validated Contract-14 / Schema-33 bridge schema handshake."""

    native_contract: int
    action_schema: int
    observation_schema: int
    environment_schema: int
    replay_schema: int
    agent_observation_schema: int
    privileged_schema: int
    row_schema: int
    registry_version: int
    reason_registry_version: int
    save_codec_magic: str
    resume_continuation: int
    transport: str
    binary_slab_magic: int | None
    core_width: int
    core_features: tuple[str, ...]
    actor_global_token_cap: int
    critic_global_token_cap: int
    registry_digest: str
    reason_registry_digest: str
    feature_flags: Mapping[str, bool]
    build_hash: str = "unknown"
    simulator_commit: str = "unknown"
    configuration_hash: str = "unknown"


def _require_exact_int(payload: Mapping[str, Any], key: str, expected: int) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value != expected:
        raise ValueError(f"r6 schema mismatch for {key!r}: got {value!r}, expected {expected!r}")
    return value


def _require_exact_str(payload: Mapping[str, Any], key: str, expected: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or value != expected:
        raise ValueError(f"r6 schema mismatch for {key!r}: got {value!r}, expected {expected!r}")
    return value


def _require_exact_sequence(
    payload: Mapping[str, Any], key: str, expected: tuple[str, ...]
) -> tuple[str, ...]:
    value = payload.get(key)
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or tuple(value) != expected
    ):
        raise ValueError(
            f"r6 schema registry mismatch for {key!r}: expected {len(expected)} canonical entries"
        )
    return expected


def build_reference_r6_schema_payload(
    *,
    transport: str = BINARY_TRANSPORT_NAME,
    feature_flags: Mapping[str, bool] | None = None,
    build_hash: str = "reference-r6",
    simulator_commit: str = "reference-commit",
    configuration_hash: str = "reference-config",
) -> dict[str, Any]:
    """Construct a complete canonical Contract-14 schema payload (for mocks/tests)."""
    flags = {flag: True for flag in R6_FEATURE_FLAGS}
    if feature_flags is not None:
        flags.update({str(k): bool(v) for k, v in feature_flags.items()})
    return {
        "nativeContract": NATIVE_CONTRACT_VERSION,
        "actionSchema": ACTION_SCHEMA_VERSION,
        "observationSchema": OBSERVATION_SCHEMA_VERSION,
        "environmentSchema": ENVIRONMENT_SCHEMA_VERSION,
        "replaySchema": REPLAY_SCHEMA_VERSION,
        "agentObservationSchema": AGENT_OBSERVATION_SCHEMA_VERSION,
        "privilegedSchema": PRIVILEGED_SCHEMA_VERSION,
        "rowSchema": ROW_SCHEMA_VERSION,
        "registryVersion": REGISTRY_VERSION,
        "reasonRegistryVersion": REASON_REGISTRY_VERSION,
        "saveCodecMagic": SAVE_CODEC_MAGIC,
        "resumeContinuation": RESUME_CONTINUATION_VERSION,
        "transport": transport,
        "binarySlabMagic": BINARY_SLAB_MAGIC,
        "coreWidth": CORE_WIDTH,
        "coreFeatures": list(CORE_FEATURES),
        "sets": [
            {"name": spec.name, "rows": spec.max_rows, "width": spec.width}
            for spec in ACTOR_WIRE_SETS
        ],
        "specialtyIds": list(SPECIALTY_IDS),
        "activityIds": list(ACTIVITY_IDS),
        "resourceIds": list(RESOURCE_IDS),
        "craftGoodIds": list(CRAFT_GOOD_IDS),
        "tradeGroupIds": list(TRADE_GROUP_IDS),
        "livestockSpeciesIds": list(LIVESTOCK_SPECIES_IDS),
        "capabilityIds": list(CAPABILITY_IDS),
        "reasonIds": list(REASON_IDS),
        "registryDigest": R6_REGISTRY_DIGEST,
        "reasonRegistryDigest": R6_REASON_REGISTRY_DIGEST,
        "elderR6": {
            "featureFlags": flags,
            "stepEnvelopeFields": list(STEP_ENVELOPE_FIELDS),
            "forkRestoreEnvelopeFields": list(FORK_RESTORE_ENVELOPE_FIELDS),
            "villageEnvelopeFields": list(VILLAGE_ENVELOPE_FIELDS),
            "actorGlobalTokenCap": ACTOR_GLOBAL_TOKEN_CAP,
            "criticGlobalTokenCap": CRITIC_GLOBAL_TOKEN_CAP,
        },
        "buildHash": build_hash,
        "simulatorCommit": simulator_commit,
        "configurationHash": configuration_hash,
    }


def validate_r6_schema_handshake(schema_payload: Mapping[str, Any]) -> R6SchemaHandshake:
    """Fail-closed validation of a bridge Contract-14 / Schema-33 schema payload.

    Verifies every version constant, transport magic, canonical registry,
    SHA-256 registry & reason digest parity, anti-time-leakage Core[138] layout,
    entity set dimensions, camelCase envelope fields, and active PR #59 feature
    flags (``sailing``, ``foodPreservation``).
    """
    if not isinstance(schema_payload, Mapping):
        raise ValueError("r6 schema payload must be a mapping")

    native_contract = _require_exact_int(
        schema_payload, "nativeContract", NATIVE_CONTRACT_VERSION
    )
    action_schema = _require_exact_int(schema_payload, "actionSchema", ACTION_SCHEMA_VERSION)
    observation_schema = _require_exact_int(
        schema_payload, "observationSchema", OBSERVATION_SCHEMA_VERSION
    )
    environment_schema = _require_exact_int(
        schema_payload, "environmentSchema", ENVIRONMENT_SCHEMA_VERSION
    )
    replay_schema = _require_exact_int(schema_payload, "replaySchema", REPLAY_SCHEMA_VERSION)
    agent_obs_schema = _require_exact_int(
        schema_payload, "agentObservationSchema", AGENT_OBSERVATION_SCHEMA_VERSION
    )
    privileged_schema = _require_exact_int(
        schema_payload, "privilegedSchema", PRIVILEGED_SCHEMA_VERSION
    )
    row_schema = _require_exact_int(schema_payload, "rowSchema", ROW_SCHEMA_VERSION)
    registry_version = _require_exact_int(schema_payload, "registryVersion", REGISTRY_VERSION)
    reason_registry_version = _require_exact_int(
        schema_payload, "reasonRegistryVersion", REASON_REGISTRY_VERSION
    )
    save_codec_magic = _require_exact_str(schema_payload, "saveCodecMagic", SAVE_CODEC_MAGIC)
    resume_continuation = _require_exact_int(
        schema_payload, "resumeContinuation", RESUME_CONTINUATION_VERSION
    )

    transport = schema_payload.get("transport", JSON_TRANSPORT_NAME)
    if not isinstance(transport, str) or transport not in SUPPORTED_TRANSPORTS:
        raise ValueError(
            f"unsupported r6 transport {transport!r}; expected one of {SUPPORTED_TRANSPORTS}"
        )

    raw_magic = schema_payload.get("binarySlabMagic")
    binary_slab_magic: int | None = None
    if transport == BINARY_TRANSPORT_NAME or raw_magic is not None:
        if isinstance(raw_magic, bool) or not isinstance(raw_magic, int):
            raise ValueError("binarySlabMagic must be an integer when binary-v1 is negotiated")
        if raw_magic != BINARY_SLAB_MAGIC:
            raise ValueError(
                f"binarySlabMagic mismatch: 0x{raw_magic:08X} != 0x{BINARY_SLAB_MAGIC:08X}"
            )
        binary_slab_magic = raw_magic

    # Verify Core[138] width, exact names, and anti-time-leakage rule (no raw Days).
    core_width = _require_exact_int(schema_payload, "coreWidth", CORE_WIDTH)
    core_features_raw = schema_payload.get("coreFeatures")
    if (
        not isinstance(core_features_raw, Sequence)
        or isinstance(core_features_raw, (str, bytes))
        or len(core_features_raw) != CORE_WIDTH
    ):
        raise ValueError(f"r6 schema coreFeatures must contain exactly {CORE_WIDTH} names")
    core_features = tuple(str(name) for name in core_features_raw)
    leaked_time = sorted(
        name for name in core_features if name.lower() in FORBIDDEN_CORE_TIME_FEATURES
    )
    if leaked_time:
        raise ValueError(f"forbidden raw time features leaked into actor Core: {leaked_time}")
    if core_features != CORE_FEATURES:
        raise ValueError("r6 schema coreFeatures differs from canonical Core[138] layout")

    # Verify all entity set shapes (Sets 0..15).
    raw_sets = schema_payload.get("sets")
    if not isinstance(raw_sets, Sequence) or isinstance(raw_sets, (str, bytes)):
        raise ValueError("r6 schema sets must be a sequence")
    expected_sets = tuple((s.name, s.max_rows, s.width) for s in ACTOR_WIRE_SETS)
    actual_sets: list[tuple[str, int, int]] = []
    for entry in raw_sets:
        if not isinstance(entry, Mapping):
            raise ValueError("r6 schema set entry must be a mapping")
        name = entry.get("name")
        rows = entry.get("rows")
        width = entry.get("width")
        if (
            not isinstance(name, str)
            or isinstance(rows, bool)
            or not isinstance(rows, int)
            or isinstance(width, bool)
            or not isinstance(width, int)
        ):
            raise ValueError(f"malformed r6 schema set entry: {entry!r}")
        actual_sets.append((name, rows, width))
    if tuple(actual_sets) != expected_sets:
        raise ValueError(f"r6 entity-set layout mismatch: {tuple(actual_sets)} != {expected_sets}")

    # Verify all canonical registries and SHA-256 digests.
    _require_exact_sequence(schema_payload, "specialtyIds", SPECIALTY_IDS)
    _require_exact_sequence(schema_payload, "activityIds", ACTIVITY_IDS)
    _require_exact_sequence(schema_payload, "resourceIds", RESOURCE_IDS)
    _require_exact_sequence(schema_payload, "craftGoodIds", CRAFT_GOOD_IDS)
    _require_exact_sequence(schema_payload, "tradeGroupIds", TRADE_GROUP_IDS)
    _require_exact_sequence(schema_payload, "livestockSpeciesIds", LIVESTOCK_SPECIES_IDS)
    _require_exact_sequence(schema_payload, "capabilityIds", CAPABILITY_IDS)
    _require_exact_sequence(schema_payload, "reasonIds", REASON_IDS)

    registry_digest = _require_exact_str(schema_payload, "registryDigest", R6_REGISTRY_DIGEST)
    reason_digest = _require_exact_str(
        schema_payload, "reasonRegistryDigest", R6_REASON_REGISTRY_DIGEST
    )

    # Verify elderR6 sidecar (featureFlags + optional envelope field manifests).
    sidecar = schema_payload.get("elderR6")
    if not isinstance(sidecar, Mapping):
        raise ValueError("r6 schema payload must include an 'elderR6' sidecar mapping")

    raw_flags = sidecar.get("featureFlags")
    if not isinstance(raw_flags, Mapping):
        raise ValueError("r6 schema elderR6.featureFlags must be a mapping")
    missing_flags = [flag for flag in R6_FEATURE_FLAGS if flag not in raw_flags]
    if missing_flags:
        raise ValueError(f"r6 schema elderR6.featureFlags missing required flags: {missing_flags}")
    feature_flags: dict[str, bool] = {}
    for flag, flag_val in raw_flags.items():
        if not isinstance(flag, str) or not isinstance(flag_val, bool):
            raise ValueError(f"r6 feature flag {flag!r} must map to a bool, got {flag_val!r}")
        feature_flags[flag] = flag_val

    if "stepEnvelopeFields" in sidecar:
        _require_exact_sequence(sidecar, "stepEnvelopeFields", STEP_ENVELOPE_FIELDS)
    if "forkRestoreEnvelopeFields" in sidecar:
        _require_exact_sequence(
            sidecar, "forkRestoreEnvelopeFields", FORK_RESTORE_ENVELOPE_FIELDS
        )
    if "villageEnvelopeFields" in sidecar:
        _require_exact_sequence(sidecar, "villageEnvelopeFields", VILLAGE_ENVELOPE_FIELDS)
    if "actorGlobalTokenCap" in sidecar:
        _require_exact_int(sidecar, "actorGlobalTokenCap", ACTOR_GLOBAL_TOKEN_CAP)
    if "criticGlobalTokenCap" in sidecar:
        _require_exact_int(sidecar, "criticGlobalTokenCap", CRITIC_GLOBAL_TOKEN_CAP)

    return R6SchemaHandshake(
        native_contract=native_contract,
        action_schema=action_schema,
        observation_schema=observation_schema,
        environment_schema=environment_schema,
        replay_schema=replay_schema,
        agent_observation_schema=agent_obs_schema,
        privileged_schema=privileged_schema,
        row_schema=row_schema,
        registry_version=registry_version,
        reason_registry_version=reason_registry_version,
        save_codec_magic=save_codec_magic,
        resume_continuation=resume_continuation,
        transport=transport,
        binary_slab_magic=binary_slab_magic,
        core_width=core_width,
        core_features=core_features,
        actor_global_token_cap=ACTOR_GLOBAL_TOKEN_CAP,
        critic_global_token_cap=CRITIC_GLOBAL_TOKEN_CAP,
        registry_digest=registry_digest,
        reason_registry_digest=reason_digest,
        feature_flags=feature_flags,
        build_hash=str(schema_payload.get("buildHash", "unknown")),
        simulator_commit=str(schema_payload.get("simulatorCommit", "unknown")),
        configuration_hash=str(schema_payload.get("configurationHash", "unknown")),
    )


# ---------------------------------------------------------------------------
# Contract-13 (r5 Frozen Sim) Compatibility Adapter Spec (M1/M2 Isolation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class R5CompatAdapterSpec:
    """Adapter specification allowing ElderActorV2/ElderTaskCriticV2 to train on
    frozen Contract-13 (r5) datasets during M1/M2 before Contract-14 sync at M3.
    """

    native_contract_version: int
    action_schema_version: int
    observation_schema_version: int
    environment_schema_version: int
    replay_schema_version: int
    privileged_schema_version: int
    row_schema_version: int
    registry_version: int
    specialty_rows: int
    role_rows: int
    activity_rows: int
    resource_rows: int
    craft_good_rows: int
    trade_group_rows: int
    legacy_sets: tuple[tuple[str, int, int], ...]
    specialty_feature_width: int
    activity_feature_width: int
    resource_feature_width: int
    privileged_rows: int
    global_register_count: int
    fixed_turn_years: float
    autoregressive_default: bool
    set_name_mapping: Mapping[str, str]
    active_action_heads: frozenset[str]
    inactive_r6_only_heads: frozenset[str]

    @property
    def legacy_set_rows(self) -> int:
        return sum(rows for _, rows, _ in self.legacy_sets)

    @property
    def actor_global_token_cap(self) -> int:
        """4 registers + 1 Core + 55 legacy + 14 specialties + 20 resources = 94."""
        return (
            self.global_register_count
            + 1
            + self.legacy_set_rows
            + self.specialty_rows
            + self.resource_rows
        )

    @property
    def critic_global_token_cap(self) -> int:
        """94 actor global tokens + 31 Privileged v1 rows = 125."""
        return self.actor_global_token_cap + self.privileged_rows

    def is_head_active(self, head_name: str) -> bool:
        if head_name in self.active_action_heads:
            return True
        if head_name in self.inactive_r6_only_heads:
            return False
        raise KeyError(f"unknown Action Schema 13 head name: {head_name!r}")


R5_COMPAT_ADAPTER_SPEC: Final[R5CompatAdapterSpec] = R5CompatAdapterSpec(
    native_contract_version=13,
    action_schema_version=12,
    observation_schema_version=13,
    environment_schema_version=13,
    replay_schema_version=13,
    privileged_schema_version=1,
    row_schema_version=1,
    registry_version=1,
    specialty_rows=14,
    role_rows=13,
    activity_rows=22,
    resource_rows=20,
    craft_good_rows=11,
    trade_group_rows=7,
    legacy_sets=(
        ("sites", 7, 14),
        ("fishing", 3, 11),
        ("herds", 8, 8),
        ("commodities", 11, 8),
        ("contacts", 8, 9),
        ("regions", 8, 24),
        ("trade", 7, 10),
        ("activities", 3, 12),
    ),
    specialty_feature_width=32,
    activity_feature_width=78,
    resource_feature_width=32,
    privileged_rows=31,
    global_register_count=GLOBAL_REGISTER_COUNT,
    fixed_turn_years=20.0,
    autoregressive_default=False,
    set_name_mapping={
        "sites": "local_sites",
        "fishing": "fishing_grounds",
        "herds": "herds",
        "commodities": "commodities",
        "contacts": "contacts",
        "regions": "regional_prospects",
        "trade": "trade_groups",
    },
    active_action_heads=frozenset(
        {
            "movement_mode",
            "local_site_ptr",
            "regional_ptr",
            "fission_policy",
            "trade_gate",
            "trade_value",
            "trade_export_share",
            "labor_specialty_allocation",
            "labor_activity_allocation",
        }
    ),
    inactive_r6_only_heads=frozenset(
        {
            "immigration_policy",
            "civic_focus",
            "pasture_mode",
            "expedition_mode",
            "subsistence_overuse_fish",
            "subsistence_overuse_pasture",
            "pasture_accept_paid",
            "livestock_use_traction",
            "livestock_buy",
            "livestock_sell",
            "allow_scouting",
            "weir_target_row",
            "irrigation_target_row",
            "pasture_destination_row",
            "expedition_site_row",
            "livestock_species_index",
            "fish_home_percent",
            "pasture_home_percent",
            "pasture_away_percent",
            "livestock_max_sale_percent",
            "expedition_max_crew_fraction",
            "protected_clothing_fraction",
            "livestock_savings_fraction",
            "pasture_max_price",
            "livestock_min_price",
            "livestock_max_price",
            "livestock_target_animals",
        }
    ),
)

# ---------------------------------------------------------------------------
# Module-Load Structural Self-Checks (Fail-Closed Contract Guarantees)
# ---------------------------------------------------------------------------

assert SPECIALTY_ROWS == 15
assert ROLE_ROWS == 14
assert CRAFT_GOOD_ROWS == 20
assert ACTIVITY_ROWS == 32
assert TOTAL_ACTIVITY_CELLS == 448
assert not (set(ACTIVITY_IDS) & EXCLUDED_ACTIVITY_IDS)
assert RESOURCE_ROWS == 28
assert TRADE_GROUP_ROWS == 7
assert "livestock" not in TRADE_GROUP_IDS
assert LIVESTOCK_SPECIES_ROWS == 6
assert CAPABILITY_ROWS == 22
assert "Sailing" in CAPABILITY_IDS
assert "FoodPreservation" in CAPABILITY_IDS
assert CORE_WIDTH == 138
assert tuple(block.width for block in CORE_SUBBLOCKS) == (9, 28, 28, 33, 28, 12)
assert not any(name.lower() in FORBIDDEN_CORE_TIME_FEATURES for name in CORE_FEATURES)
assert "scout_dispatch_population" in CORE_FEATURE_INDEX
assert "max_expedition_crew_cap" in CORE_FEATURE_INDEX
assert "food_preservation_pot_mult" in CORE_FEATURE_INDEX
assert ACTOR_UNJOINED_WIRE_ROWS == 208
assert ACTOR_JOINED_ENTITY_ROWS == 184
assert ACTOR_GLOBAL_TOKEN_CAP == 189
assert CRITIC_GLOBAL_TOKEN_CAP == 260
assert R5_COMPAT_ADAPTER_SPEC.actor_global_token_cap == 94
assert R5_COMPAT_ADAPTER_SPEC.critic_global_token_cap == 125
