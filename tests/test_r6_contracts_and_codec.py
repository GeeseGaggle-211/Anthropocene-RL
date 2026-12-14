"""Comprehensive tests for Round-6 contracts, Privileged v2, and Action Schema 13 codec."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pytest
import torch

from anthropocene_rl.autonomous_v7.labor_bridge import (
    apportion_largest_remainder as r5_apportion_largest_remainder,
)
from anthropocene_rl.r6.r6_action_codec import (
    ACTION_SCHEMA_13_HEADS,
    ACTIVITY_ANNOTATION_WIDTH,
    BETA_LEVER_HEADS,
    BINARY_TOGGLE_HEADS,
    CANAL_CONSTRUCTION_ACTIVITY_IDX,
    CAND_MACRO_WIDTH,
    EXECUTED_ACTION_SUMMARY_FIELDS,
    EXECUTED_ACTION_SUMMARY_WIDTH,
    EXPEDITION_MODE_OFF,
    EXPEDITION_MODE_TARGET,
    HORIZON_CONT_WIDTH,
    IDLE_ACTIVITY_IDX,
    IRRIGATION_TARGET_NONE,
    LOG_GAUSSIAN_LEVER_HEADS,
    MOVEMENT_MODE_KEEP_INTENT,
    MOVEMENT_MODE_LOCAL_SITE,
    MOVEMENT_MODE_REGIONAL_INTENT,
    MOVEMENT_MODE_STAY,
    PASTURE_MODE_DESTINATION,
    PASTURE_MODE_HOME,
    POINTER_HEADS,
    RETRY_FROZEN_HEADS,
    RETRY_RESAMPLED_HEADS,
    SPECIALTY_ANNOTATION_WIDTH,
    TRADE_GATE_OFFER_AND_MAKE,
    TRADE_GATE_OFFER_STOCK,
    TRADE_GATE_WITHHOLD,
    TRADE_GROUP_ANNOTATION_WIDTH,
    WEIR_CONSTRUCTION_ACTIVITY_IDX,
    WEIR_TARGET_NONE,
    ActionSchema13Sample,
    ObservationActionMasks,
    aln_simplex_from_latent,
    apportion_largest_remainder_torch,
    apportion_straight_through,
    apportion_straight_through_with_counts,
    beta_concentration_from_logits,
    build_entity_action_annotations,
    compute_conditional_action_masks,
    compute_effective_population,
    decode_executed_action_summary,
    decode_executed_action_summary_batch,
    decode_log1p_nonnegative,
    decode_movement_code,
    decode_trade_value,
    encode_directive_v13,
    encode_movement_code,
    masked_aln_log_prob_and_entropy,
    masked_bernoulli_log_prob_and_entropy,
    masked_beta_log_prob_and_entropy,
    masked_categorical_log_prob_and_entropy,
    masked_log_gaussian_log_prob_and_entropy,
)
from anthropocene_rl.r6.r6_contracts import (
    ACTION_SCHEMA_VERSION,
    ACTIVITY_IDS,
    ACTIVITY_ROWS,
    ACTOR_GLOBAL_TOKEN_CAP,
    ACTOR_JOINED_ENTITY_ROWS,
    ACTOR_MODEL_GLOBAL_SETS,
    ACTOR_UNJOINED_WIRE_ROWS,
    ACTOR_WIRE_SETS,
    AGENT_OBSERVATION_SCHEMA_VERSION,
    BINARY_SLAB_MAGIC,
    BINARY_TRANSPORT_NAME,
    CAPABILITY_IDS,
    CAPABILITY_ROWS,
    CORE_FEATURE_INDEX,
    CORE_FEATURES,
    CORE_SUBBLOCKS,
    CORE_WIDTH,
    CRAFT_GOOD_IDS,
    CRAFT_GOOD_ROWS,
    CRITIC_GLOBAL_TOKEN_CAP,
    ENVIRONMENT_SCHEMA_VERSION,
    EXCLUDED_ACTIVITY_IDS,
    FORBIDDEN_CORE_TIME_FEATURES,
    FORK_RESTORE_ENVELOPE_FIELDS,
    GLOBAL_REGISTER_COUNT,
    JSON_TRANSPORT_NAME,
    LIVESTOCK_SPECIES_IDS,
    LIVESTOCK_SPECIES_ROWS,
    NATIVE_CONTRACT_VERSION,
    OBSERVATION_SCHEMA_VERSION,
    PRIVILEGED_SCHEMA_VERSION,
    R5_COMPAT_ADAPTER_SPEC,
    R6_FEATURE_FLAGS,
    R6_REASON_REGISTRY_DIGEST,
    R6_REGISTRY_DIGEST,
    REGISTRY_VERSION,
    REPLAY_SCHEMA_VERSION,
    RESOURCE_IDS,
    RESOURCE_ROWS,
    RESOURCES_COMMODITIES_SET_SPEC,
    RESUME_CONTINUATION_VERSION,
    ROLE_IDS,
    ROLE_ROWS,
    ROW_SCHEMA_VERSION,
    SAVE_CODEC_MAGIC,
    SPECIALTY_IDS,
    SPECIALTY_ROWS,
    STEP_ENVELOPE_FIELDS,
    TOTAL_ACTIVITY_CELLS,
    TRADE_GROUP_IDS,
    TRADE_GROUP_ROWS,
    VILLAGE_ENVELOPE_FIELDS,
    build_reference_r6_schema_payload,
    validate_r6_schema_handshake,
)
from anthropocene_rl.r6.r6_privileged import (
    PRIVILEGED_LAYOUT_V2,
    PrivilegedLayoutV2,
    aggregate_privileged_overflow,
    assert_actor_batch_isolated,
    is_privileged_key,
    pack_privileged_family_rows,
    privileged_critic_keys,
    privileged_shard_keys,
    strip_privileged_keys,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_obs_masks(batch: int = 2) -> ObservationActionMasks:
    """Build an all-enabled base ObservationActionMasks batch for testing."""
    movement = torch.ones((batch, 4), dtype=torch.bool)
    fission = torch.ones((batch, 3), dtype=torch.bool)
    enabled = torch.ones((batch,), dtype=torch.bool)
    weir = torch.ones((batch, 9), dtype=torch.bool)
    irrig = torch.ones((batch, 8), dtype=torch.bool)
    spec = torch.ones((batch, SPECIALTY_ROWS), dtype=torch.bool)
    act = torch.ones((batch, ROLE_ROWS, ACTIVITY_ROWS), dtype=torch.bool)
    return ObservationActionMasks(
        movement_mode_mask=movement,
        fission_policy_mask=fission,
        civic_enabled=enabled.clone(),
        subsistence_enabled=enabled.clone(),
        pasture_enabled=enabled.clone(),
        livestock_enabled=enabled.clone(),
        expeditions_enabled=enabled.clone(),
        scouting_enabled=enabled.clone(),
        clothing_protection_enabled=enabled.clone(),
        local_site_mask=torch.ones((batch, 7), dtype=torch.bool),
        regional_mask=torch.ones((batch, 12), dtype=torch.bool),
        weir_target_mask=weir,
        irrigation_target_mask=irrig,
        pasture_destination_mask=torch.ones((batch, 8), dtype=torch.bool),
        expedition_site_mask=torch.ones((batch, 12), dtype=torch.bool),
        livestock_species_mask=torch.ones((batch, 6), dtype=torch.bool),
        trade_eligible=enabled.clone(),
        trade_group_mask=torch.ones((batch, 7), dtype=torch.bool),
        specialty_mask=spec,
        activity_mask=act,
        population=torch.full((batch,), 20, dtype=torch.int64),
        scout_dispatch_population=torch.full((batch,), 4, dtype=torch.int64),
    )


def _make_sample_dict(
    *,
    movement_mode: int = MOVEMENT_MODE_REGIONAL_INTENT,
    local_site_ptr: int = 2,
    regional_ptr: int = 5,
    pasture_mode: int = PASTURE_MODE_DESTINATION,
    expedition_mode: int = EXPEDITION_MODE_TARGET,
    pasture_accept_paid: bool = True,
    allow_scouting: bool = True,
    weir_target_row: int = 3,
    irrigation_target_row: int = 2,
    pasture_destination_row: int = 4,
    expedition_site_row: int = 7,
    livestock_species_index: int = 3,
    trade_gate: list[int] | None = None,
    trade_value: list[float] | None = None,
    expedition_max_crew_fraction: float = 0.6,
    pasture_away_percent: float = 0.5,
) -> dict[str, Any]:
    spec = [0.0] * SPECIALTY_ROWS
    spec[0] = 0.10  # idle
    spec[1] = 0.25  # Gatherer
    spec[2] = 0.25  # Farmer
    spec[7] = 0.10  # Potter
    spec[10] = 0.20  # Builder
    spec[14] = 0.10  # Steward

    act = [[0.0] * ACTIVITY_ROWS for _ in range(ROLE_ROWS)]
    for r in range(ROLE_ROWS):
        act[r][0] = 1.0
    act[0][0], act[0][1] = 0.2, 0.8  # Gatherer -> food.gather
    act[1][0], act[1][5] = 0.1, 0.9  # Farmer -> field.operation
    act[6][0], act[6][29] = 0.0, 1.0  # Potter -> goods.kiln-pots
    act[9][0], act[9][22], act[9][30] = 0.0, 0.6, 0.4  # Builder -> canal + weir
    act[13][0], act[13][31] = 0.0, 1.0  # Steward -> civic.stewardship

    return {
        "movement_mode": movement_mode,
        "fission_policy": 2,
        "immigration_policy": 1,
        "civic_focus": 2,
        "pasture_mode": pasture_mode,
        "expedition_mode": expedition_mode,
        "subsistence_overuse_fish": True,
        "subsistence_overuse_pasture": False,
        "pasture_accept_paid": pasture_accept_paid,
        "livestock_use_traction": True,
        "livestock_buy": True,
        "livestock_sell": True,
        "allow_scouting": allow_scouting,
        "local_site_ptr": local_site_ptr,
        "regional_ptr": regional_ptr,
        "weir_target_row": weir_target_row,
        "irrigation_target_row": irrigation_target_row,
        "pasture_destination_row": pasture_destination_row,
        "expedition_site_row": expedition_site_row,
        "livestock_species_index": livestock_species_index,
        "trade_gate": trade_gate if trade_gate is not None else [0, 1, 2, 0, 2, 1, 0],
        "trade_value": (
            trade_value if trade_value is not None else [1.0, 1.5, 2.0, 0.5, 0.8, 3.0, 1.0]
        ),
        "labor_specialty_allocation": spec,
        "labor_activity_allocation": act,
        "trade_export_share": 0.35,
        "fish_home_percent": 0.75,
        "pasture_home_percent": 0.65,
        "pasture_away_percent": pasture_away_percent,
        "livestock_max_sale_percent": 0.25,
        "expedition_max_crew_fraction": expedition_max_crew_fraction,
        "protected_clothing_fraction": 0.80,
        "livestock_savings_fraction": 0.45,
        "pasture_max_price": 0.12,
        "livestock_min_price": 120.0,
        "livestock_max_price": 240.0,
        "livestock_target_animals": 12.0,
    }


# ---------------------------------------------------------------------------
# 1. Contract 14 / Schema 33 & Exact Dimension Tests
# ---------------------------------------------------------------------------


def test_locked_version_constants_and_exact_counts() -> None:
    assert NATIVE_CONTRACT_VERSION == 14
    assert ACTION_SCHEMA_VERSION == 13
    assert OBSERVATION_SCHEMA_VERSION == 14
    assert ENVIRONMENT_SCHEMA_VERSION == 14
    assert REPLAY_SCHEMA_VERSION == 14
    assert AGENT_OBSERVATION_SCHEMA_VERSION == 33
    assert PRIVILEGED_SCHEMA_VERSION == 2
    assert ROW_SCHEMA_VERSION == 2
    assert REGISTRY_VERSION == 2
    assert SAVE_CODEC_MAGIC == "ANTHROPOCENE-16"
    assert RESUME_CONTINUATION_VERSION == 4
    assert BINARY_TRANSPORT_NAME == "binary-v1"
    assert BINARY_SLAB_MAGIC == 0x414E5436

    # Exact canonical registry lengths
    assert len(SPECIALTY_IDS) == SPECIALTY_ROWS == 15
    assert SPECIALTY_IDS[0] == "idle"
    assert SPECIALTY_IDS[-1] == "Steward"
    assert len(ROLE_IDS) == ROLE_ROWS == 14
    assert len(CRAFT_GOOD_IDS) == CRAFT_GOOD_ROWS == 20
    assert len(ACTIVITY_IDS) == ACTIVITY_ROWS == 32
    assert TOTAL_ACTIVITY_CELLS == 448
    assert not (set(ACTIVITY_IDS) & EXCLUDED_ACTIVITY_IDS)
    assert "expedition.haul" not in ACTIVITY_IDS
    assert "pasture.seasonal-herding" not in ACTIVITY_IDS
    assert ACTIVITY_IDS[31] == "civic.stewardship"
    assert len(RESOURCE_IDS) == RESOURCE_ROWS == 28
    assert len(TRADE_GROUP_IDS) == TRADE_GROUP_ROWS == 7
    assert "livestock" not in TRADE_GROUP_IDS
    assert len(LIVESTOCK_SPECIES_IDS) == LIVESTOCK_SPECIES_ROWS == 6
    assert len(CAPABILITY_IDS) == CAPABILITY_ROWS == 22
    # Q1: Sailing and FoodPreservation are active first-class features from day one.
    assert "Sailing" in CAPABILITY_IDS
    assert "FoodPreservation" in CAPABILITY_IDS
    assert "sailing" in R6_FEATURE_FLAGS
    assert "foodPreservation" in R6_FEATURE_FLAGS

    # Exact Core[138] and anti-time-leakage invariants
    assert CORE_WIDTH == len(CORE_FEATURES) == 138
    assert [b.width for b in CORE_SUBBLOCKS] == [9, 28, 28, 33, 28, 12]
    assert sum(b.width for b in CORE_SUBBLOCKS) == 138
    assert all(name.lower() not in FORBIDDEN_CORE_TIME_FEATURES for name in CORE_FEATURES)
    assert "scout_dispatch_population" in CORE_FEATURE_INDEX
    assert "max_expedition_crew_cap" in CORE_FEATURE_INDEX
    assert "food_preservation_pot_mult" in CORE_FEATURE_INDEX

    # Exact wire rows and global token caps
    assert len(ACTOR_WIRE_SETS) == 18
    assert GLOBAL_REGISTER_COUNT == 4
    assert ACTOR_UNJOINED_WIRE_ROWS == 208
    assert ACTOR_JOINED_ENTITY_ROWS == 184
    assert RESOURCES_COMMODITIES_SET_SPEC.max_rows == 28
    assert RESOURCES_COMMODITIES_SET_SPEC.width == 26
    assert sum(s.max_rows for s in ACTOR_MODEL_GLOBAL_SETS) == 184
    assert ACTOR_GLOBAL_TOKEN_CAP == 189
    assert CRITIC_GLOBAL_TOKEN_CAP == 260


def test_r6_schema_handshake_valid_and_fail_closed() -> None:
    payload = build_reference_r6_schema_payload(transport=BINARY_TRANSPORT_NAME)
    handshake = validate_r6_schema_handshake(payload)
    assert handshake.native_contract == 14
    assert handshake.agent_observation_schema == 33
    assert handshake.transport == BINARY_TRANSPORT_NAME
    assert handshake.binary_slab_magic == 0x414E5436
    assert handshake.registry_digest == R6_REGISTRY_DIGEST
    assert handshake.reason_registry_digest == R6_REASON_REGISTRY_DIGEST
    assert handshake.feature_flags["sailing"] is True
    assert handshake.feature_flags["foodPreservation"] is True
    assert handshake.actor_global_token_cap == 189
    assert handshake.critic_global_token_cap == 260

    json_payload = build_reference_r6_schema_payload(transport=JSON_TRANSPORT_NAME)
    json_payload.pop("binarySlabMagic")
    json_hs = validate_r6_schema_handshake(json_payload)
    assert json_hs.transport == JSON_TRANSPORT_NAME
    assert json_hs.binary_slab_magic is None

    # Fail-closed checks
    bad_contract = copy.deepcopy(payload)
    bad_contract["nativeContract"] = 13
    with pytest.raises(ValueError, match="nativeContract"):
        validate_r6_schema_handshake(bad_contract)

    bad_bool_as_int = copy.deepcopy(payload)
    bad_bool_as_int["privilegedSchema"] = True
    with pytest.raises(ValueError, match="privilegedSchema"):
        validate_r6_schema_handshake(bad_bool_as_int)

    bad_magic = copy.deepcopy(payload)
    bad_magic["binarySlabMagic"] = 0xDEADBEEF
    with pytest.raises(ValueError, match="binarySlabMagic"):
        validate_r6_schema_handshake(bad_magic)

    bad_digest = copy.deepcopy(payload)
    bad_digest["registryDigest"] = "0" * 64
    with pytest.raises(ValueError, match="registryDigest"):
        validate_r6_schema_handshake(bad_digest)

    bad_core_time = copy.deepcopy(payload)
    bad_core_time["coreFeatures"][0] = "worldDays"
    with pytest.raises(ValueError, match="forbidden raw time"):
        validate_r6_schema_handshake(bad_core_time)

    missing_q1_flag = copy.deepcopy(payload)
    del missing_q1_flag["elderR6"]["featureFlags"]["foodPreservation"]
    with pytest.raises(ValueError, match="missing required flags"):
        validate_r6_schema_handshake(missing_q1_flag)

    bad_envelope = copy.deepcopy(payload)
    bad_envelope["elderR6"]["villageEnvelopeFields"] = ["camp", "dormant"]
    with pytest.raises(ValueError, match="villageEnvelopeFields"):
        validate_r6_schema_handshake(bad_envelope)

    bad_sets = copy.deepcopy(payload)
    bad_sets["sets"][6]["rows"] = 8  # livestock trade group leak attempt
    with pytest.raises(ValueError, match="entity-set layout mismatch"):
        validate_r6_schema_handshake(bad_sets)

    assert "worldDays" in STEP_ENVELOPE_FIELDS
    assert "forkDigest" in FORK_RESTORE_ENVELOPE_FIELDS
    assert "isDormant" in VILLAGE_ENVELOPE_FIELDS
    assert "isZeroTimeRetry" in VILLAGE_ENVELOPE_FIELDS


def test_r5_compat_adapter_spec_partitions_all_action_heads() -> None:
    spec = R5_COMPAT_ADAPTER_SPEC
    assert spec.native_contract_version == 13
    assert spec.action_schema_version == 12
    assert spec.privileged_schema_version == 1
    assert spec.specialty_rows == 14
    assert spec.activity_rows == 22
    assert spec.resource_rows == 20
    assert spec.craft_good_rows == 11
    assert spec.privileged_rows == 31
    assert spec.actor_global_token_cap == 94
    assert spec.critic_global_token_cap == 125
    assert spec.autoregressive_default is False

    all_schema13_names = {h.name for h in ACTION_SCHEMA_13_HEADS}
    assert spec.active_action_heads.isdisjoint(spec.inactive_r6_only_heads)
    assert (spec.active_action_heads | spec.inactive_r6_only_heads) == all_schema13_names
    assert spec.is_head_active("labor_specialty_allocation") is True
    assert spec.is_head_active("livestock_savings_fraction") is False
    with pytest.raises(KeyError):
        spec.is_head_active("nonexistent_head")


# ---------------------------------------------------------------------------
# 2. Privileged v2 Layout, Isolation Guard & Overflow Aggregation Tests
# ---------------------------------------------------------------------------


def test_privileged_layout_v2_exact_dimensions_and_roundtrip() -> None:
    layout = PRIVILEGED_LAYOUT_V2
    assert layout.schema_version == 2
    assert layout.row_schema_version == 2
    assert layout.family_count == 9
    assert layout.base_rows == 63
    assert layout.overflow_rows == 8
    assert layout.total_rows == 71
    assert sum(f.rows for f in layout.families) == 71

    expected_shapes = {
        "core": (1, 18),
        "fields": (17, 23),
        "herds": (9, 28),
        "unlocks": (2, 54),
        "economy": (2, 102),
        "neighbors_inflow": (9, 14),
        "canals_infra": (9, 10),
        "deposits_hidden": (13, 10),
        "contracts_wild": (9, 10),
    }
    assert {f.name: (f.rows, f.width) for f in layout.families} == expected_shapes
    assert "acquired-second-tier-Sailing" in layout.family("unlocks").features
    assert "acquired-second-tier-FoodPreservation" in layout.family("unlocks").features
    assert "workers-Steward" in layout.family("economy").features
    assert len(privileged_critic_keys(layout)) == 18
    assert len(privileged_shard_keys(layout)) == 19

    restored = PrivilegedLayoutV2.from_state(layout.state_dict())
    assert restored == layout
    assert restored.digest() == layout.digest()


def test_assert_actor_batch_isolated() -> None:
    clean_batch = {
        "village_core": torch.zeros(2, 138),
        "specialties": torch.zeros(2, 15, 36),
        "activities": torch.zeros(2, 14, 32, 84),
    }
    assert_actor_batch_isolated(clean_batch)

    for bad_key in (
        "privileged__core",
        "privileged__neighbors_inflow_present",
        "priv_fields",
        "priv_unlocks_present",
        "privileged_schema_version",
        "privilegedView",
        "Priv_herds",
    ):
        assert is_privileged_key(bad_key)
        poisoned = {**clean_batch, bad_key: torch.zeros(2, 1)}
        with pytest.raises(ValueError, match="isolation violated"):
            assert_actor_batch_isolated(poisoned)

        cleaned = strip_privileged_keys(poisoned)
        assert bad_key not in cleaned
        assert_actor_batch_isolated(cleaned)


def test_privileged_overflow_aggregation_weighted_mean_and_sum() -> None:
    # Core has overflow=False -> must raise ValueError.
    with pytest.raises(ValueError, match="does not have an overflow row"):
        aggregate_privileged_overflow("core", np.zeros((2, 18), dtype=np.float32))

    # Empty overflow -> exact zeros.
    empty_out = aggregate_privileged_overflow(
        "neighbors_inflow", np.zeros((0, 14), dtype=np.float32)
    )
    assert empty_out.shape == (14,)
    assert np.all(empty_out == 0.0)

    # Neighbors inflow: rival_population (idx 3) & shared_tile_overlap_count (idx 10) are SUM;
    # rates/ratios like distance (idx 0) & rival_qol (idx 4) are WEIGHTED_MEAN.
    rows = np.zeros((2, 14), dtype=np.float32)
    rows[0, 0] = 2.0  # distance
    rows[0, 3] = 100.0  # rival_population (sum)
    rows[0, 4] = 0.80  # rival_qol (weighted_mean)
    rows[0, 10] = 3.0  # shared_tile_overlap_count (sum)

    rows[1, 0] = 6.0
    rows[1, 3] = 300.0
    rows[1, 4] = 0.40
    rows[1, 10] = 5.0

    weights = np.array([1.0, 3.0], dtype=np.float64)
    agg_np = aggregate_privileged_overflow("neighbors_inflow", rows, weights=weights)
    assert agg_np.dtype == np.float32
    assert agg_np[3] == pytest.approx(400.0)  # sum: 100 + 300
    assert agg_np[10] == pytest.approx(8.0)  # sum: 3 + 5
    assert agg_np[0] == pytest.approx(5.0)  # weighted mean: (1*2 + 3*6)/4 = 5.0
    assert agg_np[4] == pytest.approx(0.50)  # weighted mean: (1*0.8 + 3*0.4)/4 = 0.5

    # Torch input produces identical float32 tensor output.
    agg_t = aggregate_privileged_overflow(
        "neighbors_inflow", torch.from_numpy(rows), weights=torch.from_numpy(weights)
    )
    assert isinstance(agg_t, torch.Tensor)
    assert torch.allclose(agg_t, torch.from_numpy(agg_np), atol=1e-7)

    # pack_privileged_family_rows preserves top cap=8 and aggregates tail [8:] into slot 8.
    ten_rows = np.zeros((10, 14), dtype=np.float32)
    ten_rows[:8, 3] = 10.0
    ten_rows[8:] = rows
    packed, present = pack_privileged_family_rows(
        "neighbors_inflow",
        ten_rows,
        weights=np.array([1.0] * 8 + [1.0, 3.0], dtype=np.float64),
    )
    assert packed.shape == (9, 14)
    assert present.shape == (9,)
    assert present.all()
    assert np.allclose(packed[:8], ten_rows[:8])
    assert np.allclose(packed[8], agg_np)


# ---------------------------------------------------------------------------
# 3. Vectorized Apportionment Bitwise Parity & Straight-Through Tests
# ---------------------------------------------------------------------------


def test_apportion_largest_remainder_bitwise_parity_with_r5_reference() -> None:
    rng = torch.Generator().manual_seed(2026)
    batch = 512
    logits = torch.randn((batch, SPECIALTY_ROWS), generator=rng, dtype=torch.float64)
    shares = torch.softmax(logits, dim=-1)
    pops = torch.randint(0, 400, (batch,), generator=rng, dtype=torch.int64)

    got = apportion_largest_remainder_torch(shares, pops)
    assert got.dtype == torch.int64
    assert got.shape == (batch, SPECIALTY_ROWS)
    assert torch.equal(got.sum(dim=-1), pops)

    for idx in range(batch):
        expected = r5_apportion_largest_remainder(shares[idx].tolist(), int(pops[idx].item()))
        assert tuple(got[idx].tolist()) == expected, f"mismatch at row {idx}"


def test_apportion_ordinal_tie_breaking_and_scout_dispatch_subtraction() -> None:
    # Exact tie-breaking: smaller index MUST win ties!
    equal3 = torch.tensor(
        [
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [0.0, 0.5, 0.5],
            [0.25, 0.25, 0.25],  # unnormalized equal weights -> normalized to 1/3 each
        ],
        dtype=torch.float64,
    )
    pops = torch.tensor([1, 2, 1, 5], dtype=torch.int64)
    got = apportion_largest_remainder_torch(equal3, pops)
    assert got[0].tolist() == [1, 0, 0]
    assert got[1].tolist() == [1, 1, 0]
    assert got[2].tolist() == [0, 1, 0]
    assert got[3].tolist() == [2, 2, 1]

    # Exact bitwise parity against r5 reference on exact IEEE-754 simplex ties
    # (note: r5 _simplex canonicalizes [1/3, 1/3, 1/3] by adding 1 ULP to index 2;
    # exact-sum ties like [0.25]*4 and [0.0, 0.5, 0.5] and canonicalized thirds match bitwise).
    exact_ties = [
        ([0.25, 0.25, 0.25, 0.25], 1, (1, 0, 0, 0)),
        ([0.25, 0.25, 0.25, 0.25], 3, (1, 1, 1, 0)),
        ([0.0, 0.5, 0.5], 1, (0, 1, 0)),
        ([1.0 / 3.0, 1.0 / 3.0, 1.0 - (2.0 / 3.0)], 1, (0, 0, 1)),
    ]
    for tie_shares, tie_pop, expected in exact_ties:
        t_got = tuple(
            apportion_largest_remainder_torch(
                torch.tensor(tie_shares, dtype=torch.float64), tie_pop
            ).tolist()
        )
        r5_ref = r5_apportion_largest_remainder(tie_shares, tie_pop)
        assert t_got == r5_ref == expected

    # AllowScouting + ScoutDispatchPopulation subtraction (Q4):
    # Row 0: pop=10, allow=True, scouts=3 -> N_eff=7
    # Row 1: pop=10, allow=False, scouts=3 -> N_eff=10
    # Row 2: pop=2, allow=True, scouts=5 -> N_eff=0 (clamped at 0, never negative!)
    shares = torch.tensor(
        [
            [0.2, 0.3, 0.5],
            [0.2, 0.3, 0.5],
            [0.0, 0.0, 0.0],  # all-zero shares allowed when N_eff == 0
        ],
        dtype=torch.float64,
    )
    pop_vec = torch.tensor([10, 10, 2], dtype=torch.int64)
    allow_vec = torch.tensor([True, False, True], dtype=torch.bool)
    scout_vec = torch.tensor([3, 3, 5], dtype=torch.int64)

    eff = compute_effective_population(
        pop_vec, allow_scouting=allow_vec, scout_dispatch_population=scout_vec
    )
    assert eff.tolist() == [7, 10, 0]

    counts = apportion_largest_remainder_torch(
        shares, pop_vec, allow_scouting=allow_vec, scout_dispatch_population=scout_vec
    )
    assert counts.sum(dim=-1).tolist() == [7, 10, 0]
    assert counts[0].tolist() == [1, 2, 4]  # exact: [1.4, 2.1, 3.5] -> rem 1 goes to idx 2
    assert counts[1].tolist() == [2, 3, 5]
    assert counts[2].tolist() == [0, 0, 0]

    # Masked slots never receive workers.
    legal = torch.tensor([[True, False, True]], dtype=torch.bool)
    masked_counts = apportion_largest_remainder_torch(
        torch.tensor([[0.2, 0.6, 0.2]], dtype=torch.float64),
        torch.tensor([5], dtype=torch.int64),
        legal_mask=legal,
    )
    assert masked_counts[0].tolist() == [3, 0, 2]


def test_apportion_straight_through_forward_and_backward() -> None:
    logits = torch.tensor(
        [[0.2, 0.5, -0.3], [0.1, 0.2, 0.3]], dtype=torch.float32, requires_grad=True
    )
    shares = torch.softmax(logits, dim=-1)
    pops = torch.tensor([10, 0], dtype=torch.int64)

    st_shares, counts = apportion_straight_through_with_counts(shares, pops)
    st_only = apportion_straight_through(shares, pops)
    assert torch.equal(st_shares, st_only)

    # Forward matches hard apportioned counts / N_eff bit-for-bit.
    assert torch.allclose(st_shares[0], counts[0].float() / 10.0, atol=0.0)
    assert torch.all(st_shares[1] == 0.0)

    loss = (st_shares * torch.tensor([[1.0, 2.0, -1.0], [1.0, 1.0, 1.0]])).sum()
    (grad_logits,) = torch.autograd.grad(loss, (logits,))
    assert torch.isfinite(grad_logits).all()
    assert grad_logits[0].abs().sum().item() > 0.0
    assert torch.all(grad_logits[1] == 0.0)


# ---------------------------------------------------------------------------
# 4. Conditional Downstream Masks Tests
# ---------------------------------------------------------------------------


def test_compute_conditional_action_masks_all_stage_dependencies() -> None:
    obs = _make_obs_masks(batch=2)
    # Row 0: Pasture=Home, Movement=LocalSite, Expedition=Off, Livestock all False, Scouting=True
    # Row 1: Pasture=Destination + Paid, Movement=RegionalIntent, Expedition=Target,
    #        Livestock Buy=True/Sell=False/Traction=False, Scouting=False
    stage1 = {
        "movement_mode": torch.tensor([MOVEMENT_MODE_LOCAL_SITE, MOVEMENT_MODE_REGIONAL_INTENT]),
        "pasture_mode": torch.tensor([PASTURE_MODE_HOME, PASTURE_MODE_DESTINATION]),
        "expedition_mode": torch.tensor([EXPEDITION_MODE_OFF, EXPEDITION_MODE_TARGET]),
        "pasture_accept_paid": torch.tensor([True, True]),
        "livestock_use_traction": torch.tensor([False, False]),
        "livestock_buy": torch.tensor([False, True]),
        "livestock_sell": torch.tensor([False, False]),
        "allow_scouting": torch.tensor([True, False]),
    }
    stage2 = {
        "weir_target_row": torch.tensor([WEIR_TARGET_NONE, 2]),
        "irrigation_target_row": torch.tensor([IRRIGATION_TARGET_NONE, 1]),
        "trade_gate": torch.tensor(
            [
                [TRADE_GATE_WITHHOLD] * 7,
                [
                    TRADE_GATE_WITHHOLD,
                    TRADE_GATE_OFFER_STOCK,
                    TRADE_GATE_OFFER_AND_MAKE,
                    TRADE_GATE_WITHHOLD,
                    TRADE_GATE_WITHHOLD,
                    TRADE_GATE_WITHHOLD,
                    TRADE_GATE_WITHHOLD,
                ],
            ]
        ),
    }
    # Stage 3: Row 0 puts 100% into Gatherer (role 0) -> roles 1..13 unstaffed (n_r == 0)!
    # Row 1 puts 50% Builder (role 9) + 50% Steward (role 13).
    spec_alloc = torch.zeros((2, SPECIALTY_ROWS), dtype=torch.float32)
    spec_alloc[0, 1] = 1.0  # Gatherer
    spec_alloc[1, 10] = 0.5  # Builder
    spec_alloc[1, 14] = 0.5  # Steward
    stage3 = {"labor_specialty_allocation": spec_alloc}

    masks = compute_conditional_action_masks(obs, stage1=stage1, stage2=stage2, stage3=stage3)

    # Movement pointers
    assert masks.local_site_ptr[0].all() and not masks.regional_ptr[0].any()
    assert not masks.local_site_ptr[1].any() and masks.regional_ptr[1].all()

    # Pasture Home masks off pasture_accept_paid, pasture_destination_row, pasture_away_percent,
    # and pasture_max_price!
    assert masks.pasture_accept_paid.tolist() == [False, True]
    assert not masks.pasture_destination_row[0].any()
    assert masks.pasture_destination_row[1].all()
    assert masks.pasture_away_percent.tolist() == [False, True]
    assert masks.pasture_max_price.tolist() == [False, True]

    # Expedition Off vs Target
    assert not masks.expedition_site_row[0].any()
    assert masks.expedition_site_row[1].all()
    assert masks.expedition_max_crew_fraction.tolist() == [False, True]

    # Livestock conditional gating
    assert not masks.livestock_species_index[0].any()
    assert masks.livestock_species_index[1].all()
    assert masks.livestock_savings_fraction.tolist() == [False, True]
    assert masks.livestock_max_price.tolist() == [False, True]
    assert masks.livestock_min_price.tolist() == [False, False]  # sell=False on both
    assert masks.livestock_max_sale_percent.tolist() == [False, False]
    assert masks.livestock_target_animals.tolist() == [False, True]

    # Scout subtraction into effective population
    assert masks.effective_population.tolist() == [16, 20]
    assert masks.specialty_counts is not None
    assert masks.specialty_counts[0, 1].item() == 16
    assert masks.specialty_counts[1, 10].item() == 10
    assert masks.specialty_counts[1, 14].item() == 10

    # Unstaffed roles have ALL activities masked False!
    assert masks.labor_activity_allocation[0, 0].any()  # Gatherer staffed
    assert not masks.labor_activity_allocation[0, 1:].any()  # roles 1..13 unstaffed
    assert masks.labor_activity_allocation[1, 9, CANAL_CONSTRUCTION_ACTIVITY_IDX].item() is True
    assert masks.labor_activity_allocation[1, 9, WEIR_CONSTRUCTION_ACTIVITY_IDX].item() is True
    # Row 0 had weir=NONE and irrigation=NONE -> those activities masked off even on staffed role 0
    assert masks.labor_activity_allocation[0, 0, CANAL_CONSTRUCTION_ACTIVITY_IDX].item() is False
    assert masks.labor_activity_allocation[0, 0, WEIR_CONSTRUCTION_ACTIVITY_IDX].item() is False

    # Trade value & trade export share gating
    assert not masks.trade_value[0].any()
    assert masks.trade_value[1].tolist() == [False, True, True, False, False, False, False]
    assert masks.trade_export_share.tolist() == [False, True]

    # When no weir lake candidate is legal, entire weir_target_row (incl. NONE) is False!
    obs_no_weir = ObservationActionMasks(
        **{
            **obs.__dict__,
            "weir_target_mask": torch.tensor(
                [[False] * 8 + [True], [False] * 8 + [True]], dtype=torch.bool
            ),
        }
    )
    masks_no_weir = compute_conditional_action_masks(obs_no_weir, stage1=stage1)
    assert not masks_no_weir.weir_target_row.any()


# ---------------------------------------------------------------------------
# 5. Safe Masked Log-Prob & Entropy Tests (Zero NaNs, Exact 0.0 on Inactive)
# ---------------------------------------------------------------------------


def test_masked_categorical_exact_zero_and_no_nans_when_all_masked() -> None:
    logits = torch.tensor(
        [
            [2.0, -1.0, 0.5, 100.0],  # active, 3 legal
            [50.0, -50.0, 10.0, 0.0],  # ALL MASKED -> must be exact 0.0, zero NaN!
            [5.0, -2.0, 1.0, 3.0],  # single legal option -> exact 0.0 logp & entropy
            [1.0, 2.0, 3.0, 4.0],  # active_mask=False -> exact 0.0
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    legal_mask = torch.tensor(
        [
            [True, True, True, False],
            [False, False, False, False],
            [False, True, False, False],
            [True, True, True, True],
        ],
        dtype=torch.bool,
    )
    active_mask = torch.tensor([True, True, True, False], dtype=torch.bool)
    actions = torch.tensor([0, 0, 1, 2], dtype=torch.int64)

    logp, ent = masked_categorical_log_prob_and_entropy(
        logits, actions, legal_mask, active_mask=active_mask
    )

    # Row 0 matches standard 3-class categorical over logits[0, :3].
    ref_dist: Any = torch.distributions.Categorical(logits=logits[0, :3].detach())
    assert torch.allclose(logp[0], ref_dist.log_prob(torch.tensor(0)), atol=1e-6)
    assert torch.allclose(ent[0], ref_dist.entropy(), atol=1e-6)

    # Rows 1, 2, 3 are exact 0.0.
    assert logp[1:].tolist() == [0.0, 0.0, 0.0]
    assert ent[1:].tolist() == [0.0, 0.0, 0.0]

    (grad_logits,) = torch.autograd.grad(logp.sum() + ent.sum(), (logits,))
    assert torch.isfinite(grad_logits).all()
    assert grad_logits[0, 3].item() == 0.0  # masked option has exact 0 grad
    assert torch.all(grad_logits[1:] == 0.0)


def test_masked_bernoulli_aln_beta_and_log_gaussian_exact_zero_and_parity() -> None:
    # 1. Bernoulli
    b_logits = torch.tensor([1.5, -20.0, 50.0], dtype=torch.float32, requires_grad=True)
    b_acts = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)
    b_mask = torch.tensor([True, True, False], dtype=torch.bool)
    b_logp, b_ent = masked_bernoulli_log_prob_and_entropy(b_logits, b_acts, b_mask)
    ref_b: Any = torch.distributions.Bernoulli(logits=b_logits[:2].detach())
    assert torch.allclose(b_logp[:2], ref_b.log_prob(b_acts[:2]), atol=1e-6)
    assert torch.allclose(b_ent[:2], ref_b.entropy(), atol=1e-6)
    assert b_logp[2].item() == 0.0 and b_ent[2].item() == 0.0
    (b_grad,) = torch.autograd.grad(b_logp.sum() + b_ent.sum(), (b_logits,))
    assert torch.isfinite(b_grad).all()
    assert b_grad[2].item() == 0.0

    # 2. ALN (zero-reference gauge, idle-only, and all-masked rows)
    a_logits = torch.randn((3, 5), dtype=torch.float32, requires_grad=True)
    a_log_std = torch.full((3, 5), -0.5, dtype=torch.float32, requires_grad=True)
    a_latent = torch.tensor(
        [
            [0.0, 0.4, -0.2, 0.0, 0.1],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 99.0, 99.0, 99.0, 99.0],
        ],
        dtype=torch.float32,
    )
    a_mask = torch.tensor(
        [
            [True, True, True, False, True],  # 3 non-idle active dims
            [True, False, False, False, False],  # idle-only -> exact 0.0
            [False, False, False, False, False],  # all-masked -> exact 0.0
        ],
        dtype=torch.bool,
    )
    simplex = aln_simplex_from_latent(a_latent, a_mask)
    assert torch.allclose(simplex[0].sum(), torch.tensor(1.0), atol=1e-6)
    assert simplex[0, 3].item() == 0.0
    assert simplex[1].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert simplex[2].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]

    a_logp, a_ent = masked_aln_log_prob_and_entropy(a_logits, a_log_std, a_latent, a_mask)
    assert a_logp[1].item() == 0.0 and a_ent[1].item() == 0.0
    assert a_logp[2].item() == 0.0 and a_ent[2].item() == 0.0
    expected_ent_0 = 3.0 * (-0.5 + 0.5 * (1.0 + math.log(2.0 * math.pi)))
    assert a_ent[0].item() == pytest.approx(expected_ent_0, abs=1e-5)
    a_grad_l, a_grad_s = torch.autograd.grad(a_logp.sum() + a_ent.sum(), (a_logits, a_log_std))
    assert torch.isfinite(a_grad_l).all() and torch.isfinite(a_grad_s).all()
    assert torch.all(a_grad_l[1:] == 0.0)
    assert torch.all(a_grad_s[1:] == 0.0)

    # 3. Beta (exact match to torch.distributions.Beta + safe boundary/inactive zeroing)
    alpha_l = torch.tensor([0.7, -1.2, 4.0], dtype=torch.float32, requires_grad=True)
    beta_l = torch.tensor([-0.3, 1.8, -5.0], dtype=torch.float32, requires_grad=True)
    vals = torch.tensor([0.35, 0.80, 0.0], dtype=torch.float32)  # boundary 0.0 on inactive row 2!
    beta_mask = torch.tensor([True, True, False], dtype=torch.bool)
    beta_logp, beta_ent = masked_beta_log_prob_and_entropy(alpha_l, beta_l, vals, beta_mask)

    alpha, beta = beta_concentration_from_logits(alpha_l[:2].detach(), beta_l[:2].detach())
    assert (alpha >= 1.0).all() and (beta >= 1.0).all()
    ref_beta: Any = torch.distributions.Beta(alpha, beta)
    assert torch.allclose(beta_logp[:2], ref_beta.log_prob(vals[:2]), atol=1e-5)
    assert torch.allclose(beta_ent[:2], ref_beta.entropy(), atol=1e-5)
    assert beta_logp[2].item() == 0.0 and beta_ent[2].item() == 0.0
    g_a, g_b = torch.autograd.grad(beta_logp.sum() + beta_ent.sum(), (alpha_l, beta_l))
    assert torch.isfinite(g_a).all() and torch.isfinite(g_b).all()
    assert g_a[2].item() == 0.0 and g_b[2].item() == 0.0

    # 4. Log-Gaussian + decode helpers
    lg_mean = torch.tensor([0.2, 1.0, 5.0], dtype=torch.float32, requires_grad=True)
    lg_log_std = torch.tensor([-0.4, 0.1, -2.0], dtype=torch.float32, requires_grad=True)
    lg_lat = torch.tensor([0.5, 0.8, 100.0], dtype=torch.float32)
    lg_mask = torch.tensor([True, True, False], dtype=torch.bool)
    lg_logp, lg_ent = masked_log_gaussian_log_prob_and_entropy(lg_mean, lg_log_std, lg_lat, lg_mask)
    ref_n: Any = torch.distributions.Normal(lg_mean[:2].detach(), lg_log_std[:2].detach().exp())
    assert torch.allclose(lg_logp[:2], ref_n.log_prob(lg_lat[:2]), atol=1e-6)
    assert torch.allclose(lg_ent[:2], ref_n.entropy(), atol=1e-6)
    assert lg_logp[2].item() == 0.0 and lg_ent[2].item() == 0.0
    g_m, g_s = torch.autograd.grad(lg_logp.sum() + lg_ent.sum(), (lg_mean, lg_log_std))
    assert g_m[2].item() == 0.0 and g_s[2].item() == 0.0

    assert decode_trade_value(torch.tensor([-10.0, 0.0, 10.0])).tolist() == pytest.approx(
        [0.25, 1.0, 4.0]
    )
    assert decode_log1p_nonnegative(torch.tensor([-5.0, 0.0, 100.0])).tolist() == pytest.approx(
        [0.0, 0.0, 1_000_000.0]
    )


# ---------------------------------------------------------------------------
# 6. Wire Serialization & Executed Action Summary [64] Round-Trip Tests
# ---------------------------------------------------------------------------


def test_encode_directive_v13_and_decode_executed_action_summary_roundtrip() -> None:
    sample_dict = _make_sample_dict(
        movement_mode=MOVEMENT_MODE_REGIONAL_INTENT,
        regional_ptr=9,
        expedition_max_crew_fraction=0.6,
        pasture_away_percent=0.5,
    )
    sample = ActionSchema13Sample.from_mapping(sample_dict)

    # Dynamic max_expedition_crew_cap scaling (e.g. 40.0 instead of hardcoded 25.0)
    wire = encode_directive_v13(sample, max_expedition_crew_cap=40.0)
    assert wire["schemaVersion"] == 13
    assert wire["subsistenceAutomatic"] is False
    assert wire["livestockAutomatic"] is False
    assert wire["movement"] == 109
    assert wire["expeditionMaxCrewPercent"] == pytest.approx(0.6 * 40.0)
    assert wire["pastureAwayPercent"] == pytest.approx(0.5 * 80.0)
    assert wire["subsistenceFishHomePercent"] == pytest.approx(75.0)
    assert wire["subsistencePastureHomePercent"] == pytest.approx(65.0)
    assert wire["livestockMaxSalePercent"] == pytest.approx(25.0)
    assert wire["livestockSavingsFraction"] == pytest.approx(0.45)
    assert wire["protectedClothingFraction"] == pytest.approx(0.80)
    assert wire["livestockSpecies"] == "cattle"
    assert wire["livestockMaxPrice"] >= wire["livestockMinPrice"]
    assert len(wire["tradeGate"]) == 7
    assert len(wire["tradeValue"]) == 7
    assert len(wire["laborSpecialtyAllocation"]) == 15
    assert sum(wire["laborSpecialtyAllocation"]) == pytest.approx(1.0, abs=1e-8)
    assert len(wire["laborActivityAllocation"]) == 14
    assert all(len(row) == 32 for row in wire["laborActivityAllocation"])
    assert all(sum(row) == pytest.approx(1.0, abs=1e-8) for row in wire["laborActivityAllocation"])

    # Retry-only serialization emits ONLY retryResampledHeads
    retry_wire = encode_directive_v13(sample, retry_only=True)
    assert set(retry_wire) == {"laborSpecialtyAllocation", "laborActivityAllocation"}
    assert RETRY_RESAMPLED_HEADS == ("labor_specialty_allocation", "labor_activity_allocation")
    assert len(RETRY_FROZEN_HEADS) + len(RETRY_RESAMPLED_HEADS) == len(ACTION_SCHEMA_13_HEADS) == 36
    assert len(BINARY_TOGGLE_HEADS) == 7
    assert len(POINTER_HEADS) == 6
    assert len(BETA_LEVER_HEADS) == 8
    assert len(LOG_GAUSSIAN_LEVER_HEADS) == 4

    # Movement code round-trip across all 4 modes
    for mode, lptr, rptr, code in (
        (MOVEMENT_MODE_STAY, 0, 0, -1),
        (MOVEMENT_MODE_LOCAL_SITE, 4, 0, 4),
        (MOVEMENT_MODE_REGIONAL_INTENT, 0, 11, 111),
        (MOVEMENT_MODE_KEEP_INTENT, 0, 0, -3),
    ):
        assert encode_movement_code(mode, lptr, rptr) == code
        assert decode_movement_code(code) == (mode, lptr, rptr)

    # Sentinel weir/irrigation pointers serialize to -1
    sentinel_sample = _make_sample_dict(
        weir_target_row=WEIR_TARGET_NONE,
        irrigation_target_row=IRRIGATION_TARGET_NONE,
        pasture_mode=PASTURE_MODE_HOME,
        pasture_accept_paid=True,
    )
    sentinel_wire = encode_directive_v13(sentinel_sample)
    assert sentinel_wire["weirTargetRow"] == -1
    assert sentinel_wire["irrigationTargetRow"] == -1
    assert sentinel_wire["pastureDestinationRow"] == -1
    assert sentinel_wire["pastureAcceptPaid"] is False

    # decode_executed_action_summary -> float32[64] round-trip fidelity
    assert len(EXECUTED_ACTION_SUMMARY_FIELDS) == EXECUTED_ACTION_SUMMARY_WIDTH == 64
    zero_summary = decode_executed_action_summary(None)
    assert zero_summary.shape == (64,)
    assert zero_summary.dtype == torch.float32
    assert torch.all(zero_summary == 0.0)

    summary = decode_executed_action_summary(wire, max_expedition_crew_cap=40.0)
    assert summary.shape == (64,)
    assert summary.dtype == torch.float32
    assert torch.isfinite(summary).all()
    assert summary[MOVEMENT_MODE_REGIONAL_INTENT].item() == 1.0
    assert summary[4].item() == pytest.approx(9.0 / 11.0)
    assert summary[20].item() == 1.0  # subsistenceOveruseFish
    assert summary[26].item() == 1.0  # allowScouting
    assert summary[27:31].tolist() == [1.0, 1.0, 1.0, 1.0]  # all 4 pointers active
    assert summary[31].item() == pytest.approx(3.0 / 5.0)  # cattle
    assert summary[39].item() == 0.0  # group 0 Withhold -> log trade value zeroed
    assert summary[41].item() == pytest.approx(math.log(2.0) / math.log(4.0))
    assert summary[46].item() == pytest.approx(0.35)  # tradeExportShare
    assert summary[49].item() == pytest.approx(0.50)  # pastureAwayPercent / 80
    assert summary[51].item() == pytest.approx(0.60)  # expeditionMaxCrewPercent / 40
    assert summary[52].item() == pytest.approx(0.80)  # protectedClothingFraction
    assert summary[53].item() == pytest.approx(0.45)  # livestockSavingsFraction
    assert summary[58].item() == pytest.approx(0.10)  # idle
    assert summary[62].item() == pytest.approx(0.10)  # Steward
    # Layer-C share: Potter (0.10 * 1.0) + Builder (0.20 * (0.6 + 0.4)) + Steward (0.10 * 1.0) = 0.4
    assert summary[63].item() == pytest.approx(0.40)

    batch_summary = decode_executed_action_summary_batch(
        [wire, None], max_expedition_crew_cap=40.0
    )
    assert batch_summary.shape == (2, 64)
    assert torch.equal(batch_summary[0], summary)
    assert torch.all(batch_summary[1] == 0.0)


# ---------------------------------------------------------------------------
# 7. Entity-Aligned Action Annotator Tests (Neutralization Invariant)
# ---------------------------------------------------------------------------


def test_build_entity_action_annotations_and_unstaffed_neutralization() -> None:
    obs = _make_obs_masks(batch=1)
    base = _make_sample_dict()
    # Role 3 (Fisher, specialty idx 4) has 0.0 specialty share -> n_r == 0!
    alt = copy.deepcopy(base)
    alt["labor_activity_allocation"][3] = [0.0] * ACTIVITY_ROWS
    alt["labor_activity_allocation"][3][9] = 0.7  # fishing.harvest
    alt["labor_activity_allocation"][3][10] = 0.3  # fishing.development

    s_base = ActionSchema13Sample.from_mapping(base)
    s_alt = ActionSchema13Sample.from_mapping(alt)

    masks_base = compute_conditional_action_masks(
        obs, stage1=s_base, stage2=s_base, stage3=s_base
    )
    ann_base = build_entity_action_annotations(
        s_base,
        population=obs.population,
        conditional_masks=masks_base,
        scout_dispatch_population=obs.scout_dispatch_population,
        horizon_years=400.0,
        continuation_policy=1,
        branch_stream_type=5,
    )
    ann_alt = build_entity_action_annotations(
        s_alt,
        population=obs.population,
        conditional_masks=masks_base,
        scout_dispatch_population=obs.scout_dispatch_population,
        horizon_years=400.0,
        continuation_policy=1,
        branch_stream_type=5,
    )

    # Exact shapes
    assert ann_base.specialties.shape == (1, 15, SPECIALTY_ANNOTATION_WIDTH)
    assert ann_base.activities.shape == (1, 14, 32, ACTIVITY_ANNOTATION_WIDTH)
    assert ann_base.local_sites.shape == (1, 7, 1)
    assert ann_base.regional_prospects.shape == (1, 12, 1)
    assert ann_base.fishing_grounds.shape == (1, 8, 1)
    assert ann_base.irrigation_candidates.shape == (1, 7, 1)
    assert ann_base.pasture_candidates.shape == (1, 8, 1)
    assert ann_base.expedition_sites.shape == (1, 12, 1)
    assert ann_base.trade_groups.shape == (1, 7, TRADE_GROUP_ANNOTATION_WIDTH)
    assert ann_base.cand_macro.shape == (1, CAND_MACRO_WIDTH)
    assert ann_base.horizon_cont.shape == (1, HORIZON_CONT_WIDTH)

    # Effective population reflects scout subtraction: 20 - 4 = 16
    assert ann_base.effective_population.tolist() == [16]
    assert ann_base.specialty_counts.sum().item() == 16
    assert ann_base.specialty_counts[0, 4].item() == 0  # Fisher unstaffed

    # CRITICAL INVARIANT: Perturbing unstaffed role 3's activities MUST produce
    # bit-identical annotations neutralized to idle [1, 0, ..., 0] with is_active=0!
    assert torch.equal(ann_base.activities, ann_alt.activities)
    assert ann_base.activities[0, 3, IDLE_ACTIVITY_IDX, 0].item() == 1.0
    assert ann_base.activities[0, 3, 1:, 0].sum().item() == 0.0
    assert ann_base.activities[0, 3, :, 1].sum().item() == 0.0

    # Active pointers bind exact 1.0 at selected row, inactive local_sites is all 0.0
    assert ann_base.local_sites.sum().item() == 0.0
    assert ann_base.regional_prospects[0, 5, 0].item() == 1.0
    assert ann_base.fishing_grounds[0, 3, 0].item() == 1.0
    assert ann_base.irrigation_candidates[0, 2, 0].item() == 1.0
    assert ann_base.pasture_candidates[0, 4, 0].item() == 1.0
    assert ann_base.expedition_sites[0, 7, 0].item() == 1.0

    # Verify dictionary export matches dataclass fields
    as_dict = ann_base.as_dict()
    assert set(as_dict) == {
        "specialties",
        "activities",
        "local_sites",
        "regional_prospects",
        "fishing_grounds",
        "irrigation_candidates",
        "pasture_candidates",
        "expedition_sites",
        "trade_groups",
        "cand_macro",
        "horizon_cont",
    }


def test_3d_sequence_apportionment_beta_tempering_and_wire_guards() -> None:
    # 3D [B, T, K] sequence-chunk apportionment matches flattened 2D bitwise.
    rng = torch.Generator().manual_seed(99)
    shares_3d = torch.softmax(torch.randn((3, 5, SPECIALTY_ROWS), generator=rng), dim=-1)
    pops_2d = torch.randint(0, 80, (3, 5), generator=rng, dtype=torch.int64)
    scouts_2d = torch.randint(0, 10, (3, 5), generator=rng, dtype=torch.int64)
    allow_2d = torch.randint(0, 2, (3, 5), generator=rng, dtype=torch.int64).bool()

    counts_3d = apportion_largest_remainder_torch(
        shares_3d, pops_2d, allow_scouting=allow_2d, scout_dispatch_population=scouts_2d
    )
    counts_flat = apportion_largest_remainder_torch(
        shares_3d.reshape(-1, SPECIALTY_ROWS),
        pops_2d.reshape(-1),
        allow_scouting=allow_2d.reshape(-1),
        scout_dispatch_population=scouts_2d.reshape(-1),
    ).reshape(3, 5, SPECIALTY_ROWS)
    assert torch.equal(counts_3d, counts_flat)

    # P3 Beta concentration tempering: alpha' = 1 + (alpha - 1) / T.
    a_l = torch.tensor([2.0], dtype=torch.float32)
    b_l = torch.tensor([1.0], dtype=torch.float32)
    a1, b1 = beta_concentration_from_logits(a_l, b_l, temperature=1.0)
    a2, b2 = beta_concentration_from_logits(a_l, b_l, temperature=2.0)
    assert torch.allclose(a2, 1.0 + (a1 - 1.0) / 2.0)
    assert torch.allclose(b2, 1.0 + (b1 - 1.0) / 2.0)

    # Wire serialization clamps livestockMaxPrice >= livestockMinPrice and rejects invalid inputs.
    inverted = _make_sample_dict()
    inverted["livestock_min_price"] = 300.0
    inverted["livestock_max_price"] = 100.0
    wire = encode_directive_v13(inverted)
    assert wire["livestockMinPrice"] == 300.0
    assert wire["livestockMaxPrice"] == 300.0

    bad_weir = _make_sample_dict(weir_target_row=99)
    with pytest.raises(ValueError, match="weir_target_row"):
        encode_directive_v13(bad_weir)

    with pytest.raises(ValueError, match="max_expedition_crew_cap"):
        encode_directive_v13(_make_sample_dict(), max_expedition_crew_cap=-1.0)

