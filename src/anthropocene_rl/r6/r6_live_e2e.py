"""Live C# Model9Bridge <-> Python R6 integration helpers, P0-P4 smoke, and GTrXL probe.

Provides reusable, strictly typed utilities for verifying the compiled Round-6
Contract-14 / Schema-33 C# simulator bridge (``Anthropocene.Model9Bridge.dll``)
end-to-end against the Python ``anthropocene_rl.r6`` stack:

1. :class:`MeteredR6SimBridge`: exact wire-byte and per-step latency metering
   on top of :class:`R6SimBridge` for ``binary-v1`` vs ``json`` benchmarking.
2. Live observation-to-tensor and :class:`ObservationActionMasks` extraction,
   plus deterministic surviving multi-policy directives and ``ScoutDispatchPopulation``
   apportionment parity auditing.
3. Live contiguous trajectory collection and verified ``model9-r6-trajectory-shard-v1``
   shard export (CSR-packed activities + Privileged v2 71 rows + continuous ``dt``).
4. Live end-to-end ``P0 -> P1 -> P2 -> P3 -> P4`` local diagnostic runner operating
   strictly on real collected ``b39ce24 + #59`` trajectories from fitting worlds.
5. Real-trajectory 3-seed ``Option A1 (GRU-dt)`` vs ``Stateless (h == 0)`` vs
   ``Option C1 (GRU-dt + W=16 GTrXL)`` value + multi-step (``>8``-turn) physical-dynamics
   and delayed-contingency diagnostic gated via ``evaluate_temporal_memory_utility`` and
   ``gtrxl_warrant_check``.

Strictly enforces ``AGENTS.md``: refuses sealed confirmation seeds ``3000-3059``
and reserved held-out worlds ``90154-90159``, and caps local diagnostic worlds/seeds.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Final, Literal, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from anthropocene_rl.autonomous_v7.labor_worlds import require_training_worlds
from anthropocene_rl.autonomous_v7.protocol import scan as _raw_scan
from anthropocene_rl.r6.r6_a_fit import (
    PairedBranchAdvantageSample,
    R6AFitConfig,
    Stage1AnchorBatch,
    fit_r6_advantage_stage1,
    fit_r6_advantage_wp_c_stage2,
)
from anthropocene_rl.r6.r6_action_codec import (
    ACTION_SCHEMA_13_HEADS,
    ActionSchema13Sample,
    apportion_largest_remainder_torch,
    build_entity_action_annotations,
    decode_executed_action_summary,
    encode_directive_v13,
)
from anthropocene_rl.r6.r6_actor_optim import (
    R6ActorOptimConfig,
    build_r6_actor_optimizer,
)
from anthropocene_rl.r6.r6_bc import (
    R6BCBatch,
    R6BCConfig,
    fit_r6_bc_epoch,
    run_copycat_stress_test,
)
from anthropocene_rl.r6.r6_blocks import (
    GTrXLEpisodicCrossAttention,
    RMSNorm,
    SemigroupLayerNormGRU,
)
from anthropocene_rl.r6.r6_branches import (
    PairedBranchRecord,
    RecurrentContinuationFn,
)
from anthropocene_rl.r6.r6_bridge import (
    R6BridgeConfig,
    R6ResetOptions,
    R6SimBridge,
    R6StepResponse,
    TransportMode,
)
from anthropocene_rl.r6.r6_contracts import (
    ACTIVITY_FEATURE_WIDTH,
    ACTIVITY_ROWS,
    ACTOR_WIRE_SETS,
    CORE_FEATURE_INDEX,
    CORE_FEATURES,
    CORE_WIDTH,
    ROLE_ROWS,
    SPECIALTY_ROWS,
    TRADE_GROUP_ROWS,
)
from anthropocene_rl.r6.r6_memory import (
    DEFAULT_PREV_ACTION_DIM,
    DEFAULT_PREV_FEEDBACK_DIM,
    ElderMemoryState,
)
from anthropocene_rl.r6.r6_model import (
    ACTOR_AUX_DELTA_DIM,
    AUX_DYNAMICS_CONT_DIM,
    AUX_DYNAMICS_EVENT_DIM,
    ActionLatents,
    ElderActionAdvantageV2,
    ElderActorV2,
    ElderCostCriticsV2,
    ElderTaskCriticV2,
    R6ModelConfig,
)
from anthropocene_rl.r6.r6_normalizer import (
    FeatureSpec,
    R6FeatureNormalizer,
    TransformKind,
    symlog,
)
from anthropocene_rl.r6.r6_ppo import (
    QPropStagePayload,
    R6AttemptPolicyBatch,
    R6PPOConfig,
    update_r6_policy,
)
from anthropocene_rl.r6.r6_privileged import (
    PRIVILEGED_CRITIC_PREFIX,
    PRIVILEGED_LAYOUT_V2,
    assert_actor_batch_isolated,
)
from anthropocene_rl.r6.r6_returns import (
    HORIZON_YEARS,
    SymlogHLGaussSupport,
    compute_continuous_gae,
    continuous_discount,
    discounted_interval_reward,
    hl_gauss_expected_value,
    scale_feasibility_cost,
    scale_settlement_guard_cost,
)
from anthropocene_rl.r6.r6_stability import (
    GTrXLWarrantResult,
    R6StabilityMonitor,
    R6TripwireThresholds,
    TemporalMemoryUtilityResult,
    evaluate_temporal_memory_utility,
    gtrxl_warrant_check,
)
from anthropocene_rl.r6.r6_training import (
    P3CriticWarmupBatch,
    compose_r6_checkpoint,
    run_p3_critic_warmup_gate,
)
from anthropocene_rl.r6.r6_trajectory_data import (
    EPISODE_INDEX_DTYPE,
    SOURCE_TEACHER,
    SequenceChunkSampler,
    TrajectoryShardDataset,
    pack_activities_csr,
    verify_trajectory_shard,
    write_trajectory_shard,
)
from anthropocene_rl.r6.r6_v_fit import (
    GradNormState,
    R6VFitConfig,
    critic_batch_from_sequence_chunk,
    evaluate_r6_critics,
    fit_r6_critics_epoch,
)

_scan: Final[Callable[[Any, str], None]] = cast(Callable[[Any, str], None], _raw_scan)

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_BRIDGE_DLL: Final[Path] = (
    REPO_ROOT
    / "integration"
    / "bin"
    / "Release"
    / "net8.0"
    / "Anthropocene.Model9Bridge.dll"
)
REAL_DIAG_SCHEMA: Final[str] = "elder-r6-live-real-gtrxl-diag-v1"
ProbeArm = Literal["stateless", "option_a1", "option_c1"]

# Six physical indicators tracked in the >8-turn multi-step state-delta probe.
DELTA_PROBE_DIM: Final[int] = 6

_CORE_FLAG_NAMES: Final[frozenset[str]] = frozenset(
    {
        "smooth_calendar_active",
        "has_prev_interval",
        "elapsed_age_flag",
        "is_village",
        "recently_moved",
        "surplus_funded_births",
        "civic_enabled",
        "sanitation_enabled",
        "steward_enabled",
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
        "subsistence_enabled",
        "overuse_fish",
        "overuse_pasture",
        "pasture_enabled",
        "pasture_mode_home",
        "pasture_mode_automatic",
        "pasture_mode_destination",
        "pasture_accept_paid",
        "livestock_enabled",
        "livestock_buy",
        "livestock_sell",
        "livestock_use_traction",
        "expeditions_enabled",
        "expedition_mode_off",
        "expedition_mode_automatic",
        "expedition_mode_target",
        "expedition_allow_scouting",
        "fission_eligible",
        "has_previous",
        "movement_accepted",
        "commitment_active",
    }
)
_CORE_UNIT_NAMES: Final[frozenset[str]] = frozenset(
    {
        "qol",
        "food_needs_met",
        "water_needs_met",
        "clothing_coverage",
        "housing_coverage",
        "plant_food_share",
        "animal_food_share",
        "aquatic_food_share",
        "birth_funding_fraction",
        "pottery_coverage",
        "civic_complexity",
        "civic_coverage",
        "sanitation_coverage",
        "dairy_food_ratio",
        "milking_worker_share",
        "field_operating_fraction",
        "field_land_condition",
        "herd_mean_nutrition",
        "herd_mean_management_fulfillment",
        "realized_specialist_share",
    }
)
_CORE_SIGNED_UNIT_NAMES: Final[frozenset[str]] = frozenset(
    {
        "civic_stratification",
        "last_env_stratification",
    }
)
_CORE_ANGLE_SIN_NAMES: Final[frozenset[str]] = frozenset({"sin_season", "sin_2season"})
_CORE_ANGLE_COS_NAMES: Final[frozenset[str]] = frozenset({"cos_season", "cos_2season"})
_CORE_LOG1P_NAMES: Final[frozenset[str]] = frozenset({"dt_prev_years", "dt_next_years"})


def guard_local_worlds(worlds: Sequence[int], context: str) -> tuple[int, ...]:
    """Validate fitting worlds against AGENTS.md (<=3 local worlds, no sealed/reserved)."""
    if not worlds or len(worlds) > 3:
        raise ValueError(f"{context}: local diagnostic requires 1..3 worlds, got {len(worlds)}")
    clean = tuple(int(w) for w in worlds)
    _scan({"world_seeds": list(clean)}, context)
    require_training_worlds(list(clean), context)
    return clean


def make_live_bridge_config(
    bridge_dll: Path = DEFAULT_BRIDGE_DLL,
    *,
    transport: TransportMode = "binary-v1",
    opening_profile: str = "AnnualLandFoodOpeningConfig",
    episode_horizon_years: float = 1000.0,
    include_privileged: bool = True,
    timeout_s: float = 120.0,
) -> R6BridgeConfig:
    """Create a canonical ``R6BridgeConfig`` targeting the compiled C# bridge DLL."""
    return R6BridgeConfig(
        command=("dotnet", str(bridge_dll)),
        transport=transport,
        opening_profile=opening_profile,
        episode_horizon_years=episode_horizon_years,
        include_privileged=include_privileged,
        cwd=REPO_ROOT,
        timeout_s=timeout_s,
    )


# ---------------------------------------------------------------------------
# 1. Exact Wire-Byte & Latency Metering Bridge Subclass
# ---------------------------------------------------------------------------


class _ByteCountingBinaryStream:
    """Thin BinaryIO proxy counting exact bytes (header vs slab) and frame start timestamps."""

    def __init__(self, raw: BinaryIO) -> None:
        self._raw = raw
        self.bytes_read: int = 0
        self.header_bytes_read: int = 0
        self.slab_bytes_read: int = 0
        self.last_frame_start_ts: float = 0.0

    def fileno(self) -> int:
        return self._raw.fileno()

    def read(self, size: int = -1) -> bytes:
        data = self._raw.read(size)
        n = len(data)
        self.bytes_read += n
        self.slab_bytes_read += n
        return data

    def readline(self, limit: int = -1) -> bytes:
        self.last_frame_start_ts = time.perf_counter()
        data = self._raw.readline(limit)
        n = len(data)
        self.bytes_read += n
        self.header_bytes_read += n
        return data

    def close(self) -> None:
        self._raw.close()


class MeteredR6SimBridge(R6SimBridge):
    """``R6SimBridge`` recording exact per-frame wire bytes (header/slab) and latency."""

    def __init__(self, config: R6BridgeConfig) -> None:
        super().__init__(config)
        self._byte_stream: _ByteCountingBinaryStream | None = None
        self.reset_bytes: int = 0
        self.reset_header_bytes: int = 0
        self.reset_slab_bytes: int = 0
        self.reset_latency_ms: float = 0.0
        self.reset_decode_ms: float = 0.0
        self.step_bytes: list[int] = []
        self.step_header_bytes: list[int] = []
        self.step_slab_bytes: list[int] = []
        self.step_latencies_ms: list[float] = []
        self.step_decode_ms: list[float] = []

    def __enter__(self) -> MeteredR6SimBridge:
        self.start()
        return self

    def start(self) -> None:
        super().start()
        assert self._proc is not None and self._proc.stdout is not None
        if not isinstance(self._proc.stdout, _ByteCountingBinaryStream):
            self._byte_stream = _ByteCountingBinaryStream(cast(BinaryIO, self._proc.stdout))
            cast(Any, self._proc).stdout = self._byte_stream

    @property
    def total_bytes_read(self) -> int:
        return 0 if self._byte_stream is None else self._byte_stream.bytes_read

    @property
    def total_header_bytes_read(self) -> int:
        return 0 if self._byte_stream is None else self._byte_stream.header_bytes_read

    @property
    def total_slab_bytes_read(self) -> int:
        return 0 if self._byte_stream is None else self._byte_stream.slab_bytes_read

    def reset(self, options: R6ResetOptions) -> R6StepResponse:
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        before = self.total_bytes_read
        before_hdr = self.total_header_bytes_read
        before_slab = self.total_slab_bytes_read
        t0 = time.perf_counter()
        resp = super().reset(options)
        t1 = time.perf_counter()
        self.reset_latency_ms = (t1 - t0) * 1000.0
        self.reset_decode_ms = (
            (t1 - self._byte_stream.last_frame_start_ts) * 1000.0
            if self._byte_stream is not None and self._byte_stream.last_frame_start_ts > 0.0
            else 0.0
        )
        self.reset_bytes = self.total_bytes_read - before
        self.reset_header_bytes = self.total_header_bytes_read - before_hdr
        self.reset_slab_bytes = self.total_slab_bytes_read - before_slab
        return resp

    def step_labor(
        self,
        directives: Mapping[int, Mapping[str, Any]],
        *,
        decision_idx: int | None = None,
        stream_idx: int | None = None,
    ) -> R6StepResponse:
        before = self.total_bytes_read
        before_hdr = self.total_header_bytes_read
        before_slab = self.total_slab_bytes_read
        t0 = time.perf_counter()
        resp = super().step_labor(directives, decision_idx=decision_idx, stream_idx=stream_idx)
        t1 = time.perf_counter()
        self.step_latencies_ms.append((t1 - t0) * 1000.0)
        self.step_decode_ms.append(
            (t1 - self._byte_stream.last_frame_start_ts) * 1000.0
            if self._byte_stream is not None and self._byte_stream.last_frame_start_ts > 0.0
            else 0.0
        )
        self.step_bytes.append(self.total_bytes_read - before)
        self.step_header_bytes.append(self.total_header_bytes_read - before_hdr)
        self.step_slab_bytes.append(self.total_slab_bytes_read - before_slab)
        return resp


# ---------------------------------------------------------------------------
# 2. Live Observation / Mask Conversion & Thriving Multi-Policy Directives
# ---------------------------------------------------------------------------


def extract_season_phase_from_core(core: NDArray[Any]) -> float:
    """Recover canonical ``season_phase in [0, 1)`` purely from ``village_core`` harmonics."""
    sin_s = float(core[CORE_FEATURE_INDEX["sin_season"]])
    cos_s = float(core[CORE_FEATURE_INDEX["cos_season"]])
    angle = math.atan2(sin_s, cos_s)
    phase = (angle / (2.0 * math.pi)) % 1.0
    if phase >= 1.0 or phase < 0.0:
        phase = 0.0
    return phase


def extract_observation_action_masks(
    obs: Mapping[str, NDArray[Any]],
) -> dict[str, torch.Tensor]:
    """Derive canonical ``ObservationActionMasks`` tensors from a live C# observation dict."""
    core = obs["village_core"]
    pop = max(0, round(float(core[CORE_FEATURE_INDEX["population"]])))
    scout_pop = max(0, round(float(core[CORE_FEATURE_INDEX["scout_dispatch_population"]])))

    civic_on = bool(float(core[CORE_FEATURE_INDEX["civic_enabled"]]) > 0.5)
    sub_on = bool(float(core[CORE_FEATURE_INDEX["subsistence_enabled"]]) > 0.5)
    pasture_on = bool(float(core[CORE_FEATURE_INDEX["pasture_enabled"]]) > 0.5)
    livestock_on = bool(float(core[CORE_FEATURE_INDEX["livestock_enabled"]]) > 0.5)
    exp_on = bool(float(core[CORE_FEATURE_INDEX["expeditions_enabled"]]) > 0.5)

    mm = obs["movement_mask"].astype(np.bool_)
    rm = obs["region_movement_mask"].astype(np.bool_)

    local_present = obs["local_sites_present"].astype(np.bool_)
    local_mask_np = np.zeros(7, dtype=np.bool_)
    n_loc = min(7, len(mm) - 1, len(local_present))
    if n_loc > 0:
        local_mask_np[:n_loc] = mm[1 : 1 + n_loc] & local_present[:n_loc]

    reg_present = obs["regional_prospects_present"].astype(np.bool_)
    reg_mask_np = np.zeros(12, dtype=np.bool_)
    n_reg = min(12, max(0, len(rm) - 2), len(reg_present))
    if n_reg > 0:
        reg_mask_np[:n_reg] = rm[2 : 2 + n_reg] & reg_present[:n_reg]

    move_mode_np = np.array(
        [
            True,  # Stay (-1) always legal
            bool(local_mask_np.any()),
            bool(reg_mask_np.any()),
            bool(len(rm) > 1 and rm[1]),
        ],
        dtype=np.bool_,
    )

    fish_present = obs["fishing_grounds_present"].astype(np.bool_)
    fish_suitable = obs["fishing_grounds"][:, 12] > 0.5
    weir_mask_np = np.zeros(9, dtype=np.bool_)
    weir_mask_np[:8] = fish_present & fish_suitable
    weir_mask_np[8] = True  # WEIR_TARGET_NONE

    irrig_present = obs["irrigation_candidates_present"].astype(np.bool_)
    irrig_mask_np = np.zeros(8, dtype=np.bool_)
    irrig_mask_np[:7] = irrig_present
    irrig_mask_np[7] = True  # IRRIGATION_TARGET_NONE

    pasture_dest_np = obs["pasture_candidates_present"].astype(np.bool_)
    exp_present = obs["expedition_sites_present"].astype(np.bool_)
    exp_legal = obs["expedition_sites"][:, 9] > 0.5
    exp_site_np = exp_present & exp_legal

    trade_group_np = obs["trade_groups_present"].astype(np.bool_)
    spec_mask_np = obs["specialties_present"].astype(np.bool_).copy()
    spec_mask_np[0] = True  # idle always legal

    act_mask_np = (
        obs["activities_present"].reshape(ROLE_ROWS, ACTIVITY_ROWS).astype(np.bool_).copy()
    )
    act_mask_np[:, 0] = True  # idle reference gauge always legal

    return {
        "movement_mode_mask": torch.from_numpy(move_mode_np),
        "fission_policy_mask": torch.ones((3,), dtype=torch.bool),
        "civic_enabled": torch.tensor(civic_on, dtype=torch.bool),
        "subsistence_enabled": torch.tensor(sub_on, dtype=torch.bool),
        "pasture_enabled": torch.tensor(pasture_on, dtype=torch.bool),
        "livestock_enabled": torch.tensor(livestock_on, dtype=torch.bool),
        "expeditions_enabled": torch.tensor(exp_on, dtype=torch.bool),
        "scouting_enabled": torch.tensor(exp_on, dtype=torch.bool),
        "clothing_protection_enabled": torch.tensor(pop > 0, dtype=torch.bool),
        "local_site_mask": torch.from_numpy(local_mask_np),
        "regional_mask": torch.from_numpy(reg_mask_np),
        "weir_target_mask": torch.from_numpy(weir_mask_np),
        "irrigation_target_mask": torch.from_numpy(irrig_mask_np),
        "pasture_destination_mask": torch.from_numpy(pasture_dest_np),
        "expedition_site_mask": torch.from_numpy(exp_site_np),
        "livestock_species_mask": torch.ones((6,), dtype=torch.bool),
        "trade_eligible": torch.tensor(bool(trade_group_np.any()), dtype=torch.bool),
        "trade_group_mask": torch.from_numpy(trade_group_np),
        "specialty_mask": torch.from_numpy(spec_mask_np),
        "activity_mask": torch.from_numpy(act_mask_np),
        "population": torch.tensor(pop, dtype=torch.int64),
        "scout_dispatch_population": torch.tensor(scout_pop, dtype=torch.int64),
    }


def obs_np_to_tensors(
    obs: Mapping[str, NDArray[Any]],
    *,
    privileged: Mapping[str, NDArray[Any]] | None = None,
    normalizer: R6FeatureNormalizer | None = None,
    unsqueeze_batch: bool = True,
) -> dict[str, torch.Tensor]:
    """Convert raw C# numpy observation (and optional privileged) dicts to model tensors."""
    assert_actor_batch_isolated(obs)
    out: dict[str, torch.Tensor] = {}

    def _add_dict(src: Mapping[str, NDArray[Any]]) -> None:
        for key, arr in src.items():
            if key.endswith(("_present", "_mask")):
                t = torch.from_numpy(np.asarray(arr, dtype=np.bool_).copy())
            else:
                if normalizer is not None and key in normalizer.manifest.family_specs:
                    present_arr = src.get(f"{key}_present")
                    present_b = (
                        None
                        if present_arr is None or key == "village_core"
                        else np.asarray(present_arr, dtype=np.bool_)
                    )
                    t, _ = normalizer.transform_family(key, arr, present=present_b)
                else:
                    t = torch.from_numpy(np.asarray(arr, dtype=np.float32).copy())
            if key == "activities" and t.ndim == 2 and t.shape[0] == ROLE_ROWS * ACTIVITY_ROWS:
                t = t.reshape(ROLE_ROWS, ACTIVITY_ROWS, ACTIVITY_FEATURE_WIDTH)
            elif key == "activities_present" and t.ndim == 1 and t.shape[0] == (
                ROLE_ROWS * ACTIVITY_ROWS
            ):
                t = t.reshape(ROLE_ROWS, ACTIVITY_ROWS)
            out[key] = t.unsqueeze(0) if unsqueeze_batch else t

    _add_dict(obs)
    if privileged is not None:
        _add_dict(privileged)
    return out


def build_thriving_directive(
    obs: Mapping[str, NDArray[Any]],
    *,
    policy_variant: int = 0,
    step_idx: int = 0,
    allow_scouting: bool | None = None,
) -> tuple[dict[str, Any], NDArray[np.float64], NDArray[np.bool_]]:
    """Build a legal, surviving ``ElderDirective`` v13 dict with policy-regime diversity."""
    spec_present = obs["specialties_present"].astype(np.bool_)
    act_present = obs["activities_present"].reshape(ROLE_ROWS, ACTIVITY_ROWS).astype(np.bool_)

    # Four distinct legal labor/governance regimes that keep settlements alive & growing.
    variant = policy_variant % 4
    if variant == 0:
        # Food-growth + active scouting
        role_weights = {
            0: 0.02, 1: 0.42, 2: 0.48, 3: 0.22, 4: 0.26,
            5: 0.08, 6: 0.05, 7: 0.05, 8: 0.06, 9: 0.04,
            10: 0.08, 11: 0.06, 12: 0.04, 13: 0.04, 14: 0.05,
        }
        civic_focus = 0
        fission_policy = 0
        pasture_mode = 1
        exp_mode = 1
        default_scouting = True
    elif variant == 1:
        # Balanced craft/housing + subsistence
        role_weights = {
            0: 0.03, 1: 0.30, 2: 0.38, 3: 0.18, 4: 0.20,
            5: 0.14, 6: 0.09, 7: 0.08, 8: 0.10, 9: 0.07,
            10: 0.14, 11: 0.09, 12: 0.06, 13: 0.05, 14: 0.07,
        }
        civic_focus = 1
        fission_policy = 1
        pasture_mode = 0
        exp_mode = 0
        default_scouting = (step_idx % 2 == 0)
    elif variant == 2:
        # Seasonal oscillation + trade/pasture active
        seasonal_boost = 0.10 if (step_idx % 4) in (0, 1) else -0.05
        role_weights = {
            0: 0.04, 1: 0.34 + seasonal_boost, 2: 0.40, 3: 0.28, 4: 0.22,
            5: 0.10, 6: 0.06, 7: 0.07, 8: 0.08, 9: 0.05,
            10: 0.10, 11: 0.07, 12: 0.05, 13: 0.04, 14: 0.06,
        }
        civic_focus = 2
        fission_policy = 2
        pasture_mode = 1
        exp_mode = 1
        default_scouting = (step_idx % 3 != 0)
    else:
        # High-gatherer + field expansion + scouting
        role_weights = {
            0: 0.01, 1: 0.50, 2: 0.44, 3: 0.16, 4: 0.24,
            5: 0.06, 6: 0.05, 7: 0.04, 8: 0.05, 9: 0.03,
            10: 0.07, 11: 0.05, 12: 0.03, 13: 0.03, 14: 0.04,
        }
        civic_focus = 0
        fission_policy = 0
        pasture_mode = 0
        exp_mode = 1
        default_scouting = True

    spec = np.zeros(SPECIALTY_ROWS, dtype=np.float64)
    for idx in range(SPECIALTY_ROWS):
        if spec_present[idx]:
            spec[idx] = max(1e-4, role_weights.get(idx, 0.02))
    spec /= float(spec.sum())

    act = np.zeros((ROLE_ROWS, ACTIVITY_ROWS), dtype=np.float64)
    for role in range(ROLE_ROWS):
        legal = np.flatnonzero(act_present[role])
        if len(legal) == 0:
            act[role, 0] = 1.0
        else:
            w = np.zeros(len(legal), dtype=np.float64)
            for j, a_idx in enumerate(legal):
                if a_idx == 0:
                    w[j] = 0.05
                elif a_idx in (1, 5, 7, 9):
                    w[j] = 1.0
                elif a_idx in (6, 8, 10):
                    w[j] = 0.30 if variant == 3 else 0.20
                else:
                    w[j] = 0.45 if variant == 1 else 0.35
            act[role, legal] = w / float(w.sum())

    scouting_flag = default_scouting if allow_scouting is None else bool(allow_scouting)
    core = obs["village_core"]
    max_crew_cap = float(core[CORE_FEATURE_INDEX["max_expedition_crew_cap"]])
    if not math.isfinite(max_crew_cap) or max_crew_cap <= 0.0:
        max_crew_cap = 25.0

    directive = encode_directive_v13(
        {
            "movement_mode": 0,
            "local_site_ptr": 0,
            "regional_ptr": 0,
            "fission_policy": fission_policy,
            "immigration_policy": variant % 3,
            "civic_focus": civic_focus,
            "fish_home_percent": 0.70,
            "pasture_home_percent": 0.70,
            "subsistence_overuse_fish": False,
            "subsistence_overuse_pasture": False,
            "pasture_mode": pasture_mode,
            "pasture_destination_row": 0,
            "pasture_away_percent": 0.25 if pasture_mode != 0 else 0.0,
            "pasture_accept_paid": pasture_mode != 0,
            "pasture_max_price": 1.0 if pasture_mode != 0 else 0.0,
            "livestock_buy": False,
            "livestock_sell": False,
            "livestock_use_traction": True,
            "livestock_species_index": 3,
            "livestock_target_animals": 0.0,
            "livestock_max_sale_percent": 0.0,
            "livestock_min_price": 0.0,
            "livestock_max_price": 0.0,
            "livestock_savings_fraction": 0.05 if variant == 1 else 0.0,
            "expedition_mode": exp_mode,
            "expedition_site_row": 0,
            "expedition_max_crew_fraction": 0.40 if exp_mode != 0 else 0.0,
            "allow_scouting": scouting_flag,
            "weir_target_row": 8,
            "irrigation_target_row": 7,
            "protected_clothing_fraction": 0.20 if variant == 1 else 0.0,
            "trade_gate": [2] * TRADE_GROUP_ROWS,
            "trade_value": [1.0] * TRADE_GROUP_ROWS,
            "trade_export_share": 0.15 if variant == 2 else 0.0,
            "labor_specialty_allocation": spec,
            "labor_activity_allocation": act,
        },
        max_expedition_crew_cap=max_crew_cap,
    )
    return directive, spec, spec_present


# ---------------------------------------------------------------------------
# 3. Live World Collection, Telemetry & Shard Export
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApportionmentCheckRecord:
    """One live C# <-> Python ``ScoutDispatchPopulation`` apportionment parity check."""

    world_seed: int
    step_idx: int
    camp_id: int
    population: int
    scout_dispatch_population: int
    allow_scouting: bool
    cs_counts: tuple[int, ...]
    py_counts: tuple[int, ...]
    matched: bool
    fallback_flag: float


@dataclass(frozen=True)
class StepTelemetryRecord:
    """Committed step-level SmoothCalendar & transport telemetry."""

    step_idx: int
    turn: int
    world_days: float
    dt_prev_years: float
    dt_next_years: float
    cumulative_episode_years: float
    season: int
    season_phase: float
    smooth_calendar_active: bool
    horizon_truncated: bool
    fingerprint: str
    active_count: int
    dormant_count: int


@dataclass(frozen=True)
class LiveCampStep:
    """One recorded camp decision boundary from a live C# bridge rollout."""

    turn_idx: int
    decision_idx: int
    world_days: float
    dt_prev_years: float
    dt_next_years: float
    season: int
    season_phase: float
    cumulative_episode_years: float
    episode_start: bool
    terminated: bool
    horizon_truncated: bool
    is_dormant: bool
    population: int
    qol: float
    reward_welfare: float
    executed_action_summary: NDArray[np.float32]  # [64]
    observation: Mapping[str, NDArray[Any]] | None
    privileged: Mapping[str, NDArray[Any]] | None


@dataclass(frozen=True)
class LiveCampEpisode:
    """Contiguous per-camp trajectory collected from a real C# bridge rollout."""

    world_seed: int
    policy_variant: int
    camp_id: int
    parent_camp_id: int
    steps: tuple[LiveCampStep, ...]

    @property
    def length(self) -> int:
        return len(self.steps)


@dataclass(frozen=True)
class LiveWorldCollection:
    """All episodes, telemetry, wire stats, and apportionment audits from one world."""

    world_seed: int
    opening_profile: str
    transport: TransportMode
    reset_bytes: int
    reset_latency_ms: float
    step_bytes: tuple[int, ...]
    step_latencies_ms: tuple[float, ...]
    episodes: tuple[LiveCampEpisode, ...]
    apportionment_checks: tuple[ApportionmentCheckRecord, ...]
    step_telemetry: tuple[StepTelemetryRecord, ...]
    responses_first_rollout: tuple[R6StepResponse, ...]
    step_header_bytes: tuple[int, ...] = ()
    step_slab_bytes: tuple[int, ...] = ()
    step_decode_ms: tuple[float, ...] = ()


def collect_live_world_trajectories(
    world_seed: int,
    *,
    bridge_dll: Path = DEFAULT_BRIDGE_DLL,
    transport: TransportMode = "binary-v1",
    opening_profile: str = "AnnualLandFoodOpeningConfig",
    players: int = 4,
    opening_turns: int = 12,
    num_turns: int = 30,
    policy_variants: Sequence[int] = (0,),
    episode_horizon_years: float = 1000.0,
    keep_first_rollout_responses: bool = False,
    post_collect_fn: Callable[[MeteredR6SimBridge, str, tuple[LiveCampEpisode, ...]], None]
    | None = None,
) -> LiveWorldCollection:
    """Collect real contiguous trajectories across one or more forked policies on a world."""
    guard_local_worlds((world_seed,), "collect_live_world_trajectories")
    cfg = make_live_bridge_config(
        bridge_dll,
        transport=transport,
        opening_profile=opening_profile,
        episode_horizon_years=episode_horizon_years,
        include_privileged=True,
    )
    all_episodes: list[LiveCampEpisode] = []
    all_apportion: list[ApportionmentCheckRecord] = []
    first_telemetry: list[StepTelemetryRecord] = []
    first_responses: list[R6StepResponse] = []

    with MeteredR6SimBridge(cfg) as bridge:
        bridge.schema()
        reset_opts = R6ResetOptions(
            world_seed=world_seed,
            extra_options={"players": int(players), "openingTurns": int(opening_turns)},
        )
        root_resp = bridge.reset(reset_opts)
        root_fork_id: str | None = None
        if len(policy_variants) > 1 or post_collect_fn is not None:
            root_fork_id, _, _, _ = bridge.fork()

        for v_idx, variant in enumerate(policy_variants):
            if v_idx == 0:
                cur_resp = root_resp
            else:
                assert root_fork_id is not None
                _, _, _, restored = bridge._restore_raw(root_fork_id)
                assert restored is not None
                cur_resp = restored

            if v_idx == 0:
                if keep_first_rollout_responses:
                    first_responses.append(cur_resp)
                first_telemetry.append(
                    StepTelemetryRecord(
                        step_idx=0,
                        turn=cur_resp.turn,
                        world_days=cur_resp.world_days,
                        dt_prev_years=0.0,
                        dt_next_years=cur_resp.next_interval_years,
                        cumulative_episode_years=cur_resp.cumulative_episode_years,
                        season=cur_resp.season,
                        season_phase=cur_resp.season_phase,
                        smooth_calendar_active=cur_resp.smooth_calendar_active,
                        horizon_truncated=cur_resp.horizon_truncated,
                        fingerprint=cur_resp.fingerprint,
                        active_count=len(cur_resp.active_camp_ids),
                        dormant_count=len(cur_resp.dormant_camp_ids),
                    )
                )

            ep_steps: dict[int, list[LiveCampStep]] = {}
            ep_parents: dict[int, int] = {}

            def _record_boundary(
                resp: R6StepResponse,
                decision_idx: int,
                steps_map: dict[int, list[LiveCampStep]],
                parents_map: dict[int, int],
            ) -> None:
                for view in resp.villages:
                    cid = view.camp_id
                    if cid not in steps_map:
                        if view.terminated:
                            continue
                        steps_map[cid] = []
                        parents_map[cid] = view.parent_camp_id
                    is_first_for_camp = len(steps_map[cid]) == 0
                    exec_summary = (
                        decode_executed_action_summary(view.executed_action)
                        .numpy()
                        .astype(np.float32, copy=False)
                    )
                    steps_map[cid].append(
                        LiveCampStep(
                            turn_idx=resp.turn,
                            decision_idx=decision_idx,
                            world_days=resp.world_days,
                            dt_prev_years=0.0 if is_first_for_camp else view.dt_prev_years,
                            dt_next_years=view.dt_next_years,
                            season=resp.season,
                            season_phase=resp.season_phase,
                            cumulative_episode_years=resp.cumulative_episode_years,
                            episode_start=is_first_for_camp,
                            terminated=view.terminated,
                            horizon_truncated=resp.horizon_truncated,
                            is_dormant=view.is_dormant,
                            population=int(view.raw.get("population", 0)),
                            qol=float(view.raw.get("qol", 0.0)),
                            reward_welfare=float(view.reward),
                            executed_action_summary=exec_summary,
                            observation=view.observation,
                            privileged=view.privileged,
                        )
                    )

            _record_boundary(cur_resp, 0, ep_steps, ep_parents)

            for step_i in range(num_turns):
                if not cur_resp.active_camp_ids or cur_resp.horizon_truncated:
                    break
                directives: dict[int, dict[str, Any]] = {}
                pending_checks: dict[
                    int, tuple[int, int, bool, NDArray[np.float64], NDArray[np.bool_]]
                ] = {}
                for cid, view in cur_resp.active_villages.items():
                    assert view.observation is not None
                    d, spec_shares, spec_present = build_thriving_directive(
                        view.observation,
                        policy_variant=variant,
                        step_idx=step_i,
                    )
                    directives[cid] = d
                    core = view.observation["village_core"]
                    pop_i = max(0, round(float(core[CORE_FEATURE_INDEX["population"]])))
                    scout_i = max(
                        0, round(float(core[CORE_FEATURE_INDEX["scout_dispatch_population"]]))
                    )
                    pending_checks[cid] = (
                        pop_i,
                        scout_i,
                        bool(d["allowScouting"]),
                        spec_shares,
                        spec_present,
                    )

                next_resp = bridge.step_labor(directives, decision_idx=step_i)

                for cid, (pop_i, scout_i, allow_sc, req_spec, spec_pres) in pending_checks.items():
                    if cid in next_resp.active_villages:
                        v_next = next_resp.active_villages[cid]
                        assert v_next.observation is not None
                        exec_act = v_next.executed_action
                        shares_used = (
                            np.asarray(exec_act["laborSpecialtyAllocation"], dtype=np.float64)
                            if exec_act is not None and "laborSpecialtyAllocation" in exec_act
                            else req_spec
                        )
                        allow_used = (
                            bool(exec_act.get("allowScouting", allow_sc))
                            if exec_act is not None
                            else allow_sc
                        )
                        cs_counts = np.round(v_next.observation["specialties"][:, 18]).astype(
                            np.int64
                        )
                        py_counts = apportion_largest_remainder_torch(
                            torch.tensor(shares_used, dtype=torch.float64),
                            pop_i,
                            allow_scouting=allow_used,
                            scout_dispatch_population=scout_i,
                            legal_mask=torch.tensor(spec_pres, dtype=torch.bool),
                        ).numpy()
                        fb_flag = float(v_next.observation["specialties"][0, 23])
                        all_apportion.append(
                            ApportionmentCheckRecord(
                                world_seed=world_seed,
                                step_idx=step_i,
                                camp_id=cid,
                                population=pop_i,
                                scout_dispatch_population=scout_i,
                                allow_scouting=allow_used,
                                cs_counts=tuple(int(x) for x in cs_counts.tolist()),
                                py_counts=tuple(int(x) for x in py_counts.tolist()),
                                matched=bool(np.array_equal(cs_counts, py_counts)),
                                fallback_flag=fb_flag,
                            )
                        )

                _record_boundary(next_resp, step_i + 1, ep_steps, ep_parents)

                if v_idx == 0:
                    if keep_first_rollout_responses:
                        first_responses.append(next_resp)
                    dt_prev_step = 0.0
                    for v_view in next_resp.villages:
                        if not v_view.is_zero_time_retry and v_view.dt_prev_years > 0.0:
                            dt_prev_step = v_view.dt_prev_years
                            break
                    first_telemetry.append(
                        StepTelemetryRecord(
                            step_idx=step_i + 1,
                            turn=next_resp.turn,
                            world_days=next_resp.world_days,
                            dt_prev_years=dt_prev_step,
                            dt_next_years=next_resp.next_interval_years,
                            cumulative_episode_years=next_resp.cumulative_episode_years,
                            season=next_resp.season,
                            season_phase=next_resp.season_phase,
                            smooth_calendar_active=next_resp.smooth_calendar_active,
                            horizon_truncated=next_resp.horizon_truncated,
                            fingerprint=next_resp.fingerprint,
                            active_count=len(next_resp.active_camp_ids),
                            dormant_count=len(next_resp.dormant_camp_ids),
                        )
                    )
                cur_resp = next_resp

            for cid in sorted(ep_steps):
                steps_list = ep_steps[cid]
                if steps_list:
                    all_episodes.append(
                        LiveCampEpisode(
                            world_seed=world_seed,
                            policy_variant=variant,
                            camp_id=cid,
                            parent_camp_id=ep_parents[cid],
                            steps=tuple(steps_list),
                        )
                    )

        collection = LiveWorldCollection(
            world_seed=world_seed,
            opening_profile=opening_profile,
            transport=transport,
            reset_bytes=bridge.reset_bytes,
            reset_latency_ms=bridge.reset_latency_ms,
            step_bytes=tuple(bridge.step_bytes),
            step_latencies_ms=tuple(bridge.step_latencies_ms),
            episodes=tuple(all_episodes),
            apportionment_checks=tuple(all_apportion),
            step_telemetry=tuple(first_telemetry),
            responses_first_rollout=tuple(first_responses),
            step_header_bytes=tuple(bridge.step_header_bytes),
            step_slab_bytes=tuple(bridge.step_slab_bytes),
            step_decode_ms=tuple(bridge.step_decode_ms),
        )
        if post_collect_fn is not None:
            assert root_fork_id is not None
            post_collect_fn(bridge, root_fork_id, collection.episodes)
        return collection


# ---------------------------------------------------------------------------
# 4. P0 Physical Normalizer Specs & Verified Trajectory Shard Writer
# ---------------------------------------------------------------------------


def build_live_normalizer_specs() -> dict[str, tuple[FeatureSpec, ...]]:
    """Build declared physical-scale ``FeatureSpec`` definitions for all live wire families."""
    core_specs: list[FeatureSpec] = []
    for name in CORE_FEATURES:
        kind: TransformKind
        if name in _CORE_FLAG_NAMES:
            kind = "flag"
        elif name in _CORE_UNIT_NAMES:
            kind = "unit"
        elif name in _CORE_SIGNED_UNIT_NAMES:
            kind = "signed_unit"
        elif name in _CORE_ANGLE_SIN_NAMES:
            kind = "angle_sin"
        elif name in _CORE_ANGLE_COS_NAMES:
            kind = "angle_cos"
        elif name in _CORE_LOG1P_NAMES:
            kind = "log1p"
        else:
            kind = "symlog"
        core_specs.append(FeatureSpec(name=name, transform=kind))

    specs: dict[str, tuple[FeatureSpec, ...]] = {"village_core": tuple(core_specs)}
    for wire_set in ACTOR_WIRE_SETS:
        specs[wire_set.name] = tuple(
            FeatureSpec(name=f"{wire_set.name}_{i}", transform="symlog")
            for i in range(wire_set.width)
        )
    specs["resources_history"] = tuple(
        FeatureSpec(name=f"res_hist_{i}", transform="symlog") for i in range(6)
    )
    for fam in PRIVILEGED_LAYOUT_V2.families:
        key = f"{PRIVILEGED_CRITIC_PREFIX}{fam.name}"
        specs[key] = tuple(
            FeatureSpec(name=f"{fam.name}_{feat}", transform="symlog") for feat in fam.features
        )
    return specs


def fit_live_normalizer_on_episodes(
    episodes: Sequence[LiveCampEpisode],
    *,
    fit_worlds: Sequence[int],
) -> tuple[R6FeatureNormalizer, dict[str, float]]:
    """Fit ``R6FeatureNormalizer`` on real collected episodes and audit 0.0% rail clipping."""
    worlds_checked = guard_local_worlds(fit_worlds, "fit_live_normalizer_on_episodes")
    specs = build_live_normalizer_specs()

    active_steps = [
        st
        for ep in episodes
        for st in ep.steps
        if (not st.is_dormant and not st.terminated and st.observation is not None)
    ]
    if not active_steps:
        raise ValueError("fit_live_normalizer_on_episodes requires at least one active step")

    family_arrays: dict[str, NDArray[np.float32]] = {}
    family_present: dict[str, NDArray[np.bool_]] = {}

    for fam_name in specs:
        if fam_name.startswith(PRIVILEGED_CRITIC_PREFIX):
            arrs = [
                np.asarray(st.privileged[fam_name], dtype=np.float32)
                for st in active_steps
                if st.privileged is not None and fam_name in st.privileged
            ]
            pres = [
                np.asarray(st.privileged[f"{fam_name}_present"], dtype=np.bool_)
                for st in active_steps
                if st.privileged is not None and f"{fam_name}_present" in st.privileged
            ]
            family_arrays[fam_name] = np.stack(arrs, axis=0)
            family_present[fam_name] = np.stack(pres, axis=0)
        elif fam_name == "village_core":
            arrs = [
                np.asarray(st.observation["village_core"], dtype=np.float32)
                for st in active_steps
                if st.observation is not None
            ]
            family_arrays[fam_name] = np.stack(arrs, axis=0)
        elif fam_name == "resources_history":
            arrs = [
                np.asarray(st.observation["resources_history"], dtype=np.float32)
                for st in active_steps
                if st.observation is not None
            ]
            family_arrays[fam_name] = np.stack(arrs, axis=0)
        else:
            arrs = [
                np.asarray(st.observation[fam_name], dtype=np.float32)
                for st in active_steps
                if st.observation is not None
            ]
            pres = [
                np.asarray(st.observation[f"{fam_name}_present"], dtype=np.bool_)
                for st in active_steps
                if st.observation is not None
            ]
            family_arrays[fam_name] = np.stack(arrs, axis=0)
            family_present[fam_name] = np.stack(pres, axis=0)

    normalizer = R6FeatureNormalizer.fit(
        specs,
        family_arrays,
        family_present=family_present,
        fit_worlds=worlds_checked,
    )
    clip_audit = normalizer.audit_rail_clipping(family_arrays, family_present=family_present)
    return normalizer, clip_audit


def write_live_episodes_to_shard(
    shard_dir: Path,
    episodes: Sequence[LiveCampEpisode],
    *,
    normalizer: R6FeatureNormalizer | None = None,
    opening_profile: str = "AnnualLandFoodOpeningConfig",
) -> dict[str, Any]:
    """Write real contiguous episodes into a verified ``model9-r6-trajectory-shard-v1`` dir."""
    valid_eps = [ep for ep in episodes if ep.length >= 2]
    if not valid_eps:
        raise ValueError("write_live_episodes_to_shard requires episodes with length >= 2")

    world_seeds = sorted({ep.world_seed for ep in valid_eps})
    guard_local_worlds(world_seeds, "write_live_episodes_to_shard")

    total_steps = sum(ep.length for ep in valid_eps)
    ep_index = np.zeros((len(valid_eps),), dtype=EPISODE_INDEX_DTYPE)

    step_turn = np.zeros(total_steps, dtype=np.int32)
    step_dec = np.zeros(total_steps, dtype=np.int32)
    step_dt_prev = np.zeros(total_steps, dtype=np.float32)
    step_dt_next = np.zeros(total_steps, dtype=np.float32)
    step_season = np.zeros(total_steps, dtype=np.int32)
    step_phase = np.zeros(total_steps, dtype=np.float32)
    step_days = np.zeros(total_steps, dtype=np.float64)
    step_cum_y = np.zeros(total_steps, dtype=np.float64)
    step_ep_start = np.zeros(total_steps, dtype=np.bool_)
    step_term = np.zeros(total_steps, dtype=np.bool_)
    step_trunc = np.zeros(total_steps, dtype=np.bool_)
    step_retry = np.zeros(total_steps, dtype=np.bool_)
    step_dorm = np.zeros(total_steps, dtype=np.bool_)
    step_lv_actor = np.zeros(total_steps, dtype=np.bool_)
    step_lv_critic = np.zeros(total_steps, dtype=np.bool_)

    # Dense buffers for CSR activities + all wire actor & Privileged v2 families.
    act_feats_dense = np.zeros(
        (total_steps, ROLE_ROWS, ACTIVITY_ROWS, ACTIVITY_FEATURE_WIDTH), dtype=np.float32
    )
    act_pres_dense = np.zeros((total_steps, ROLE_ROWS, ACTIVITY_ROWS), dtype=np.bool_)

    payload_arrays: dict[str, NDArray[Any]] = {
        "village_core": np.zeros((total_steps, CORE_WIDTH), dtype=np.float32),
        "resources_history": np.zeros((total_steps, 28, 6), dtype=np.float32),
        "rewards_qol": np.zeros((total_steps,), dtype=np.float32),
        "rewards_pop": np.zeros((total_steps,), dtype=np.float32),
        "costs_feas": np.zeros((total_steps,), dtype=np.float32),
        "costs_guard": np.zeros((total_steps,), dtype=np.float32),
        "prev_executed_action": np.zeros((total_steps, DEFAULT_PREV_ACTION_DIM), dtype=np.float32),
        "prev_feedback": np.zeros((total_steps, DEFAULT_PREV_FEEDBACK_DIM), dtype=np.float32),
        "executed_action_summary": np.zeros(
            (total_steps, DEFAULT_PREV_ACTION_DIM), dtype=np.float32
        ),
        "aux_dynamics_cont_targets": np.zeros(
            (total_steps, AUX_DYNAMICS_CONT_DIM), dtype=np.float32
        ),
        "aux_dynamics_event_targets": np.zeros(
            (total_steps, AUX_DYNAMICS_EVENT_DIM), dtype=np.float32
        ),
    }

    non_local_sets = [s for s in ACTOR_WIRE_SETS if s.name != "activities"]
    for spec in non_local_sets:
        payload_arrays[spec.name] = np.zeros(
            (total_steps, spec.max_rows, spec.width), dtype=np.float32
        )
        payload_arrays[f"{spec.name}_present"] = np.zeros(
            (total_steps, spec.max_rows), dtype=np.bool_
        )
    for fam in PRIVILEGED_LAYOUT_V2.families:
        key = f"{PRIVILEGED_CRITIC_PREFIX}{fam.name}"
        payload_arrays[key] = np.zeros((total_steps, fam.rows, fam.width), dtype=np.float32)
        payload_arrays[f"{key}_present"] = np.zeros((total_steps, fam.rows), dtype=np.bool_)

    def _maybe_norm(
        fam: str, arr: NDArray[Any], present: NDArray[np.bool_] | None = None
    ) -> NDArray[np.float32]:
        if normalizer is not None and fam in normalizer.manifest.family_specs:
            t, _ = normalizer.transform_family(fam, arr, present=present)
            return t.numpy().astype(np.float32, copy=False)
        return np.asarray(arr, dtype=np.float32)

    cursor = 0
    for ep_i, ep in enumerate(valid_eps):
        ep_len = ep.length
        ep_index[ep_i]["ep_start"] = cursor
        ep_index[ep_i]["ep_len"] = ep_len
        ep_index[ep_i]["world_seed"] = ep.world_seed
        ep_index[ep_i]["camp_id"] = ep.camp_id
        ep_index[ep_i]["parent_camp_id"] = ep.parent_camp_id
        ep_index[ep_i]["branch_id_hash"] = np.uint64(ep.policy_variant)
        ep_index[ep_i]["parent_branch_id_hash"] = np.uint64(0)
        ep_index[ep_i]["fork_decision_idx"] = -1
        ep_index[ep_i]["source_type"] = SOURCE_TEACHER
        ep_index[ep_i]["continuation_policy_id"] = 0
        ep_index[ep_i]["background_policy_id"] = 0
        ep_index[ep_i]["split_world_id"] = ep.world_seed

        prev_exec = np.zeros((DEFAULT_PREV_ACTION_DIM,), dtype=np.float32)
        for local_t, st in enumerate(ep.steps):
            row = cursor + local_t
            step_turn[row] = st.turn_idx
            step_dec[row] = st.decision_idx
            step_dt_prev[row] = st.dt_prev_years
            step_dt_next[row] = st.dt_next_years
            step_season[row] = st.season
            step_phase[row] = st.season_phase
            step_days[row] = st.world_days
            step_cum_y[row] = st.cumulative_episode_years
            step_ep_start[row] = local_t == 0
            step_term[row] = st.terminated
            step_trunc[row] = st.horizon_truncated
            step_retry[row] = False
            step_dorm[row] = st.is_dormant
            active = (not st.is_dormant) and (not st.terminated) and (st.observation is not None)
            step_lv_actor[row] = active
            step_lv_critic[row] = active

            # Continuous-time interval rewards (SmoothCalendar-invariant float64 -> float32).
            qol_rate = max(0.0, float(st.qol))
            pop_rate = max(0.0, float(st.population)) / 24.0
            r_qol = discounted_interval_reward(
                qol_rate, max(0.0, st.dt_next_years), horizon_years=HORIZON_YEARS
            )
            r_pop = discounted_interval_reward(
                pop_rate, max(0.0, st.dt_next_years), horizon_years=HORIZON_YEARS
            )
            payload_arrays["rewards_qol"][row] = np.float32(r_qol)
            payload_arrays["rewards_pop"][row] = np.float32(r_pop)
            payload_arrays["costs_feas"][row] = np.float32(
                scale_feasibility_cost(0.0, max(0.0, st.dt_next_years))
            )
            payload_arrays["costs_guard"][row] = np.float32(
                scale_settlement_guard_cost(
                    0.0,
                    max(0.0, st.dt_next_years),
                    is_dormant=st.is_dormant,
                    age_years=max(0.0, st.cumulative_episode_years),
                )
            )
            payload_arrays["prev_executed_action"][row] = prev_exec
            payload_arrays["executed_action_summary"][row] = st.executed_action_summary
            prev_exec = st.executed_action_summary

            if active and st.observation is not None:
                obs = st.observation
                payload_arrays["village_core"][row] = _maybe_norm(
                    "village_core", obs["village_core"]
                )
                payload_arrays["resources_history"][row] = _maybe_norm(
                    "resources_history", obs["resources_history"]
                )
                for spec in non_local_sets:
                    pres = obs[f"{spec.name}_present"].astype(np.bool_)
                    payload_arrays[spec.name][row] = _maybe_norm(spec.name, obs[spec.name], pres)
                    payload_arrays[f"{spec.name}_present"][row] = pres

                raw_act_pres = obs["activities_present"].astype(np.bool_)
                norm_act = _maybe_norm("activities", obs["activities"], raw_act_pres)
                act_feats_dense[row] = norm_act.reshape(
                    ROLE_ROWS, ACTIVITY_ROWS, ACTIVITY_FEATURE_WIDTH
                )
                act_pres_dense[row] = raw_act_pres.reshape(ROLE_ROWS, ACTIVITY_ROWS)

                if st.privileged is not None:
                    for fam in PRIVILEGED_LAYOUT_V2.families:
                        key = f"{PRIVILEGED_CRITIC_PREFIX}{fam.name}"
                        p_pres = st.privileged[f"{key}_present"].astype(np.bool_)
                        payload_arrays[key][row] = _maybe_norm(key, st.privileged[key], p_pres)
                        payload_arrays[f"{key}_present"][row] = p_pres

                # Real next-step physical dynamics targets (32 continuous + 12 binary events).
                if local_t + 1 < ep_len:
                    nxt = ep.steps[local_t + 1]
                    if nxt.observation is not None:
                        delta32 = (
                            nxt.observation["village_core"][:AUX_DYNAMICS_CONT_DIM]
                            - obs["village_core"][:AUX_DYNAMICS_CONT_DIM]
                        )
                        payload_arrays["aux_dynamics_cont_targets"][row] = np.asarray(
                            symlog(delta32), dtype=np.float32
                        )
                        c_now = obs["village_core"]
                        c_nxt = nxt.observation["village_core"]
                        events = np.array(
                            [
                                float(nxt.population > st.population),
                                float(nxt.population < st.population),
                                float(nxt.qol > st.qol + 1e-4),
                                float(nxt.reward_welfare > st.reward_welfare),
                                float(
                                    c_nxt[CORE_FEATURE_INDEX["food_reserve_years"]]
                                    > c_now[CORE_FEATURE_INDEX["food_reserve_years"]]
                                ),
                                float(
                                    c_nxt[CORE_FEATURE_INDEX["food_needs_met"]] >= 0.95
                                ),
                                float(
                                    c_nxt[CORE_FEATURE_INDEX["clothing_coverage"]]
                                    > c_now[CORE_FEATURE_INDEX["clothing_coverage"]]
                                ),
                                float(
                                    c_nxt[CORE_FEATURE_INDEX["housing_coverage"]]
                                    > c_now[CORE_FEATURE_INDEX["housing_coverage"]]
                                ),
                                float(
                                    c_nxt[CORE_FEATURE_INDEX["field_capital"]]
                                    > c_now[CORE_FEATURE_INDEX["field_capital"]]
                                ),
                                float(
                                    c_nxt[CORE_FEATURE_INDEX["herd_total_animals"]]
                                    > c_now[CORE_FEATURE_INDEX["herd_total_animals"]]
                                ),
                                float(
                                    c_nxt[CORE_FEATURE_INDEX["civic_complexity"]]
                                    > c_now[CORE_FEATURE_INDEX["civic_complexity"]]
                                ),
                                float(nxt.is_dormant or nxt.terminated),
                            ],
                            dtype=np.float32,
                        )
                        payload_arrays["aux_dynamics_event_targets"][row] = events

        cursor += ep_len

    csr_activities = pack_activities_csr(act_feats_dense, act_pres_dense)
    step_arrays: dict[str, NDArray[Any]] = {
        "turn_idx": step_turn,
        "decision_idx": step_dec,
        "dt_prev_years": step_dt_prev,
        "dt_next_years": step_dt_next,
        "season": step_season,
        "season_phase": step_phase,
        "world_days": step_days,
        "cumulative_episode_years": step_cum_y,
        "episode_start": step_ep_start,
        "terminated": step_term,
        "horizon_truncated": step_trunc,
        "is_retry": step_retry,
        "is_dormant": step_dorm,
        "loss_valid_actor": step_lv_actor,
        "loss_valid_critic": step_lv_critic,
    }
    meta = {
        "world_seeds": world_seeds,
        "opening_profile": opening_profile,
        "transport": "binary-v1",
        "privileged_rows": PRIVILEGED_LAYOUT_V2.total_rows,
        "csr_dense_nbytes": int(act_feats_dense.nbytes + act_pres_dense.nbytes),
        "csr_packed_nbytes": int(csr_activities.nbytes),
    }
    write_trajectory_shard(
        shard_dir,
        episodes=ep_index,
        step_arrays=step_arrays,
        payload_arrays=payload_arrays,
        csr_activities=csr_activities,
        meta=meta,
    )
    verified_meta = verify_trajectory_shard(shard_dir)
    return verified_meta


# ---------------------------------------------------------------------------
# 5. Live End-to-End P0 -> P4 Diagnostic Smoke on Real Trajectories
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiveP0ToP4Report:
    """Quantitative summary of the live ``P0 -> P1 -> P2 -> P3 -> P4`` diagnostic smoke."""

    shard_num_episodes: int
    shard_num_steps: int
    csr_compression_ratio: float
    p0_max_rail_clip: float
    p0_dead_core_cols: int
    p0_qol_high: float
    p0_pop_high: float
    p1_bc_loss: float
    p1_min_log_std: float
    p1_srank_z: float
    p1_srank_h: float
    p1_copycat_passed: bool
    p1_copycat_logp_shift: float
    p2_v_loss_qol: float
    p2_v_loss_pop: float
    p2_v_loss_aux_dyn: float
    p2_hl_gauss_boundary_mass: float
    p2_hl_gauss_gate_passed: bool
    p2_aux_dynamics_r2: float
    p2_a_stage1_loss: float
    p3_passed: bool
    p3_steps_run: int
    p3_actor_unchanged_bitwise: bool
    p3_head_mae: Mapping[str, float]
    p4_qprop_mode: str
    p4_rolled_back: bool
    p4_audit_kl: float
    p4_policy_loss: float
    p4_bc_kl_loss: float
    p4_wpc_v_guard_passed: bool
    p4_wpc_total_loss: float
    p4_stability_status: str
    p4_stability_metrics: Mapping[str, float]


def run_live_p0_to_p4_smoke(
    shard_dir: Path,
    episodes: Sequence[LiveCampEpisode],
    *,
    fit_worlds: Sequence[int],
    wpb_records: Sequence[PairedBranchRecord],
    wpb_root_critic_obs: Mapping[str, torch.Tensor],
    wpb_root_population: int,
    seed: int = 0,
) -> LiveP0ToP4Report:
    """Run full ``P0 -> P1 -> P2 -> P3 -> P4`` pipeline on real collected trajectories."""
    worlds_checked = guard_local_worlds(fit_worlds, "run_live_p0_to_p4_smoke")
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 31)

    # --- P0: Fit physical normalizer, verify 0.0% rail clipping, write verified shard ---
    normalizer, clip_audit = fit_live_normalizer_on_episodes(episodes, fit_worlds=worlds_checked)
    max_rail_clip = max(clip_audit.values()) if clip_audit else 0.0

    verified_meta = write_live_episodes_to_shard(
        shard_dir, episodes, normalizer=normalizer
    )
    dense_bytes = int(verified_meta["csr_dense_nbytes"])
    packed_bytes = max(1, int(verified_meta["csr_packed_nbytes"]))
    csr_ratio = float(dense_bytes) / float(packed_bytes)

    dataset = TrajectoryShardDataset.open(shard_dir, for_training=True, verify=True)
    sampler = SequenceChunkSampler(
        dataset,
        batch_size=min(2, dataset.num_episodes),
        max_full_episode_len=16,
        train_len=12,
        burn_in_len=4,
        seed=seed,
    )
    seq_chunk = next(sampler.iter_batches(epoch=0, unpack_csr=True))
    critic_batch = critic_batch_from_sequence_chunk(seq_chunk, device="cpu")

    # Compute real empirical continuous-time discounted returns for P0 dynamic HL-Gauss supports.
    with torch.no_grad():
        qol_gae = compute_continuous_gae(
            rewards=critic_batch.rewards_qol,
            values=torch.zeros_like(critic_batch.rewards_qol),
            dt_years=critic_batch.dt_next_seq,
            is_dormant=critic_batch.is_dormant,
            terminated=critic_batch.terminated,
            valid_mask=critic_batch.valid_mask,
            bootstrap_value=torch.zeros((critic_batch.valid_mask.shape[0],), dtype=torch.float32),
            lam_ref=1.0,
        )
        pop_gae = compute_continuous_gae(
            rewards=critic_batch.rewards_pop,
            values=torch.zeros_like(critic_batch.rewards_pop),
            dt_years=critic_batch.dt_next_seq,
            is_dormant=critic_batch.is_dormant,
            terminated=critic_batch.terminated,
            valid_mask=critic_batch.valid_mask,
            bootstrap_value=torch.zeros((critic_batch.valid_mask.shape[0],), dtype=torch.float32),
            lam_ref=1.0,
        )

    sup_m = critic_batch.supervision_mask
    real_qol_returns = qol_gae.returns[sup_m].detach().cpu().numpy().astype(np.float64)
    real_pop_returns = pop_gae.returns[sup_m].detach().cpu().numpy().astype(np.float64)
    q75_qol = float(np.percentile(np.abs(real_qol_returns), 75)) if real_qol_returns.size else 10.0
    q75_pop = float(np.percentile(np.abs(real_pop_returns), 75)) if real_pop_returns.size else 10.0
    s_q = max(1.0, q75_qol)
    s_n = max(1.0, q75_pop)

    cfg = R6ModelConfig(
        d_model=32,
        num_heads=4,
        d_ff=48,
        actor_loc_layers=1,
        actor_glob_layers=1,
        critic_loc_layers=1,
        critic_glob_layers=1,
        cost_d_model=24,
        cost_heads=3,
        cost_d_ff=36,
        cost_loc_layers=1,
        cost_glob_layers=1,
        gru_dim=64,
        cost_gru_dim=32,
        hl_gauss_bins=101,
    )
    qol_support = SymlogHLGaussSupport.fit_qol(ref_scale=s_q, num_bins=cfg.hl_gauss_bins)
    pop_support = SymlogHLGaussSupport.fit_population(
        ref_scale=s_n,
        train_returns=real_pop_returns if real_pop_returns.size else np.array([1.0]),
        num_bins=cfg.hl_gauss_bins,
    )

    actor = ElderActorV2(cfg)
    task_critic = ElderTaskCriticV2(cfg)
    cost_critics = ElderCostCriticsV2(cfg)
    advantage_head = ElderActionAdvantageV2(cfg)

    dead_core_mask = normalizer.dead_mask_tensor("village_core")
    dead_core_cols = int(dead_core_mask.sum().item())
    actor.encoder.zero_dead_input_columns({"village_core": dead_core_mask})

    # Build actor-isolated sequence dict & legal masks from the real shard episodes.
    bsz, seq_len = critic_batch.valid_mask.shape
    actor_obs_seq: dict[str, torch.Tensor] = {
        k: v for k, v in critic_batch.obs_seq.items() if not k.startswith(PRIVILEGED_CRITIC_PREFIX)
    }
    assert_actor_batch_isolated(actor_obs_seq)

    # Extract real ObservationActionMasks per (chunk, t) from the underlying live episodes.
    # For consistent indexing, match each chunk's episode and step offsets directly.
    mask_rows: list[list[dict[str, torch.Tensor]]] = []
    ep_lookup = [ep for ep in episodes if ep.length >= 2]
    for c_spec in seq_chunk.chunks:
        ep = ep_lookup[c_spec.episode_idx]
        row_masks: list[dict[str, torch.Tensor]] = []
        for t_i in range(seq_len):
            ep_t = c_spec.ep_offset + t_i
            if ep_t < ep.length and ep.steps[ep_t].observation is not None:
                obs_raw = ep.steps[ep_t].observation
                assert obs_raw is not None
                row_masks.append(extract_observation_action_masks(obs_raw))
            else:
                # Fallback legal mask on padded/dormant steps (masked out of loss).
                ref_obs = ep.steps[0].observation
                assert ref_obs is not None
                row_masks.append(extract_observation_action_masks(ref_obs))
        mask_rows.append(row_masks)

    mask_keys = list(mask_rows[0][0].keys())
    obs_masks_seq: dict[str, torch.Tensor] = {
        mk: torch.stack(
            [
                torch.stack([mask_rows[b][t][mk] for t in range(seq_len)], dim=0)
                for b in range(bsz)
            ],
            dim=0,
        )
        for mk in mask_keys
    }

    prev_exec_seq = (
        critic_batch.prev_executed_action_seq
        if critic_batch.prev_executed_action_seq is not None
        else torch.zeros((bsz, seq_len, DEFAULT_PREV_ACTION_DIM), dtype=torch.float32)
    )
    prev_fb_seq = (
        critic_batch.prev_feedback_seq
        if critic_batch.prev_feedback_seq is not None
        else torch.zeros((bsz, seq_len, DEFAULT_PREV_FEEDBACK_DIM), dtype=torch.float32)
    )
    aux_delta_seq = (
        critic_batch.aux_dynamics_cont_targets
        if critic_batch.aux_dynamics_cont_targets is not None
        else torch.zeros((bsz, seq_len, ACTOR_AUX_DELTA_DIM), dtype=torch.float32)
    )

    # Sample consistent legal teacher actions/latents over the real normalized observations.
    with torch.no_grad():
        teacher_actor = copy.deepcopy(actor).eval()
        step_samples: list[ActionSchema13Sample] = []
        step_latents: list[ActionLatents] = []
        h_t = torch.zeros((bsz, cfg.gru_dim), dtype=torch.float32)
        ep_buf_t: torch.Tensor | None = None
        ep_val_t: torch.Tensor | None = None
        for t_i in range(seq_len):
            s_out = teacher_actor.sample_step(
                {k: v[:, t_i] for k, v in actor_obs_seq.items()},
                {k: v[:, t_i] for k, v in obs_masks_seq.items()},
                h_prev=h_t,
                prev_executed_action=prev_exec_seq[:, t_i],
                prev_feedback=prev_fb_seq[:, t_i],
                dt_prev=critic_batch.dt_prev_seq[:, t_i],
                dt_next=critic_batch.dt_next_seq[:, t_i],
                season_phase=critic_batch.season_phase_seq[:, t_i],
                episode_start=critic_batch.episode_start[:, t_i],
                is_dormant=critic_batch.is_dormant[:, t_i],
                episodic_memory=ep_buf_t,
                episodic_valid_mask=ep_val_t,
                deterministic=False,
                generator=gen,
            )
            h_t = s_out.h_next
            ep_buf_t = s_out.episodic_buf_next
            ep_val_t = s_out.episodic_valid_next
            step_samples.append(s_out.sample)
            step_latents.append(s_out.latents)

        teacher_actions = ActionSchema13Sample.from_mapping(
            {
                h.name: torch.stack([getattr(s, h.name) for s in step_samples], dim=1)
                for h in ACTION_SCHEMA_13_HEADS
            }
        )
        teacher_latents = ActionLatents(
            specialty_latent=torch.stack([la.specialty_latent for la in step_latents], dim=1),
            activity_latent=torch.stack([la.activity_latent for la in step_latents], dim=1),
            trade_value_latent=torch.stack([la.trade_value_latent for la in step_latents], dim=1),
            log_gaussian_latents={
                k: torch.stack([la.log_gaussian_latents[k] for la in step_latents], dim=1)
                for k in step_latents[0].log_gaussian_latents
            },
        )

    # --- P1: Recurrent BC (action_history_dropout=0.25) + Copycat Stress Test ---
    bc_batch = R6BCBatch(
        obs_seq=actor_obs_seq,
        obs_masks_seq=obs_masks_seq,
        teacher_actions=teacher_actions,
        teacher_latents=teacher_latents,
        dt_prev_seq=critic_batch.dt_prev_seq,
        dt_next_seq=critic_batch.dt_next_seq,
        season_phase_seq=critic_batch.season_phase_seq,
        prev_executed_action_seq=prev_exec_seq,
        prev_feedback_seq=prev_fb_seq,
        valid_mask=critic_batch.valid_mask,
        burn_in_mask=critic_batch.burn_in_mask,
        episode_start=critic_batch.episode_start,
        is_dormant=critic_batch.is_dormant,
        is_zero_time_retry=critic_batch.is_retry,
        aux_delta_targets=aux_delta_seq,
        world_seeds=worlds_checked,
    )
    bc_cfg = R6BCConfig(
        lr_peak=1e-3,
        lr_min=1e-4,
        action_history_dropout=0.25,
        log_std_floor=-2.0,
    )
    bc_opt = torch.optim.AdamW(actor.parameters(), lr=bc_cfg.lr_peak, weight_decay=1e-4)
    bc_summary = fit_r6_bc_epoch(actor, bc_opt, [bc_batch] * 3, bc_cfg)
    copycat_report = run_copycat_stress_test(actor, bc_batch, seed=seed)

    bc_ref_actor = copy.deepcopy(actor)
    for param in bc_ref_actor.parameters():
        param.requires_grad_(False)

    # --- P2: Recurrent Privileged v2 V-fit (<0.1% HL-Gauss boundary mass + aux_dynamics) ---
    v_cfg = R6VFitConfig(
        lr=1.5e-2,
        weight_decay=1e-4,
        aux_dynamics_weight=0.25,
        epochs=30,
        hl_gauss_boundary_gate=0.001,
    )
    task_opt = torch.optim.AdamW(
        task_critic.parameters(), lr=v_cfg.lr, weight_decay=v_cfg.weight_decay
    )
    cost_opt = torch.optim.AdamW(
        cost_critics.parameters(), lr=v_cfg.lr, weight_decay=v_cfg.weight_decay
    )
    gn_state = GradNormState()

    # Anchor P2 targets on real discounted returns so HL-Gauss converges sharply inside support.
    from dataclasses import replace as dc_replace

    p2_batch = dc_replace(
        critic_batch,
        targets_qol=qol_gae.returns.detach(),
        targets_pop=pop_gae.returns.detach(),
        targets_feas=torch.zeros_like(critic_batch.costs_feas),
        targets_guard=torch.zeros_like(critic_batch.costs_guard),
    )

    last_v_metrics = fit_r6_critics_epoch(
        task_critic,
        cost_critics,
        [p2_batch],
        qol_support,
        pop_support,
        v_cfg,
        task_optimizer=task_opt,
        cost_optimizer=cost_opt,
        gradnorm_state=gn_state,
        refresh_targets=False,
    )
    for ep_i in range(1, v_cfg.epochs):
        last_v_metrics = fit_r6_critics_epoch(
            task_critic,
            cost_critics,
            [p2_batch],
            qol_support,
            pop_support,
            v_cfg,
            task_optimizer=task_opt,
            cost_optimizer=cost_opt,
            gradnorm_state=gn_state,
            refresh_targets=False,
        )
        max_bm = max(
            last_v_metrics.hl_gauss_boundary_mass_qol,
            last_v_metrics.hl_gauss_boundary_mass_pop,
        )
        if ep_i >= 7 and max_bm < 5e-4:
            break

    p2_monitor = R6StabilityMonitor(
        thresholds=R6TripwireThresholds(gru_norm_min=0.01, hl_gauss_p2_gate=0.001)
    )
    v_verdict = evaluate_r6_critics(
        task_critic,
        cost_critics,
        [p2_batch],
        qol_support,
        pop_support,
        v_cfg,
        stability_monitor=p2_monitor,
    )

    # Stage-1 A-fit on detached real critic tokens & real candidate vs anchor actions.
    a_cfg = R6AFitConfig(lr=1e-3, weight_decay=1e-4)
    a_opt = torch.optim.AdamW(
        advantage_head.parameters(), lr=a_cfg.lr, weight_decay=a_cfg.weight_decay
    )
    with torch.no_grad():
        step0_critic = task_critic.forward_step(
            {k: v[:, 0] for k, v in critic_batch.obs_seq.items()},
            dt_prev=critic_batch.dt_prev_seq[:, 0],
            dt_next=critic_batch.dt_next_seq[:, 0],
            season_phase=critic_batch.season_phase_seq[:, 0],
        )
        cand_act = ActionSchema13Sample.from_mapping(
            {h.name: getattr(teacher_actions, h.name)[:, 0] for h in ACTION_SCHEMA_13_HEADS}
        )
        anch_act = ActionSchema13Sample.from_mapping(
            {
                h.name: (
                    (getattr(teacher_actions, h.name)[:, 0] + 1) % 3
                    if h.name == "fission_policy"
                    else getattr(teacher_actions, h.name)[:, 0]
                )
                for h in ACTION_SCHEMA_13_HEADS
            }
        )
        pop0 = obs_masks_seq["population"][:, 0]
        qol_diff = (qol_gae.returns[:, 0] - qol_gae.returns[:, 0].mean()).detach()
        pop_diff = (pop_gae.returns[:, 0] - pop_gae.returns[:, 0].mean()).detach()

    stage1_batch = Stage1AnchorBatch(
        encoded_critic=step0_critic.encoded,
        critic_h_t=step0_critic.h_next,
        candidate_action=cand_act,
        anchor_action=anch_act,
        population=pop0,
        target_diff={
            "qol": qol_diff,
            "pop": pop_diff,
            "feas": torch.zeros((bsz,), dtype=torch.float32),
            "guard": torch.zeros((bsz,), dtype=torch.float32),
        },
        se_diff={
            "qol": torch.ones((bsz,), dtype=torch.float32),
            "pop": torch.ones((bsz,), dtype=torch.float32),
            "feas": torch.ones((bsz,), dtype=torch.float32),
            "guard": torch.ones((bsz,), dtype=torch.float32),
        },
    )
    a_stage1_res = fit_r6_advantage_stage1(
        advantage_head, [stage1_batch], a_cfg, optimizer=a_opt, epochs=4
    )

    # --- P3: Frozen-Actor Critic Warmup (assert exact bitwise actor immutability) ---
    actor_before_p3 = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    p3_batch = P3CriticWarmupBatch(
        obs_seq=critic_batch.obs_seq,
        dt_prev_seq=critic_batch.dt_prev_seq,
        dt_next_seq=critic_batch.dt_next_seq,
        season_phase_seq=critic_batch.season_phase_seq,
        prev_executed_action_seq=prev_exec_seq,
        prev_feedback_seq=prev_fb_seq,
        valid_mask=critic_batch.valid_mask,
        qol_targets=qol_gae.returns.detach(),
        pop_targets=pop_gae.returns.detach(),
        feas_targets=torch.zeros_like(critic_batch.costs_feas),
        guard_targets=torch.zeros_like(critic_batch.costs_guard),
        burn_in_mask=critic_batch.burn_in_mask,
        episode_start=critic_batch.episode_start,
        is_dormant=critic_batch.is_dormant,
        is_zero_time_retry=critic_batch.is_retry,
        world_seeds=worlds_checked,
    )
    p3_res = run_p3_critic_warmup_gate(
        actor,
        task_critic,
        cost_critics,
        qol_support,
        pop_support,
        [p3_batch],
        max_steps=4,
        lr=2e-3,
        mae_thresholds={
            "qol": max(50.0, 2.0 * s_q),
            "pop": max(50.0, 2.0 * s_n),
            "feas": 5.0,
            "guard": 5.0,
        },
    )
    actor_unchanged = all(
        torch.equal(v.detach(), actor_before_p3[k]) for k, v in actor.state_dict().items()
    )

    compose_r6_checkpoint(
        actor,
        task_critic,
        cost_critics,
        advantage_head,
        normalizer,
        qol_support,
        pop_support,
        cfg,
        metadata={"seed": seed, "worlds": list(worlds_checked), "stage": "p3_live_smoke"},
    )

    # --- P4: WP-C Stage-2 A-Refit (v_guard) + Recurrent PPO (qprop_mode="wp_c", 3-group AdamW) ---
    wpc_action_a = ActionSchema13Sample.from_mapping(
        {h.name: getattr(teacher_actions, h.name)[:1, 0] for h in ACTION_SCHEMA_13_HEADS}
    )
    wpc_action_b = ActionSchema13Sample.from_mapping(
        {
            h.name: (
                (getattr(teacher_actions, h.name)[:1, 0] + 1) % 3
                if h.name == "fission_policy"
                else getattr(teacher_actions, h.name)[:1, 0]
            )
            for h in ACTION_SCHEMA_13_HEADS
        }
    )
    paired_samples = [
        PairedBranchAdvantageSample(
            record=rec,
            root_obs=wpb_root_critic_obs,
            action_a=wpc_action_a,
            action_b=wpc_action_b,
            population=torch.tensor([max(1, wpb_root_population)], dtype=torch.int64),
        )
        for rec in wpb_records
    ]
    wpc_opt = torch.optim.AdamW(advantage_head.parameters(), lr=3e-4, weight_decay=1e-4)
    wpc_res = fit_r6_advantage_wp_c_stage2(
        advantage_head,
        task_critic,
        paired_samples,
        a_cfg,
        optimizer=wpc_opt,
        cost_critics=cost_critics,
    )

    actor_optim_cfg = R6ActorOptimConfig(encoder_lr=1e-6, gru_lr=1e-5, head_lr=3e-5)
    ppo_cfg = R6PPOConfig(
        epochs=2,
        qprop_mode="wp_c",
        seed=seed,
        actor_optim=actor_optim_cfg,
    )
    actor_opt = build_r6_actor_optimizer(actor, ppo_cfg.actor_optim)

    with torch.no_grad():
        beh_out = actor.evaluate_sequence(
            actor_obs_seq,
            obs_masks_seq,
            teacher_actions,
            teacher_latents,
            dt_prev_seq=critic_batch.dt_prev_seq,
            dt_next_seq=critic_batch.dt_next_seq,
            season_phase_seq=critic_batch.season_phase_seq,
            prev_executed_action_seq=prev_exec_seq,
            prev_feedback_seq=prev_fb_seq,
            episode_start=critic_batch.episode_start,
            is_dormant=critic_batch.is_dormant,
            is_zero_time_retry=critic_batch.is_retry,
        )
        tc_eval = task_critic.forward_sequence(
            critic_batch.obs_seq,
            dt_prev_seq=critic_batch.dt_prev_seq,
            dt_next_seq=critic_batch.dt_next_seq,
            season_phase_seq=critic_batch.season_phase_seq,
            prev_executed_action_seq=prev_exec_seq,
            prev_feedback_seq=prev_fb_seq,
            episode_start=critic_batch.episode_start,
            is_dormant=critic_batch.is_dormant,
            is_zero_time_retry=critic_batch.is_retry,
        )
        v_pred = hl_gauss_expected_value(tc_eval.qol_logits, qol_support, from_logits=True)
        gae_res = compute_continuous_gae(
            rewards=critic_batch.rewards_qol,
            values=v_pred,
            dt_years=critic_batch.dt_next_seq,
            is_dormant=critic_batch.is_dormant,
            terminated=critic_batch.terminated,
            valid_mask=critic_batch.valid_mask,
            bootstrap_value=v_pred[:, -1],
        )

        # Compute WP-C counterfactual advantage scores f_m_all[B, T, 3] for fission_policy.
        f_m_all = torch.zeros((bsz, seq_len, 3), dtype=torch.float32)
        for t_i in range(seq_len):
            step_tc = task_critic.forward_step(
                {k: v[:, t_i] for k, v in critic_batch.obs_seq.items()},
                dt_prev=critic_batch.dt_prev_seq[:, t_i],
                dt_next=critic_batch.dt_next_seq[:, t_i],
                season_phase=critic_batch.season_phase_seq[:, t_i],
            )
            pop_t = obs_masks_seq["population"][:, t_i].to(dtype=torch.float32)
            for k_opt in range(3):
                cf_act = ActionSchema13Sample.from_mapping(
                    {
                        h.name: (
                            torch.full((bsz,), k_opt, dtype=torch.int64)
                            if h.name == "fission_policy"
                            else getattr(teacher_actions, h.name)[:, t_i]
                        )
                        for h in ACTION_SCHEMA_13_HEADS
                    }
                )
                ann = build_entity_action_annotations(cf_act, population=pop_t)
                f_m_all[:, t_i, k_opt] = advantage_head(step_tc.encoded, step_tc.h_next, ann)["qol"]

    def _fission_log_probs_fn(
        cur_actor: ElderActorV2, mb: R6AttemptPolicyBatch
    ) -> torch.Tensor:
        s_seq, _, _, _, _, _ = cur_actor.forward_sequence(
            mb.obs_seq,
            dt_prev_seq=mb.dt_prev_seq,
            dt_next_seq=mb.dt_next_seq,
            season_phase_seq=mb.season_phase_seq,
            prev_executed_action_seq=mb.prev_executed_action_seq,
            prev_feedback_seq=mb.prev_feedback_seq,
            h_init=mb.h_init_actor,
            episode_start=mb.episode_start,
            is_dormant=mb.is_dormant,
            is_zero_time_retry=mb.is_retry,
            episodic_buf_init=mb.episodic_buf_init_actor,
            episodic_valid_init=mb.episodic_valid_init_actor,
        )
        cat_logits, _ = cur_actor.heads._stage1_logits(
            s_seq.reshape(mb.num_chunks * mb.seq_len, cur_actor.config.gru_dim)
        )
        return F.log_softmax(cat_logits["fission_policy"], dim=-1).view(
            mb.num_chunks, mb.seq_len, 3
        )

    qprop_payload = QPropStagePayload(
        head_name="fission_policy",
        head_kind="discrete",
        eta=0.5,
        f_m_all=f_m_all,
        legal_mask=obs_masks_seq["fission_policy_mask"],
        stage_log_probs_fn=_fission_log_probs_fn,
    )
    audit_indices = tuple(range(bsz))
    adv_raw = gae_res.advantages.detach()
    if bool(sup_m.any()):
        adv_mean = adv_raw[sup_m].mean()
        adv_std = adv_raw[sup_m].std(unbiased=False).clamp_min(1e-6)
        adv_norm = ((adv_raw - adv_mean) / adv_std).clamp(-5.0, 5.0)
    else:
        adv_norm = adv_raw
    ppo_batch = R6AttemptPolicyBatch(
        obs_seq=actor_obs_seq,
        obs_masks_seq=obs_masks_seq,
        actions_seq=teacher_actions,
        latents_seq=teacher_latents,
        dt_prev_seq=critic_batch.dt_prev_seq,
        dt_next_seq=critic_batch.dt_next_seq,
        season_phase_seq=critic_batch.season_phase_seq,
        prev_executed_action_seq=prev_exec_seq,
        prev_feedback_seq=prev_fb_seq,
        valid_mask=critic_batch.valid_mask,
        burn_in_mask=critic_batch.burn_in_mask,
        is_retry=critic_batch.is_retry,
        is_dormant=critic_batch.is_dormant,
        episode_start=critic_batch.episode_start,
        h_init_actor=torch.zeros((bsz, cfg.gru_dim), dtype=torch.float32),
        h_init_critic=torch.zeros((bsz, cfg.gru_dim), dtype=torch.float32),
        behavior_logp=beh_out.total_log_prob.detach(),
        advantages=adv_norm,
        returns=gae_res.returns.detach(),
        behavior_head_logp={k: v.detach() for k, v in beh_out.head_log_probs.items()},
        qprop_stage_payloads=(qprop_payload,),
        fixed_audit_chunk_indices=audit_indices,
        world_seeds=worlds_checked,
    )

    p4_monitor = R6StabilityMonitor(
        thresholds=R6TripwireThresholds(gru_norm_min=0.01),
        p1_baseline_srank_z=max(bc_summary.srank_z, 1e-3),
        p1_baseline_srank_h=max(bc_summary.srank_h, 1e-3),
    )
    ppo_res = update_r6_policy(
        actor,
        actor_opt,
        ppo_batch,
        ppo_cfg,
        bc_ref_actor=bc_ref_actor,
        advantage_head=advantage_head,
        stability_monitor=p4_monitor,
        step_idx=0,
        hl_gauss_boundary_mass=v_verdict.hl_gauss_boundary_mass,
    )
    verdict_status = (
        "none" if ppo_res.stability_verdict is None else ppo_res.stability_verdict.status
    )
    verdict_metrics: dict[str, float] = (
        {} if ppo_res.stability_verdict is None else dict(ppo_res.stability_verdict.metrics)
    )

    return LiveP0ToP4Report(
        shard_num_episodes=dataset.num_episodes,
        shard_num_steps=dataset.num_steps,
        csr_compression_ratio=csr_ratio,
        p0_max_rail_clip=max_rail_clip,
        p0_dead_core_cols=dead_core_cols,
        p0_qol_high=qol_support.high,
        p0_pop_high=pop_support.high,
        p1_bc_loss=bc_summary.mean_loss,
        p1_min_log_std=bc_summary.min_log_std,
        p1_srank_z=bc_summary.srank_z,
        p1_srank_h=bc_summary.srank_h,
        p1_copycat_passed=copycat_report.passed,
        p1_copycat_logp_shift=copycat_report.mean_abs_logp_shift,
        p2_v_loss_qol=last_v_metrics.loss_qol,
        p2_v_loss_pop=last_v_metrics.loss_pop,
        p2_v_loss_aux_dyn=last_v_metrics.loss_aux_dynamics,
        p2_hl_gauss_boundary_mass=v_verdict.hl_gauss_boundary_mass,
        p2_hl_gauss_gate_passed=v_verdict.hl_gauss_gate_passed,
        p2_aux_dynamics_r2=v_verdict.aux_dynamics_r2,
        p2_a_stage1_loss=a_stage1_res.total_loss,
        p3_passed=p3_res.passed,
        p3_steps_run=p3_res.steps_run,
        p3_actor_unchanged_bitwise=actor_unchanged and p3_res.actor_unchanged,
        p3_head_mae=dict(p3_res.head_mae),
        p4_qprop_mode=ppo_res.qprop_mode,
        p4_rolled_back=ppo_res.rolled_back,
        p4_audit_kl=ppo_res.audit_kl,
        p4_policy_loss=ppo_res.policy_loss,
        p4_bc_kl_loss=ppo_res.bc_kl_loss,
        p4_wpc_v_guard_passed=wpc_res.v_guard_passed,
        p4_wpc_total_loss=wpc_res.total_loss,
        p4_stability_status=verdict_status,
        p4_stability_metrics=verdict_metrics,
    )


# ---------------------------------------------------------------------------
# 6. Live WP-B Helper Building Real RecurrentContinuationFn Over R6SimBridge
# ---------------------------------------------------------------------------


def make_live_neural_continuation_fn(
    actor: ElderActorV2,
    task_critic: ElderTaskCriticV2,
    cost_critics: ElderCostCriticsV2,
    *,
    normalizer: R6FeatureNormalizer | None = None,
    policy_variant_override: int | None = None,
) -> RecurrentContinuationFn:
    """Build a pure deterministic ``RecurrentContinuationFn`` running live neural models."""

    def _fn(
        decision: int,
        camp_id: int,
        obs: Any,
        state: ElderMemoryState,
    ) -> tuple[dict[str, Any], ElderMemoryState]:
        obs_map = cast(Mapping[str, NDArray[Any]], obs)
        core = obs_map["village_core"]
        dt_prev = max(0.0, float(core[CORE_FEATURE_INDEX["dt_prev_years"]]))
        dt_next = max(1e-6, float(core[CORE_FEATURE_INDEX["dt_next_years"]]))
        season_phase = extract_season_phase_from_core(core)

        obs_t = obs_np_to_tensors(obs_map, normalizer=normalizer, unsqueeze_batch=True)
        masks_t = {k: v.unsqueeze(0) for k, v in extract_observation_action_masks(obs_map).items()}
        actor_ep_in = None if state.episodic_buf is None else state.episodic_buf.unsqueeze(0)
        actor_ep_val = None if state.episodic_valid is None else state.episodic_valid.unsqueeze(0)
        tc_ep_in = (
            None
            if state.task_critic_episodic_buf is None
            else state.task_critic_episodic_buf.unsqueeze(0)
        )
        tc_ep_val = (
            None
            if state.task_critic_episodic_valid is None
            else state.task_critic_episodic_valid.unsqueeze(0)
        )

        with torch.no_grad():
            a_out = actor.sample_step(
                obs_t,
                masks_t,
                h_prev=state.actor_h,
                prev_executed_action=state.prev_executed_action.unsqueeze(0),
                prev_feedback=state.prev_feedback.unsqueeze(0),
                dt_prev=dt_prev,
                dt_next=dt_next,
                season_phase=season_phase,
                episodic_memory=actor_ep_in,
                episodic_valid_mask=actor_ep_val,
                deterministic=True,
            )
            t_out = task_critic.forward_step(
                obs_t,
                h_prev=state.task_critic_h,
                prev_executed_action=state.prev_executed_action.unsqueeze(0),
                prev_feedback=state.prev_feedback.unsqueeze(0),
                dt_prev=dt_prev,
                dt_next=dt_next,
                season_phase=season_phase,
                episodic_memory=tc_ep_in,
                episodic_valid_mask=tc_ep_val,
            )
            c_out = cost_critics.forward_step(
                obs_t,
                h_feas_prev=state.cost_feas_h,
                h_guard_prev=state.cost_guard_h,
                prev_executed_action=state.prev_executed_action.unsqueeze(0),
                prev_feedback=state.prev_feedback.unsqueeze(0),
                dt_prev=dt_prev,
                dt_next=dt_next,
                season_phase=season_phase,
            )

        if policy_variant_override is not None:
            directive, _, _ = build_thriving_directive(
                obs_map, policy_variant=policy_variant_override, step_idx=decision
            )
        else:
            # Extract deterministic sampled directive from actor (safe & legal on C# bridge).
            sample_single = {
                h.name: getattr(a_out.sample, h.name)[0] for h in ACTION_SCHEMA_13_HEADS
            }
            max_cap = float(core[CORE_FEATURE_INDEX["max_expedition_crew_cap"]])
            crew_cap = max_cap if (math.isfinite(max_cap) and max_cap > 0.0) else 25.0
            directive = encode_directive_v13(
                sample_single,
                max_expedition_crew_cap=crew_cap,
            )

        exec_summary = decode_executed_action_summary(directive).to(dtype=torch.float32)
        next_state = ElderMemoryState(
            actor_h=a_out.h_next.detach().clone(),
            task_critic_h=t_out.h_next.detach().clone(),
            cost_feas_h=c_out.h_feas_next.detach().clone(),
            cost_guard_h=c_out.h_guard_next.detach().clone(),
            prev_executed_action=exec_summary,
            prev_feedback=state.prev_feedback.clone(),
            last_days=state.last_days,
            dormant_elapsed_years=0.0,
            camp_id=camp_id,
            parent_camp_id=state.parent_camp_id,
            is_dormant=False,
            episodic_buf=(
                None
                if a_out.episodic_buf_next is None
                else a_out.episodic_buf_next.squeeze(0).detach().clone()
            ),
            episodic_valid=(
                None
                if a_out.episodic_valid_next is None
                else a_out.episodic_valid_next.squeeze(0).detach().clone()
            ),
            task_critic_episodic_buf=(
                None
                if t_out.episodic_buf_next is None
                else t_out.episodic_buf_next.squeeze(0).detach().clone()
            ),
            task_critic_episodic_valid=(
                None
                if t_out.episodic_valid_next is None
                else t_out.episodic_valid_next.squeeze(0).detach().clone()
            ),
        )
        return directive, next_state

    return _fn


# ---------------------------------------------------------------------------
# 7. Real-Trajectory GTrXL-Warrant 3-Seed Diagnostic (Gate 5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RealTrajectoryBatch:
    """Strictly causal actor-only real simulator episodes for A1 vs Stateless vs C1 probes."""

    obs: torch.Tensor  # [B, T, F]
    dt_prev_years: torch.Tensor  # [B, T]
    season_phase: torch.Tensor  # [B, T]
    episode_start: torch.Tensor  # [B, T] bool
    is_dormant: torch.Tensor  # [B, T] bool
    value_target: torch.Tensor  # [B, T] normalized discounted return
    delta_target: torch.Tensor  # [B, T, 6] normalized lag-turn forward state delta
    long_lag_event_target: torch.Tensor  # [B, T] binary >8-turn delayed-contingency outcome
    value_eval_mask: torch.Tensor  # [B, T] bool
    long_lag_eval_mask: torch.Tensor  # [B, T] bool (t >= lag and t + lag < T)
    lag_turns: int
    value_scale: float

    @property
    def batch_size(self) -> int:
        return int(self.obs.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.obs.shape[1])

    @property
    def obs_dim(self) -> int:
        return int(self.obs.shape[2])


def _extract_actor_step_feature_vector(step: LiveCampStep) -> NDArray[np.float32]:
    """Extract strictly actor-only, non-time-leaking feature vector from a real live step."""
    if step.observation is None or step.is_dormant or step.terminated:
        return np.zeros((CORE_WIDTH + DEFAULT_PREV_ACTION_DIM + 24,), dtype=np.float32)

    assert_actor_batch_isolated(step.observation)
    core = np.asarray(step.observation["village_core"], dtype=np.float32)
    # Compact actor-visible entity summaries (mean magnitude + active fraction for 12 sets).
    summary_sets = (
        "local_sites",
        "regional_prospects",
        "fishing_grounds",
        "herds",
        "contacts",
        "trade_groups",
        "capabilities",
        "pasture_candidates",
        "expedition_sites",
        "information_needs",
        "own_scouts_hunters",
        "specialties",
    )
    ent_stats = np.zeros((2 * len(summary_sets),), dtype=np.float32)
    for idx, name in enumerate(summary_sets):
        mat = np.asarray(step.observation[name], dtype=np.float32)
        pres = np.asarray(step.observation[f"{name}_present"], dtype=np.bool_)
        ent_stats[2 * idx] = float(pres.mean()) if pres.size else 0.0
        if bool(pres.any()):
            ent_stats[2 * idx + 1] = float(np.mean(symlog(mat[pres])))
    return np.concatenate(
        [
            np.asarray(symlog(core), dtype=np.float32),
            step.executed_action_summary.astype(np.float32, copy=False),
            ent_stats,
        ],
        axis=0,
    )


def _extract_physical_state_6(step: LiveCampStep) -> NDArray[np.float64]:
    """Six core physical indicators for >8-turn multi-step state-delta prediction."""
    if step.observation is None:
        return np.zeros((DELTA_PROBE_DIM,), dtype=np.float64)
    c = step.observation["village_core"]
    return np.array(
        [
            math.log1p(max(0.0, float(c[CORE_FEATURE_INDEX["population"]]))),
            float(c[CORE_FEATURE_INDEX["qol"]]),
            math.log1p(max(0.0, float(c[CORE_FEATURE_INDEX["food_reserve_years"]]))),
            math.log1p(max(0.0, float(c[CORE_FEATURE_INDEX["field_capital"]]))),
            math.log1p(max(0.0, float(c[CORE_FEATURE_INDEX["herd_total_animals"]]))),
            float(c[CORE_FEATURE_INDEX["civic_complexity"]]),
        ],
        dtype=np.float64,
    )


def build_real_trajectory_batches(
    train_episodes: Sequence[LiveCampEpisode],
    eval_episodes: Sequence[LiveCampEpisode],
    *,
    lag_turns: int = 10,
    min_episode_len: int = 25,
) -> tuple[RealTrajectoryBatch, RealTrajectoryBatch]:
    """Convert real train/eval episodes into strictly standardized, leak-free probe batches."""
    if lag_turns <= 8:
        raise ValueError(f"lag_turns must be > 8 for GTrXL warrant check, got {lag_turns}")

    tr_eps = [ep for ep in train_episodes if ep.length >= min_episode_len]
    ev_eps = [ep for ep in eval_episodes if ep.length >= min_episode_len]
    if not tr_eps or not ev_eps:
        raise ValueError(
            f"need episodes with len >= {min_episode_len}: train={len(tr_eps)}, eval={len(ev_eps)}"
        )

    # Verify strict world disjointness between train and held-out eval.
    tr_worlds = {ep.world_seed for ep in tr_eps}
    ev_worlds = {ep.world_seed for ep in ev_eps}
    if tr_worlds & ev_worlds:
        raise ValueError(f"train/eval world leakage detected: {sorted(tr_worlds & ev_worlds)}")

    seq_len = min(min(ep.length for ep in tr_eps), min(ep.length for ep in ev_eps))
    if seq_len < 2 * lag_turns + 2:
        raise ValueError(
            f"common seq_len={seq_len} too short for lag_turns={lag_turns} "
            f"(need >= {2 * lag_turns + 2})"
        )

    def _raw_pack(
        eps: Sequence[LiveCampEpisode],
    ) -> tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.bool_],
        NDArray[np.bool_],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.bool_],
        NDArray[np.bool_],
    ]:
        bsz = len(eps)
        feat_dim = CORE_WIDTH + DEFAULT_PREV_ACTION_DIM + 24
        obs_arr = np.zeros((bsz, seq_len, feat_dim), dtype=np.float32)
        dt_arr = np.zeros((bsz, seq_len), dtype=np.float32)
        phase_arr = np.zeros((bsz, seq_len), dtype=np.float32)
        ep_start = np.zeros((bsz, seq_len), dtype=np.bool_)
        ep_start[:, 0] = True
        dorm_arr = np.zeros((bsz, seq_len), dtype=np.bool_)
        val_arr = np.zeros((bsz, seq_len), dtype=np.float64)
        delta_arr = np.zeros((bsz, seq_len, DELTA_PROBE_DIM), dtype=np.float64)
        lag_ret_arr = np.zeros((bsz, seq_len), dtype=np.float64)
        val_mask = np.zeros((bsz, seq_len), dtype=np.bool_)
        lag_mask = np.zeros((bsz, seq_len), dtype=np.bool_)

        for b, ep in enumerate(eps):
            steps = ep.steps[:seq_len]
            # Exact backward continuous-time discounted return over the real episode.
            g_acc = 0.0
            returns_t = np.zeros((seq_len,), dtype=np.float64)
            step_rew = np.zeros((seq_len,), dtype=np.float64)
            phys6 = np.zeros((seq_len, DELTA_PROBE_DIM), dtype=np.float64)
            for t in range(seq_len):
                st = steps[t]
                phys6[t] = _extract_physical_state_6(st)
                step_rew[t] = float(
                    discounted_interval_reward(
                        float(st.reward_welfare),
                        max(0.0, float(st.dt_next_years)),
                        horizon_years=HORIZON_YEARS,
                    )
                )
            for t in range(seq_len - 1, -1, -1):
                gamma = float(
                    continuous_discount(
                        max(0.0, float(steps[t].dt_next_years)), horizon_years=HORIZON_YEARS
                    )
                )
                g_acc = step_rew[t] + gamma * g_acc
                returns_t[t] = g_acc

            for t in range(seq_len):
                st = steps[t]
                obs_arr[b, t] = _extract_actor_step_feature_vector(st)
                dt_arr[b, t] = np.float32(max(0.0, st.dt_prev_years))
                phase_arr[b, t] = np.float32(st.season_phase)
                dorm = bool(st.is_dormant or st.terminated or st.observation is None)
                dorm_arr[b, t] = dorm
                val_arr[b, t] = returns_t[t]
                val_mask[b, t] = not dorm

                # Strictly >8-turn delayed-contingency evaluation: requires both >= lag_turns
                # of causal history (0..t) AND lag_turns of real physical forward evolution.
                if (not dorm) and t >= lag_turns and (t + lag_turns) < seq_len:
                    fut_st = steps[t + lag_turns]
                    if not (fut_st.is_dormant or fut_st.terminated or fut_st.observation is None):
                        delta_arr[b, t] = phys6[t + lag_turns] - phys6[t]
                        # Real lag-turn forward discounted return change / cumulative trajectory.
                        lag_ret_arr[b, t] = float(
                            (phys6[t + lag_turns, 0] - phys6[t, 0])
                            + 2.0 * (phys6[t + lag_turns, 1] - phys6[t, 1])
                            + 0.5 * (phys6[t + lag_turns, 2] - phys6[t, 2])
                        )
                        lag_mask[b, t] = True

        return (
            obs_arr,
            dt_arr,
            phase_arr,
            ep_start,
            dorm_arr,
            val_arr,
            delta_arr,
            lag_ret_arr,
            val_mask,
            lag_mask,
        )

    tr_raw = _raw_pack(tr_eps)
    ev_raw = _raw_pack(ev_eps)

    # Fit ALL feature/target normalization statistics STRICTLY on TRAIN worlds (zero leakage!).
    tr_obs, _, _, _, _, tr_val, tr_delta, tr_lag_score, tr_vmask, tr_lmask = tr_raw
    obs_mean = tr_obs[tr_vmask].mean(axis=0, dtype=np.float64)
    raw_obs_std = tr_obs[tr_vmask].std(axis=0, dtype=np.float64)
    dead_obs_cols = raw_obs_std < 1e-6
    obs_std = np.where(dead_obs_cols, 1.0, raw_obs_std)

    val_mean = float(tr_val[tr_vmask].mean())
    val_std = max(float(tr_val[tr_vmask].std()), 1e-3)

    delta_mean = tr_delta[tr_lmask].mean(axis=0)
    delta_std = np.maximum(tr_delta[tr_lmask].std(axis=0), 1e-3)

    event_threshold = float(np.median(tr_lag_score[tr_lmask]))

    def _finalize(
        raw: tuple[
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.bool_],
            NDArray[np.bool_],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.bool_],
            NDArray[np.bool_],
        ],
    ) -> RealTrajectoryBatch:
        obs_a, dt_a, ph_a, es_a, dm_a, v_a, d_a, ls_a, vm_a, lm_a = raw
        obs_n = np.clip((obs_a.astype(np.float64) - obs_mean) / obs_std, -10.0, 10.0).astype(
            np.float32
        )
        obs_n[:, :, dead_obs_cols] = 0.0
        obs_n[dm_a] = 0.0
        v_n = ((v_a - val_mean) / val_std).astype(np.float32)
        d_n = ((d_a - delta_mean) / delta_std).astype(np.float32)
        ev_bin = (ls_a > event_threshold).astype(np.float32)
        return RealTrajectoryBatch(
            obs=torch.from_numpy(obs_n),
            dt_prev_years=torch.from_numpy(dt_a),
            season_phase=torch.from_numpy(ph_a),
            episode_start=torch.from_numpy(es_a),
            is_dormant=torch.from_numpy(dm_a),
            value_target=torch.from_numpy(v_n),
            delta_target=torch.from_numpy(d_n),
            long_lag_event_target=torch.from_numpy(ev_bin),
            value_eval_mask=torch.from_numpy(vm_a),
            long_lag_eval_mask=torch.from_numpy(lm_a),
            lag_turns=lag_turns,
            value_scale=val_std,
        )

    return _finalize(tr_raw), _finalize(ev_raw)


def _build_causal_windows(
    mem_seq: torch.Tensor,
    active_mask: torch.Tensor,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, dim = mem_seq.shape
    device = mem_seq.device
    pad_mem = torch.zeros((bsz, window, dim), dtype=mem_seq.dtype, device=device)
    pad_act = torch.zeros((bsz, window), dtype=torch.bool, device=device)
    ext_mem = torch.cat([pad_mem, mem_seq], dim=1)
    ext_act = torch.cat([pad_act, active_mask], dim=1)
    windows = ext_mem[:, : seq_len + window - 1, :].unfold(dimension=1, size=window, step=1)
    windows = windows.transpose(2, 3).contiguous()
    win_masks = ext_act[:, : seq_len + window - 1].unfold(dimension=1, size=window, step=1)
    return windows, win_masks.contiguous()


class RealTrajectoryProbeModel(nn.Module):
    """Matched strictly-causal probe comparing Stateless vs Option A1 vs Option C1 (GTrXL)."""

    def __init__(
        self,
        obs_dim: int,
        dim: int,
        arm: ProbeArm,
        *,
        episodic_window: int = 16,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.dim = dim
        self.arm: ProbeArm = arm
        self.episodic_window = episodic_window

        self.in_proj = nn.Linear(obs_dim, dim, bias=True)
        self.in_norm = RMSNorm(dim)

        self.stateless_mlp: nn.Sequential | None = None
        self.gru: SemigroupLayerNormGRU | None = None
        self.episodic_attn: GTrXLEpisodicCrossAttention | None = None

        if arm == "stateless":
            self.stateless_mlp = nn.Sequential(
                nn.Linear(dim, dim * 2, bias=True),
                nn.SiLU(),
                nn.Linear(dim * 2, dim, bias=True),
                RMSNorm(dim),
            )
        else:
            self.gru = SemigroupLayerNormGRU(dim)
            if arm == "option_c1":
                self.episodic_attn = GTrXLEpisodicCrossAttention(
                    dim=dim, num_heads=num_heads, gate_bias=2.0
                )

        self.value_head = nn.Linear(dim, 1, bias=True)
        self.delta_head = nn.Linear(dim, DELTA_PROBE_DIM, bias=True)
        self.event_head = nn.Linear(dim, 1, bias=True)

    def forward(
        self, batch: RealTrajectoryBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_seq = F.silu(self.in_norm(self.in_proj(batch.obs)))
        if self.arm == "stateless":
            assert self.stateless_mlp is not None
            rep = u_seq + self.stateless_mlp(u_seq)
        else:
            assert self.gru is not None
            rep, _ = self.gru.forward_sequence(
                u_seq,
                batch.dt_prev_years,
                episode_start=batch.episode_start,
                is_dormant=batch.is_dormant,
                return_gates=False,
            )
            if self.arm == "option_c1":
                assert self.episodic_attn is not None
                bsz, seq_len, dim = rep.shape
                mem_source = u_seq + rep
                windows, win_masks = _build_causal_windows(
                    mem_source, ~batch.is_dormant, self.episodic_window
                )
                attended = self.episodic_attn(
                    rep.reshape(bsz * seq_len, dim),
                    windows.reshape(bsz * seq_len, self.episodic_window, dim),
                    memory_valid_mask=win_masks.reshape(bsz * seq_len, self.episodic_window),
                    return_gate_z=False,
                )
                rep = attended.reshape(bsz, seq_len, dim)
        val_pred = self.value_head(rep).squeeze(-1)
        delta_pred = self.delta_head(rep)
        event_logits = self.event_head(rep).squeeze(-1)
        return val_pred, delta_pred, event_logits


@dataclass(frozen=True)
class RealTrajectoryGTrXLReport:
    """Complete 3-seed real-trajectory report for Option A1 vs Stateless vs Option C1."""

    seeds: tuple[int, ...]
    train_worlds: tuple[int, ...]
    eval_worlds: tuple[int, ...]
    train_episodes: int
    eval_episodes: int
    seq_len: int
    lag_turns: int
    stateless_mae: float
    gru_small_mae: float
    gru_large_mae: float
    c1_mae: float
    stateless_delta_mae: float
    gru_small_delta_mae: float
    gru_large_delta_mae: float
    c1_delta_mae: float
    stateless_value_corr: float
    gru_small_value_corr: float
    gru_large_value_corr: float
    c1_value_corr: float
    long_lag_recall_stateless: float
    long_lag_recall_gru_small: float
    long_lag_recall_gru_large: float
    long_lag_recall_c1: float
    gru_beats_stateless: bool
    gtrxl_warranted: bool
    memory_utility_result: TemporalMemoryUtilityResult
    gtrxl_warrant_result: GTrXLWarrantResult
    per_seed_metrics: tuple[dict[str, float], ...]
    verdict_summary: str


def _pearson_f64(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.detach().double().reshape(-1)
    t = target.detach().double().reshape(-1)
    if p.numel() < 2:
        return 0.0
    dp = p - p.mean()
    dt = t - t.mean()
    denom = float(torch.sqrt((dp * dp).sum() * (dt * dt).sum()).item())
    if denom <= 1e-12:
        return 0.0
    return float(((dp * dt).sum() / denom).item())


def _train_and_eval_real_arm(
    arm: ProbeArm,
    dim: int,
    train_batch: RealTrajectoryBatch,
    eval_batch: RealTrajectoryBatch,
    *,
    seed: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    episodic_window: int,
) -> tuple[float, float, float, float]:
    """Train one arm on real episodes and return ``(val_mae, delta_mae, val_corr, lag_recall)``."""
    torch.manual_seed(seed)
    model = RealTrajectoryProbeModel(
        obs_dim=train_batch.obs_dim,
        dim=dim,
        arm=arm,
        episodic_window=episodic_window,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    v_mask_tr = train_batch.value_eval_mask
    l_mask_tr = train_batch.long_lag_eval_mask
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        v_pred, d_pred, e_logits = model(train_batch)
        loss_v = F.smooth_l1_loss(v_pred[v_mask_tr], train_batch.value_target[v_mask_tr])
        loss_d = F.smooth_l1_loss(d_pred[l_mask_tr], train_batch.delta_target[l_mask_tr])
        loss_e = F.binary_cross_entropy_with_logits(
            e_logits[l_mask_tr], train_batch.long_lag_event_target[l_mask_tr]
        )
        loss = loss_v + 1.0 * loss_d + 1.0 * loss_e
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        v_pred, d_pred, e_logits = model(eval_batch)
        vm = eval_batch.value_eval_mask
        lm = eval_batch.long_lag_eval_mask
        val_mae = float(
            (v_pred[vm].double() - eval_batch.value_target[vm].double()).abs().mean().item()
        )
        delta_mae = float(
            (d_pred[lm].double() - eval_batch.delta_target[lm].double()).abs().mean().item()
        )
        val_corr = _pearson_f64(v_pred[vm], eval_batch.value_target[vm])
        preds_bin = (e_logits[lm] >= 0.0).to(dtype=torch.float64)
        recall = float(
            (preds_bin == eval_batch.long_lag_event_target[lm].double()).double().mean().item()
        )
    return val_mae, delta_mae, val_corr, recall


def run_real_trajectory_gtrxl_diagnostic(
    train_episodes: Sequence[LiveCampEpisode],
    eval_episodes: Sequence[LiveCampEpisode],
    *,
    seeds: Sequence[int] = (0, 1, 2),
    lag_turns: int = 10,
    min_episode_len: int = 25,
    epochs: int = 60,
    lr: float = 3e-3,
    weight_decay: float = 1e-3,
    gru_small_dim: int = 64,
    gru_large_dim: int = 128,
    c1_dim: int = 64,
    episodic_window: int = 16,
) -> RealTrajectoryGTrXLReport:
    """Run 3-seed Stateless vs Option A1 (D=64, 128) vs Option C1 (D=64 + W=16) on real data."""
    seed_tuple = tuple(int(s) for s in seeds)
    if not seed_tuple or len(seed_tuple) > 3:
        raise ValueError(
            f"local diagnostic requires 1..3 seeds per AGENTS.md, got {len(seed_tuple)}"
        )

    train_worlds = tuple(sorted({ep.world_seed for ep in train_episodes}))
    eval_worlds = tuple(sorted({ep.world_seed for ep in eval_episodes}))
    guard_local_worlds((*train_worlds, *eval_worlds), "run_real_trajectory_gtrxl_diagnostic")

    train_batch, eval_batch = build_real_trajectory_batches(
        train_episodes,
        eval_episodes,
        lag_turns=lag_turns,
        min_episode_len=min_episode_len,
    )

    st_maes: list[float] = []
    gs_maes: list[float] = []
    gl_maes: list[float] = []
    c1_maes: list[float] = []

    st_d_maes: list[float] = []
    gs_d_maes: list[float] = []
    gl_d_maes: list[float] = []
    c1_d_maes: list[float] = []

    st_corrs: list[float] = []
    gs_corrs: list[float] = []
    gl_corrs: list[float] = []
    c1_corrs: list[float] = []

    st_recs: list[float] = []
    gs_recs: list[float] = []
    gl_recs: list[float] = []
    c1_recs: list[float] = []

    per_seed: list[dict[str, float]] = []

    for seed in seed_tuple:
        st_m, st_dm, st_c, st_r = _train_and_eval_real_arm(
            "stateless",
            gru_small_dim,
            train_batch,
            eval_batch,
            seed=seed,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            episodic_window=episodic_window,
        )
        gs_m, gs_dm, gs_c, gs_r = _train_and_eval_real_arm(
            "option_a1",
            gru_small_dim,
            train_batch,
            eval_batch,
            seed=seed,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            episodic_window=episodic_window,
        )
        gl_m, gl_dm, gl_c, gl_r = _train_and_eval_real_arm(
            "option_a1",
            gru_large_dim,
            train_batch,
            eval_batch,
            seed=seed,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            episodic_window=episodic_window,
        )
        c1_m, c1_dm, c1_c, c1_r = _train_and_eval_real_arm(
            "option_c1",
            c1_dim,
            train_batch,
            eval_batch,
            seed=seed,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            episodic_window=episodic_window,
        )

        st_maes.append(st_m)
        gs_maes.append(gs_m)
        gl_maes.append(gl_m)
        c1_maes.append(c1_m)

        st_d_maes.append(st_dm)
        gs_d_maes.append(gs_dm)
        gl_d_maes.append(gl_dm)
        c1_d_maes.append(c1_dm)

        st_corrs.append(st_c)
        gs_corrs.append(gs_c)
        gl_corrs.append(gl_c)
        c1_corrs.append(c1_c)

        st_recs.append(st_r)
        gs_recs.append(gs_r)
        gl_recs.append(gl_r)
        c1_recs.append(c1_r)

        per_seed.append(
            {
                "seed": float(seed),
                "stateless_mae": st_m,
                "gru_small_mae": gs_m,
                "gru_large_mae": gl_m,
                "c1_mae": c1_m,
                "stateless_delta_mae": st_dm,
                "gru_small_delta_mae": gs_dm,
                "gru_large_delta_mae": gl_dm,
                "c1_delta_mae": c1_dm,
                "stateless_value_corr": st_c,
                "gru_small_value_corr": gs_c,
                "gru_large_value_corr": gl_c,
                "c1_value_corr": c1_c,
                "long_lag_recall_stateless": st_r,
                "long_lag_recall_gru_small": gs_r,
                "long_lag_recall_gru_large": gl_r,
                "long_lag_recall_c1": c1_r,
            }
        )

    n = len(seed_tuple)
    utility_res = evaluate_temporal_memory_utility(
        gru_calibration_scores=gl_maes,
        stateless_calibration_scores=st_maes,
        gru_welfare_scores=gl_recs,
        stateless_welfare_scores=st_recs,
        min_paired_seeds=min(5, n),
        calibration_higher_is_better=False,
    )
    gaps_small = [c1 - gs for c1, gs in zip(c1_recs, gs_recs, strict=True)]
    gaps_large = [c1 - gl for c1, gl in zip(c1_recs, gl_recs, strict=True)]
    warrant_res = gtrxl_warrant_check(
        gaps_small,
        gaps_large,
        lag_turns=lag_turns,
        min_lag_turns=8,
        min_paired_seeds=max(3, min(5, n)),
    )

    def _mean(xs: Sequence[float]) -> float:
        return math.fsum(xs) / float(len(xs))

    st_mae_m, gs_mae_m, gl_mae_m, c1_mae_m = (
        _mean(st_maes),
        _mean(gs_maes),
        _mean(gl_maes),
        _mean(c1_maes),
    )
    st_dm_m, gs_dm_m, gl_dm_m, c1_dm_m = (
        _mean(st_d_maes),
        _mean(gs_d_maes),
        _mean(gl_d_maes),
        _mean(c1_d_maes),
    )
    st_c_m, gs_c_m, gl_c_m, c1_c_m = (
        _mean(st_corrs),
        _mean(gs_corrs),
        _mean(gl_corrs),
        _mean(c1_corrs),
    )
    st_r_m, gs_r_m, gl_r_m, c1_r_m = (
        _mean(st_recs),
        _mean(gs_recs),
        _mean(gl_recs),
        _mean(c1_recs),
    )

    reason_str = ",".join(warrant_res.reasons) if warrant_res.reasons else "none"
    verdict = (
        f"Real b39ce24+#59 3-seed diagnostic (train={train_worlds} -> eval={eval_worlds}, "
        f"T={eval_batch.seq_len}, lag={lag_turns}t): "
        f"val_MAE stateless={st_mae_m:.4f}, gru64={gs_mae_m:.4f}, gru128={gl_mae_m:.4f}, "
        f"c1={c1_mae_m:.4f}; delta10_MAE stateless={st_dm_m:.4f}, gru64={gs_dm_m:.4f}, "
        f"gru128={gl_dm_m:.4f}, c1={c1_dm_m:.4f}; "
        f"lag10_recall stateless={st_r_m:.4f}, gru64={gs_r_m:.4f}, gru128={gl_r_m:.4f}, "
        f"c1={c1_r_m:.4f}; gru_beats_stateless={utility_res.passed}; "
        f"gtrxl_warranted={warrant_res.warranted} (reasons={reason_str})."
    )

    return RealTrajectoryGTrXLReport(
        seeds=seed_tuple,
        train_worlds=train_worlds,
        eval_worlds=eval_worlds,
        train_episodes=train_batch.batch_size,
        eval_episodes=eval_batch.batch_size,
        seq_len=eval_batch.seq_len,
        lag_turns=lag_turns,
        stateless_mae=st_mae_m,
        gru_small_mae=gs_mae_m,
        gru_large_mae=gl_mae_m,
        c1_mae=c1_mae_m,
        stateless_delta_mae=st_dm_m,
        gru_small_delta_mae=gs_dm_m,
        gru_large_delta_mae=gl_dm_m,
        c1_delta_mae=c1_dm_m,
        stateless_value_corr=st_c_m,
        gru_small_value_corr=gs_c_m,
        gru_large_value_corr=gl_c_m,
        c1_value_corr=c1_c_m,
        long_lag_recall_stateless=st_r_m,
        long_lag_recall_gru_small=gs_r_m,
        long_lag_recall_gru_large=gl_r_m,
        long_lag_recall_c1=c1_r_m,
        gru_beats_stateless=utility_res.passed,
        gtrxl_warranted=warrant_res.warranted,
        memory_utility_result=utility_res,
        gtrxl_warrant_result=warrant_res,
        per_seed_metrics=tuple(per_seed),
        verdict_summary=verdict,
    )


__all__ = [
    "DEFAULT_BRIDGE_DLL",
    "DELTA_PROBE_DIM",
    "REAL_DIAG_SCHEMA",
    "ApportionmentCheckRecord",
    "LiveCampEpisode",
    "LiveCampStep",
    "LiveP0ToP4Report",
    "LiveWorldCollection",
    "MeteredR6SimBridge",
    "RealTrajectoryBatch",
    "RealTrajectoryGTrXLReport",
    "RealTrajectoryProbeModel",
    "StepTelemetryRecord",
    "build_live_normalizer_specs",
    "build_real_trajectory_batches",
    "build_thriving_directive",
    "collect_live_world_trajectories",
    "extract_observation_action_masks",
    "extract_season_phase_from_core",
    "fit_live_normalizer_on_episodes",
    "guard_local_worlds",
    "make_live_bridge_config",
    "make_live_neural_continuation_fn",
    "obs_np_to_tensors",
    "run_live_p0_to_p4_smoke",
    "run_real_trajectory_gtrxl_diagnostic",
    "write_live_episodes_to_shard",
]
