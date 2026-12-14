"""Option A1 + C1-hook neural model suite for Anthropocene RL Round 6 (r6).

Implements the full decision-locked architecture from
``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md`` (Sections 2.4-2.5, 3.1-3.3, 4.2,
5.1-5.3, and ``IF-3``..``IF-8``):

- :class:`R6ModelConfig`: validated model hyperparameters supporting both
  ``"r6"`` (Contract 14 / Schema 33 / Privileged v2) and ``"r5_compat"``
  (Contract 13 / Privileged v1) modes, plus ``use_gru``, ``autoregressive``,
  ``split_task_gru``, and ``episodic_window`` (Phase-2 Option C1) toggles.
- :class:`ElderObservationEncoderV2`: hierarchical local-activity + global-entity
  Pre-RMSNorm/QK-Norm SwiGLU Transformer with 4-token global register readout,
  zero slot embeddings, zero-init bounded FiLM personality conditioning,
  ``zero_dead_input_columns``, and optional Privileged v2/v1 critic token streams.
- :class:`ElderActorV2`: asymmetric actor (fail-closed via
  :func:`assert_actor_batch_isolated`) with pre-action ``SemigroupLayerNormGRU``,
  optional ``GTrXLEpisodicCrossAttention``, ``PostGRUMemoryToEntityFiLM``,
  4-Stage Autoregressive (or parallel) Action Schema 13 decoder, zero-time retry
  resampling of ``RETRY_RESAMPLED_HEADS`` with frozen ``h_t``, training-only
  action-history dropout, and ``("encoder", "gru", "heads")`` param naming.
- :class:`ElderTaskCriticV2`: shared Privileged v2 encoder + shared (or split)
  ``SemigroupLayerNormGRU(256)`` + dedicated QoL/Pop FiLM residual adapters +
  unified Symlog HL-Gauss (``K=101``) heads + ``aux_dynamics`` (32+12) +
  ``aux_viability`` (4) + zero-time ``retry_value`` support.
- :class:`ElderCostCriticsV2`: two independent leaner Privileged v2 networks
  (``d=96, H=3, d_ff=144, L_loc=1, L_glob=2, D_gru=128``) for ``feasibility``
  and ``settlement_guard`` with zero-time ``retry_value`` support.
- :class:`ElderActionAdvantageV2`: entity-aligned action advantage head over
  detached critic tokens + ``build_entity_action_annotations`` + ``[CAND_MACRO]``
  + ``[HORIZON_CONT]`` with 4 zero-initialized objective heads (``Q === V`` at init).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, overload

import torch
import torch.nn.functional as F
from torch import nn

from .r6_action_codec import (
    ACTION_SCHEMA_13_HEADS,
    ACTIVITY_ANNOTATION_WIDTH,
    BETA_LEVER_HEADS,
    BINARY_TOGGLE_HEADS,
    CAND_MACRO_WIDTH,
    CIVIC_FOCUS_COUNT,
    EXPEDITION_MODE_COUNT,
    FISSION_POLICY_COUNT,
    HORIZON_CONT_WIDTH,
    IMMIGRATION_POLICY_COUNT,
    IRRIGATION_TARGET_NONE,
    LOG_GAUSSIAN_LEVER_HEADS,
    MOVEMENT_MODE_COUNT,
    PASTURE_MODE_COUNT,
    POINTER_ANNOTATION_WIDTH,
    RETRY_RESAMPLED_HEADS,
    SPECIALTY_ANNOTATION_WIDTH,
    TRADE_GATE_COUNT,
    TRADE_GROUP_ANNOTATION_WIDTH,
    WEIR_TARGET_NONE,
    ActionSchema13Sample,
    ConditionalActionMasks,
    EntityActionAnnotations,
    ObservationActionMasks,
    aln_simplex_from_latent,
    beta_concentration_from_logits,
    build_entity_action_annotations,
    compute_conditional_action_masks,
    decode_log1p_nonnegative,
    decode_trade_value,
    masked_aln_log_prob_and_entropy,
    masked_bernoulli_log_prob_and_entropy,
    masked_beta_log_prob_and_entropy,
    masked_categorical_log_prob_and_entropy,
    masked_log_gaussian_log_prob_and_entropy,
)
from .r6_blocks import (
    DEFAULT_GTRXL_GATE_BIAS,
    DEFAULT_NORM_EPS,
    MASK_FILL_VALUE,
    EntityTransformerBlock,
    GlobalRegisterReadout,
    GTrXLEpisodicCrossAttention,
    PostGRUMemoryToEntityFiLM,
    RMSNorm,
    SemigroupLayerNormGRU,
    ZeroInitBoundedFiLM,
)
from .r6_contracts import (
    ACTIVITY_FEATURE_WIDTH,
    ACTIVITY_ROWS,
    ACTOR_MODEL_GLOBAL_SETS,
    CORE_WIDTH,
    JOINED_RESOURCE_WIDTH,
    LIVESTOCK_SPECIES_ROWS,
    R5_COMPAT_ADAPTER_SPEC,
    RESOURCE_ROWS,
    ROLE_ROWS,
    SPECIALTY_ROWS,
    TRADE_GROUP_ROWS,
)
from .r6_memory import (
    DEFAULT_EPISODIC_WINDOW,
    DEFAULT_PREV_ACTION_DIM,
    DEFAULT_PREV_FEEDBACK_DIM,
    advance_episodic_ring_buffer,
)
from .r6_normalizer import zero_dead_input_columns as zero_linear_dead_columns
from .r6_privileged import (
    PRIVILEGED_CRITIC_PREFIX,
    PRIVILEGED_LAYOUT_V2,
    PRIVILEGED_SHARD_PREFIX,
    assert_actor_batch_isolated,
)

ContractMode = Literal["r6", "r5_compat"]

TIME_PHASE_DIM: Final[int] = 24
PERSONALITY_DIM: Final[int] = 2
ACTOR_AUX_DELTA_DIM: Final[int] = 32
AUX_DYNAMICS_CONT_DIM: Final[int] = 32
AUX_DYNAMICS_EVENT_DIM: Final[int] = 12
AUX_VIABILITY_DIM: Final[int] = 4
ALN_LOG_STD_MIN: Final[float] = -5.0
ALN_LOG_STD_MAX: Final[float] = 1.0
LOG_GAUSSIAN_LOG_STD_MIN: Final[float] = -5.0
LOG_GAUSSIAN_LOG_STD_MAX: Final[float] = 1.0
DEFAULT_R5_CORE_WIDTH: Final[int] = 145

# Contract-13 Privileged v1 layout (5 families / 31 rows = 27 base + 4 overflow).
_R5_PRIVILEGED_FAMILIES: Final[tuple[tuple[str, int, int, bool], ...]] = (
    ("core", 1, 10, False),
    ("fields", 17, 19, True),
    ("herds", 9, 24, True),
    ("unlocks", 2, 28, True),
    ("economy", 2, 64, True),
)

_STAGE1_CAT_SPECS: Final[tuple[tuple[str, int], ...]] = (
    ("movement_mode", MOVEMENT_MODE_COUNT),
    ("fission_policy", FISSION_POLICY_COUNT),
    ("immigration_policy", IMMIGRATION_POLICY_COUNT),
    ("civic_focus", CIVIC_FOCUS_COUNT),
    ("pasture_mode", PASTURE_MODE_COUNT),
    ("expedition_mode", EXPEDITION_MODE_COUNT),
)

_STAGE2_POINTER_SPECS: Final[tuple[tuple[str, str, bool], ...]] = (
    ("local_site_ptr", "local_sites", False),
    ("regional_ptr", "regional_prospects", False),
    ("weir_target_row", "fishing_grounds", True),
    ("irrigation_target_row", "irrigation_candidates", True),
    ("pasture_destination_row", "pasture_candidates", False),
    ("expedition_site_row", "expedition_sites", False),
)

_ADVANTAGE_OBJECTIVES: Final[tuple[str, ...]] = ("qol", "pop", "feas", "guard")


def _require_pos_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _require_nonneg_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


@dataclass(frozen=True)
class R6ModelConfig:
    """Validated hyperparameter configuration for all Round-6 Option C1 (default) / A1 models."""

    d_model: int = 128
    num_heads: int = 4
    d_ff: int = 192
    actor_loc_layers: int = 2
    actor_glob_layers: int = 3
    critic_loc_layers: int = 2
    critic_glob_layers: int = 3
    cost_d_model: int = 96
    cost_heads: int = 3
    cost_d_ff: int = 144
    cost_loc_layers: int = 1
    cost_glob_layers: int = 2
    gru_dim: int = 256
    cost_gru_dim: int = 128
    num_registers: int = 4
    use_gru: bool = True
    autoregressive: bool = True
    split_task_gru: bool = False
    episodic_window: int = DEFAULT_EPISODIC_WINDOW
    cost_episodic_window: int = 0
    hl_gauss_bins: int = 101
    contract_mode: ContractMode = "r6"
    r5_core_width: int = DEFAULT_R5_CORE_WIDTH
    film_bound: float = 1.0

    def __post_init__(self) -> None:
        _require_pos_int(self.d_model, "d_model")
        _require_pos_int(self.num_heads, "num_heads")
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        _require_pos_int(self.d_ff, "d_ff")
        _require_pos_int(self.actor_loc_layers, "actor_loc_layers")
        _require_pos_int(self.actor_glob_layers, "actor_glob_layers")
        _require_pos_int(self.critic_loc_layers, "critic_loc_layers")
        _require_pos_int(self.critic_glob_layers, "critic_glob_layers")
        _require_pos_int(self.cost_d_model, "cost_d_model")
        _require_pos_int(self.cost_heads, "cost_heads")
        if self.cost_d_model % self.cost_heads != 0:
            raise ValueError("cost_d_model must be divisible by cost_heads")
        _require_pos_int(self.cost_d_ff, "cost_d_ff")
        _require_pos_int(self.cost_loc_layers, "cost_loc_layers")
        _require_pos_int(self.cost_glob_layers, "cost_glob_layers")
        _require_pos_int(self.gru_dim, "gru_dim")
        _require_pos_int(self.cost_gru_dim, "cost_gru_dim")
        _require_pos_int(self.num_registers, "num_registers")
        _require_nonneg_int(self.episodic_window, "episodic_window")
        _require_nonneg_int(self.cost_episodic_window, "cost_episodic_window")
        if self.hl_gauss_bins < 2:
            raise ValueError(f"hl_gauss_bins must be >= 2, got {self.hl_gauss_bins}")
        if self.contract_mode not in ("r6", "r5_compat"):
            raise ValueError(f"unsupported contract_mode {self.contract_mode!r}")
        _require_pos_int(self.r5_core_width, "r5_core_width")
        if not math.isfinite(self.film_bound) or self.film_bound <= 0.0:
            raise ValueError(f"film_bound must be finite and positive, got {self.film_bound}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
            "actor_loc_layers": self.actor_loc_layers,
            "actor_glob_layers": self.actor_glob_layers,
            "critic_loc_layers": self.critic_loc_layers,
            "critic_glob_layers": self.critic_glob_layers,
            "cost_d_model": self.cost_d_model,
            "cost_heads": self.cost_heads,
            "cost_d_ff": self.cost_d_ff,
            "cost_loc_layers": self.cost_loc_layers,
            "cost_glob_layers": self.cost_glob_layers,
            "gru_dim": self.gru_dim,
            "cost_gru_dim": self.cost_gru_dim,
            "num_registers": self.num_registers,
            "use_gru": self.use_gru,
            "autoregressive": self.autoregressive,
            "split_task_gru": self.split_task_gru,
            "episodic_window": self.episodic_window,
            "cost_episodic_window": self.cost_episodic_window,
            "hl_gauss_bins": self.hl_gauss_bins,
            "contract_mode": self.contract_mode,
            "r5_core_width": self.r5_core_width,
            "film_bound": self.film_bound,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> R6ModelConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("R6ModelConfig payload must be a Mapping")
        return cls(**dict(payload))


def build_causal_episodic_windows(
    h_seq: torch.Tensor,
    window: int,
    *,
    init_buf: torch.Tensor | None = None,
    init_valid: torch.Tensor | None = None,
    episode_start: torch.Tensor | None = None,
    is_dormant: torch.Tensor | None = None,
    is_zero_time_retry: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct strictly causal episodic ring-buffer windows across a sequence ``[B, T, D]``.

    At step ``t``, ``mem_seq[:, t]`` and ``valid_seq[:, t]`` hold the ring buffer of the
    previous ``window`` committed active ``h`` states **strictly before** step ``t``:

    * ``episode_start[:, t]`` clears the buffer to ``(zeros, False)`` **before** step ``t``
      attends.
    * ``h_seq[:, t]`` is pushed into the newest slot ``W-1`` **after** step ``t`` ONLY when
      ``~is_dormant[:, t] & ~is_zero_time_retry[:, t]``.

    Returns ``(mem_seq [B, T, W, D], valid_seq [B, T, W], next_buf [B, W, D], next_valid [B, W])``.
    """
    if not isinstance(h_seq, torch.Tensor) or h_seq.ndim != 3 or not h_seq.is_floating_point():
        raise ValueError(
            f"h_seq must be a 3D floating-point tensor [B, T, D], got {type(h_seq).__name__}"
        )
    win = _require_nonneg_int(window, "window")
    bsz, seq_len, dim = h_seq.shape
    device = h_seq.device
    dtype = h_seq.dtype

    for name, mask in (
        ("episode_start", episode_start),
        ("is_dormant", is_dormant),
        ("is_zero_time_retry", is_zero_time_retry),
    ):
        if mask is not None and (
            mask.dtype != torch.bool or tuple(mask.shape) != (bsz, seq_len)
        ):
            raise ValueError(
                f"{name} must be bool of shape {(bsz, seq_len)}, "
                f"got {mask.dtype} {tuple(mask.shape)}"
            )

    if init_buf is None:
        cur_buf = torch.zeros((bsz, win, dim), dtype=dtype, device=device)
    else:
        if tuple(init_buf.shape) != (bsz, win, dim):
            raise ValueError(
                f"init_buf must have shape {(bsz, win, dim)}, got {tuple(init_buf.shape)}"
            )
        cur_buf = init_buf.to(device=device, dtype=dtype)

    if init_valid is None:
        cur_valid = (
            torch.zeros((bsz, win), dtype=torch.bool, device=device)
            if init_buf is None
            else torch.ones((bsz, win), dtype=torch.bool, device=device)
        )
    else:
        if init_valid.dtype != torch.bool or tuple(init_valid.shape) != (bsz, win):
            raise ValueError(
                f"init_valid must be bool of shape {(bsz, win)}, "
                f"got {init_valid.dtype} {tuple(init_valid.shape)}"
            )
        cur_valid = init_valid.to(device=device)

    if seq_len == 0:
        empty_mem = torch.empty((bsz, 0, win, dim), dtype=dtype, device=device)
        empty_val = torch.empty((bsz, 0, win), dtype=torch.bool, device=device)
        return empty_mem, empty_val, cur_buf, cur_valid

    mem_list: list[torch.Tensor] = []
    valid_list: list[torch.Tensor] = []
    for t in range(seq_len):
        if episode_start is not None:
            ep_t = episode_start[:, t].to(device=device)
            buf_for_t = torch.where(ep_t[:, None, None], torch.zeros_like(cur_buf), cur_buf)
            valid_for_t = (~ep_t[:, None]) & cur_valid
        else:
            buf_for_t = cur_buf
            valid_for_t = cur_valid

        mem_list.append(buf_for_t)
        valid_list.append(valid_for_t)

        dorm_t = None if is_dormant is None else is_dormant[:, t]
        retry_t: torch.Tensor | bool = (
            False if is_zero_time_retry is None else is_zero_time_retry[:, t]
        )
        cur_buf, cur_valid = advance_episodic_ring_buffer(
            buf_for_t,
            valid_for_t,
            h_seq[:, t, :],
            episode_start=None,
            is_dormant=dorm_t,
            is_zero_time_retry=retry_t,
        )

    return torch.stack(mem_list, dim=1), torch.stack(valid_list, dim=1), cur_buf, cur_valid


def _prepare_step_episodic_memory(
    bsz: int,
    window: int,
    dim: int,
    device: torch.device,
    *,
    episodic_memory: torch.Tensor | None,
    episodic_valid_mask: torch.Tensor | None,
    episode_start: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve and episode-start-clear single-step episodic memory ``(buf, valid)``."""
    if episodic_memory is None:
        buf_in = torch.zeros((bsz, window, dim), dtype=torch.float32, device=device)
        valid_in = (
            torch.zeros((bsz, window), dtype=torch.bool, device=device)
            if episodic_valid_mask is None
            else episodic_valid_mask.to(device=device, dtype=torch.bool)
        )
    else:
        buf_in = episodic_memory.to(device=device, dtype=torch.float32)
        valid_in = (
            torch.ones((bsz, buf_in.shape[1]), dtype=torch.bool, device=device)
            if episodic_valid_mask is None
            else episodic_valid_mask.to(device=device, dtype=torch.bool)
        )
    if episode_start is not None:
        ep_b = episode_start.to(device=device, dtype=torch.bool)
        buf_eff = torch.where(ep_b[:, None, None], torch.zeros_like(buf_in), buf_in)
        valid_eff = (~ep_b[:, None]) & valid_in
        return buf_eff, valid_eff
    return buf_in, valid_in


def encode_time_phase(
    dt_prev: torch.Tensor,
    dt_next: torch.Tensor,
    season_phase: torch.Tensor,
) -> torch.Tensor:
    """Encode ``(dt_prev, dt_next, season_phase)`` into ``float32[..., 24]``.

    Captures multi-scale ``SmoothCalendar`` durations (``0.25y``..``100y``),
    exponential decay landmarks, zero-time indicator, and 4 seasonal harmonics.
    """
    dt_p = dt_prev.to(dtype=torch.float32).clamp(min=0.0)
    dt_n = dt_next.to(dtype=torch.float32).clamp(min=0.0)
    phase = season_phase.to(dtype=torch.float32)

    scales = (0.25, 1.0, 5.0, 20.0, 100.0)
    prev_feats = [torch.log1p(dt_p / s) for s in scales]
    prev_feats.extend(
        [
            torch.exp(-dt_p / 20.0),
            torch.exp(-dt_p / 400.0),
            (dt_p == 0.0).to(dtype=torch.float32),
        ]
    )
    next_feats = [torch.log1p(dt_n / s) for s in scales]
    next_feats.extend(
        [
            torch.exp(-dt_n / 20.0),
            torch.exp(-dt_n / 400.0),
            torch.log1p(dt_n) - torch.log1p(dt_p),
        ]
    )
    two_pi = 2.0 * math.pi
    season_feats: list[torch.Tensor] = []
    for k in (1.0, 2.0, 3.0, 4.0):
        angle = two_pi * k * phase
        season_feats.append(torch.sin(angle))
        season_feats.append(torch.cos(angle))

    return torch.stack((*prev_feats, *next_feats, *season_feats), dim=-1)


@dataclass(frozen=True)
class EncodedObservation:
    """Structured contextual entity representation from :class:`ElderObservationEncoderV2`."""

    z_t: torch.Tensor  # [B, out_dim]
    global_tokens: torch.Tensor  # [B, S_glob, d_model]
    global_valid_mask: torch.Tensor  # [B, S_glob] bool
    family_tokens: dict[str, torch.Tensor]
    family_valid_masks: dict[str, torch.Tensor]
    local_activities: torch.Tensor  # [B, R, A, d_model]
    local_activities_mask: torch.Tensor  # [B, R, A] bool
    priv_summary: torch.Tensor | None = None  # [B, d_model] when include_privileged=True
    attn_entropy: dict[str, torch.Tensor] | None = None


class _FamilySpecInternal:
    __slots__ = ("name", "overflow", "rows", "width")

    def __init__(self, name: str, rows: int, width: int, overflow: bool = False) -> None:
        self.name = name
        self.rows = rows
        self.width = width
        self.overflow = overflow


class ElderObservationEncoderV2(nn.Module):
    """Hierarchical local-activity + global-entity Pre-RMSNorm/QK-Norm SwiGLU encoder.

    Zero ``legacy_position`` slot embeddings: every entity set is permutation-equivariant
    and the 4-token :class:`GlobalRegisterReadout` is permutation-invariant.
    """

    def __init__(
        self,
        config: R6ModelConfig,
        *,
        include_privileged: bool = False,
        d_model: int | None = None,
        num_heads: int | None = None,
        d_ff: int | None = None,
        loc_layers: int | None = None,
        glob_layers: int | None = None,
        out_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.include_privileged = bool(include_privileged)
        self.contract_mode = config.contract_mode
        self.d_model = config.d_model if d_model is None else _require_pos_int(d_model, "d_model")
        self.num_heads = (
            config.num_heads if num_heads is None else _require_pos_int(num_heads, "num_heads")
        )
        self.d_ff = config.d_ff if d_ff is None else _require_pos_int(d_ff, "d_ff")
        self.loc_layers = (
            (config.critic_loc_layers if include_privileged else config.actor_loc_layers)
            if loc_layers is None
            else _require_pos_int(loc_layers, "loc_layers")
        )
        self.glob_layers = (
            (config.critic_glob_layers if include_privileged else config.actor_glob_layers)
            if glob_layers is None
            else _require_pos_int(glob_layers, "glob_layers")
        )
        self.out_dim = config.gru_dim if out_dim is None else _require_pos_int(out_dim, "out_dim")

        if self.contract_mode == "r6":
            self.core_width = CORE_WIDTH
            self.role_rows = ROLE_ROWS
            self.activity_rows = ACTIVITY_ROWS
            self.activity_width = ACTIVITY_FEATURE_WIDTH
            self.global_specs: tuple[_FamilySpecInternal, ...] = tuple(
                _FamilySpecInternal(s.name, s.max_rows, s.width, False)
                for s in ACTOR_MODEL_GLOBAL_SETS
            )
            self.priv_specs: tuple[_FamilySpecInternal, ...] = (
                tuple(
                    _FamilySpecInternal(f.name, f.rows, f.width, f.overflow)
                    for f in PRIVILEGED_LAYOUT_V2.families
                )
                if include_privileged
                else ()
            )
        else:
            r5 = R5_COMPAT_ADAPTER_SPEC
            self.core_width = config.r5_core_width
            self.role_rows = r5.role_rows
            self.activity_rows = r5.activity_rows
            self.activity_width = r5.activity_feature_width
            r5_global: list[_FamilySpecInternal] = [
                _FamilySpecInternal(name, rows, width, False)
                for name, rows, width in r5.legacy_sets
            ]
            r5_global.append(
                _FamilySpecInternal("specialties", r5.specialty_rows, r5.specialty_feature_width)
            )
            r5_global.append(
                _FamilySpecInternal(
                    "labor_resources", r5.resource_rows, r5.resource_feature_width
                )
            )
            self.global_specs = tuple(r5_global)
            self.priv_specs = (
                tuple(
                    _FamilySpecInternal(name, rows, width, overflow)
                    for name, rows, width, overflow in _R5_PRIVILEGED_FAMILIES
                )
                if include_privileged
                else ()
            )

        # Core projection (2-layer MLP with first layer exposed for zero_dead_input_columns).
        self.core_proj = nn.Linear(self.core_width, self.d_model, bias=True)
        self.core_norm = RMSNorm(self.d_model, eps=DEFAULT_NORM_EPS)
        self.core_proj2 = nn.Linear(self.d_model, self.d_model, bias=False)

        # Local activity projection + local Transformer stack + masked-mean pool to specialties.
        self.activity_proj = nn.Linear(self.activity_width, self.d_model, bias=True)
        self.activity_norm = RMSNorm(self.d_model, eps=DEFAULT_NORM_EPS)
        self.activity_proj2 = nn.Linear(self.d_model, self.d_model, bias=False)
        self.local_blocks = nn.ModuleList(
            [
                EntityTransformerBlock(
                    self.d_model,
                    self.num_heads,
                    self.d_ff,
                    cond_dim=PERSONALITY_DIM,
                    film_bound=config.film_bound,
                )
                for _ in range(self.loc_layers)
            ]
        )
        self.activity_pool_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.activity_pool_norm = RMSNorm(self.d_model, eps=DEFAULT_NORM_EPS)

        # Per-family input projections & RMSNorms (no slot/position embeddings!).
        self.family_projs = nn.ModuleDict()
        self.family_norms = nn.ModuleDict()
        for spec in self.global_specs:
            self.family_projs[spec.name] = nn.Linear(spec.width, self.d_model, bias=True)
            self.family_norms[spec.name] = RMSNorm(self.d_model, eps=DEFAULT_NORM_EPS)

        # Family type embeddings: index 0 = village_core, 1..M = global entity sets.
        self.family_type_embed = nn.Embedding(1 + len(self.global_specs), self.d_model)
        nn.init.normal_(self.family_type_embed.weight, std=0.02)

        # Optional critic-only Privileged v2/v1 projections + type & overflow embeddings.
        self.priv_projs = nn.ModuleDict()
        self.priv_norms = nn.ModuleDict()
        self.priv_type_embed: nn.Embedding | None = None
        self.priv_overflow_embed: nn.Parameter | None = None
        self.priv_summary_proj: nn.Linear | None = None
        self.priv_summary_norm: RMSNorm | None = None
        if include_privileged:
            for pspec in self.priv_specs:
                self.priv_projs[pspec.name] = nn.Linear(pspec.width, self.d_model, bias=True)
                self.priv_norms[pspec.name] = RMSNorm(self.d_model, eps=DEFAULT_NORM_EPS)
            self.priv_type_embed = nn.Embedding(len(self.priv_specs), self.d_model)
            nn.init.normal_(self.priv_type_embed.weight, std=0.02)
            self.priv_overflow_embed = nn.Parameter(torch.zeros(self.d_model, dtype=torch.float32))
            self.priv_summary_proj = nn.Linear(self.d_model, self.d_model, bias=False)
            self.priv_summary_norm = RMSNorm(self.d_model, eps=DEFAULT_NORM_EPS)

        # Global Transformer stack + 4-token GlobalRegisterReadout.
        self.global_blocks = nn.ModuleList(
            [
                EntityTransformerBlock(
                    self.d_model,
                    self.num_heads,
                    self.d_ff,
                    cond_dim=PERSONALITY_DIM,
                    film_bound=config.film_bound,
                )
                for _ in range(self.glob_layers)
            ]
        )
        self.register_readout = GlobalRegisterReadout(
            num_registers=config.num_registers,
            d_model=self.d_model,
            out_dim=self.out_dim,
        )

    @property
    def global_token_cap(self) -> int:
        base = self.config.num_registers + 1 + sum(s.rows for s in self.global_specs)
        priv = sum(s.rows for s in self.priv_specs)
        return base + priv

    def zero_dead_input_columns(
        self,
        dead_masks: Mapping[str, torch.Tensor | Sequence[bool]],
    ) -> dict[str, int]:
        """Zero first-layer weight columns for every family present in ``dead_masks``."""
        counts: dict[str, int] = {}
        for key, mask in dead_masks.items():
            layer: nn.Linear | None = None
            if key in ("village_core", "core"):
                layer = self.core_proj
            elif key in ("activities", "labor_activities"):
                layer = self.activity_proj
            elif key in self.family_projs:
                mod = self.family_projs[key]
                assert isinstance(mod, nn.Linear)
                layer = mod
            elif self.include_privileged:
                priv_name = key
                if key.startswith(PRIVILEGED_CRITIC_PREFIX):
                    priv_name = key[len(PRIVILEGED_CRITIC_PREFIX) :]
                elif key.startswith(PRIVILEGED_SHARD_PREFIX):
                    priv_name = key[len(PRIVILEGED_SHARD_PREFIX) :]
                if priv_name in self.priv_projs:
                    pmod = self.priv_projs[priv_name]
                    assert isinstance(pmod, nn.Linear)
                    layer = pmod
            if layer is not None:
                counts[key] = zero_linear_dead_columns(layer, mask)
        return counts

    def _get_core(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if "village_core" in obs:
            core = obs["village_core"]
        elif "core" in obs:
            core = obs["core"]
        else:
            raise KeyError("observation mapping must contain 'village_core' or 'core'")
        if core.ndim != 2 or core.shape[-1] != self.core_width:
            raise ValueError(
                f"core tensor must have shape [B, {self.core_width}], got {tuple(core.shape)}"
            )
        return core.to(dtype=torch.float32)

    def _get_joined_resources(
        self,
        obs: Mapping[str, torch.Tensor],
        bsz: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if "resources_commodities" in obs:
            feats = obs["resources_commodities"].to(device=device, dtype=torch.float32)
            mask = obs.get("resources_commodities_present")
            present = (
                torch.ones((bsz, RESOURCE_ROWS), dtype=torch.bool, device=device)
                if mask is None
                else mask.to(device=device, dtype=torch.bool)
            )
            return feats, present

        res = obs.get("labor_resources")
        if res is None:
            return (
                torch.zeros(
                    (bsz, RESOURCE_ROWS, JOINED_RESOURCE_WIDTH), dtype=torch.float32, device=device
                ),
                torch.zeros((bsz, RESOURCE_ROWS), dtype=torch.bool, device=device),
            )
        res_f = res.to(device=device, dtype=torch.float32)
        res_p = obs.get("labor_resources_present")
        present = (
            torch.ones((bsz, RESOURCE_ROWS), dtype=torch.bool, device=device)
            if res_p is None
            else res_p.to(device=device, dtype=torch.bool)
        )
        comm = obs.get("commodities")
        comm_padded = torch.zeros((bsz, RESOURCE_ROWS, 10), dtype=torch.float32, device=device)
        if comm is not None:
            comm_f = comm.to(device=device, dtype=torch.float32)
            rows_c = min(comm_f.shape[1], RESOURCE_ROWS)
            comm_padded[:, :rows_c, : comm_f.shape[-1]] = comm_f[:, :rows_c, :]
        hist = obs.get("resources_history")
        hist_f = (
            torch.zeros((bsz, RESOURCE_ROWS, 6), dtype=torch.float32, device=device)
            if hist is None
            else hist.to(device=device, dtype=torch.float32)
        )
        return torch.cat((res_f, comm_padded, hist_f), dim=-1), present

    def _get_activities(
        self,
        obs: Mapping[str, torch.Tensor],
        bsz: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        act_key = "activities" if self.contract_mode == "r6" else "labor_activities"
        raw = obs.get(act_key)
        if raw is None and act_key == "labor_activities":
            raw = obs.get("activities")
        if raw is None:
            return (
                torch.zeros(
                    (bsz, self.role_rows, self.activity_rows, self.activity_width),
                    dtype=torch.float32,
                    device=device,
                ),
                torch.zeros(
                    (bsz, self.role_rows, self.activity_rows),
                    dtype=torch.bool,
                    device=device,
                ),
            )
        feats = raw.to(device=device, dtype=torch.float32)
        if feats.ndim == 3 and feats.shape[1] == self.role_rows * self.activity_rows:
            feats = feats.reshape(bsz, self.role_rows, self.activity_rows, self.activity_width)
        exp_act_shape = (bsz, self.role_rows, self.activity_rows, self.activity_width)
        if tuple(feats.shape) != exp_act_shape:
            raise ValueError(
                f"{act_key} must have shape {exp_act_shape}, got {tuple(feats.shape)}"
            )
        mask = obs.get(f"{act_key}_present")
        if mask is None and act_key == "labor_activities":
            mask = obs.get("activities_present")
        if mask is None:
            present = torch.ones(
                (bsz, self.role_rows, self.activity_rows), dtype=torch.bool, device=device
            )
        else:
            present = mask.to(device=device, dtype=torch.bool)
            if present.ndim == 2 and present.shape[1] == self.role_rows * self.activity_rows:
                present = present.reshape(bsz, self.role_rows, self.activity_rows)
        return feats, present

    def forward(
        self,
        obs: Mapping[str, torch.Tensor],
        *,
        personality: torch.Tensor | None = None,
        return_attn_entropy: bool = False,
    ) -> EncodedObservation:
        core = self._get_core(obs)
        bsz = core.shape[0]
        device = core.device

        if personality is not None:
            cond = personality.to(device=device, dtype=torch.float32)
        elif "personality" in obs:
            cond = obs["personality"].to(device=device, dtype=torch.float32)
        else:
            cond = torch.full((bsz, PERSONALITY_DIM), 0.5, dtype=torch.float32, device=device)

        attn_entropies: dict[str, torch.Tensor] = {}

        # 1. Local activity attention (strictly local: never enters global self-attention).
        act_feats, act_mask = self._get_activities(obs, bsz, device)
        act_h = self.activity_proj2(F.silu(self.activity_norm(self.activity_proj(act_feats))))
        act_flat = act_h.reshape(bsz * self.role_rows, self.activity_rows, self.d_model)
        act_mask_flat = act_mask.reshape(bsz * self.role_rows, self.activity_rows)
        cond_local = cond.unsqueeze(1).expand(bsz, self.role_rows, PERSONALITY_DIM).reshape(
            bsz * self.role_rows, PERSONALITY_DIM
        )
        for idx, block in enumerate(self.local_blocks):
            if return_attn_entropy:
                act_flat, ent_l = block(
                    act_flat,
                    cond=cond_local,
                    key_valid_mask=act_mask_flat,
                    return_attn_entropy=True,
                )
                attn_entropies[f"local_{idx}"] = ent_l.reshape(
                    bsz, self.role_rows, self.num_heads
                ).mean(dim=1)
            else:
                act_flat = block(
                    act_flat,
                    cond=cond_local,
                    key_valid_mask=act_mask_flat,
                    return_attn_entropy=False,
                )
        local_activities = act_flat.reshape(bsz, self.role_rows, self.activity_rows, self.d_model)
        # Masked mean-pool activities per role -> enrich specialties[:, 1:, :].
        act_mask_f = act_mask.to(dtype=torch.float32).unsqueeze(-1)
        act_denom = act_mask_f.sum(dim=2).clamp(min=1.0)
        pooled_roles = (local_activities * act_mask_f).sum(dim=2) / act_denom  # [B, R, d_model]
        pooled_roles = self.activity_pool_norm(self.activity_pool_proj(pooled_roles))
        role_has_act = act_mask.any(dim=2, keepdim=True)
        pooled_roles = torch.where(role_has_act, pooled_roles, torch.zeros_like(pooled_roles))

        # 2. Core token + all global entity tokens (zero slot embeddings).
        core_tok = self.core_proj2(F.silu(self.core_norm(self.core_proj(core)))).unsqueeze(1)
        core_type = self.family_type_embed(torch.zeros((1,), dtype=torch.long, device=device))
        core_tok = core_tok + core_type.unsqueeze(0)

        token_chunks: list[torch.Tensor] = [core_tok]
        mask_chunks: list[torch.Tensor] = [torch.ones((bsz, 1), dtype=torch.bool, device=device)]
        n_reg = self.config.num_registers
        slices: list[tuple[str, int, int]] = [("village_core", n_reg, n_reg + 1)]
        cursor = n_reg + 1

        for fam_idx, spec in enumerate(self.global_specs, start=1):
            if self.contract_mode == "r6" and spec.name == "resources_commodities":
                feats, present = self._get_joined_resources(obs, bsz, device)
            elif spec.name in obs:
                feats = obs[spec.name].to(device=device, dtype=torch.float32)
                raw_m = obs.get(f"{spec.name}_present")
                present = (
                    torch.ones((bsz, spec.rows), dtype=torch.bool, device=device)
                    if raw_m is None
                    else raw_m.to(device=device, dtype=torch.bool)
                )
            else:
                feats = torch.zeros(
                    (bsz, spec.rows, spec.width), dtype=torch.float32, device=device
                )
                present = torch.zeros((bsz, spec.rows), dtype=torch.bool, device=device)

            if tuple(feats.shape) != (bsz, spec.rows, spec.width):
                raise ValueError(
                    f"family {spec.name!r} must have shape {(bsz, spec.rows, spec.width)}, "
                    f"got {tuple(feats.shape)}"
                )
            proj_mod = self.family_projs[spec.name]
            norm_mod = self.family_norms[spec.name]
            fam_tok = norm_mod(proj_mod(feats))
            if spec.name == "specialties":
                # Enrich non-idle role tokens (indices 1..R) with locally pooled activities.
                idle_zero = torch.zeros((bsz, 1, self.d_model), dtype=torch.float32, device=device)
                fam_tok = fam_tok + torch.cat((idle_zero, pooled_roles), dim=1)
            type_emb = self.family_type_embed(
                torch.full((1,), fam_idx, dtype=torch.long, device=device)
            )
            fam_tok = fam_tok + type_emb.unsqueeze(0)
            fam_tok = torch.where(present.unsqueeze(-1), fam_tok, torch.zeros_like(fam_tok))

            token_chunks.append(fam_tok)
            mask_chunks.append(present)
            slices.append((spec.name, cursor, cursor + spec.rows))
            cursor += spec.rows

        # 3. Optional critic-only Privileged v2/v1 families.
        priv_start = cursor
        if self.include_privileged:
            assert self.priv_type_embed is not None and self.priv_overflow_embed is not None
            for pidx, pspec in enumerate(self.priv_specs):
                ckey = f"{PRIVILEGED_CRITIC_PREFIX}{pspec.name}"
                skey = f"{PRIVILEGED_SHARD_PREFIX}{pspec.name}"
                if ckey in obs:
                    pfeats = obs[ckey].to(device=device, dtype=torch.float32)
                    pmask_raw = obs.get(f"{ckey}_present")
                elif skey in obs:
                    pfeats = obs[skey].to(device=device, dtype=torch.float32)
                    pmask_raw = obs.get(f"{skey}_present")
                else:
                    pfeats = torch.zeros(
                        (bsz, pspec.rows, pspec.width), dtype=torch.float32, device=device
                    )
                    pmask_raw = torch.zeros((bsz, pspec.rows), dtype=torch.bool, device=device)

                if pfeats.ndim == 2 and pspec.rows == 1:
                    pfeats = pfeats.unsqueeze(1)
                if tuple(pfeats.shape) != (bsz, pspec.rows, pspec.width):
                    raise ValueError(
                        f"privileged family {pspec.name!r} must have shape "
                        f"{(bsz, pspec.rows, pspec.width)}, got {tuple(pfeats.shape)}"
                    )
                if pmask_raw is None:
                    ppresent = torch.ones((bsz, pspec.rows), dtype=torch.bool, device=device)
                else:
                    ppresent = pmask_raw.to(device=device, dtype=torch.bool)
                    if ppresent.ndim == 1 and pspec.rows == 1:
                        ppresent = ppresent.unsqueeze(1)

                ptok = self.priv_norms[pspec.name](self.priv_projs[pspec.name](pfeats))
                ptype = self.priv_type_embed(
                    torch.full((1,), pidx, dtype=torch.long, device=device)
                )
                ptok = ptok + ptype.unsqueeze(0)
                if pspec.overflow:
                    ovf_add = torch.zeros_like(ptok)
                    ovf_add[:, -1, :] = self.priv_overflow_embed
                    ptok = ptok + ovf_add
                ptok = torch.where(ppresent.unsqueeze(-1), ptok, torch.zeros_like(ptok))

                token_chunks.append(ptok)
                mask_chunks.append(ppresent)
                slices.append((ckey, cursor, cursor + pspec.rows))
                cursor += pspec.rows

        entity_seq = torch.cat(token_chunks, dim=1)
        entity_mask = torch.cat(mask_chunks, dim=1)
        global_seq, global_mask = self.register_readout.prepend(entity_seq, entity_mask)
        assert global_mask is not None

        for idx, block in enumerate(self.global_blocks):
            if return_attn_entropy:
                global_seq, ent_g = block(
                    global_seq,
                    cond=cond,
                    key_valid_mask=global_mask,
                    return_attn_entropy=True,
                )
                attn_entropies[f"global_{idx}"] = ent_g
            else:
                global_seq = block(
                    global_seq,
                    cond=cond,
                    key_valid_mask=global_mask,
                    return_attn_entropy=False,
                )

        z_t = self.register_readout(global_seq)

        family_tokens: dict[str, torch.Tensor] = {}
        family_valid_masks: dict[str, torch.Tensor] = {}
        for name, start, stop in slices:
            family_tokens[name] = global_seq[:, start:stop, :]
            family_valid_masks[name] = global_mask[:, start:stop]

        priv_summary: torch.Tensor | None = None
        if self.include_privileged:
            assert self.priv_summary_proj is not None and self.priv_summary_norm is not None
            priv_toks = global_seq[:, priv_start:, :]
            priv_m = global_mask[:, priv_start:].to(dtype=torch.float32).unsqueeze(-1)
            priv_mean = (priv_toks * priv_m).sum(dim=1) / priv_m.sum(dim=1).clamp(min=1.0)
            priv_summary = self.priv_summary_norm(self.priv_summary_proj(priv_mean))

        return EncodedObservation(
            z_t=z_t,
            global_tokens=global_seq,
            global_valid_mask=global_mask,
            family_tokens=family_tokens,
            family_valid_masks=family_valid_masks,
            local_activities=local_activities,
            local_activities_mask=act_mask,
            priv_summary=priv_summary,
            attn_entropy=attn_entropies if return_attn_entropy else None,
        )


def _flatten_seq_obs(
    obs_seq: Mapping[str, torch.Tensor], bsz: int, seq_len: int
) -> dict[str, torch.Tensor]:
    flat: dict[str, torch.Tensor] = {}
    for key, val in obs_seq.items():
        if val.ndim >= 2 and val.shape[0] == bsz and val.shape[1] == seq_len:
            flat[key] = val.reshape(bsz * seq_len, *val.shape[2:])
        else:
            raise ValueError(
                f"sequence observation key {key!r} must start with {(bsz, seq_len)}, "
                f"got shape {tuple(val.shape)}"
            )
    return flat


class _TemporalInputFusion(nn.Module):
    """Pre-GRU fusion: ``SiLU(RMSNorm(W_u [z_t, prev_act, prev_fb, time_phase, p]))``."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=True)
        self.norm = RMSNorm(out_dim, eps=DEFAULT_NORM_EPS)

    def forward(self, parts: Sequence[torch.Tensor]) -> torch.Tensor:
        return F.silu(self.norm(self.proj(torch.cat(tuple(parts), dim=-1))))


class _QKNormPointerHead(nn.Module):
    """Bias-free QK-Norm scaled dot-product entity pointer head with optional sentinel."""

    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        d_ptr: int = 32,
        *,
        has_none_sentinel: bool = False,
    ) -> None:
        super().__init__()
        self.d_ptr = d_ptr
        self.scale = 1.0 / math.sqrt(d_ptr)
        self.q_proj = nn.Linear(query_dim, d_ptr, bias=False)
        self.q_norm = RMSNorm(d_ptr, eps=DEFAULT_NORM_EPS)
        self.none_key: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, 1, d_ptr, dtype=torch.float32))
            if has_none_sentinel
            else None
        )

    def forward(self, ctx: torch.Tensor, entity_keys: torch.Tensor) -> torch.Tensor:
        q = self.q_norm(self.q_proj(ctx)).unsqueeze(1)  # [B, 1, d_ptr]
        keys = entity_keys
        if self.none_key is not None:
            sentinel = self.none_key.expand(entity_keys.shape[0], -1, -1)
            keys = torch.cat((entity_keys, sentinel), dim=1)
        return torch.matmul(q, keys.transpose(-2, -1)).squeeze(1) * self.scale


@dataclass(frozen=True)
class ActionLatents:
    """Retained continuous latents for exact PPO ratio evaluation."""

    specialty_latent: torch.Tensor  # [..., 15]
    activity_latent: torch.Tensor  # [..., 14, 32]
    trade_value_latent: torch.Tensor  # [..., 7]
    log_gaussian_latents: dict[str, torch.Tensor]  # 4 heads, each [...]


@dataclass(frozen=True)
class ActorStepOutput:
    """Pure output container for :meth:`ElderActorV2.sample_step`."""

    sample: ActionSchema13Sample
    latents: ActionLatents
    total_log_prob: torch.Tensor  # [B]
    total_entropy: torch.Tensor  # [B]
    head_log_probs: dict[str, torch.Tensor]
    head_entropies: dict[str, torch.Tensor]
    h_next: torch.Tensor  # [B, gru_dim]
    z_t: torch.Tensor  # [B, gru_dim]
    s_t: torch.Tensor  # [B, gru_dim]
    aux_delta: torch.Tensor  # [B, 32]
    gru_gates: dict[str, torch.Tensor] | None = None
    attn_entropy: dict[str, torch.Tensor] | None = None
    episodic_buf_next: torch.Tensor | None = None  # [B, W, gru_dim] when episodic_window > 0
    episodic_valid_next: torch.Tensor | None = None  # [B, W] bool when episodic_window > 0


@dataclass(frozen=True)
class ActorSequenceOutput:
    """Pure output container for :meth:`ElderActorV2.evaluate_sequence`."""

    total_log_prob: torch.Tensor  # [B, T]
    total_entropy: torch.Tensor  # [B, T]
    head_log_probs: dict[str, torch.Tensor]
    head_entropies: dict[str, torch.Tensor]
    h_last: torch.Tensor  # [B, gru_dim]
    z_seq: torch.Tensor  # [B, T, gru_dim]
    s_seq: torch.Tensor  # [B, T, gru_dim]
    aux_delta: torch.Tensor  # [B, T, 32]
    gru_gates: dict[str, torch.Tensor] | None = None
    attn_entropy: dict[str, torch.Tensor] | None = None
    episodic_buf_last: torch.Tensor | None = None  # [B, W, gru_dim] when episodic_window > 0
    episodic_valid_last: torch.Tensor | None = None  # [B, W] bool when episodic_window > 0


def _sample_categorical_masked(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    *,
    deterministic: bool,
    generator: torch.Generator | None,
) -> torch.Tensor:
    has_any = legal_mask.any(dim=-1)
    safe_mask = torch.where(has_any.unsqueeze(-1), legal_mask, torch.ones_like(legal_mask))
    masked = torch.where(safe_mask, logits, torch.full_like(logits, MASK_FILL_VALUE))
    if deterministic:
        chosen = masked.argmax(dim=-1)
    else:
        probs = torch.softmax(masked, dim=-1)
        flat_p = probs.reshape(-1, probs.shape[-1])
        chosen = torch.multinomial(flat_p, num_samples=1, generator=generator).reshape(
            probs.shape[:-1]
        )
    return torch.where(has_any, chosen, torch.zeros_like(chosen))


def _sample_bernoulli_masked(
    logits: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    deterministic: bool,
    generator: torch.Generator | None,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    if deterministic:
        chosen = (probs >= 0.5).to(dtype=torch.float32)
    else:
        u = torch.rand(probs.shape, dtype=probs.dtype, device=probs.device, generator=generator)
        chosen = (u < probs).to(dtype=torch.float32)
    return torch.where(active_mask, chosen, torch.zeros_like(chosen))


def _sample_normal(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    *,
    deterministic: bool,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if deterministic:
        return mean
    noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
    return mean + log_std.exp() * noise


def _sample_beta(
    alpha_logit: torch.Tensor,
    beta_logit: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    deterministic: bool,
) -> torch.Tensor:
    alpha, beta = beta_concentration_from_logits(alpha_logit, beta_logit)
    if deterministic:
        val = alpha / (alpha + beta)
    else:
        val = torch.distributions.Beta(alpha, beta).sample()
    val = val.clamp(1e-6, 1.0 - 1e-6)
    return torch.where(active_mask, val, torch.full_like(val, 0.5))


class ElderActionDecoderV2(nn.Module):
    """Four-stage autoregressive (or parallel) Action Schema 13 decoder."""

    def __init__(self, config: R6ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.autoregressive = config.autoregressive
        self.gru_dim = config.gru_dim
        self.d_model = config.d_model
        self.d_ptr = config.d_model // config.num_heads  # 32 at d=128, H=4

        # Stage 1: Macro posture & discrete policies (6 categoricals + 7 toggles = 26).
        self.stage1_mlp = nn.Linear(self.gru_dim, self.gru_dim, bias=True)
        self.stage1_norm = RMSNorm(self.gru_dim, eps=DEFAULT_NORM_EPS)
        stage1_out_dim = sum(k for _, k in _STAGE1_CAT_SPECS) + len(BINARY_TOGGLE_HEADS)  # 19+7=26
        self.stage1_head = nn.Linear(self.gru_dim, stage1_out_dim, bias=True)
        self.stage1_embed = nn.Linear(stage1_out_dim, self.gru_dim, bias=False)
        self.c1_norm = RMSNorm(self.gru_dim, eps=DEFAULT_NORM_EPS)

        # Stage 2: Shared bias-free pointer K-proj + 6 QK-Norm pointers + species + trade gates.
        self.ptr_k_proj = nn.Linear(self.d_model, self.d_ptr, bias=False)
        self.ptr_k_norm = RMSNorm(self.d_ptr, eps=DEFAULT_NORM_EPS)
        self.pointers = nn.ModuleDict(
            {
                name: _QKNormPointerHead(
                    self.gru_dim, self.d_model, self.d_ptr, has_none_sentinel=has_none
                )
                for name, _, has_none in _STAGE2_POINTER_SPECS
            }
        )
        self.ptr_fuse_gates = nn.Parameter(
            torch.ones(len(_STAGE2_POINTER_SPECS), self.d_model, dtype=torch.float32)
            / float(len(_STAGE2_POINTER_SPECS))
        )
        self.species_head = nn.Linear(self.gru_dim, LIVESTOCK_SPECIES_ROWS, bias=True)
        self.trade_ctx_proj = nn.Linear(self.gru_dim, self.d_model, bias=False)
        self.trade_gate_head = nn.Linear(self.d_model, TRADE_GATE_COUNT, bias=True)
        s2_fuse_in = self.d_model + LIVESTOCK_SPECIES_ROWS + TRADE_GROUP_ROWS * TRADE_GATE_COUNT
        self.s2_fuse = nn.Linear(s2_fuse_in, self.gru_dim, bias=True)
        self.c2_norm = RMSNorm(self.gru_dim, eps=DEFAULT_NORM_EPS)

        # Stage 3: Workforce specialty ALN simplex (retryResampled).
        self.spec_ctx_proj = nn.Linear(self.gru_dim, self.d_model, bias=False)
        self.spec_head = nn.Linear(self.d_model, 2, bias=True)
        self.spec_embed = nn.Linear(SPECIALTY_ROWS, self.gru_dim, bias=False)
        self.c3_norm = RMSNorm(self.gru_dim, eps=DEFAULT_NORM_EPS)

        # Stage 4: Activities ALN (retryResampled) + trade_value + 8 Beta + 4 Log-Gaussian levers.
        self.act_ctx_proj = nn.Linear(self.gru_dim, self.d_model, bias=False)
        self.role_share_proj = nn.Linear(1, self.d_model, bias=False)
        self.act_head = nn.Linear(self.d_model, 2, bias=True)
        self.tv_ctx_proj = nn.Linear(self.gru_dim, self.d_model, bias=False)
        self.tv_head = nn.Linear(self.d_model, 2, bias=True)
        self.beta_head = nn.Linear(self.gru_dim, 2 * len(BETA_LEVER_HEADS), bias=True)
        self.log_gaussian_head = nn.Linear(
            self.gru_dim, 2 * len(LOG_GAUSSIAN_LEVER_HEADS), bias=True
        )

        # Lightweight P1 actor aux delta head (discarded at inference).
        self.aux_delta_head = nn.Linear(self.gru_dim, ACTOR_AUX_DELTA_DIM, bias=True)

    def _get_entity(
        self,
        family_tokens: Mapping[str, torch.Tensor],
        name: str,
        bsz: int,
        rows: int,
        device: torch.device,
    ) -> torch.Tensor:
        if name in family_tokens:
            tok = family_tokens[name]
            if tok.shape[1] == rows:
                return tok
            if tok.shape[1] > rows:
                return tok[:, :rows, :]
            pad = torch.zeros((bsz, rows - tok.shape[1], self.d_model), device=device)
            return torch.cat((tok, pad), dim=1)
        return torch.zeros((bsz, rows, self.d_model), dtype=torch.float32, device=device)

    def _stage1_logits(
        self, s_t: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        h1 = F.silu(self.stage1_norm(self.stage1_mlp(s_t)))
        raw = self.stage1_head(h1)
        cat_logits: dict[str, torch.Tensor] = {}
        cursor = 0
        for name, width in _STAGE1_CAT_SPECS:
            cat_logits[name] = raw[:, cursor : cursor + width]
            cursor += width
        toggle_logits: dict[str, torch.Tensor] = {}
        for idx, name in enumerate(BINARY_TOGGLE_HEADS):
            toggle_logits[name] = raw[:, cursor + idx]
        return cat_logits, toggle_logits

    def _build_c1(self, s_t: torch.Tensor, stage1_vals: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if not self.autoregressive:
            return s_t
        parts: list[torch.Tensor] = []
        for name, width in _STAGE1_CAT_SPECS:
            idx = stage1_vals[name].to(dtype=torch.int64).clamp(0, width - 1)
            parts.append(F.one_hot(idx, num_classes=width).to(dtype=torch.float32))
        for name in BINARY_TOGGLE_HEADS:
            parts.append(stage1_vals[name].to(dtype=torch.float32).unsqueeze(-1))
        emb = self.stage1_embed(torch.cat(parts, dim=-1))
        out: torch.Tensor = self.c1_norm(s_t + emb)
        return out

    def _stage2_logits(
        self,
        c1: torch.Tensor,
        family_tokens: Mapping[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        bsz = c1.shape[0]
        device = c1.device
        slot_counts = {
            "local_sites": 7,
            "regional_prospects": 12,
            "fishing_grounds": 8,
            "irrigation_candidates": 7,
            "pasture_candidates": 8,
            "expedition_sites": 12,
        }
        ptr_logits: dict[str, torch.Tensor] = {}
        ptr_entities: dict[str, torch.Tensor] = {}
        for head_name, fam_name, _ in _STAGE2_POINTER_SPECS:
            ent = self._get_entity(family_tokens, fam_name, bsz, slot_counts[fam_name], device)
            ptr_entities[head_name] = ent
            keys = self.ptr_k_norm(self.ptr_k_proj(ent))
            ptr_mod = self.pointers[head_name]
            assert isinstance(ptr_mod, _QKNormPointerHead)
            ptr_logits[head_name] = ptr_mod(c1, keys)

        species_logits = self.species_head(c1)
        trade_ent = self._get_entity(family_tokens, "trade_groups", bsz, TRADE_GROUP_ROWS, device)
        trade_in = trade_ent + self.trade_ctx_proj(c1).unsqueeze(1)
        trade_gate_logits = self.trade_gate_head(trade_in)  # [B, 7, 3]
        return ptr_logits, species_logits, trade_gate_logits, ptr_entities

    def _build_c2(
        self,
        s_t: torch.Tensor,
        c1: torch.Tensor,
        stage2_vals: Mapping[str, torch.Tensor],
        masks_s2: ConditionalActionMasks,
        ptr_entities: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        if not self.autoregressive:
            return s_t
        bsz = c1.shape[0]
        device = c1.device
        selected_sum = torch.zeros((bsz, self.d_model), dtype=torch.float32, device=device)
        for p_idx, (head_name, _, has_none) in enumerate(_STAGE2_POINTER_SPECS):
            ent = ptr_entities[head_name]  # [B, M, d_model]
            m_slots = ent.shape[1]
            chosen = stage2_vals[head_name].to(dtype=torch.int64)
            mask_head = getattr(masks_s2, head_name)
            active = mask_head.any(dim=-1)
            if has_none:
                none_idx = (
                    WEIR_TARGET_NONE
                    if head_name == "weir_target_row"
                    else IRRIGATION_TARGET_NONE
                )
                active = active & (chosen != none_idx)
            safe_idx = chosen.clamp(0, m_slots - 1)
            gather_idx = safe_idx.view(bsz, 1, 1).expand(bsz, 1, self.d_model)
            gathered = ent.gather(1, gather_idx).squeeze(1)
            gathered = torch.where(active.unsqueeze(-1), gathered, torch.zeros_like(gathered))
            selected_sum = selected_sum + self.ptr_fuse_gates[p_idx].unsqueeze(0) * gathered

        species_idx = stage2_vals["livestock_species_index"].to(dtype=torch.int64)
        species_oh = F.one_hot(
            species_idx.clamp(0, LIVESTOCK_SPECIES_ROWS - 1),
            num_classes=LIVESTOCK_SPECIES_ROWS,
        ).to(dtype=torch.float32)
        species_active = masks_s2.livestock_species_index.any(dim=-1, keepdim=True)
        species_oh = torch.where(species_active, species_oh, torch.zeros_like(species_oh))

        gate_oh = F.one_hot(
            stage2_vals["trade_gate"].to(dtype=torch.int64).clamp(0, TRADE_GATE_COUNT - 1),
            num_classes=TRADE_GATE_COUNT,
        ).to(dtype=torch.float32)
        gate_active = masks_s2.trade_gate.any(dim=-1, keepdim=True)
        gate_oh = torch.where(gate_active, gate_oh, torch.zeros_like(gate_oh)).reshape(
            bsz, TRADE_GROUP_ROWS * TRADE_GATE_COUNT
        )
        fused = self.s2_fuse(torch.cat((selected_sum, species_oh, gate_oh), dim=-1))
        out: torch.Tensor = self.c2_norm(c1 + fused)
        return out

    def _stage3_params(
        self, c2: torch.Tensor, family_tokens: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = c2.shape[0]
        device = c2.device
        spec_ent = self._get_entity(family_tokens, "specialties", bsz, SPECIALTY_ROWS, device)
        spec_in = spec_ent + self.spec_ctx_proj(c2).unsqueeze(1)
        raw = self.spec_head(spec_in)
        mu = raw[..., 0]
        log_std = raw[..., 1].clamp(ALN_LOG_STD_MIN, ALN_LOG_STD_MAX)
        return mu, log_std

    def _build_c3(
        self, s_t: torch.Tensor, c2: torch.Tensor, spec_shares: torch.Tensor
    ) -> torch.Tensor:
        if not self.autoregressive:
            return s_t
        out: torch.Tensor = self.c3_norm(c2 + self.spec_embed(spec_shares))
        return out

    def _stage4_params(
        self,
        c3: torch.Tensor,
        family_tokens: Mapping[str, torch.Tensor],
        local_activities: torch.Tensor,
        spec_shares: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        bsz = c3.shape[0]
        device = c3.device
        # Pad/slice local activities if in r5_compat mode (13x22 -> 14x32).
        if tuple(local_activities.shape[1:3]) != (ROLE_ROWS, ACTIVITY_ROWS):
            act_buf = torch.zeros(
                (bsz, ROLE_ROWS, ACTIVITY_ROWS, self.d_model), dtype=torch.float32, device=device
            )
            r_c = min(local_activities.shape[1], ROLE_ROWS)
            a_c = min(local_activities.shape[2], ACTIVITY_ROWS)
            act_buf[:, :r_c, :a_c, :] = local_activities[:, :r_c, :a_c, :]
        else:
            act_buf = local_activities

        role_shares = (
            spec_shares[:, 1:].unsqueeze(-1)
            if self.autoregressive
            else torch.zeros((bsz, ROLE_ROWS, 1), dtype=torch.float32, device=device)
        )
        act_in = (
            act_buf
            + self.act_ctx_proj(c3)[:, None, None, :]
            + self.role_share_proj(role_shares)[:, :, None, :]
        )
        act_raw = self.act_head(act_in)
        act_mu = act_raw[..., 0]
        act_log_std = act_raw[..., 1].clamp(ALN_LOG_STD_MIN, ALN_LOG_STD_MAX)

        trade_ent = self._get_entity(family_tokens, "trade_groups", bsz, TRADE_GROUP_ROWS, device)
        tv_raw = self.tv_head(trade_ent + self.tv_ctx_proj(c3).unsqueeze(1))
        tv_mean = tv_raw[..., 0]
        tv_log_std = tv_raw[..., 1].clamp(LOG_GAUSSIAN_LOG_STD_MIN, LOG_GAUSSIAN_LOG_STD_MAX)

        beta_raw = self.beta_head(c3).view(bsz, len(BETA_LEVER_HEADS), 2)
        beta_a, beta_b = beta_raw[..., 0], beta_raw[..., 1]

        lg_raw = self.log_gaussian_head(c3).view(bsz, len(LOG_GAUSSIAN_LEVER_HEADS), 2)
        lg_mean = lg_raw[..., 0]
        lg_log_std = lg_raw[..., 1].clamp(LOG_GAUSSIAN_LOG_STD_MIN, LOG_GAUSSIAN_LOG_STD_MAX)
        return act_mu, act_log_std, tv_mean, tv_log_std, beta_a, beta_b, lg_mean, lg_log_std

    def decode_and_score(
        self,
        s_t: torch.Tensor,
        family_tokens: Mapping[str, torch.Tensor],
        local_activities: torch.Tensor,
        obs_masks: ObservationActionMasks | Mapping[str, torch.Tensor],
        *,
        given_sample: ActionSchema13Sample | None = None,
        given_latents: ActionLatents | None = None,
        retry_mask: torch.Tensor | None = None,
        frozen_sample: ActionSchema13Sample | None = None,
        frozen_latents: ActionLatents | None = None,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[
        ActionSchema13Sample,
        ActionLatents,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        torch.Tensor,
    ]:
        """Run all 4 stages for either sampling (``given_sample=None``) or scoring."""
        bsz = s_t.shape[0]
        device = s_t.device
        zeros_b = torch.zeros((bsz,), dtype=torch.float32, device=device)

        if retry_mask is not None:
            retry_b = retry_mask.to(device=device, dtype=torch.bool)
            if tuple(retry_b.shape) != (bsz,):
                raise ValueError(f"retry_mask must have shape {(bsz,)}, got {tuple(retry_b.shape)}")
        else:
            retry_b = torch.zeros((bsz,), dtype=torch.bool, device=device)

        is_scoring = given_sample is not None
        if is_scoring and given_latents is None:
            raise ValueError("given_latents is required when scoring given_sample")
        if not is_scoring and bool(retry_b.any().item()) and (
            frozen_sample is None or frozen_latents is None
        ):
            raise ValueError(
                "frozen_sample and frozen_latents are required when sampling with retry_mask=True"
            )

        head_lp: dict[str, torch.Tensor] = {}
        head_ent: dict[str, torch.Tensor] = {}

        # --- Stage 1 ---
        masks_s1_base = compute_conditional_action_masks(obs_masks)
        cat_logits, toggle_logits = self._stage1_logits(s_t)
        s1_vals: dict[str, torch.Tensor] = {}

        for name, _ in _STAGE1_CAT_SPECS:
            legal = getattr(masks_s1_base, name)
            if is_scoring:
                assert given_sample is not None
                val = getattr(given_sample, name).to(device=device, dtype=torch.int64)
            else:
                sampled = _sample_categorical_masked(
                    cat_logits[name], legal, deterministic=deterministic, generator=generator
                )
                if frozen_sample is not None:
                    fval = getattr(frozen_sample, name).to(device=device, dtype=torch.int64)
                    val = torch.where(retry_b, fval, sampled)
                else:
                    val = sampled
            s1_vals[name] = val
            lp, ent = masked_categorical_log_prob_and_entropy(
                cat_logits[name], val, legal, active_mask=~retry_b
            )
            head_lp[name] = lp
            head_ent[name] = ent

        # Recompute conditional masks after Stage-1 categoricals so pasture_accept_paid
        # respects pasture_mode != Home identically in sampling & scoring.
        masks_s1_toggles = compute_conditional_action_masks(obs_masks, stage1=s1_vals)
        for name in BINARY_TOGGLE_HEADS:
            active_t = getattr(masks_s1_toggles, name)
            if is_scoring:
                assert given_sample is not None
                val_t = getattr(given_sample, name).to(device=device, dtype=torch.float32)
            else:
                sampled_t = _sample_bernoulli_masked(
                    toggle_logits[name], active_t, deterministic=deterministic, generator=generator
                )
                if frozen_sample is not None:
                    fval_t = getattr(frozen_sample, name).to(device=device, dtype=torch.float32)
                    val_t = torch.where(retry_b, fval_t, sampled_t)
                else:
                    val_t = sampled_t
            s1_vals[name] = val_t
            lp_t, ent_t = masked_bernoulli_log_prob_and_entropy(
                toggle_logits[name], val_t, active_t & (~retry_b)
            )
            head_lp[name] = lp_t
            head_ent[name] = ent_t

        c1 = self._build_c1(s_t, s1_vals)

        # --- Stage 2 ---
        masks_s2 = compute_conditional_action_masks(obs_masks, stage1=s1_vals)
        ptr_logits, species_logits, trade_gate_logits, ptr_entities = self._stage2_logits(
            c1, family_tokens
        )
        s2_vals: dict[str, torch.Tensor] = {}

        for head_name, _, _ in _STAGE2_POINTER_SPECS:
            legal_p = getattr(masks_s2, head_name)
            if is_scoring:
                assert given_sample is not None
                val_p = getattr(given_sample, head_name).to(device=device, dtype=torch.int64)
            else:
                sampled_p = _sample_categorical_masked(
                    ptr_logits[head_name], legal_p, deterministic=deterministic, generator=generator
                )
                if frozen_sample is not None:
                    fval_p = getattr(frozen_sample, head_name).to(device=device, dtype=torch.int64)
                    val_p = torch.where(retry_b, fval_p, sampled_p)
                else:
                    val_p = sampled_p
            s2_vals[head_name] = val_p
            lp_p, ent_p = masked_categorical_log_prob_and_entropy(
                ptr_logits[head_name], val_p, legal_p, active_mask=~retry_b
            )
            head_lp[head_name] = lp_p
            head_ent[head_name] = ent_p

        if is_scoring:
            assert given_sample is not None
            species_val = given_sample.livestock_species_index.to(device=device, dtype=torch.int64)
        else:
            species_s = _sample_categorical_masked(
                species_logits,
                masks_s2.livestock_species_index,
                deterministic=deterministic,
                generator=generator,
            )
            if frozen_sample is not None:
                species_val = torch.where(
                    retry_b,
                    frozen_sample.livestock_species_index.to(device=device, dtype=torch.int64),
                    species_s,
                )
            else:
                species_val = species_s
        s2_vals["livestock_species_index"] = species_val
        lp_sp, ent_sp = masked_categorical_log_prob_and_entropy(
            species_logits, species_val, masks_s2.livestock_species_index, active_mask=~retry_b
        )
        head_lp["livestock_species_index"] = lp_sp
        head_ent["livestock_species_index"] = ent_sp

        if is_scoring:
            assert given_sample is not None
            tg_val = given_sample.trade_gate.to(device=device, dtype=torch.int64)
        else:
            tg_s = _sample_categorical_masked(
                trade_gate_logits,
                masks_s2.trade_gate,
                deterministic=deterministic,
                generator=generator,
            )
            if frozen_sample is not None:
                tg_val = torch.where(
                    retry_b.unsqueeze(-1),
                    frozen_sample.trade_gate.to(device=device, dtype=torch.int64),
                    tg_s,
                )
            else:
                tg_val = tg_s
        s2_vals["trade_gate"] = tg_val
        lp_tg, ent_tg = masked_categorical_log_prob_and_entropy(
            trade_gate_logits,
            tg_val,
            masks_s2.trade_gate,
            active_mask=(~retry_b).unsqueeze(-1).expand(bsz, TRADE_GROUP_ROWS),
        )
        head_lp["trade_gate"] = lp_tg.sum(dim=-1)
        head_ent["trade_gate"] = ent_tg.sum(dim=-1)

        c2 = self._build_c2(s_t, c1, s2_vals, masks_s2, ptr_entities)

        # --- Stage 3: Workforce Specialty Simplex (retryResampled) ---
        masks_s3 = compute_conditional_action_masks(obs_masks, stage1=s1_vals, stage2=s2_vals)
        spec_mu, spec_log_std = self._stage3_params(c2, family_tokens)
        spec_mean_centered = spec_mu - spec_mu[:, :1]
        if is_scoring:
            assert given_sample is not None and given_latents is not None
            spec_latent = given_latents.specialty_latent.to(device=device, dtype=torch.float32)
            spec_shares = given_sample.labor_specialty_allocation.to(
                device=device, dtype=torch.float32
            )
        else:
            spec_latent = _sample_normal(
                spec_mean_centered, spec_log_std, deterministic=deterministic, generator=generator
            )
            spec_latent = spec_latent.clone()
            spec_latent[:, 0] = 0.0
            spec_shares = aln_simplex_from_latent(spec_latent, masks_s3.labor_specialty_allocation)
        lp_spec, ent_spec = masked_aln_log_prob_and_entropy(
            spec_mu, spec_log_std, spec_latent, masks_s3.labor_specialty_allocation
        )
        head_lp["labor_specialty_allocation"] = lp_spec
        head_ent["labor_specialty_allocation"] = ent_spec

        c3 = self._build_c3(s_t, c2, spec_shares)

        # --- Stage 4: Activities (retryResampled) + Continuous Levers (retryFrozen) ---
        s3_dict = {"labor_specialty_allocation": spec_shares}
        masks_s4 = compute_conditional_action_masks(
            obs_masks, stage1=s1_vals, stage2=s2_vals, stage3=s3_dict
        )
        (
            act_mu,
            act_log_std,
            tv_mean,
            tv_log_std,
            beta_a,
            beta_b,
            lg_mean,
            lg_log_std,
        ) = self._stage4_params(c3, family_tokens, local_activities, spec_shares)

        act_mean_centered = act_mu - act_mu[..., :1]
        if is_scoring:
            assert given_sample is not None and given_latents is not None
            act_latent = given_latents.activity_latent.to(device=device, dtype=torch.float32)
            act_shares = given_sample.labor_activity_allocation.to(
                device=device, dtype=torch.float32
            )
        else:
            act_latent = _sample_normal(
                act_mean_centered, act_log_std, deterministic=deterministic, generator=generator
            )
            act_latent = act_latent.clone()
            act_latent[..., 0] = 0.0
            act_shares = aln_simplex_from_latent(act_latent, masks_s4.labor_activity_allocation)
        lp_act, ent_act = masked_aln_log_prob_and_entropy(
            act_mu, act_log_std, act_latent, masks_s4.labor_activity_allocation
        )
        head_lp["labor_activity_allocation"] = lp_act.sum(dim=-1)
        head_ent["labor_activity_allocation"] = ent_act.sum(dim=-1)

        # Trade values [B, 7] (retryFrozen).
        if is_scoring:
            assert given_sample is not None and given_latents is not None
            tv_latent = given_latents.trade_value_latent.to(device=device, dtype=torch.float32)
            tv_val = given_sample.trade_value.to(device=device, dtype=torch.float32)
        else:
            tv_lat_s = _sample_normal(
                tv_mean, tv_log_std, deterministic=deterministic, generator=generator
            )
            tv_val_s = decode_trade_value(tv_lat_s)
            if frozen_sample is not None and frozen_latents is not None:
                tv_latent = torch.where(
                    retry_b.unsqueeze(-1),
                    frozen_latents.trade_value_latent.to(device=device, dtype=torch.float32),
                    tv_lat_s,
                )
                tv_val = torch.where(
                    retry_b.unsqueeze(-1),
                    frozen_sample.trade_value.to(device=device, dtype=torch.float32),
                    tv_val_s,
                )
            else:
                tv_latent, tv_val = tv_lat_s, tv_val_s
        lp_tv, ent_tv = masked_log_gaussian_log_prob_and_entropy(
            tv_mean,
            tv_log_std,
            tv_latent,
            masks_s4.trade_value & (~retry_b).unsqueeze(-1),
        )
        head_lp["trade_value"] = lp_tv.sum(dim=-1)
        head_ent["trade_value"] = ent_tv.sum(dim=-1)

        # 8 Beta levers (retryFrozen).
        beta_vals: dict[str, torch.Tensor] = {}
        for idx, name in enumerate(BETA_LEVER_HEADS):
            b_mask = getattr(masks_s4, name) & (~retry_b)
            if is_scoring:
                assert given_sample is not None
                b_val = getattr(given_sample, name).to(device=device, dtype=torch.float32)
            else:
                b_val_s = _sample_beta(
                    beta_a[:, idx], beta_b[:, idx], b_mask, deterministic=deterministic
                )
                if frozen_sample is not None:
                    b_val = torch.where(
                        retry_b,
                        getattr(frozen_sample, name).to(device=device, dtype=torch.float32),
                        b_val_s,
                    )
                else:
                    b_val = b_val_s
            beta_vals[name] = b_val
            lp_b, ent_b = masked_beta_log_prob_and_entropy(
                beta_a[:, idx], beta_b[:, idx], b_val, b_mask
            )
            head_lp[name] = lp_b
            head_ent[name] = ent_b

        # 4 Log-Gaussian levers (retryFrozen).
        lg_vals: dict[str, torch.Tensor] = {}
        lg_latents: dict[str, torch.Tensor] = {}
        for idx, name in enumerate(LOG_GAUSSIAN_LEVER_HEADS):
            lg_mask = getattr(masks_s4, name) & (~retry_b)
            if is_scoring:
                assert given_sample is not None and given_latents is not None
                lat = given_latents.log_gaussian_latents[name].to(
                    device=device, dtype=torch.float32
                )
                val_lg = getattr(given_sample, name).to(device=device, dtype=torch.float32)
            else:
                lat_s = _sample_normal(
                    lg_mean[:, idx],
                    lg_log_std[:, idx],
                    deterministic=deterministic,
                    generator=generator,
                )
                val_s = decode_log1p_nonnegative(lat_s)
                if frozen_sample is not None and frozen_latents is not None:
                    lat = torch.where(
                        retry_b,
                        frozen_latents.log_gaussian_latents[name].to(
                            device=device, dtype=torch.float32
                        ),
                        lat_s,
                    )
                    val_lg = torch.where(
                        retry_b,
                        getattr(frozen_sample, name).to(device=device, dtype=torch.float32),
                        val_s,
                    )
                else:
                    lat, val_lg = lat_s, val_s
            lg_latents[name] = lat
            lg_vals[name] = val_lg
            lp_lg, ent_lg = masked_log_gaussian_log_prob_and_entropy(
                lg_mean[:, idx], lg_log_std[:, idx], lat, lg_mask
            )
            head_lp[name] = lp_lg
            head_ent[name] = ent_lg

        total_lp = zeros_b.clone()
        total_ent = zeros_b.clone()
        for head in ACTION_SCHEMA_13_HEADS:
            total_lp = total_lp + head_lp[head.name]
            total_ent = total_ent + head_ent[head.name]

        sample = ActionSchema13Sample(
            movement_mode=s1_vals["movement_mode"],
            fission_policy=s1_vals["fission_policy"],
            immigration_policy=s1_vals["immigration_policy"],
            civic_focus=s1_vals["civic_focus"],
            pasture_mode=s1_vals["pasture_mode"],
            expedition_mode=s1_vals["expedition_mode"],
            subsistence_overuse_fish=s1_vals["subsistence_overuse_fish"],
            subsistence_overuse_pasture=s1_vals["subsistence_overuse_pasture"],
            pasture_accept_paid=s1_vals["pasture_accept_paid"],
            livestock_use_traction=s1_vals["livestock_use_traction"],
            livestock_buy=s1_vals["livestock_buy"],
            livestock_sell=s1_vals["livestock_sell"],
            allow_scouting=s1_vals["allow_scouting"],
            local_site_ptr=s2_vals["local_site_ptr"],
            regional_ptr=s2_vals["regional_ptr"],
            weir_target_row=s2_vals["weir_target_row"],
            irrigation_target_row=s2_vals["irrigation_target_row"],
            pasture_destination_row=s2_vals["pasture_destination_row"],
            expedition_site_row=s2_vals["expedition_site_row"],
            livestock_species_index=s2_vals["livestock_species_index"],
            trade_gate=s2_vals["trade_gate"],
            labor_specialty_allocation=spec_shares,
            labor_activity_allocation=act_shares,
            trade_value=tv_val,
            trade_export_share=beta_vals["trade_export_share"],
            fish_home_percent=beta_vals["fish_home_percent"],
            pasture_home_percent=beta_vals["pasture_home_percent"],
            pasture_away_percent=beta_vals["pasture_away_percent"],
            livestock_max_sale_percent=beta_vals["livestock_max_sale_percent"],
            expedition_max_crew_fraction=beta_vals["expedition_max_crew_fraction"],
            protected_clothing_fraction=beta_vals["protected_clothing_fraction"],
            livestock_savings_fraction=beta_vals["livestock_savings_fraction"],
            pasture_max_price=lg_vals["pasture_max_price"],
            livestock_min_price=lg_vals["livestock_min_price"],
            livestock_max_price=lg_vals["livestock_max_price"],
            livestock_target_animals=lg_vals["livestock_target_animals"],
        )
        latents = ActionLatents(
            specialty_latent=spec_latent,
            activity_latent=act_latent,
            trade_value_latent=tv_latent,
            log_gaussian_latents=lg_latents,
        )
        aux_delta = self.aux_delta_head(s_t)
        return sample, latents, total_lp, total_ent, head_lp, head_ent, aux_delta


class ElderActorV2(nn.Module):
    """Option A1 (+ optional Option C1 hook) Round-6 Village Elder Actor.

    Parameter prefixes strictly follow :func:`r6_actor_optim.classify_actor_param_group`:
    - ``encoder.*`` -> ``"encoder"``
    - ``temporal_fuse.*``, ``gru.*``, ``episodic_attn.*``, ``m2e_film.*`` -> ``"gru"``
    - ``heads.*`` -> ``"heads"``
    """

    def __init__(self, config: R6ModelConfig | None = None) -> None:
        super().__init__()
        self.config = R6ModelConfig() if config is None else config
        self.encoder = ElderObservationEncoderV2(self.config, include_privileged=False)

        fuse_in = (
            self.config.gru_dim
            + DEFAULT_PREV_ACTION_DIM
            + DEFAULT_PREV_FEEDBACK_DIM
            + TIME_PHASE_DIM
            + PERSONALITY_DIM
        )  # 256 + 64 + 24 + 24 + 2 = 370
        self.temporal_fuse = _TemporalInputFusion(fuse_in, self.config.gru_dim)
        self.gru: SemigroupLayerNormGRU | None = (
            SemigroupLayerNormGRU(self.config.gru_dim) if self.config.use_gru else None
        )
        self.episodic_attn: GTrXLEpisodicCrossAttention | None = (
            GTrXLEpisodicCrossAttention(
                dim=self.config.gru_dim,
                num_heads=self.config.num_heads,
                gate_bias=DEFAULT_GTRXL_GATE_BIAS,
            )
            if self.config.episodic_window > 0
            else None
        )
        self.m2e_film = PostGRUMemoryToEntityFiLM(
            mem_dim=self.config.gru_dim, entity_dim=self.config.d_model
        )
        self.heads = ElderActionDecoderV2(self.config)

    def _apply_action_history_dropout(
        self,
        prev_executed_action: torch.Tensor,
        dropout_p: float,
    ) -> torch.Tensor:
        if not self.training or dropout_p <= 0.0:
            return prev_executed_action
        if dropout_p >= 1.0:
            return torch.zeros_like(prev_executed_action)
        keep_shape = (*prev_executed_action.shape[:-1], 1)
        keep = (
            torch.rand(keep_shape, device=prev_executed_action.device, dtype=torch.float32)
            >= dropout_p
        )
        return torch.where(keep, prev_executed_action, torch.zeros_like(prev_executed_action))

    def _modulate_encoded(
        self, encoded: EncodedObservation, s_t: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        mod_families = {
            name: self.m2e_film(tok, s_t) for name, tok in encoded.family_tokens.items()
        }
        mod_activities = self.m2e_film(encoded.local_activities, s_t)
        return mod_families, mod_activities

    @overload
    def forward_step(
        self,
        obs: Mapping[str, torch.Tensor],
        *,
        h_prev: torch.Tensor | None = None,
        prev_executed_action: torch.Tensor | None = None,
        prev_feedback: torch.Tensor | None = None,
        dt_prev: float | torch.Tensor = 0.0,
        dt_next: float | torch.Tensor = 20.0,
        season_phase: float | torch.Tensor = 0.0,
        personality: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | bool | None = None,
        is_zero_time_retry: torch.Tensor | bool = False,
        episodic_memory: torch.Tensor | None = None,
        episodic_valid_mask: torch.Tensor | None = None,
        action_history_dropout: float = 0.0,
        return_telemetry: bool = False,
        return_episodic_next: Literal[False] = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        EncodedObservation,
        dict[str, torch.Tensor] | None,
    ]: ...

    @overload
    def forward_step(
        self,
        obs: Mapping[str, torch.Tensor],
        *,
        h_prev: torch.Tensor | None = None,
        prev_executed_action: torch.Tensor | None = None,
        prev_feedback: torch.Tensor | None = None,
        dt_prev: float | torch.Tensor = 0.0,
        dt_next: float | torch.Tensor = 20.0,
        season_phase: float | torch.Tensor = 0.0,
        personality: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | bool | None = None,
        is_zero_time_retry: torch.Tensor | bool = False,
        episodic_memory: torch.Tensor | None = None,
        episodic_valid_mask: torch.Tensor | None = None,
        action_history_dropout: float = 0.0,
        return_telemetry: bool = False,
        return_episodic_next: Literal[True],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        EncodedObservation,
        dict[str, torch.Tensor] | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]: ...

    def forward_step(
        self,
        obs: Mapping[str, torch.Tensor],
        *,
        h_prev: torch.Tensor | None = None,
        prev_executed_action: torch.Tensor | None = None,
        prev_feedback: torch.Tensor | None = None,
        dt_prev: float | torch.Tensor = 0.0,
        dt_next: float | torch.Tensor = 20.0,
        season_phase: float | torch.Tensor = 0.0,
        personality: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | bool | None = None,
        is_zero_time_retry: torch.Tensor | bool = False,
        episodic_memory: torch.Tensor | None = None,
        episodic_valid_mask: torch.Tensor | None = None,
        action_history_dropout: float = 0.0,
        return_telemetry: bool = False,
        return_episodic_next: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        EncodedObservation,
        dict[str, torch.Tensor] | None,
    ] | tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        EncodedObservation,
        dict[str, torch.Tensor] | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Compute post-GRU (+ optional GTrXL episodic) state, modulated entities, and gates."""
        assert_actor_batch_isolated(obs)
        encoded = self.encoder(obs, personality=personality, return_attn_entropy=return_telemetry)
        bsz = encoded.z_t.shape[0]
        device = encoded.z_t.device

        prev_act = (
            torch.zeros((bsz, DEFAULT_PREV_ACTION_DIM), dtype=torch.float32, device=device)
            if prev_executed_action is None
            else prev_executed_action.to(device=device, dtype=torch.float32)
        )
        prev_act = self._apply_action_history_dropout(prev_act, action_history_dropout)
        prev_fb = (
            torch.zeros((bsz, DEFAULT_PREV_FEEDBACK_DIM), dtype=torch.float32, device=device)
            if prev_feedback is None
            else prev_feedback.to(device=device, dtype=torch.float32)
        )
        dt_p = (
            dt_prev.to(device=device, dtype=torch.float32)
            if isinstance(dt_prev, torch.Tensor)
            else torch.full((bsz,), float(dt_prev), dtype=torch.float32, device=device)
        )
        dt_n = (
            dt_next.to(device=device, dtype=torch.float32)
            if isinstance(dt_next, torch.Tensor)
            else torch.full((bsz,), float(dt_next), dtype=torch.float32, device=device)
        )
        s_phase = (
            season_phase.to(device=device, dtype=torch.float32)
            if isinstance(season_phase, torch.Tensor)
            else torch.full((bsz,), float(season_phase), dtype=torch.float32, device=device)
        )
        time_feat = encode_time_phase(dt_p, dt_n, s_phase)
        pers = (
            torch.full((bsz, PERSONALITY_DIM), 0.5, dtype=torch.float32, device=device)
            if personality is None
            else personality.to(device=device, dtype=torch.float32)
        )

        u_t = self.temporal_fuse((encoded.z_t, prev_act, prev_fb, time_feat, pers))
        h_in = (
            torch.zeros((bsz, self.config.gru_dim), dtype=torch.float32, device=device)
            if h_prev is None
            else h_prev.to(device=device, dtype=torch.float32)
        )

        gru_gates: dict[str, torch.Tensor] | None = None
        if self.gru is not None:
            if return_telemetry:
                s_t, h_next, gru_gates = self.gru.forward_step(
                    u_t,
                    h_in,
                    dt_p,
                    episode_start=episode_start,
                    is_dormant=is_dormant,
                    is_zero_time_retry=is_zero_time_retry,
                    return_gates=True,
                )
            else:
                s_t, h_next = self.gru.forward_step(
                    u_t,
                    h_in,
                    dt_p,
                    episode_start=episode_start,
                    is_dormant=is_dormant,
                    is_zero_time_retry=is_zero_time_retry,
                    return_gates=False,
                )
        else:
            s_t = u_t
            h_next = torch.zeros_like(h_in)

        episodic_buf_next: torch.Tensor | None = None
        episodic_valid_next: torch.Tensor | None = None
        if self.episodic_attn is not None:
            buf_eff, valid_eff = _prepare_step_episodic_memory(
                bsz,
                self.config.episodic_window,
                self.config.gru_dim,
                device,
                episodic_memory=episodic_memory,
                episodic_valid_mask=episodic_valid_mask,
                episode_start=episode_start,
            )
            s_t = self.episodic_attn(s_t, buf_eff, memory_valid_mask=valid_eff)
            episodic_buf_next, episodic_valid_next = advance_episodic_ring_buffer(
                buf_eff,
                valid_eff,
                h_next,
                episode_start=None,
                is_dormant=is_dormant,
                is_zero_time_retry=is_zero_time_retry,
            )

        mod_families, mod_activities = self._modulate_encoded(encoded, s_t)
        if return_episodic_next:
            return (
                s_t,
                h_next,
                mod_families,
                mod_activities,
                encoded,
                gru_gates,
                episodic_buf_next,
                episodic_valid_next,
            )
        return s_t, h_next, mod_families, mod_activities, encoded, gru_gates

    def sample_step(
        self,
        obs: Mapping[str, torch.Tensor],
        obs_masks: ObservationActionMasks | Mapping[str, torch.Tensor],
        *,
        h_prev: torch.Tensor | None = None,
        prev_executed_action: torch.Tensor | None = None,
        prev_feedback: torch.Tensor | None = None,
        dt_prev: float | torch.Tensor = 0.0,
        dt_next: float | torch.Tensor = 20.0,
        season_phase: float | torch.Tensor = 0.0,
        personality: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | bool | None = None,
        is_zero_time_retry: torch.Tensor | bool = False,
        frozen_sample: ActionSchema13Sample | None = None,
        frozen_latents: ActionLatents | None = None,
        episodic_memory: torch.Tensor | None = None,
        episodic_valid_mask: torch.Tensor | None = None,
        action_history_dropout: float = 0.0,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
        return_telemetry: bool = False,
    ) -> ActorStepOutput:
        """Sample a complete Action Schema 13 step (or labor-only retry with frozen ``h_t``)."""
        (
            s_t,
            h_next,
            mod_families,
            mod_activities,
            encoded,
            gru_gates,
            episodic_buf_next,
            episodic_valid_next,
        ) = self.forward_step(
            obs,
            h_prev=h_prev,
            prev_executed_action=prev_executed_action,
            prev_feedback=prev_feedback,
            dt_prev=dt_prev,
            dt_next=dt_next,
            season_phase=season_phase,
            personality=personality,
            episode_start=episode_start,
            is_dormant=is_dormant,
            is_zero_time_retry=is_zero_time_retry,
            episodic_memory=episodic_memory,
            episodic_valid_mask=episodic_valid_mask,
            action_history_dropout=action_history_dropout,
            return_telemetry=return_telemetry,
            return_episodic_next=True,
        )
        bsz = s_t.shape[0]
        device = s_t.device
        retry_tensor = (
            is_zero_time_retry.to(device=device, dtype=torch.bool)
            if isinstance(is_zero_time_retry, torch.Tensor)
            else torch.full((bsz,), bool(is_zero_time_retry), dtype=torch.bool, device=device)
        )
        sample, latents, total_lp, total_ent, head_lp, head_ent, aux_delta = (
            self.heads.decode_and_score(
                s_t,
                mod_families,
                mod_activities,
                obs_masks,
                retry_mask=retry_tensor,
                frozen_sample=frozen_sample,
                frozen_latents=frozen_latents,
                deterministic=deterministic,
                generator=generator,
            )
        )
        return ActorStepOutput(
            sample=sample,
            latents=latents,
            total_log_prob=total_lp,
            total_entropy=total_ent,
            head_log_probs=head_lp,
            head_entropies=head_ent,
            h_next=h_next,
            z_t=encoded.z_t,
            s_t=s_t,
            aux_delta=aux_delta,
            gru_gates=gru_gates,
            attn_entropy=encoded.attn_entropy,
            episodic_buf_next=episodic_buf_next,
            episodic_valid_next=episodic_valid_next,
        )

    @overload
    def forward_sequence(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        *,
        dt_prev_seq: torch.Tensor,
        dt_next_seq: torch.Tensor,
        season_phase_seq: torch.Tensor,
        prev_executed_action_seq: torch.Tensor | None = None,
        prev_feedback_seq: torch.Tensor | None = None,
        personality_seq: torch.Tensor | None = None,
        h_init: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | None = None,
        is_zero_time_retry: torch.Tensor | None = None,
        episodic_memory_seq: torch.Tensor | None = None,
        episodic_valid_mask_seq: torch.Tensor | None = None,
        episodic_buf_init: torch.Tensor | None = None,
        episodic_valid_init: torch.Tensor | None = None,
        action_history_dropout: float = 0.0,
        return_telemetry: bool = False,
        return_episodic_next: Literal[False] = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        EncodedObservation,
        dict[str, torch.Tensor] | None,
    ]: ...

    @overload
    def forward_sequence(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        *,
        dt_prev_seq: torch.Tensor,
        dt_next_seq: torch.Tensor,
        season_phase_seq: torch.Tensor,
        prev_executed_action_seq: torch.Tensor | None = None,
        prev_feedback_seq: torch.Tensor | None = None,
        personality_seq: torch.Tensor | None = None,
        h_init: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | None = None,
        is_zero_time_retry: torch.Tensor | None = None,
        episodic_memory_seq: torch.Tensor | None = None,
        episodic_valid_mask_seq: torch.Tensor | None = None,
        episodic_buf_init: torch.Tensor | None = None,
        episodic_valid_init: torch.Tensor | None = None,
        action_history_dropout: float = 0.0,
        return_telemetry: bool = False,
        return_episodic_next: Literal[True],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        EncodedObservation,
        dict[str, torch.Tensor] | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]: ...

    def forward_sequence(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        *,
        dt_prev_seq: torch.Tensor,
        dt_next_seq: torch.Tensor,
        season_phase_seq: torch.Tensor,
        prev_executed_action_seq: torch.Tensor | None = None,
        prev_feedback_seq: torch.Tensor | None = None,
        personality_seq: torch.Tensor | None = None,
        h_init: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | None = None,
        is_zero_time_retry: torch.Tensor | None = None,
        episodic_memory_seq: torch.Tensor | None = None,
        episodic_valid_mask_seq: torch.Tensor | None = None,
        episodic_buf_init: torch.Tensor | None = None,
        episodic_valid_init: torch.Tensor | None = None,
        action_history_dropout: float = 0.0,
        return_telemetry: bool = False,
        return_episodic_next: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        EncodedObservation,
        dict[str, torch.Tensor] | None,
    ] | tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        EncodedObservation,
        dict[str, torch.Tensor] | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Parallel Entity Transformer over ``(B*T)`` + sequential ``GRU-dt`` + causal GTrXL."""
        assert_actor_batch_isolated(obs_seq)
        bsz, seq_len = dt_prev_seq.shape
        device = dt_prev_seq.device

        flat_obs = _flatten_seq_obs(obs_seq, bsz, seq_len)
        pers_flat = (
            None
            if personality_seq is None
            else personality_seq.reshape(bsz * seq_len, PERSONALITY_DIM)
        )
        encoded = self.encoder(
            flat_obs, personality=pers_flat, return_attn_entropy=return_telemetry
        )

        prev_act = (
            torch.zeros(
                (bsz, seq_len, DEFAULT_PREV_ACTION_DIM), dtype=torch.float32, device=device
            )
            if prev_executed_action_seq is None
            else prev_executed_action_seq.to(device=device, dtype=torch.float32)
        )
        prev_act = self._apply_action_history_dropout(prev_act, action_history_dropout)
        prev_fb = (
            torch.zeros(
                (bsz, seq_len, DEFAULT_PREV_FEEDBACK_DIM), dtype=torch.float32, device=device
            )
            if prev_feedback_seq is None
            else prev_feedback_seq.to(device=device, dtype=torch.float32)
        )
        pers_seq = (
            torch.full((bsz, seq_len, PERSONALITY_DIM), 0.5, dtype=torch.float32, device=device)
            if personality_seq is None
            else personality_seq.to(device=device, dtype=torch.float32)
        )
        time_seq = encode_time_phase(dt_prev_seq, dt_next_seq, season_phase_seq)
        z_seq = encoded.z_t.view(bsz, seq_len, self.config.gru_dim)

        u_seq = self.temporal_fuse((z_seq, prev_act, prev_fb, time_seq, pers_seq))
        gru_gates: dict[str, torch.Tensor] | None = None
        h_seq_all: torch.Tensor
        if self.gru is not None:
            if return_telemetry or self.episodic_attn is not None:
                s_seq, h_last, all_gates = self.gru.forward_sequence(
                    u_seq,
                    dt_prev_seq,
                    h_init=h_init,
                    episode_start=episode_start,
                    is_dormant=is_dormant,
                    is_zero_time_retry=is_zero_time_retry,
                    return_gates=True,
                )
                h_seq_all = all_gates["h"]
                gru_gates = all_gates if return_telemetry else None
            else:
                s_seq, h_last = self.gru.forward_sequence(
                    u_seq,
                    dt_prev_seq,
                    h_init=h_init,
                    episode_start=episode_start,
                    is_dormant=is_dormant,
                    is_zero_time_retry=is_zero_time_retry,
                    return_gates=False,
                )
                h_seq_all = torch.zeros_like(u_seq)
        else:
            s_seq = u_seq
            h_last = torch.zeros((bsz, self.config.gru_dim), dtype=torch.float32, device=device)
            h_seq_all = torch.zeros_like(u_seq)

        s_flat = s_seq.reshape(bsz * seq_len, self.config.gru_dim)
        episodic_buf_last: torch.Tensor | None = None
        episodic_valid_last: torch.Tensor | None = None
        if self.episodic_attn is not None:
            if episodic_memory_seq is None:
                mem_seq, valid_seq, episodic_buf_last, episodic_valid_last = (
                    build_causal_episodic_windows(
                        h_seq_all,
                        self.config.episodic_window,
                        init_buf=episodic_buf_init,
                        init_valid=episodic_valid_init,
                        episode_start=episode_start,
                        is_dormant=is_dormant,
                        is_zero_time_retry=is_zero_time_retry,
                    )
                )
                em_flat: torch.Tensor | None = mem_seq.reshape(
                    bsz * seq_len, self.config.episodic_window, self.config.gru_dim
                )
                ev_flat: torch.Tensor | None = valid_seq.reshape(
                    bsz * seq_len, self.config.episodic_window
                )
            else:
                em_flat = episodic_memory_seq.reshape(
                    bsz * seq_len, episodic_memory_seq.shape[2], self.config.gru_dim
                )
                ev_flat = (
                    None
                    if episodic_valid_mask_seq is None
                    else episodic_valid_mask_seq.reshape(
                        bsz * seq_len, episodic_valid_mask_seq.shape[2]
                    )
                )
            s_flat = self.episodic_attn(s_flat, em_flat, memory_valid_mask=ev_flat)
            s_seq = s_flat.view(bsz, seq_len, self.config.gru_dim)

        mod_families, mod_activities = self._modulate_encoded(encoded, s_flat)
        if return_episodic_next:
            return (
                s_seq,
                h_last,
                mod_families,
                mod_activities,
                encoded,
                gru_gates,
                episodic_buf_last,
                episodic_valid_last,
            )
        return s_seq, h_last, mod_families, mod_activities, encoded, gru_gates

    def evaluate_sequence(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        obs_masks_seq: Mapping[str, torch.Tensor],
        actions_seq: ActionSchema13Sample,
        latents_seq: ActionLatents,
        *,
        dt_prev_seq: torch.Tensor,
        dt_next_seq: torch.Tensor,
        season_phase_seq: torch.Tensor,
        prev_executed_action_seq: torch.Tensor | None = None,
        prev_feedback_seq: torch.Tensor | None = None,
        personality_seq: torch.Tensor | None = None,
        h_init: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | None = None,
        is_zero_time_retry: torch.Tensor | None = None,
        episodic_memory_seq: torch.Tensor | None = None,
        episodic_valid_mask_seq: torch.Tensor | None = None,
        episodic_buf_init: torch.Tensor | None = None,
        episodic_valid_init: torch.Tensor | None = None,
        action_history_dropout: float = 0.0,
        return_telemetry: bool = False,
    ) -> ActorSequenceOutput:
        """Evaluate exact per-head log-probs, entropies, and aux deltas over ``[B, T]``."""
        bsz, seq_len = dt_prev_seq.shape
        (
            s_seq,
            h_last,
            mod_families,
            mod_activities,
            encoded,
            gru_gates,
            episodic_buf_last,
            episodic_valid_last,
        ) = self.forward_sequence(
            obs_seq,
            dt_prev_seq=dt_prev_seq,
            dt_next_seq=dt_next_seq,
            season_phase_seq=season_phase_seq,
            prev_executed_action_seq=prev_executed_action_seq,
            prev_feedback_seq=prev_feedback_seq,
            personality_seq=personality_seq,
            h_init=h_init,
            episode_start=episode_start,
            is_dormant=is_dormant,
            is_zero_time_retry=is_zero_time_retry,
            episodic_memory_seq=episodic_memory_seq,
            episodic_valid_mask_seq=episodic_valid_mask_seq,
            episodic_buf_init=episodic_buf_init,
            episodic_valid_init=episodic_valid_init,
            action_history_dropout=action_history_dropout,
            return_telemetry=return_telemetry,
            return_episodic_next=True,
        )
        flat_masks = _flatten_seq_obs(obs_masks_seq, bsz, seq_len)
        flat_action_dict = {
            head.name: getattr(actions_seq, head.name).reshape(
                bsz * seq_len, *getattr(actions_seq, head.name).shape[2:]
            )
            for head in ACTION_SCHEMA_13_HEADS
        }
        flat_sample = ActionSchema13Sample.from_mapping(flat_action_dict)
        flat_latents = ActionLatents(
            specialty_latent=latents_seq.specialty_latent.reshape(bsz * seq_len, SPECIALTY_ROWS),
            activity_latent=latents_seq.activity_latent.reshape(
                bsz * seq_len, ROLE_ROWS, ACTIVITY_ROWS
            ),
            trade_value_latent=latents_seq.trade_value_latent.reshape(
                bsz * seq_len, TRADE_GROUP_ROWS
            ),
            log_gaussian_latents={
                k: v.reshape(bsz * seq_len) for k, v in latents_seq.log_gaussian_latents.items()
            },
        )
        retry_flat = (
            None if is_zero_time_retry is None else is_zero_time_retry.reshape(bsz * seq_len)
        )
        s_flat = s_seq.reshape(bsz * seq_len, self.config.gru_dim)
        _, _, total_lp, total_ent, head_lp, head_ent, aux_delta = self.heads.decode_and_score(
            s_flat,
            mod_families,
            mod_activities,
            flat_masks,
            given_sample=flat_sample,
            given_latents=flat_latents,
            retry_mask=retry_flat,
        )

        # Zero dormant rows' log-probs & entropies cleanly so dormant steps never affect loss.
        if is_dormant is not None:
            dorm_flat = is_dormant.reshape(bsz * seq_len).to(device=s_flat.device, dtype=torch.bool)
            total_lp = torch.where(dorm_flat, torch.zeros_like(total_lp), total_lp)
            total_ent = torch.where(dorm_flat, torch.zeros_like(total_ent), total_ent)
            for k in list(head_lp):
                head_lp[k] = torch.where(dorm_flat, torch.zeros_like(head_lp[k]), head_lp[k])
                head_ent[k] = torch.where(dorm_flat, torch.zeros_like(head_ent[k]), head_ent[k])

        return ActorSequenceOutput(
            total_log_prob=total_lp.view(bsz, seq_len),
            total_entropy=total_ent.view(bsz, seq_len),
            head_log_probs={k: v.view(bsz, seq_len) for k, v in head_lp.items()},
            head_entropies={k: v.view(bsz, seq_len) for k, v in head_ent.items()},
            h_last=h_last,
            z_seq=encoded.z_t.view(bsz, seq_len, self.config.gru_dim),
            s_seq=s_seq,
            aux_delta=aux_delta.view(bsz, seq_len, ACTOR_AUX_DELTA_DIM),
            gru_gates=gru_gates,
            attn_entropy=encoded.attn_entropy,
            episodic_buf_last=episodic_buf_last,
            episodic_valid_last=episodic_valid_last,
        )


class _FiLMResidualAdapter(nn.Module):
    """Dedicated objective FiLM residual adapter: ``133,120`` params at ``dim=256``."""

    def __init__(
        self, dim: int, *, cond_dim: int = PERSONALITY_DIM, film_bound: float = 1.0
    ) -> None:
        super().__init__()
        self.film = ZeroInitBoundedFiLM(cond_dim, dim, bound=film_bound)
        self.fc1 = nn.Linear(dim, dim, bias=True)
        self.norm = RMSNorm(dim, eps=DEFAULT_NORM_EPS)
        self.fc2 = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, personality: torch.Tensor) -> torch.Tensor:
        h = self.film(x, personality)
        out: torch.Tensor = x + self.fc2(F.silu(self.norm(self.fc1(h))))
        return out


@dataclass(frozen=True)
class TaskCriticOutput:
    """Output container for :class:`ElderTaskCriticV2` (step or sequence)."""

    qol_logits: torch.Tensor  # [..., hl_gauss_bins]
    pop_logits: torch.Tensor  # [..., hl_gauss_bins]
    h_next: torch.Tensor  # [B, gru_dim] (shared or QoL branch when split)
    h_pop_next: torch.Tensor | None  # [B, gru_dim] iff split_task_gru=True
    s_qol: torch.Tensor
    s_pop: torch.Tensor
    encoded: EncodedObservation
    aux_dynamics_cont: torch.Tensor | None = None  # [..., 32]
    aux_dynamics_events: torch.Tensor | None = None  # [..., 12]
    aux_viability: torch.Tensor | None = None  # [..., 4]
    gru_gates: dict[str, torch.Tensor] | None = None
    episodic_buf_next: torch.Tensor | None = None  # [B, W, gru_dim] when episodic_window > 0
    episodic_valid_next: torch.Tensor | None = None  # [B, W] bool when episodic_window > 0


class ElderTaskCriticV2(nn.Module):
    """Privileged v2 Task Critic with unified Symlog HL-Gauss (``K=101``) and aux heads."""

    def __init__(self, config: R6ModelConfig | None = None) -> None:
        super().__init__()
        self.config = R6ModelConfig() if config is None else config
        self.split_task_gru = self.config.split_task_gru
        self.encoder = ElderObservationEncoderV2(self.config, include_privileged=True)

        fuse_in = (
            self.config.gru_dim
            + DEFAULT_PREV_ACTION_DIM
            + DEFAULT_PREV_FEEDBACK_DIM
            + TIME_PHASE_DIM
            + PERSONALITY_DIM
            + self.config.d_model  # priv_summary[128] -> 498 total (128,000 params exact!)
        )
        self.temporal_fuse = _TemporalInputFusion(fuse_in, self.config.gru_dim)

        self.gru: SemigroupLayerNormGRU | None = None
        self.gru_qol: SemigroupLayerNormGRU | None = None
        self.gru_pop: SemigroupLayerNormGRU | None = None
        if self.config.use_gru:
            if self.split_task_gru:
                self.gru_qol = SemigroupLayerNormGRU(self.config.gru_dim)
                self.gru_pop = SemigroupLayerNormGRU(self.config.gru_dim)
            else:
                self.gru = SemigroupLayerNormGRU(self.config.gru_dim)

        self.episodic_attn: GTrXLEpisodicCrossAttention | None = (
            GTrXLEpisodicCrossAttention(
                dim=self.config.gru_dim,
                num_heads=self.config.num_heads,
                gate_bias=DEFAULT_GTRXL_GATE_BIAS,
            )
            if self.config.episodic_window > 0
            else None
        )

        # Dedicated QoL & Pop FiLM residual adapters + unified Symlog HL-Gauss logit heads.
        self.qol_adapter = _FiLMResidualAdapter(
            self.config.gru_dim, film_bound=self.config.film_bound
        )
        self.pop_adapter = _FiLMResidualAdapter(
            self.config.gru_dim, film_bound=self.config.film_bound
        )
        self.qol_head = nn.Linear(self.config.gru_dim, self.config.hl_gauss_bins, bias=True)
        self.pop_head = nn.Linear(self.config.gru_dim, self.config.hl_gauss_bins, bias=True)

        # aux_dynamics (32 cont deltas + 12 binary event logits) & aux_viability (4 logits).
        dyn_in = self.config.gru_dim + DEFAULT_PREV_ACTION_DIM + 1
        self.aux_dynamics_fc1 = nn.Linear(dyn_in, 192, bias=True)
        self.aux_dynamics_norm = RMSNorm(192, eps=DEFAULT_NORM_EPS)
        self.aux_dynamics_out = nn.Linear(
            192, AUX_DYNAMICS_CONT_DIM + AUX_DYNAMICS_EVENT_DIM, bias=True
        )

        viab_in = self.config.gru_dim + DEFAULT_PREV_ACTION_DIM
        self.aux_viability_fc1 = nn.Linear(viab_in, 40, bias=True)
        self.aux_viability_norm = RMSNorm(40, eps=DEFAULT_NORM_EPS)
        self.aux_viability_out = nn.Linear(40, AUX_VIABILITY_DIM, bias=True)

    def predict_aux(
        self,
        h_state: torch.Tensor,
        executed_action_summary: torch.Tensor,
        dt_next: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(aux_dynamics_cont[32], aux_dynamics_events[12], aux_viability[4])``."""
        dt_col = torch.log1p(dt_next.to(dtype=torch.float32).clamp(min=0.0)).unsqueeze(-1)
        dyn_h = F.silu(
            self.aux_dynamics_norm(
                self.aux_dynamics_fc1(torch.cat((h_state, executed_action_summary, dt_col), dim=-1))
            )
        )
        dyn_raw = self.aux_dynamics_out(dyn_h)
        dyn_cont = dyn_raw[..., :AUX_DYNAMICS_CONT_DIM]
        dyn_events = dyn_raw[..., AUX_DYNAMICS_CONT_DIM:]

        viab_h = F.silu(
            self.aux_viability_norm(
                self.aux_viability_fc1(torch.cat((h_state, executed_action_summary), dim=-1))
            )
        )
        viab_logits = self.aux_viability_out(viab_h)
        return dyn_cont, dyn_events, viab_logits

    def forward_step(
        self,
        obs: Mapping[str, torch.Tensor],
        *,
        h_prev: torch.Tensor | None = None,
        h_pop_prev: torch.Tensor | None = None,
        prev_executed_action: torch.Tensor | None = None,
        prev_feedback: torch.Tensor | None = None,
        dt_prev: float | torch.Tensor = 0.0,
        dt_next: float | torch.Tensor = 20.0,
        season_phase: float | torch.Tensor = 0.0,
        personality: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | bool | None = None,
        is_zero_time_retry: torch.Tensor | bool = False,
        executed_action_summary: torch.Tensor | None = None,
        episodic_memory: torch.Tensor | None = None,
        episodic_valid_mask: torch.Tensor | None = None,
        return_telemetry: bool = False,
    ) -> TaskCriticOutput:
        encoded = self.encoder(obs, personality=personality, return_attn_entropy=return_telemetry)
        assert encoded.priv_summary is not None
        bsz = encoded.z_t.shape[0]
        device = encoded.z_t.device

        prev_act = (
            torch.zeros((bsz, DEFAULT_PREV_ACTION_DIM), dtype=torch.float32, device=device)
            if prev_executed_action is None
            else prev_executed_action.to(device=device, dtype=torch.float32)
        )
        prev_fb = (
            torch.zeros((bsz, DEFAULT_PREV_FEEDBACK_DIM), dtype=torch.float32, device=device)
            if prev_feedback is None
            else prev_feedback.to(device=device, dtype=torch.float32)
        )
        dt_p = (
            dt_prev.to(device=device, dtype=torch.float32)
            if isinstance(dt_prev, torch.Tensor)
            else torch.full((bsz,), float(dt_prev), dtype=torch.float32, device=device)
        )
        dt_n = (
            dt_next.to(device=device, dtype=torch.float32)
            if isinstance(dt_next, torch.Tensor)
            else torch.full((bsz,), float(dt_next), dtype=torch.float32, device=device)
        )
        s_phase = (
            season_phase.to(device=device, dtype=torch.float32)
            if isinstance(season_phase, torch.Tensor)
            else torch.full((bsz,), float(season_phase), dtype=torch.float32, device=device)
        )
        pers = (
            torch.full((bsz, PERSONALITY_DIM), 0.5, dtype=torch.float32, device=device)
            if personality is None
            else personality.to(device=device, dtype=torch.float32)
        )
        time_feat = encode_time_phase(dt_p, dt_n, s_phase)

        u_t = self.temporal_fuse(
            (encoded.z_t, prev_act, prev_fb, time_feat, pers, encoded.priv_summary)
        )
        h_in = (
            torch.zeros((bsz, self.config.gru_dim), dtype=torch.float32, device=device)
            if h_prev is None
            else h_prev.to(device=device, dtype=torch.float32)
        )

        gru_gates: dict[str, torch.Tensor] | None = None
        h_pop_next: torch.Tensor | None = None
        if not self.config.use_gru:
            s_qol = u_t
            s_pop = u_t
            h_next = torch.zeros_like(h_in)
            if self.split_task_gru:
                h_pop_next = torch.zeros_like(h_in)
        elif self.split_task_gru:
            assert self.gru_qol is not None and self.gru_pop is not None
            h_pop_in = (
                torch.zeros((bsz, self.config.gru_dim), dtype=torch.float32, device=device)
                if h_pop_prev is None
                else h_pop_prev.to(device=device, dtype=torch.float32)
            )
            if return_telemetry:
                s_qol, h_next, gru_gates = self.gru_qol.forward_step(
                    u_t,
                    h_in,
                    dt_p,
                    episode_start=episode_start,
                    is_dormant=is_dormant,
                    is_zero_time_retry=is_zero_time_retry,
                    return_gates=True,
                )
            else:
                s_qol, h_next = self.gru_qol.forward_step(
                    u_t,
                    h_in,
                    dt_p,
                    episode_start=episode_start,
                    is_dormant=is_dormant,
                    is_zero_time_retry=is_zero_time_retry,
                    return_gates=False,
                )
            s_pop, h_pop_next = self.gru_pop.forward_step(
                u_t,
                h_pop_in,
                dt_p,
                episode_start=episode_start,
                is_dormant=is_dormant,
                is_zero_time_retry=is_zero_time_retry,
                return_gates=False,
            )
        else:
            assert self.gru is not None
            if return_telemetry:
                s_shared, h_next, gru_gates = self.gru.forward_step(
                    u_t,
                    h_in,
                    dt_p,
                    episode_start=episode_start,
                    is_dormant=is_dormant,
                    is_zero_time_retry=is_zero_time_retry,
                    return_gates=True,
                )
            else:
                s_shared, h_next = self.gru.forward_step(
                    u_t,
                    h_in,
                    dt_p,
                    episode_start=episode_start,
                    is_dormant=is_dormant,
                    is_zero_time_retry=is_zero_time_retry,
                    return_gates=False,
                )
            s_qol, s_pop = s_shared, s_shared

        episodic_buf_next: torch.Tensor | None = None
        episodic_valid_next: torch.Tensor | None = None
        if self.episodic_attn is not None:
            buf_eff, valid_eff = _prepare_step_episodic_memory(
                bsz,
                self.config.episodic_window,
                self.config.gru_dim,
                device,
                episodic_memory=episodic_memory,
                episodic_valid_mask=episodic_valid_mask,
                episode_start=episode_start,
            )
            s_qol = self.episodic_attn(s_qol, buf_eff, memory_valid_mask=valid_eff)
            s_pop = (
                self.episodic_attn(s_pop, buf_eff, memory_valid_mask=valid_eff)
                if self.split_task_gru
                else s_qol
            )
            episodic_buf_next, episodic_valid_next = advance_episodic_ring_buffer(
                buf_eff,
                valid_eff,
                h_next,
                episode_start=None,
                is_dormant=is_dormant,
                is_zero_time_retry=is_zero_time_retry,
            )

        qol_logits = self.qol_head(self.qol_adapter(s_qol, pers))
        pop_logits = self.pop_head(self.pop_adapter(s_pop, pers))

        aux_cont: torch.Tensor | None = None
        aux_events: torch.Tensor | None = None
        aux_viab: torch.Tensor | None = None
        if executed_action_summary is not None:
            aux_cont, aux_events, aux_viab = self.predict_aux(
                h_next, executed_action_summary.to(device=device, dtype=torch.float32), dt_n
            )

        return TaskCriticOutput(
            qol_logits=qol_logits,
            pop_logits=pop_logits,
            h_next=h_next,
            h_pop_next=h_pop_next,
            s_qol=s_qol,
            s_pop=s_pop,
            encoded=encoded,
            aux_dynamics_cont=aux_cont,
            aux_dynamics_events=aux_events,
            aux_viability=aux_viab,
            gru_gates=gru_gates,
            episodic_buf_next=episodic_buf_next,
            episodic_valid_next=episodic_valid_next,
        )

    def forward_sequence(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        *,
        dt_prev_seq: torch.Tensor,
        dt_next_seq: torch.Tensor,
        season_phase_seq: torch.Tensor,
        prev_executed_action_seq: torch.Tensor | None = None,
        prev_feedback_seq: torch.Tensor | None = None,
        personality_seq: torch.Tensor | None = None,
        h_init: torch.Tensor | None = None,
        h_pop_init: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | None = None,
        is_zero_time_retry: torch.Tensor | None = None,
        executed_action_summary_seq: torch.Tensor | None = None,
        episodic_memory_seq: torch.Tensor | None = None,
        episodic_valid_mask_seq: torch.Tensor | None = None,
        episodic_buf_init: torch.Tensor | None = None,
        episodic_valid_init: torch.Tensor | None = None,
        return_telemetry: bool = False,
    ) -> TaskCriticOutput:
        bsz, seq_len = dt_prev_seq.shape
        device = dt_prev_seq.device
        flat_obs = _flatten_seq_obs(obs_seq, bsz, seq_len)
        pers_flat = (
            None
            if personality_seq is None
            else personality_seq.reshape(bsz * seq_len, PERSONALITY_DIM)
        )
        encoded = self.encoder(
            flat_obs, personality=pers_flat, return_attn_entropy=return_telemetry
        )
        assert encoded.priv_summary is not None

        prev_act = (
            torch.zeros(
                (bsz, seq_len, DEFAULT_PREV_ACTION_DIM), dtype=torch.float32, device=device
            )
            if prev_executed_action_seq is None
            else prev_executed_action_seq.to(device=device, dtype=torch.float32)
        )
        prev_fb = (
            torch.zeros(
                (bsz, seq_len, DEFAULT_PREV_FEEDBACK_DIM), dtype=torch.float32, device=device
            )
            if prev_feedback_seq is None
            else prev_feedback_seq.to(device=device, dtype=torch.float32)
        )
        pers_seq = (
            torch.full((bsz, seq_len, PERSONALITY_DIM), 0.5, dtype=torch.float32, device=device)
            if personality_seq is None
            else personality_seq.to(device=device, dtype=torch.float32)
        )
        time_seq = encode_time_phase(dt_prev_seq, dt_next_seq, season_phase_seq)
        z_seq = encoded.z_t.view(bsz, seq_len, self.config.gru_dim)
        priv_seq = encoded.priv_summary.view(bsz, seq_len, self.config.d_model)

        u_seq = self.temporal_fuse((z_seq, prev_act, prev_fb, time_seq, pers_seq, priv_seq))

        gru_gates: dict[str, torch.Tensor] | None = None
        h_pop_last: torch.Tensor | None = None
        h_seq_for_aux: torch.Tensor
        if not self.config.use_gru:
            s_qol = u_seq
            s_pop = u_seq
            h_last = torch.zeros((bsz, self.config.gru_dim), dtype=torch.float32, device=device)
            h_seq_for_aux = torch.zeros_like(u_seq)
            if self.split_task_gru:
                h_pop_last = torch.zeros_like(h_last)
        elif self.split_task_gru:
            assert self.gru_qol is not None and self.gru_pop is not None
            s_qol, h_last, q_gates = self.gru_qol.forward_sequence(
                u_seq,
                dt_prev_seq,
                h_init=h_init,
                episode_start=episode_start,
                is_dormant=is_dormant,
                is_zero_time_retry=is_zero_time_retry,
                return_gates=True,
            )
            s_pop, h_pop_last = self.gru_pop.forward_sequence(
                u_seq,
                dt_prev_seq,
                h_init=h_pop_init,
                episode_start=episode_start,
                is_dormant=is_dormant,
                is_zero_time_retry=is_zero_time_retry,
                return_gates=False,
            )
            h_seq_for_aux = q_gates["h"]
            gru_gates = q_gates if return_telemetry else None
        else:
            assert self.gru is not None
            s_shared, h_last, shared_gates = self.gru.forward_sequence(
                u_seq,
                dt_prev_seq,
                h_init=h_init,
                episode_start=episode_start,
                is_dormant=is_dormant,
                is_zero_time_retry=is_zero_time_retry,
                return_gates=True,
            )
            s_qol, s_pop = s_shared, s_shared
            h_seq_for_aux = shared_gates["h"]
            gru_gates = shared_gates if return_telemetry else None

        episodic_buf_next: torch.Tensor | None = None
        episodic_valid_next: torch.Tensor | None = None
        if self.episodic_attn is not None:
            if episodic_memory_seq is None:
                mem_seq, valid_seq, episodic_buf_next, episodic_valid_next = (
                    build_causal_episodic_windows(
                        h_seq_for_aux,
                        self.config.episodic_window,
                        init_buf=episodic_buf_init,
                        init_valid=episodic_valid_init,
                        episode_start=episode_start,
                        is_dormant=is_dormant,
                        is_zero_time_retry=is_zero_time_retry,
                    )
                )
                em_flat: torch.Tensor | None = mem_seq.reshape(
                    bsz * seq_len, self.config.episodic_window, self.config.gru_dim
                )
                ev_flat: torch.Tensor | None = valid_seq.reshape(
                    bsz * seq_len, self.config.episodic_window
                )
            else:
                em_flat = episodic_memory_seq.reshape(
                    bsz * seq_len, episodic_memory_seq.shape[2], self.config.gru_dim
                )
                ev_flat = (
                    None
                    if episodic_valid_mask_seq is None
                    else episodic_valid_mask_seq.reshape(
                        bsz * seq_len, episodic_valid_mask_seq.shape[2]
                    )
                )
            s_qol = self.episodic_attn(
                s_qol.reshape(bsz * seq_len, self.config.gru_dim),
                em_flat,
                memory_valid_mask=ev_flat,
            ).view(bsz, seq_len, self.config.gru_dim)
            s_pop = (
                self.episodic_attn(
                    s_pop.reshape(bsz * seq_len, self.config.gru_dim),
                    em_flat,
                    memory_valid_mask=ev_flat,
                ).view(bsz, seq_len, self.config.gru_dim)
                if self.split_task_gru
                else s_qol
            )

        qol_logits = self.qol_head(self.qol_adapter(s_qol, pers_seq))
        pop_logits = self.pop_head(self.pop_adapter(s_pop, pers_seq))

        aux_cont: torch.Tensor | None = None
        aux_events: torch.Tensor | None = None
        aux_viab: torch.Tensor | None = None
        if executed_action_summary_seq is not None:
            aux_cont, aux_events, aux_viab = self.predict_aux(
                h_seq_for_aux,
                executed_action_summary_seq.to(device=device, dtype=torch.float32),
                dt_next_seq,
            )

        return TaskCriticOutput(
            qol_logits=qol_logits,
            pop_logits=pop_logits,
            h_next=h_last,
            h_pop_next=h_pop_last,
            s_qol=s_qol,
            s_pop=s_pop,
            encoded=encoded,
            aux_dynamics_cont=aux_cont,
            aux_dynamics_events=aux_events,
            aux_viability=aux_viab,
            gru_gates=gru_gates,
            episodic_buf_next=episodic_buf_next,
            episodic_valid_next=episodic_valid_next,
        )


class _SingleCostCriticV2(nn.Module):
    """Lean Privileged v2 cost critic (``d=96, H=3, d_ff=144, L_loc=1, L_glob=2, D_gru=128``)."""

    def __init__(self, config: R6ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = ElderObservationEncoderV2(
            config,
            include_privileged=True,
            d_model=config.cost_d_model,
            num_heads=config.cost_heads,
            d_ff=config.cost_d_ff,
            loc_layers=config.cost_loc_layers,
            glob_layers=config.cost_glob_layers,
            out_dim=config.cost_gru_dim,
        )
        fuse_in = (
            config.cost_gru_dim
            + DEFAULT_PREV_ACTION_DIM
            + DEFAULT_PREV_FEEDBACK_DIM
            + TIME_PHASE_DIM
            + PERSONALITY_DIM
            + config.cost_d_model
        )
        self.temporal_fuse = _TemporalInputFusion(fuse_in, config.cost_gru_dim)
        self.gru: SemigroupLayerNormGRU | None = (
            SemigroupLayerNormGRU(config.cost_gru_dim) if config.use_gru else None
        )
        self.episodic_attn: GTrXLEpisodicCrossAttention | None = (
            GTrXLEpisodicCrossAttention(
                dim=config.cost_gru_dim,
                num_heads=4 if config.cost_gru_dim % 4 == 0 else 1,
                gate_bias=DEFAULT_GTRXL_GATE_BIAS,
            )
            if config.cost_episodic_window > 0
            else None
        )
        self.film = ZeroInitBoundedFiLM(
            PERSONALITY_DIM, config.cost_gru_dim, bound=config.film_bound
        )
        self.head_fc = nn.Linear(config.cost_gru_dim, config.cost_gru_dim, bias=True)
        self.head_norm = RMSNorm(config.cost_gru_dim, eps=DEFAULT_NORM_EPS)
        self.value_head = nn.Linear(config.cost_gru_dim, 1, bias=True)

    def forward_step(
        self,
        obs: Mapping[str, torch.Tensor],
        *,
        h_prev: torch.Tensor | None = None,
        prev_executed_action: torch.Tensor | None = None,
        prev_feedback: torch.Tensor | None = None,
        dt_prev: float | torch.Tensor = 0.0,
        dt_next: float | torch.Tensor = 20.0,
        season_phase: float | torch.Tensor = 0.0,
        personality: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | bool | None = None,
        is_zero_time_retry: torch.Tensor | bool = False,
        episodic_memory: torch.Tensor | None = None,
        episodic_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(obs, personality=personality, return_attn_entropy=False)
        assert encoded.priv_summary is not None
        bsz = encoded.z_t.shape[0]
        device = encoded.z_t.device

        prev_act = (
            torch.zeros((bsz, DEFAULT_PREV_ACTION_DIM), dtype=torch.float32, device=device)
            if prev_executed_action is None
            else prev_executed_action.to(device=device, dtype=torch.float32)
        )
        prev_fb = (
            torch.zeros((bsz, DEFAULT_PREV_FEEDBACK_DIM), dtype=torch.float32, device=device)
            if prev_feedback is None
            else prev_feedback.to(device=device, dtype=torch.float32)
        )
        dt_p = (
            dt_prev.to(device=device, dtype=torch.float32)
            if isinstance(dt_prev, torch.Tensor)
            else torch.full((bsz,), float(dt_prev), dtype=torch.float32, device=device)
        )
        dt_n = (
            dt_next.to(device=device, dtype=torch.float32)
            if isinstance(dt_next, torch.Tensor)
            else torch.full((bsz,), float(dt_next), dtype=torch.float32, device=device)
        )
        s_phase = (
            season_phase.to(device=device, dtype=torch.float32)
            if isinstance(season_phase, torch.Tensor)
            else torch.full((bsz,), float(season_phase), dtype=torch.float32, device=device)
        )
        pers = (
            torch.full((bsz, PERSONALITY_DIM), 0.5, dtype=torch.float32, device=device)
            if personality is None
            else personality.to(device=device, dtype=torch.float32)
        )
        time_feat = encode_time_phase(dt_p, dt_n, s_phase)
        u_t = self.temporal_fuse(
            (encoded.z_t, prev_act, prev_fb, time_feat, pers, encoded.priv_summary)
        )
        h_in = (
            torch.zeros((bsz, self.config.cost_gru_dim), dtype=torch.float32, device=device)
            if h_prev is None
            else h_prev.to(device=device, dtype=torch.float32)
        )
        if self.gru is not None:
            s_t, h_next = self.gru.forward_step(
                u_t,
                h_in,
                dt_p,
                episode_start=episode_start,
                is_dormant=is_dormant,
                is_zero_time_retry=is_zero_time_retry,
                return_gates=False,
            )
        else:
            s_t = u_t
            h_next = torch.zeros_like(h_in)

        if self.episodic_attn is not None:
            buf_eff, valid_eff = _prepare_step_episodic_memory(
                bsz,
                self.config.cost_episodic_window,
                self.config.cost_gru_dim,
                device,
                episodic_memory=episodic_memory,
                episodic_valid_mask=episodic_valid_mask,
                episode_start=episode_start,
            )
            s_t = self.episodic_attn(s_t, buf_eff, memory_valid_mask=valid_eff)
        h_out = F.silu(self.head_norm(self.head_fc(self.film(s_t, pers))))
        val = self.value_head(h_out).squeeze(-1)
        return val, h_next

    def forward_sequence(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        *,
        dt_prev_seq: torch.Tensor,
        dt_next_seq: torch.Tensor,
        season_phase_seq: torch.Tensor,
        prev_executed_action_seq: torch.Tensor | None = None,
        prev_feedback_seq: torch.Tensor | None = None,
        personality_seq: torch.Tensor | None = None,
        h_init: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | None = None,
        is_zero_time_retry: torch.Tensor | None = None,
        episodic_memory_seq: torch.Tensor | None = None,
        episodic_valid_mask_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = dt_prev_seq.shape
        device = dt_prev_seq.device
        flat_obs = _flatten_seq_obs(obs_seq, bsz, seq_len)
        pers_flat = (
            None
            if personality_seq is None
            else personality_seq.reshape(bsz * seq_len, PERSONALITY_DIM)
        )
        encoded = self.encoder(flat_obs, personality=pers_flat, return_attn_entropy=False)
        assert encoded.priv_summary is not None

        prev_act = (
            torch.zeros(
                (bsz, seq_len, DEFAULT_PREV_ACTION_DIM), dtype=torch.float32, device=device
            )
            if prev_executed_action_seq is None
            else prev_executed_action_seq.to(device=device, dtype=torch.float32)
        )
        prev_fb = (
            torch.zeros(
                (bsz, seq_len, DEFAULT_PREV_FEEDBACK_DIM), dtype=torch.float32, device=device
            )
            if prev_feedback_seq is None
            else prev_feedback_seq.to(device=device, dtype=torch.float32)
        )
        pers_seq = (
            torch.full((bsz, seq_len, PERSONALITY_DIM), 0.5, dtype=torch.float32, device=device)
            if personality_seq is None
            else personality_seq.to(device=device, dtype=torch.float32)
        )
        time_seq = encode_time_phase(dt_prev_seq, dt_next_seq, season_phase_seq)
        z_seq = encoded.z_t.view(bsz, seq_len, self.config.cost_gru_dim)
        priv_seq = encoded.priv_summary.view(bsz, seq_len, self.config.cost_d_model)
        u_seq = self.temporal_fuse((z_seq, prev_act, prev_fb, time_seq, pers_seq, priv_seq))

        h_seq_all: torch.Tensor
        if self.gru is not None:
            if self.episodic_attn is not None:
                s_seq, h_last, c_gates = self.gru.forward_sequence(
                    u_seq,
                    dt_prev_seq,
                    h_init=h_init,
                    episode_start=episode_start,
                    is_dormant=is_dormant,
                    is_zero_time_retry=is_zero_time_retry,
                    return_gates=True,
                )
                h_seq_all = c_gates["h"]
            else:
                s_seq, h_last = self.gru.forward_sequence(
                    u_seq,
                    dt_prev_seq,
                    h_init=h_init,
                    episode_start=episode_start,
                    is_dormant=is_dormant,
                    is_zero_time_retry=is_zero_time_retry,
                    return_gates=False,
                )
                h_seq_all = torch.zeros_like(u_seq)
        else:
            s_seq = u_seq
            h_last = torch.zeros(
                (bsz, self.config.cost_gru_dim), dtype=torch.float32, device=device
            )
            h_seq_all = torch.zeros_like(u_seq)

        if self.episodic_attn is not None:
            if episodic_memory_seq is None:
                mem_seq, valid_seq, _, _ = build_causal_episodic_windows(
                    h_seq_all,
                    self.config.cost_episodic_window,
                    episode_start=episode_start,
                    is_dormant=is_dormant,
                    is_zero_time_retry=is_zero_time_retry,
                )
                em_flat: torch.Tensor | None = mem_seq.reshape(
                    bsz * seq_len, self.config.cost_episodic_window, self.config.cost_gru_dim
                )
                ev_flat: torch.Tensor | None = valid_seq.reshape(
                    bsz * seq_len, self.config.cost_episodic_window
                )
            else:
                em_flat = episodic_memory_seq.reshape(
                    bsz * seq_len, episodic_memory_seq.shape[2], self.config.cost_gru_dim
                )
                ev_flat = (
                    None
                    if episodic_valid_mask_seq is None
                    else episodic_valid_mask_seq.reshape(
                        bsz * seq_len, episodic_valid_mask_seq.shape[2]
                    )
                )
            s_seq = self.episodic_attn(
                s_seq.reshape(bsz * seq_len, self.config.cost_gru_dim),
                em_flat,
                memory_valid_mask=ev_flat,
            ).view(bsz, seq_len, self.config.cost_gru_dim)

        h_out = F.silu(self.head_norm(self.head_fc(self.film(s_seq, pers_seq))))
        vals = self.value_head(h_out).squeeze(-1)
        return vals, h_last


@dataclass(frozen=True)
class CostCriticsOutput:
    """Output container for :class:`ElderCostCriticsV2`."""

    feasibility: torch.Tensor
    settlement_guard: torch.Tensor
    h_feas_next: torch.Tensor
    h_guard_next: torch.Tensor


class ElderCostCriticsV2(nn.Module):
    """Two completely independent leaner Privileged v2 cost critics."""

    def __init__(self, config: R6ModelConfig | None = None) -> None:
        super().__init__()
        self.config = R6ModelConfig() if config is None else config
        self.feasibility = _SingleCostCriticV2(self.config)
        self.settlement_guard = _SingleCostCriticV2(self.config)

    def forward_step(
        self,
        obs: Mapping[str, torch.Tensor],
        *,
        h_feas_prev: torch.Tensor | None = None,
        h_guard_prev: torch.Tensor | None = None,
        prev_executed_action: torch.Tensor | None = None,
        prev_feedback: torch.Tensor | None = None,
        dt_prev: float | torch.Tensor = 0.0,
        dt_next: float | torch.Tensor = 20.0,
        season_phase: float | torch.Tensor = 0.0,
        personality: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | bool | None = None,
        is_zero_time_retry: torch.Tensor | bool = False,
        episodic_memory: torch.Tensor | None = None,
        episodic_valid_mask: torch.Tensor | None = None,
    ) -> CostCriticsOutput:
        v_feas, h_feas = self.feasibility.forward_step(
            obs,
            h_prev=h_feas_prev,
            prev_executed_action=prev_executed_action,
            prev_feedback=prev_feedback,
            dt_prev=dt_prev,
            dt_next=dt_next,
            season_phase=season_phase,
            personality=personality,
            episode_start=episode_start,
            is_dormant=is_dormant,
            is_zero_time_retry=is_zero_time_retry,
            episodic_memory=episodic_memory,
            episodic_valid_mask=episodic_valid_mask,
        )
        v_guard, h_guard = self.settlement_guard.forward_step(
            obs,
            h_prev=h_guard_prev,
            prev_executed_action=prev_executed_action,
            prev_feedback=prev_feedback,
            dt_prev=dt_prev,
            dt_next=dt_next,
            season_phase=season_phase,
            personality=personality,
            episode_start=episode_start,
            is_dormant=is_dormant,
            is_zero_time_retry=is_zero_time_retry,
            episodic_memory=episodic_memory,
            episodic_valid_mask=episodic_valid_mask,
        )
        return CostCriticsOutput(
            feasibility=v_feas,
            settlement_guard=v_guard,
            h_feas_next=h_feas,
            h_guard_next=h_guard,
        )

    def forward_sequence(
        self,
        obs_seq: Mapping[str, torch.Tensor],
        *,
        dt_prev_seq: torch.Tensor,
        dt_next_seq: torch.Tensor,
        season_phase_seq: torch.Tensor,
        prev_executed_action_seq: torch.Tensor | None = None,
        prev_feedback_seq: torch.Tensor | None = None,
        personality_seq: torch.Tensor | None = None,
        h_feas_init: torch.Tensor | None = None,
        h_guard_init: torch.Tensor | None = None,
        episode_start: torch.Tensor | None = None,
        is_dormant: torch.Tensor | None = None,
        is_zero_time_retry: torch.Tensor | None = None,
        episodic_memory_seq: torch.Tensor | None = None,
        episodic_valid_mask_seq: torch.Tensor | None = None,
    ) -> CostCriticsOutput:
        v_feas, h_feas = self.feasibility.forward_sequence(
            obs_seq,
            dt_prev_seq=dt_prev_seq,
            dt_next_seq=dt_next_seq,
            season_phase_seq=season_phase_seq,
            prev_executed_action_seq=prev_executed_action_seq,
            prev_feedback_seq=prev_feedback_seq,
            personality_seq=personality_seq,
            h_init=h_feas_init,
            episode_start=episode_start,
            is_dormant=is_dormant,
            is_zero_time_retry=is_zero_time_retry,
            episodic_memory_seq=episodic_memory_seq,
            episodic_valid_mask_seq=episodic_valid_mask_seq,
        )
        v_guard, h_guard = self.settlement_guard.forward_sequence(
            obs_seq,
            dt_prev_seq=dt_prev_seq,
            dt_next_seq=dt_next_seq,
            season_phase_seq=season_phase_seq,
            prev_executed_action_seq=prev_executed_action_seq,
            prev_feedback_seq=prev_feedback_seq,
            personality_seq=personality_seq,
            h_init=h_guard_init,
            episode_start=episode_start,
            is_dormant=is_dormant,
            is_zero_time_retry=is_zero_time_retry,
            episodic_memory_seq=episodic_memory_seq,
            episodic_valid_mask_seq=episodic_valid_mask_seq,
        )
        return CostCriticsOutput(
            feasibility=v_feas,
            settlement_guard=v_guard,
            h_feas_next=h_feas,
            h_guard_next=h_guard,
        )


class ElderActionAdvantageV2(nn.Module):
    """Entity-aligned semantic Action Advantage head (``~648,836`` params).

    Consumes detached recurrent critic tokens ``E'_t``, annotates entities with
    :func:`r6_action_codec.build_entity_action_annotations`, appends ``[CAND_MACRO]``
    and ``[HORIZON_CONT]``, runs 2x ``EntityTransformerBlock(128, 4, 192)``, and
    outputs 4 **zero-initialized** objective advantage heads (``qol, pop, feas, guard``)
    with zero candidate-menu centering so untrained ``Q === V``.
    """

    def __init__(self, config: R6ModelConfig | None = None) -> None:
        super().__init__()
        self.config = R6ModelConfig() if config is None else config
        d = self.config.d_model
        gru_d = self.config.gru_dim

        self.spec_ann_proj = nn.Linear(SPECIALTY_ANNOTATION_WIDTH, d, bias=True)
        self.act_ann_proj = nn.Linear(ACTIVITY_ANNOTATION_WIDTH, d, bias=True)
        self.act_pool_proj = nn.Linear(d, d, bias=False)
        self.act_pool_norm = RMSNorm(d, eps=DEFAULT_NORM_EPS)
        self.ptr_ann_proj = nn.Linear(POINTER_ANNOTATION_WIDTH, d, bias=True)
        self.trade_ann_proj = nn.Linear(TRADE_GROUP_ANNOTATION_WIDTH, d, bias=True)

        self.cand_macro_proj = nn.Linear(CAND_MACRO_WIDTH, d, bias=True)
        self.cand_macro_norm = RMSNorm(d, eps=DEFAULT_NORM_EPS)
        self.horizon_cont_proj = nn.Linear(HORIZON_CONT_WIDTH, d, bias=True)
        self.horizon_cont_norm = RMSNorm(d, eps=DEFAULT_NORM_EPS)

        self.blocks = nn.ModuleList(
            [
                EntityTransformerBlock(
                    d,
                    self.config.num_heads,
                    self.config.d_ff,
                    cond_dim=PERSONALITY_DIM,
                    film_bound=self.config.film_bound,
                )
                for _ in range(2)
            ]
        )
        self.readout_proj = nn.Linear(2 * d, d, bias=True)
        self.readout_norm = RMSNorm(d, eps=DEFAULT_NORM_EPS)

        # Joint trunk over [critic_h_t(256), priv_summary(128), phi_act(128)] = 512.
        trunk_in = gru_d + d + d
        self.trunk_fc1 = nn.Linear(trunk_in, gru_d, bias=True)
        self.trunk_norm1 = RMSNorm(gru_d, eps=DEFAULT_NORM_EPS)
        self.trunk_fc2 = nn.Linear(gru_d, gru_d, bias=True)
        self.trunk_norm2 = RMSNorm(gru_d, eps=DEFAULT_NORM_EPS)
        self.trunk_fc3 = nn.Linear(gru_d, gru_d, bias=True)
        self.trunk_norm3 = RMSNorm(gru_d, eps=DEFAULT_NORM_EPS)

        # 4 zero-initialized objective heads (qol, pop, feas, guard): Q === V at init!
        self.head_qol = nn.Linear(gru_d, 1, bias=True)
        self.head_pop = nn.Linear(gru_d, 1, bias=True)
        self.head_feas = nn.Linear(gru_d, 1, bias=True)
        self.head_guard = nn.Linear(gru_d, 1, bias=True)
        for head in (self.head_qol, self.head_pop, self.head_feas, self.head_guard):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        encoded_critic: EncodedObservation,
        critic_h_t: torch.Tensor,
        action: ActionSchema13Sample | EntityActionAnnotations | Mapping[str, Any],
        *,
        population: torch.Tensor | None = None,
        conditional_masks: ConditionalActionMasks | None = None,
        scout_dispatch_population: torch.Tensor | None = None,
        horizon_years: torch.Tensor | float = 400.0,
        continuation_policy: torch.Tensor | int = 0,
        branch_stream_type: torch.Tensor | int = 0,
        personality: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return zero-centered-free objective advantages ``{qol, pop, feas, guard}``."""
        bsz = critic_h_t.shape[0]
        device = critic_h_t.device

        if isinstance(action, EntityActionAnnotations):
            ann = action
        else:
            if population is None:
                raise ValueError(
                    "population is required when action is not EntityActionAnnotations"
                )
            ann = build_entity_action_annotations(
                action,
                population=population,
                conditional_masks=conditional_masks,
                scout_dispatch_population=scout_dispatch_population,
                horizon_years=horizon_years,
                continuation_policy=continuation_policy,
                branch_stream_type=branch_stream_type,
            )

        # Strictly detach critic representations before action-value reasoning.
        h_det = critic_h_t.detach().to(device=device, dtype=torch.float32)
        priv_det = (
            torch.zeros((bsz, self.config.d_model), dtype=torch.float32, device=device)
            if encoded_critic.priv_summary is None
            else encoded_critic.priv_summary.detach().to(device=device, dtype=torch.float32)
        )
        local_act_det = encoded_critic.local_activities.detach().to(
            device=device, dtype=torch.float32
        )
        local_act_mask = encoded_critic.local_activities_mask.to(device=device, dtype=torch.bool)

        # Bind activity annotations locally and pool into owning specialties.
        act_ann = ann.activities.to(device=device, dtype=torch.float32)
        if tuple(local_act_det.shape[1:3]) != (ROLE_ROWS, ACTIVITY_ROWS):
            act_pad = torch.zeros(
                (bsz, ROLE_ROWS, ACTIVITY_ROWS, self.config.d_model),
                dtype=torch.float32,
                device=device,
            )
            mask_pad = torch.zeros((bsz, ROLE_ROWS, ACTIVITY_ROWS), dtype=torch.bool, device=device)
            rc = min(local_act_det.shape[1], ROLE_ROWS)
            ac = min(local_act_det.shape[2], ACTIVITY_ROWS)
            act_pad[:, :rc, :ac, :] = local_act_det[:, :rc, :ac, :]
            mask_pad[:, :rc, :ac] = local_act_mask[:, :rc, :ac]
            local_act_det, local_act_mask = act_pad, mask_pad

        act_bound = local_act_det + self.act_ann_proj(act_ann)
        act_m_f = local_act_mask.to(dtype=torch.float32).unsqueeze(-1)
        act_pooled = (act_bound * act_m_f).sum(dim=2) / act_m_f.sum(dim=2).clamp(min=1.0)
        act_pooled = self.act_pool_norm(self.act_pool_proj(act_pooled))
        act_pooled = torch.where(
            local_act_mask.any(dim=2, keepdim=True), act_pooled, torch.zeros_like(act_pooled)
        )

        # Annotate pointer sets, trade_groups, and specialties on detached critic entity tokens.
        ptr_ann_map = {
            "local_sites": ann.local_sites,
            "regional_prospects": ann.regional_prospects,
            "fishing_grounds": ann.fishing_grounds,
            "irrigation_candidates": ann.irrigation_candidates,
            "pasture_candidates": ann.pasture_candidates,
            "expedition_sites": ann.expedition_sites,
        }
        seq_parts: list[torch.Tensor] = []
        mask_parts: list[torch.Tensor] = []
        for fam_name, tok in encoded_critic.family_tokens.items():
            t_det = tok.detach().to(device=device, dtype=torch.float32)
            t_mask = encoded_critic.family_valid_masks[fam_name].to(
                device=device, dtype=torch.bool
            )
            if fam_name == "specialties" and t_det.shape[1] == SPECIALTY_ROWS:
                idle_z = torch.zeros(
                    (bsz, 1, self.config.d_model), dtype=torch.float32, device=device
                )
                t_det = (
                    t_det
                    + self.spec_ann_proj(ann.specialties.to(device=device, dtype=torch.float32))
                    + torch.cat((idle_z, act_pooled), dim=1)
                )
            elif fam_name in ptr_ann_map and t_det.shape[1] == ptr_ann_map[fam_name].shape[1]:
                t_det = t_det + self.ptr_ann_proj(
                    ptr_ann_map[fam_name].to(device=device, dtype=torch.float32)
                )
            elif fam_name == "trade_groups" and t_det.shape[1] == TRADE_GROUP_ROWS:
                t_det = t_det + self.trade_ann_proj(
                    ann.trade_groups.to(device=device, dtype=torch.float32)
                )
            seq_parts.append(t_det)
            mask_parts.append(t_mask)

        cand_tok = self.cand_macro_norm(
            self.cand_macro_proj(ann.cand_macro.to(device=device, dtype=torch.float32))
        ).unsqueeze(1)
        hor_tok = self.horizon_cont_norm(
            self.horizon_cont_proj(ann.horizon_cont.to(device=device, dtype=torch.float32))
        ).unsqueeze(1)
        seq_parts.extend((cand_tok, hor_tok))
        mask_parts.append(torch.ones((bsz, 2), dtype=torch.bool, device=device))

        x = torch.cat(seq_parts, dim=1)
        valid = torch.cat(mask_parts, dim=1)
        pers = (
            torch.full((bsz, PERSONALITY_DIM), 0.5, dtype=torch.float32, device=device)
            if personality is None
            else personality.to(device=device, dtype=torch.float32)
        )
        for block in self.blocks:
            x = block(x, cond=pers, key_valid_mask=valid, return_attn_entropy=False)

        query_out = x[:, -2:, :].reshape(bsz, 2 * self.config.d_model)
        phi_act = self.readout_norm(self.readout_proj(query_out))

        joint = torch.cat((h_det, priv_det, phi_act), dim=-1)
        h1 = F.silu(self.trunk_norm1(self.trunk_fc1(joint)))
        h2 = h1 + F.silu(self.trunk_norm2(self.trunk_fc2(h1)))
        h3 = h2 + F.silu(self.trunk_norm3(self.trunk_fc3(h2)))

        return {
            "qol": self.head_qol(h3).squeeze(-1),
            "pop": self.head_pop(h3).squeeze(-1),
            "feas": self.head_feas(h3).squeeze(-1),
            "guard": self.head_guard(h3).squeeze(-1),
        }


__all__ = [
    "ACTOR_AUX_DELTA_DIM",
    "AUX_DYNAMICS_CONT_DIM",
    "AUX_DYNAMICS_EVENT_DIM",
    "AUX_VIABILITY_DIM",
    "PERSONALITY_DIM",
    "RETRY_RESAMPLED_HEADS",
    "TIME_PHASE_DIM",
    "ActionLatents",
    "ActorSequenceOutput",
    "ActorStepOutput",
    "ContractMode",
    "CostCriticsOutput",
    "ElderActionAdvantageV2",
    "ElderActionDecoderV2",
    "ElderActorV2",
    "ElderCostCriticsV2",
    "ElderObservationEncoderV2",
    "ElderTaskCriticV2",
    "EncodedObservation",
    "R6ModelConfig",
    "TaskCriticOutput",
    "build_causal_episodic_windows",
    "encode_time_phase",
]
