"""Stage P2 recurrent Privileged v2 V-fit, GradNorm, and calibration gates for Round 6.

Implements ``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md`` Sections 5.1, 7.4 (P2),
and 7.5:

- Unrolls :class:`ElderTaskCriticV2` and :class:`ElderCostCriticsV2` over contiguous
  ``SequenceChunkBatch`` / :class:`R6CriticChunkBatch` sequences without ever dropping
  mid-episode rows (supervision mask = ``valid_mask & ~burn_in_mask & loss_valid_critic
  & ~is_dormant``).
- Unified Symlog HL-Gauss (``K = 101``) cross-entropy loss on both ``qol_years`` and
  ``population_years`` using frozen P0 :class:`SymlogHLGaussSupport` objects, Huber
  loss on ``feasibility`` and ``settlement_guard``, ``aux_dynamics`` (32 continuous
  deltas Huber + 12 binary event logits BCE), and optional ``aux_viability`` (4 BCE).
- Float64 Chen et al. GradNorm (``alpha = 1.5``, ``gradnorm_lr = 0.025``) balancing
  QoL and Population task heads plus per-encoder gradient norm clipping (``1.0``).
- Episode-ordered ``no_grad`` continuous-time ``TD(lambda_ref = 0.95)`` target refresh
  via :func:`r6_returns.compute_continuous_gae`.
- Full float64 P2 calibration and promotion metrics (``relative_ordering_lag5``,
  ``relative_ordering_all``, ``td0_mae_scaled``, ``td0_bias_scaled``,
  ``hl_gauss_boundary_mass``, ``aux_dynamics_r2``) integrated with
  :class:`R6StabilityMonitor` and the hard ``< 0.1%`` HL-Gauss boundary-bin gate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .r6_model import (
    AUX_DYNAMICS_CONT_DIM,
    AUX_DYNAMICS_EVENT_DIM,
    AUX_VIABILITY_DIM,
    ElderCostCriticsV2,
    ElderTaskCriticV2,
)
from .r6_returns import (
    DEFAULT_GAE_LAMBDA_REF,
    HORIZON_YEARS,
    REFERENCE_TURN_YEARS,
    SymlogHLGaussSupport,
    compute_continuous_gae,
    continuous_discount,
    hl_gauss_boundary_mass,
    hl_gauss_expected_value,
    hl_gauss_loss,
)
from .r6_stability import R6StabilityMonitor, StabilityVerdict
from .r6_trajectory_data import SequenceChunkBatch

VFIT_CONFIG_SCHEMA = "elder-r6-v-fit-config-v1"


def _require_pos_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {out}")
    return out


def _require_nonneg_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {out}")
    return out


def _require_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class R6VFitConfig:
    """Locked Stage P2 recurrent V-fit hyperparameters and promotion thresholds."""

    lr: float = 1e-4
    weight_decay: float = 1e-4
    gradnorm_alpha: float = 1.5
    gradnorm_lr: float = 0.025
    max_grad_norm: float = 1.0
    aux_dynamics_weight: float = 0.25
    aux_viability_weight: float = 0.0
    td_lambda_ref: float = DEFAULT_GAE_LAMBDA_REF
    epochs: int = 4
    per_encoder_clip: bool = True
    cost_huber_delta: float = 1.0
    horizon_years: float = HORIZON_YEARS
    ref_turn_years: float = REFERENCE_TURN_YEARS
    hl_gauss_boundary_gate: float = 0.001

    def __post_init__(self) -> None:
        _require_pos_float(self.lr, "lr")
        _require_nonneg_float(self.weight_decay, "weight_decay")
        _require_nonneg_float(self.gradnorm_alpha, "gradnorm_alpha")
        _require_nonneg_float(self.gradnorm_lr, "gradnorm_lr")
        _require_pos_float(self.max_grad_norm, "max_grad_norm")
        _require_nonneg_float(self.aux_dynamics_weight, "aux_dynamics_weight")
        _require_nonneg_float(self.aux_viability_weight, "aux_viability_weight")
        lam = _require_nonneg_float(self.td_lambda_ref, "td_lambda_ref")
        if lam > 1.0:
            raise ValueError(f"td_lambda_ref must be in [0, 1], got {lam}")
        _require_pos_int(self.epochs, "epochs")
        if not isinstance(self.per_encoder_clip, bool):
            raise ValueError("per_encoder_clip must be bool")
        _require_pos_float(self.cost_huber_delta, "cost_huber_delta")
        _require_pos_float(self.horizon_years, "horizon_years")
        _require_pos_float(self.ref_turn_years, "ref_turn_years")
        gate = _require_pos_float(self.hl_gauss_boundary_gate, "hl_gauss_boundary_gate")
        if gate > 1.0:
            raise ValueError(f"hl_gauss_boundary_gate must be in (0, 1], got {gate}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": VFIT_CONFIG_SCHEMA,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "gradnorm_alpha": self.gradnorm_alpha,
            "gradnorm_lr": self.gradnorm_lr,
            "max_grad_norm": self.max_grad_norm,
            "aux_dynamics_weight": self.aux_dynamics_weight,
            "aux_viability_weight": self.aux_viability_weight,
            "td_lambda_ref": self.td_lambda_ref,
            "epochs": self.epochs,
            "per_encoder_clip": self.per_encoder_clip,
            "cost_huber_delta": self.cost_huber_delta,
            "horizon_years": self.horizon_years,
            "ref_turn_years": self.ref_turn_years,
            "hl_gauss_boundary_gate": self.hl_gauss_boundary_gate,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> R6VFitConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("R6VFitConfig payload must be a Mapping")
        data = dict(payload)
        schema = data.pop("schema", None)
        if schema is not None and schema != VFIT_CONFIG_SCHEMA:
            raise ValueError(f"unexpected R6VFitConfig schema {schema!r}")
        return cls(**data)


@dataclass(frozen=True)
class R6CriticChunkBatch:
    """Contiguous sequence chunk batch ``[B, T, ...]`` for recurrent critic fitting/eval."""

    obs_seq: Mapping[str, torch.Tensor]
    dt_prev_seq: torch.Tensor  # [B, T]
    dt_next_seq: torch.Tensor  # [B, T]
    season_phase_seq: torch.Tensor  # [B, T]
    episode_start: torch.Tensor  # [B, T] bool
    terminated: torch.Tensor  # [B, T] bool
    is_dormant: torch.Tensor  # [B, T] bool
    is_retry: torch.Tensor  # [B, T] bool
    valid_mask: torch.Tensor  # [B, T] bool
    burn_in_mask: torch.Tensor  # [B, T] bool
    loss_valid_critic: torch.Tensor  # [B, T] bool
    rewards_qol: torch.Tensor  # [B, T]
    rewards_pop: torch.Tensor  # [B, T]
    costs_feas: torch.Tensor  # [B, T]
    costs_guard: torch.Tensor  # [B, T]
    targets_qol: torch.Tensor | None = None
    targets_pop: torch.Tensor | None = None
    targets_feas: torch.Tensor | None = None
    targets_guard: torch.Tensor | None = None
    prev_executed_action_seq: torch.Tensor | None = None
    prev_feedback_seq: torch.Tensor | None = None
    executed_action_summary_seq: torch.Tensor | None = None
    personality_seq: torch.Tensor | None = None
    aux_dynamics_cont_targets: torch.Tensor | None = None  # [B, T, 32]
    aux_dynamics_event_targets: torch.Tensor | None = None  # [B, T, 12]
    aux_viability_targets: torch.Tensor | None = None  # [B, T, 4]
    h_init_task: torch.Tensor | None = None
    h_init_task_pop: torch.Tensor | None = None
    h_init_feas: torch.Tensor | None = None
    h_init_guard: torch.Tensor | None = None
    episodic_buf_init_task: torch.Tensor | None = None
    episodic_valid_init_task: torch.Tensor | None = None
    bootstrap_qol: torch.Tensor | None = None  # [B]
    bootstrap_pop: torch.Tensor | None = None  # [B]
    bootstrap_feas: torch.Tensor | None = None  # [B]
    bootstrap_guard: torch.Tensor | None = None  # [B]

    @property
    def supervision_mask(self) -> torch.Tensor:
        """Exact critic mask: ``loss_valid_critic & valid_mask & ~burn_in_mask & ~is_dormant``."""
        return (
            self.valid_mask.to(dtype=torch.bool)
            & (~self.burn_in_mask.to(dtype=torch.bool))
            & self.loss_valid_critic.to(dtype=torch.bool)
            & (~self.is_dormant.to(dtype=torch.bool))
        )


def critic_batch_from_sequence_chunk(
    chunk: SequenceChunkBatch,
    *,
    device: torch.device | str | None = None,
) -> R6CriticChunkBatch:
    """Convert a :class:`SequenceChunkBatch` from ``r6_trajectory_data`` into a critic batch."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    payload = chunk.payload_arrays
    step = chunk.step_arrays

    def _step_t(key: str, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(step[key], dtype=dtype, device=dev)

    def _opt_payload(key: str, dtype: torch.dtype = torch.float32) -> torch.Tensor | None:
        if key not in payload:
            return None
        return torch.as_tensor(payload[key], dtype=dtype, device=dev)

    reserved_payload = {
        "rewards_qol",
        "rewards_pop",
        "costs_feas",
        "costs_guard",
        "targets_qol",
        "targets_pop",
        "targets_feas",
        "targets_guard",
        "prev_executed_action",
        "prev_feedback",
        "executed_action_summary",
        "personality",
        "aux_dynamics_cont_targets",
        "aux_dynamics_event_targets",
        "aux_viability_targets",
    }
    obs_seq: dict[str, torch.Tensor] = {}
    for k, arr in payload.items():
        if k in reserved_payload:
            continue
        dtype = torch.bool if arr.dtype == np.bool_ else torch.float32
        obs_seq[k] = torch.as_tensor(arr, dtype=dtype, device=dev)

    if chunk.csr_activities_features is not None:
        obs_seq["activities"] = torch.as_tensor(
            chunk.csr_activities_features, dtype=torch.float32, device=dev
        )
    if chunk.csr_activities_present is not None:
        obs_seq["activities_present"] = torch.as_tensor(
            chunk.csr_activities_present, dtype=torch.bool, device=dev
        )

    bsz, seq_len = chunk.valid_mask.shape
    zeros = torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)

    def _req_payload(key: str) -> torch.Tensor:
        if key in payload:
            return torch.as_tensor(payload[key], dtype=torch.float32, device=dev)
        return zeros.clone()

    return R6CriticChunkBatch(
        obs_seq=obs_seq,
        dt_prev_seq=_step_t("dt_prev_years", torch.float32),
        dt_next_seq=_step_t("dt_next_years", torch.float32),
        season_phase_seq=_step_t("season_phase", torch.float32),
        episode_start=_step_t("episode_start", torch.bool),
        terminated=_step_t("terminated", torch.bool),
        is_dormant=_step_t("is_dormant", torch.bool),
        is_retry=_step_t("is_retry", torch.bool),
        valid_mask=torch.as_tensor(chunk.valid_mask, dtype=torch.bool, device=dev),
        burn_in_mask=torch.as_tensor(chunk.burn_in_mask, dtype=torch.bool, device=dev),
        loss_valid_critic=torch.as_tensor(chunk.loss_valid_critic, dtype=torch.bool, device=dev),
        rewards_qol=_req_payload("rewards_qol"),
        rewards_pop=_req_payload("rewards_pop"),
        costs_feas=_req_payload("costs_feas"),
        costs_guard=_req_payload("costs_guard"),
        targets_qol=_opt_payload("targets_qol"),
        targets_pop=_opt_payload("targets_pop"),
        targets_feas=_opt_payload("targets_feas"),
        targets_guard=_opt_payload("targets_guard"),
        prev_executed_action_seq=_opt_payload("prev_executed_action"),
        prev_feedback_seq=_opt_payload("prev_feedback"),
        executed_action_summary_seq=_opt_payload("executed_action_summary"),
        personality_seq=_opt_payload("personality"),
        aux_dynamics_cont_targets=_opt_payload("aux_dynamics_cont_targets"),
        aux_dynamics_event_targets=_opt_payload("aux_dynamics_event_targets"),
        aux_viability_targets=_opt_payload("aux_viability_targets"),
    )


def _as_critic_batch(
    batch: R6CriticChunkBatch | SequenceChunkBatch,
    device: torch.device,
) -> R6CriticChunkBatch:
    if isinstance(batch, SequenceChunkBatch):
        return critic_batch_from_sequence_chunk(batch, device=device)
    return batch


@dataclass
class GradNormState:
    """Mutable Chen et al. GradNorm state balancing QoL and Population task heads."""

    w_qol: float = 1.0
    w_pop: float = 1.0
    init_loss_qol: float | None = None
    init_loss_pop: float | None = None
    min_weight: float = 0.05

    def update(
        self,
        loss_qol: torch.Tensor,
        loss_pop: torch.Tensor,
        shared_param: torch.Tensor,
        *,
        alpha: float = 1.5,
        lr: float = 0.025,
    ) -> tuple[float, float]:
        """Update task weights ``(w_qol, w_pop)`` in float64 using shared-layer grad norms."""
        l_q = max(float(loss_qol.detach().item()), 1e-8)
        l_p = max(float(loss_pop.detach().item()), 1e-8)
        if self.init_loss_qol is None:
            self.init_loss_qol = l_q
        if self.init_loss_pop is None:
            self.init_loss_pop = l_p

        if lr <= 0.0 or not shared_param.requires_grad:
            return self.w_qol, self.w_pop

        g_q_raw = torch.autograd.grad(
            loss_qol, shared_param, retain_graph=True, allow_unused=True
        )[0]
        g_p_raw = torch.autograd.grad(
            loss_pop, shared_param, retain_graph=True, allow_unused=True
        )[0]
        if g_q_raw is None or g_p_raw is None:
            return self.w_qol, self.w_pop

        gn_q_base = float(g_q_raw.detach().to(torch.float64).norm().item())
        gn_p_base = float(g_p_raw.detach().to(torch.float64).norm().item())
        g_q = self.w_qol * gn_q_base
        g_p = self.w_pop * gn_p_base
        g_avg = 0.5 * (g_q + g_p)
        if not math.isfinite(g_avg) or g_avg <= 1e-12:
            return self.w_qol, self.w_pop

        rel_q = l_q / max(self.init_loss_qol, 1e-8)
        rel_p = l_p / max(self.init_loss_pop, 1e-8)
        rel_mean = 0.5 * (rel_q + rel_p)
        r_q = rel_q / max(rel_mean, 1e-8)
        r_p = rel_p / max(rel_mean, 1e-8)

        target_q = g_avg * (r_q**alpha)
        target_p = g_avg * (r_p**alpha)

        # Subgradient of |w_i * gn_i_base - target_i| with respect to w_i.
        grad_w_q = math.copysign(gn_q_base, g_q - target_q) if g_q != target_q else 0.0
        grad_w_p = math.copysign(gn_p_base, g_p - target_p) if g_p != target_p else 0.0

        w_q_new = max(self.min_weight, self.w_qol - lr * grad_w_q)
        w_p_new = max(self.min_weight, self.w_pop - lr * grad_w_p)
        total = w_q_new + w_p_new
        self.w_qol = 2.0 * w_q_new / total
        self.w_pop = 2.0 * w_p_new / total
        return self.w_qol, self.w_pop


def refresh_td_lambda_targets(
    task_critic: ElderTaskCriticV2,
    cost_critics: ElderCostCriticsV2,
    batch: R6CriticChunkBatch,
    qol_support: SymlogHLGaussSupport,
    pop_support: SymlogHLGaussSupport,
    config: R6VFitConfig,
) -> R6CriticChunkBatch:
    """Episode-ordered ``no_grad`` continuous-time ``TD(lambda_ref)`` target refresh."""
    was_tc_train = task_critic.training
    was_cc_train = cost_critics.training
    task_critic.eval()
    cost_critics.eval()
    try:
        with torch.no_grad():
            tc_out = task_critic.forward_sequence(
                batch.obs_seq,
                dt_prev_seq=batch.dt_prev_seq,
                dt_next_seq=batch.dt_next_seq,
                season_phase_seq=batch.season_phase_seq,
                prev_executed_action_seq=batch.prev_executed_action_seq,
                prev_feedback_seq=batch.prev_feedback_seq,
                personality_seq=batch.personality_seq,
                h_init=batch.h_init_task,
                h_pop_init=batch.h_init_task_pop,
                episode_start=batch.episode_start,
                is_dormant=batch.is_dormant,
                is_zero_time_retry=batch.is_retry,
                episodic_buf_init=batch.episodic_buf_init_task,
                episodic_valid_init=batch.episodic_valid_init_task,
            )
            cc_out = cost_critics.forward_sequence(
                batch.obs_seq,
                dt_prev_seq=batch.dt_prev_seq,
                dt_next_seq=batch.dt_next_seq,
                season_phase_seq=batch.season_phase_seq,
                prev_executed_action_seq=batch.prev_executed_action_seq,
                prev_feedback_seq=batch.prev_feedback_seq,
                personality_seq=batch.personality_seq,
                h_feas_init=batch.h_init_feas,
                h_guard_init=batch.h_init_guard,
                episode_start=batch.episode_start,
                is_dormant=batch.is_dormant,
                is_zero_time_retry=batch.is_retry,
            )
            v_qol = hl_gauss_expected_value(tc_out.qol_logits, qol_support, from_logits=True)
            v_pop = hl_gauss_expected_value(tc_out.pop_logits, pop_support, from_logits=True)

            gae_qol = compute_continuous_gae(
                batch.rewards_qol,
                v_qol,
                batch.dt_next_seq,
                is_dormant=batch.is_dormant,
                is_retry=batch.is_retry,
                terminated=batch.terminated,
                valid_mask=batch.valid_mask,
                bootstrap_value=0.0 if batch.bootstrap_qol is None else batch.bootstrap_qol,
                horizon_years=config.horizon_years,
                lam_ref=config.td_lambda_ref,
                ref_turn_years=config.ref_turn_years,
            )
            gae_pop = compute_continuous_gae(
                batch.rewards_pop,
                v_pop,
                batch.dt_next_seq,
                is_dormant=batch.is_dormant,
                is_retry=batch.is_retry,
                terminated=batch.terminated,
                valid_mask=batch.valid_mask,
                bootstrap_value=0.0 if batch.bootstrap_pop is None else batch.bootstrap_pop,
                horizon_years=config.horizon_years,
                lam_ref=config.td_lambda_ref,
                ref_turn_years=config.ref_turn_years,
            )
            gae_feas = compute_continuous_gae(
                batch.costs_feas,
                cc_out.feasibility,
                batch.dt_next_seq,
                is_dormant=batch.is_dormant,
                is_retry=batch.is_retry,
                terminated=batch.terminated,
                valid_mask=batch.valid_mask,
                bootstrap_value=0.0 if batch.bootstrap_feas is None else batch.bootstrap_feas,
                horizon_years=config.horizon_years,
                lam_ref=config.td_lambda_ref,
                ref_turn_years=config.ref_turn_years,
            )
            gae_guard = compute_continuous_gae(
                batch.costs_guard,
                cc_out.settlement_guard,
                batch.dt_next_seq,
                is_dormant=batch.is_dormant,
                is_retry=batch.is_retry,
                terminated=batch.terminated,
                valid_mask=batch.valid_mask,
                bootstrap_value=0.0 if batch.bootstrap_guard is None else batch.bootstrap_guard,
                horizon_years=config.horizon_years,
                lam_ref=config.td_lambda_ref,
                ref_turn_years=config.ref_turn_years,
            )
    finally:
        task_critic.train(was_tc_train)
        cost_critics.train(was_cc_train)

    return replace(
        batch,
        targets_qol=gae_qol.returns,
        targets_pop=gae_pop.returns,
        targets_feas=gae_feas.returns,
        targets_guard=gae_guard.returns,
    )


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(device=values.device, dtype=values.dtype)
    while m.ndim < values.ndim:
        m = m.unsqueeze(-1)
    denom = m.sum().clamp(min=1.0)
    return (values * m).sum() / denom


def _clip_critic_grads(
    task_critic: ElderTaskCriticV2,
    cost_critics: ElderCostCriticsV2,
    *,
    max_grad_norm: float,
    per_encoder_clip: bool,
) -> dict[str, float]:
    norms: dict[str, float] = {}
    if per_encoder_clip:
        tc_enc_ids = {id(p) for p in task_critic.encoder.parameters()}
        tc_enc_params = [p for p in task_critic.encoder.parameters() if p.grad is not None]
        tc_rest_params = [
            p
            for p in task_critic.parameters()
            if id(p) not in tc_enc_ids and p.grad is not None
        ]
        if tc_enc_params:
            norms["task_encoder"] = float(
                nn.utils.clip_grad_norm_(tc_enc_params, max_grad_norm).item()
            )
        if tc_rest_params:
            norms["task_head_gru"] = float(
                nn.utils.clip_grad_norm_(tc_rest_params, max_grad_norm).item()
            )

        for cname, sub in (
            ("feas", cost_critics.feasibility),
            ("guard", cost_critics.settlement_guard),
        ):
            enc_ids = {id(p) for p in sub.encoder.parameters()}
            enc_p = [p for p in sub.encoder.parameters() if p.grad is not None]
            rest_p = [p for p in sub.parameters() if id(p) not in enc_ids and p.grad is not None]
            if enc_p:
                norms[f"{cname}_encoder"] = float(
                    nn.utils.clip_grad_norm_(enc_p, max_grad_norm).item()
                )
            if rest_p:
                norms[f"{cname}_head_gru"] = float(
                    nn.utils.clip_grad_norm_(rest_p, max_grad_norm).item()
                )
    else:
        tc_p = [p for p in task_critic.parameters() if p.grad is not None]
        cc_p = [p for p in cost_critics.parameters() if p.grad is not None]
        if tc_p:
            norms["task_all"] = float(nn.utils.clip_grad_norm_(tc_p, max_grad_norm).item())
        if cc_p:
            norms["cost_all"] = float(nn.utils.clip_grad_norm_(cc_p, max_grad_norm).item())
    return norms


@dataclass(frozen=True)
class R6VFitEpochMetrics:
    """Float64 summary metrics for one P2 critic training epoch."""

    loss_qol: float
    loss_pop: float
    loss_feas: float
    loss_guard: float
    loss_aux_dynamics: float
    loss_aux_viability: float
    total_task_loss: float
    total_cost_loss: float
    gradnorm_w_qol: float
    gradnorm_w_pop: float
    hl_gauss_boundary_mass_qol: float
    hl_gauss_boundary_mass_pop: float
    steps: int


def fit_r6_critics_epoch(
    task_critic: ElderTaskCriticV2,
    cost_critics: ElderCostCriticsV2,
    batches: Sequence[R6CriticChunkBatch | SequenceChunkBatch],
    qol_support: SymlogHLGaussSupport,
    pop_support: SymlogHLGaussSupport,
    config: R6VFitConfig,
    *,
    task_optimizer: torch.optim.Optimizer,
    cost_optimizer: torch.optim.Optimizer,
    gradnorm_state: GradNormState | None = None,
    refresh_targets: bool = True,
) -> R6VFitEpochMetrics:
    """Train ``ElderTaskCriticV2`` + ``ElderCostCriticsV2`` for one epoch over contiguous chunks."""
    if not batches:
        raise ValueError("fit_r6_critics_epoch requires at least one batch")

    device = next(task_critic.parameters()).device
    gn_state = GradNormState() if gradnorm_state is None else gradnorm_state

    prepared: list[R6CriticChunkBatch] = []
    for raw_b in batches:
        cb = _as_critic_batch(raw_b, device)
        if refresh_targets or (
            cb.targets_qol is None
            or cb.targets_pop is None
            or cb.targets_feas is None
            or cb.targets_guard is None
        ):
            cb = refresh_td_lambda_targets(
                task_critic, cost_critics, cb, qol_support, pop_support, config
            )
        prepared.append(cb)

    task_critic.train()
    cost_critics.train()

    sum_qol = 0.0
    sum_pop = 0.0
    sum_feas = 0.0
    sum_guard = 0.0
    sum_aux_dyn = 0.0
    sum_aux_viab = 0.0
    sum_task = 0.0
    sum_cost = 0.0
    sum_bm_qol = 0.0
    sum_bm_pop = 0.0
    steps = 0

    for cb in prepared:
        assert cb.targets_qol is not None and cb.targets_pop is not None
        assert cb.targets_feas is not None and cb.targets_guard is not None
        sup_mask = cb.supervision_mask.to(device=device)
        if not bool(sup_mask.any().item()):
            continue

        task_optimizer.zero_grad(set_to_none=True)
        cost_optimizer.zero_grad(set_to_none=True)

        tc_out = task_critic.forward_sequence(
            cb.obs_seq,
            dt_prev_seq=cb.dt_prev_seq,
            dt_next_seq=cb.dt_next_seq,
            season_phase_seq=cb.season_phase_seq,
            prev_executed_action_seq=cb.prev_executed_action_seq,
            prev_feedback_seq=cb.prev_feedback_seq,
            personality_seq=cb.personality_seq,
            h_init=cb.h_init_task,
            h_pop_init=cb.h_init_task_pop,
            episode_start=cb.episode_start,
            is_dormant=cb.is_dormant,
            is_zero_time_retry=cb.is_retry,
            executed_action_summary_seq=cb.executed_action_summary_seq,
            episodic_buf_init=cb.episodic_buf_init_task,
            episodic_valid_init=cb.episodic_valid_init_task,
        )
        cc_out = cost_critics.forward_sequence(
            cb.obs_seq,
            dt_prev_seq=cb.dt_prev_seq,
            dt_next_seq=cb.dt_next_seq,
            season_phase_seq=cb.season_phase_seq,
            prev_executed_action_seq=cb.prev_executed_action_seq,
            prev_feedback_seq=cb.prev_feedback_seq,
            personality_seq=cb.personality_seq,
            h_feas_init=cb.h_init_feas,
            h_guard_init=cb.h_init_guard,
            episode_start=cb.episode_start,
            is_dormant=cb.is_dormant,
            is_zero_time_retry=cb.is_retry,
        )

        # Unified Symlog HL-Gauss (K=101) cross-entropy losses over supervised non-burn-in steps.
        loss_qol_mat = hl_gauss_loss(
            tc_out.qol_logits, cb.targets_qol, qol_support, reduction="none"
        )
        loss_pop_mat = hl_gauss_loss(
            tc_out.pop_logits, cb.targets_pop, pop_support, reduction="none"
        )
        loss_qol = _masked_mean(loss_qol_mat, sup_mask)
        loss_pop = _masked_mean(loss_pop_mat, sup_mask)

        # GradNorm balancing across QoL & Pop task heads.
        w_qol, w_pop = gn_state.update(
            loss_qol,
            loss_pop,
            task_critic.temporal_fuse.proj.weight,
            alpha=config.gradnorm_alpha,
            lr=config.gradnorm_lr,
        )

        # Auxiliary dynamics (32 continuous Huber + 12 binary BCE) & optional viability (4 BCE).
        loss_aux_dyn = torch.zeros((), dtype=torch.float32, device=device)
        if config.aux_dynamics_weight > 0.0 and tc_out.aux_dynamics_cont is not None:
            dyn_terms = 0
            if cb.aux_dynamics_cont_targets is not None:
                cont_err = F.huber_loss(
                    tc_out.aux_dynamics_cont,
                    cb.aux_dynamics_cont_targets.to(device=device, dtype=torch.float32),
                    delta=1.0,
                    reduction="none",
                ).mean(dim=-1)
                loss_aux_dyn = loss_aux_dyn + _masked_mean(cont_err, sup_mask)
                dyn_terms += 1
            if (
                cb.aux_dynamics_event_targets is not None
                and tc_out.aux_dynamics_events is not None
            ):
                ev_err = F.binary_cross_entropy_with_logits(
                    tc_out.aux_dynamics_events,
                    cb.aux_dynamics_event_targets.to(device=device, dtype=torch.float32),
                    reduction="none",
                ).mean(dim=-1)
                loss_aux_dyn = loss_aux_dyn + _masked_mean(ev_err, sup_mask)
                dyn_terms += 1
            if dyn_terms == 2:
                loss_aux_dyn = 0.5 * loss_aux_dyn

        loss_aux_viab = torch.zeros((), dtype=torch.float32, device=device)
        if (
            config.aux_viability_weight > 0.0
            and tc_out.aux_viability is not None
            and cb.aux_viability_targets is not None
        ):
            viab_err = F.binary_cross_entropy_with_logits(
                tc_out.aux_viability,
                cb.aux_viability_targets.to(device=device, dtype=torch.float32),
                reduction="none",
            ).mean(dim=-1)
            loss_aux_viab = _masked_mean(viab_err, sup_mask)

        total_task_loss = (
            w_qol * loss_qol
            + w_pop * loss_pop
            + config.aux_dynamics_weight * loss_aux_dyn
            + config.aux_viability_weight * loss_aux_viab
        )

        # Cost critics Huber losses.
        loss_feas_mat = F.huber_loss(
            cc_out.feasibility,
            cb.targets_feas.to(device=device, dtype=torch.float32),
            delta=config.cost_huber_delta,
            reduction="none",
        )
        loss_guard_mat = F.huber_loss(
            cc_out.settlement_guard,
            cb.targets_guard.to(device=device, dtype=torch.float32),
            delta=config.cost_huber_delta,
            reduction="none",
        )
        loss_feas = _masked_mean(loss_feas_mat, sup_mask)
        loss_guard = _masked_mean(loss_guard_mat, sup_mask)
        total_cost_loss = loss_feas + loss_guard

        torch.autograd.backward(total_task_loss)
        torch.autograd.backward(total_cost_loss)
        _clip_critic_grads(
            task_critic,
            cost_critics,
            max_grad_norm=config.max_grad_norm,
            per_encoder_clip=config.per_encoder_clip,
        )
        task_optimizer.step()
        cost_optimizer.step()

        with torch.no_grad():
            bm_qol = float(
                hl_gauss_boundary_mass(tc_out.qol_logits[sup_mask], from_logits=True).item()
            )
            bm_pop = float(
                hl_gauss_boundary_mass(tc_out.pop_logits[sup_mask], from_logits=True).item()
            )

        sum_qol += float(loss_qol.detach().item())
        sum_pop += float(loss_pop.detach().item())
        sum_feas += float(loss_feas.detach().item())
        sum_guard += float(loss_guard.detach().item())
        sum_aux_dyn += float(loss_aux_dyn.detach().item())
        sum_aux_viab += float(loss_aux_viab.detach().item())
        sum_task += float(total_task_loss.detach().item())
        sum_cost += float(total_cost_loss.detach().item())
        sum_bm_qol += bm_qol
        sum_bm_pop += bm_pop
        steps += 1

    denom = float(max(steps, 1))
    return R6VFitEpochMetrics(
        loss_qol=sum_qol / denom,
        loss_pop=sum_pop / denom,
        loss_feas=sum_feas / denom,
        loss_guard=sum_guard / denom,
        loss_aux_dynamics=sum_aux_dyn / denom,
        loss_aux_viability=sum_aux_viab / denom,
        total_task_loss=sum_task / denom,
        total_cost_loss=sum_cost / denom,
        gradnorm_w_qol=gn_state.w_qol,
        gradnorm_w_pop=gn_state.w_pop,
        hl_gauss_boundary_mass_qol=sum_bm_qol / denom,
        hl_gauss_boundary_mass_pop=sum_bm_pop / denom,
        steps=steps,
    )


def _pairwise_concordance_f64(preds: np.ndarray[Any, Any], targets: np.ndarray[Any, Any]) -> float:
    n = int(preds.size)
    if n < 2:
        return 0.5
    p = preds.astype(np.float64, copy=False)
    t = targets.astype(np.float64, copy=False)
    # Vectorized exact concordance over all pairs (capped via deterministic stride if huge).
    if n > 2048:
        idx = np.linspace(0, n - 1, 2048, dtype=np.int64)
        p, t = p[idx], t[idx]
    dp = p[:, None] - p[None, :]
    dt = t[:, None] - t[None, :]
    tri = np.triu(np.ones((p.size, p.size), dtype=np.bool_), k=1)
    distinct = tri & (dt != 0.0)
    total = int(distinct.sum())
    if total == 0:
        return 0.5
    prod = dp[distinct] * dt[distinct]
    concordant = float((prod > 0.0).sum()) + 0.5 * float((prod == 0.0).sum())
    return concordant / float(total)


def _lag5_concordance_f64(
    preds_bt: np.ndarray[Any, Any],
    targets_bt: np.ndarray[Any, Any],
    mask_bt: np.ndarray[Any, Any],
    *,
    min_lag: int = 5,
) -> tuple[float, int]:
    concordant = 0.0
    total = 0
    bsz, _seq_len = preds_bt.shape
    for b in range(bsz):
        valid_idx = np.flatnonzero(mask_bt[b])
        if valid_idx.size < 2:
            continue
        p = preds_bt[b, valid_idx].astype(np.float64)
        t = targets_bt[b, valid_idx].astype(np.float64)
        for i in range(valid_idx.size):
            for j in range(i + 1, valid_idx.size):
                if int(valid_idx[j] - valid_idx[i]) < min_lag:
                    continue
                dt = float(t[j] - t[i])
                if dt == 0.0:
                    continue
                dp = float(p[j] - p[i])
                total += 1
                if dp * dt > 0.0:
                    concordant += 1.0
                elif dp == 0.0:
                    concordant += 0.5
    return concordant, total


def _td0_errors_f64(
    rewards_bt: np.ndarray[Any, Any],
    values_bt: np.ndarray[Any, Any],
    dt_next_bt: np.ndarray[Any, Any],
    terminated_bt: np.ndarray[Any, Any],
    dormant_bt: np.ndarray[Any, Any],
    mask_bt: np.ndarray[Any, Any],
    *,
    horizon_years: float,
) -> list[float]:
    errs: list[float] = []
    bsz, seq_len = rewards_bt.shape
    for b in range(bsz):
        for t in range(seq_len):
            if not bool(mask_bt[b, t]):
                continue
            v_t = float(values_bt[b, t])
            r_t = float(rewards_bt[b, t])
            if bool(terminated_bt[b, t]):
                td_target = r_t
            else:
                # Bridge across any consecutive dormant steps to find the next active V.
                dt_acc = float(dt_next_bt[b, t])
                r_acc = r_t
                k = t + 1
                ended = False
                while k < seq_len and bool(dormant_bt[b, k]):
                    r_acc += continuous_discount(dt_acc, horizon_years=horizon_years) * float(
                        rewards_bt[b, k]
                    )
                    dt_acc += float(dt_next_bt[b, k])
                    if bool(terminated_bt[b, k]):
                        ended = True
                        break
                    k += 1
                if ended:
                    td_target = r_acc
                elif k < seq_len and bool(mask_bt[b, k]):
                    gamma = continuous_discount(dt_acc, horizon_years=horizon_years)
                    td_target = r_acc + gamma * float(values_bt[b, k])
                else:
                    continue
            errs.append(v_t - td_target)
    return errs


@dataclass(frozen=True)
class P2VFitVerdict:
    """Float64 P2 calibration, promotion metrics, and HL-Gauss / stability verdict."""

    passed: bool
    hl_gauss_gate_passed: bool
    hl_gauss_boundary_mass: float
    hl_gauss_boundary_mass_per_head: dict[str, float]
    relative_ordering_lag5: float
    relative_ordering_lag5_per_head: dict[str, float]
    relative_ordering_all: float
    relative_ordering_all_per_head: dict[str, float]
    td0_mae_scaled: float
    td0_mae_scaled_per_head: dict[str, float]
    td0_bias_scaled: float
    td0_bias_scaled_per_head: dict[str, float]
    aux_dynamics_r2: float
    stability_verdict: StabilityVerdict


def evaluate_r6_critics(
    task_critic: ElderTaskCriticV2,
    cost_critics: ElderCostCriticsV2,
    batches: Sequence[R6CriticChunkBatch | SequenceChunkBatch],
    qol_support: SymlogHLGaussSupport,
    pop_support: SymlogHLGaussSupport,
    config: R6VFitConfig,
    *,
    stability_monitor: R6StabilityMonitor | None = None,
) -> P2VFitVerdict:
    """Evaluate full float64 P2 calibration metrics and HL-Gauss ``< 0.1%`` gate."""
    if not batches:
        raise ValueError("evaluate_r6_critics requires at least one batch")

    device = next(task_critic.parameters()).device
    was_tc_train = task_critic.training
    was_cc_train = cost_critics.training
    task_critic.eval()
    cost_critics.eval()

    heads = ("qol", "pop", "feas", "guard")
    all_preds: dict[str, list[np.ndarray[Any, Any]]] = {h: [] for h in heads}
    all_targets: dict[str, list[np.ndarray[Any, Any]]] = {h: [] for h in heads}
    lag5_conc: dict[str, float] = {h: 0.0 for h in heads}
    lag5_tot: dict[str, int] = {h: 0 for h in heads}
    td0_errs: dict[str, list[float]] = {h: [] for h in heads}

    bm_qol_sum = 0.0
    bm_pop_sum = 0.0
    bm_count = 0

    dyn_preds_list: list[np.ndarray[Any, Any]] = []
    dyn_targs_list: list[np.ndarray[Any, Any]] = []
    gru_r_list: list[torch.Tensor] = []
    gru_z_list: list[torch.Tensor] = []
    gru_h_list: list[torch.Tensor] = []
    min_attn_ent = float("inf")

    try:
        with torch.no_grad():
            for raw_b in batches:
                cb = _as_critic_batch(raw_b, device)
                if (
                    cb.targets_qol is None
                    or cb.targets_pop is None
                    or cb.targets_feas is None
                    or cb.targets_guard is None
                ):
                    cb = refresh_td_lambda_targets(
                        task_critic, cost_critics, cb, qol_support, pop_support, config
                    )
                assert cb.targets_qol is not None and cb.targets_pop is not None
                assert cb.targets_feas is not None and cb.targets_guard is not None

                sup_mask = cb.supervision_mask.to(device=device)
                if not bool(sup_mask.any().item()):
                    continue

                tc_out = task_critic.forward_sequence(
                    cb.obs_seq,
                    dt_prev_seq=cb.dt_prev_seq,
                    dt_next_seq=cb.dt_next_seq,
                    season_phase_seq=cb.season_phase_seq,
                    prev_executed_action_seq=cb.prev_executed_action_seq,
                    prev_feedback_seq=cb.prev_feedback_seq,
                    personality_seq=cb.personality_seq,
                    h_init=cb.h_init_task,
                    h_pop_init=cb.h_init_task_pop,
                    episode_start=cb.episode_start,
                    is_dormant=cb.is_dormant,
                    is_zero_time_retry=cb.is_retry,
                    executed_action_summary_seq=cb.executed_action_summary_seq,
                    episodic_buf_init=cb.episodic_buf_init_task,
                    episodic_valid_init=cb.episodic_valid_init_task,
                    return_telemetry=True,
                )
                cc_out = cost_critics.forward_sequence(
                    cb.obs_seq,
                    dt_prev_seq=cb.dt_prev_seq,
                    dt_next_seq=cb.dt_next_seq,
                    season_phase_seq=cb.season_phase_seq,
                    prev_executed_action_seq=cb.prev_executed_action_seq,
                    prev_feedback_seq=cb.prev_feedback_seq,
                    personality_seq=cb.personality_seq,
                    h_feas_init=cb.h_init_feas,
                    h_guard_init=cb.h_init_guard,
                    episode_start=cb.episode_start,
                    is_dormant=cb.is_dormant,
                    is_zero_time_retry=cb.is_retry,
                )

                v_qol = hl_gauss_expected_value(tc_out.qol_logits, qol_support, from_logits=True)
                v_pop = hl_gauss_expected_value(tc_out.pop_logits, pop_support, from_logits=True)

                bm_q = hl_gauss_boundary_mass(
                    tc_out.qol_logits[sup_mask], from_logits=True, reduction="none"
                )
                bm_p = hl_gauss_boundary_mass(
                    tc_out.pop_logits[sup_mask], from_logits=True, reduction="none"
                )
                bm_qol_sum += float(bm_q.sum().item())
                bm_pop_sum += float(bm_p.sum().item())
                bm_count += int(bm_q.numel())

                if tc_out.gru_gates is not None:
                    gru_r_list.append(tc_out.gru_gates["r"][sup_mask].detach().cpu())
                    gru_z_list.append(tc_out.gru_gates["z"][sup_mask].detach().cpu())
                    gru_h_list.append(tc_out.gru_gates["h"][sup_mask].detach().cpu())
                if tc_out.encoded.attn_entropy is not None:
                    for ent_t in tc_out.encoded.attn_entropy.values():
                        if ent_t.numel() > 0:
                            min_attn_ent = min(min_attn_ent, float(ent_t.min().item()))

                if (
                    tc_out.aux_dynamics_cont is not None
                    and cb.aux_dynamics_cont_targets is not None
                ):
                    dyn_preds_list.append(
                        tc_out.aux_dynamics_cont[sup_mask].detach().cpu().to(torch.float64).numpy()
                    )
                    dyn_targs_list.append(
                        cb.aux_dynamics_cont_targets.to(device=device)[sup_mask]
                        .detach()
                        .cpu()
                        .to(torch.float64)
                        .numpy()
                    )

                mask_np = sup_mask.detach().cpu().numpy()
                dt_np = cb.dt_next_seq.detach().cpu().to(torch.float64).numpy()
                term_np = cb.terminated.detach().cpu().numpy()
                dorm_np = cb.is_dormant.detach().cpu().numpy()

                head_data = {
                    "qol": (
                        v_qol.detach().cpu().to(torch.float64).numpy(),
                        cb.targets_qol.detach().cpu().to(torch.float64).numpy(),
                        cb.rewards_qol.detach().cpu().to(torch.float64).numpy(),
                    ),
                    "pop": (
                        v_pop.detach().cpu().to(torch.float64).numpy(),
                        cb.targets_pop.detach().cpu().to(torch.float64).numpy(),
                        cb.rewards_pop.detach().cpu().to(torch.float64).numpy(),
                    ),
                    "feas": (
                        cc_out.feasibility.detach().cpu().to(torch.float64).numpy(),
                        cb.targets_feas.detach().cpu().to(torch.float64).numpy(),
                        cb.costs_feas.detach().cpu().to(torch.float64).numpy(),
                    ),
                    "guard": (
                        cc_out.settlement_guard.detach().cpu().to(torch.float64).numpy(),
                        cb.targets_guard.detach().cpu().to(torch.float64).numpy(),
                        cb.costs_guard.detach().cpu().to(torch.float64).numpy(),
                    ),
                }
                for hname, (p_bt, t_bt, r_bt) in head_data.items():
                    all_preds[hname].append(p_bt[mask_np])
                    all_targets[hname].append(t_bt[mask_np])
                    c5, n5 = _lag5_concordance_f64(p_bt, t_bt, mask_np, min_lag=5)
                    lag5_conc[hname] += c5
                    lag5_tot[hname] += n5
                    td0_errs[hname].extend(
                        _td0_errors_f64(
                            r_bt,
                            p_bt,
                            dt_np,
                            term_np,
                            dorm_np,
                            mask_np,
                            horizon_years=config.horizon_years,
                        )
                    )
    finally:
        task_critic.train(was_tc_train)
        cost_critics.train(was_cc_train)

    scales = {
        "qol": qol_support.ref_scale,
        "pop": pop_support.ref_scale,
        "feas": 1.0,
        "guard": 1.0,
    }
    ord_all_head: dict[str, float] = {}
    ord_lag5_head: dict[str, float] = {}
    td0_mae_head: dict[str, float] = {}
    td0_bias_head: dict[str, float] = {}
    for hname in heads:
        p_cat = np.concatenate(all_preds[hname]) if all_preds[hname] else np.zeros(0)
        t_cat = np.concatenate(all_targets[hname]) if all_targets[hname] else np.zeros(0)
        ord_all_head[hname] = _pairwise_concordance_f64(p_cat, t_cat)
        ord_lag5_head[hname] = (
            lag5_conc[hname] / float(lag5_tot[hname])
            if lag5_tot[hname] > 0
            else ord_all_head[hname]
        )
        errs = np.asarray(td0_errs[hname], dtype=np.float64)
        sc = scales[hname]
        td0_mae_head[hname] = float(np.mean(np.abs(errs)) / sc) if errs.size > 0 else 0.0
        td0_bias_head[hname] = float(np.mean(errs) / sc) if errs.size > 0 else 0.0

    bm_qol_mean = bm_qol_sum / float(bm_count) if bm_count > 0 else 0.0
    bm_pop_mean = bm_pop_sum / float(bm_count) if bm_count > 0 else 0.0
    bm_max = max(bm_qol_mean, bm_pop_mean)
    hl_gate_ok = bm_max < config.hl_gauss_boundary_gate

    aux_dyn_r2 = 0.0
    if dyn_preds_list:
        dp = np.concatenate(dyn_preds_list, axis=0)
        dt = np.concatenate(dyn_targs_list, axis=0)
        sse = float(np.sum((dp - dt) ** 2))
        sst = float(np.sum((dt - np.mean(dt, axis=0, keepdims=True)) ** 2))
        aux_dyn_r2 = 1.0 - sse / sst if sst > 1e-12 else 0.0

    monitor = R6StabilityMonitor() if stability_monitor is None else stability_monitor
    verdict = monitor.evaluate(
        gru_r_gate=torch.cat(gru_r_list, dim=0) if gru_r_list else None,
        gru_z_gate=torch.cat(gru_z_list, dim=0) if gru_z_list else None,
        gru_h=torch.cat(gru_h_list, dim=0) if gru_h_list else None,
        min_attn_entropy=None if not math.isfinite(min_attn_ent) else min_attn_ent,
        hl_gauss_boundary_mass=bm_max,
        mode="p2",
    )
    passed = hl_gate_ok and verdict.status not in ("abort", "rollback")

    return P2VFitVerdict(
        passed=passed,
        hl_gauss_gate_passed=hl_gate_ok,
        hl_gauss_boundary_mass=bm_max,
        hl_gauss_boundary_mass_per_head={"qol": bm_qol_mean, "pop": bm_pop_mean},
        relative_ordering_lag5=float(np.mean(list(ord_lag5_head.values()))),
        relative_ordering_lag5_per_head=ord_lag5_head,
        relative_ordering_all=float(np.mean(list(ord_all_head.values()))),
        relative_ordering_all_per_head=ord_all_head,
        td0_mae_scaled=float(np.mean(list(td0_mae_head.values()))),
        td0_mae_scaled_per_head=td0_mae_head,
        td0_bias_scaled=float(np.mean(list(td0_bias_head.values()))),
        td0_bias_scaled_per_head=td0_bias_head,
        aux_dynamics_r2=aux_dyn_r2,
        stability_verdict=verdict,
    )


__all__ = [
    "AUX_DYNAMICS_CONT_DIM",
    "AUX_DYNAMICS_EVENT_DIM",
    "AUX_VIABILITY_DIM",
    "VFIT_CONFIG_SCHEMA",
    "GradNormState",
    "P2VFitVerdict",
    "R6CriticChunkBatch",
    "R6VFitConfig",
    "R6VFitEpochMetrics",
    "critic_batch_from_sequence_chunk",
    "evaluate_r6_critics",
    "fit_r6_critics_epoch",
    "refresh_td_lambda_targets",
]
