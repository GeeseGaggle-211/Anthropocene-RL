"""Stage P4 recurrent PPO with Causal Stage-by-Stage Q-Prop and transactional KL rollback.

Implements the Round-6 Stage P4 actor update loop from
``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md`` (§4.3, §7.4 P4, §7.5, ``IF-8``):

- Contiguous chunk batching (:class:`R6AttemptPolicyBatch`): shuffles strictly
  across chunks (never across timesteps), preserves burn-in / dormant / retry
  boundaries, and supports epoch-start hidden refresh (:func:`refresh_chunk_hidden_states`)
  for ``L > 64`` episodes while keeping ``behavior_logp`` strictly frozen.
- Exact float64 nonnegative Schulman ``k3`` approximate KL (:func:`compute_nonnegative_k3_kl`)
  evaluated over whole contiguous ``fixed_audit_chunks``.
- Supports ``qprop_mode="gae"`` (pure PPO), ``"wp_a1"`` (Causal Stage-by-Stage Q-Prop
  using Stage-1 advantage payloads), and ``"wp_c"`` (Causal Q-Prop with online WP-C
  refitted advantage payloads) via :mod:`anthropocene_rl.r6.r6_a_ppo`.
- Decaying reverse-KL anchor against a frozen ``bc_ref_actor`` unrolled with its own
  independent ``h_ref``, active-head entropy floor, 3-group ``AdamW`` warmup schedule,
  6-tripwire :class:`R6StabilityMonitor` evaluation, and full transactional rollback
  restoring exact pre-update actor weights and AdamW state on KL/NaN/tripwire breach.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, cast

import numpy as np
import torch
import torch.nn.functional as F

from anthropocene_rl.autonomous_v7.protocol import scan as _raw_scan
from anthropocene_rl.r6.r6_a_ppo import (
    CausalQPropConfig,
    causal_qprop_continuous_stage_loss,
    causal_qprop_discrete_stage_loss,
    parallel_qprop_head_loss,
)
from anthropocene_rl.r6.r6_action_codec import (
    ACTION_SCHEMA_13_HEADS,
    ActionSchema13Sample,
)
from anthropocene_rl.r6.r6_actor_optim import (
    R6ActorOptimConfig,
    apply_warmup_schedule,
    measure_group_grad_norms,
    restore_actor_and_optimizer,
    snapshot_actor_and_optimizer,
)
from anthropocene_rl.r6.r6_model import (
    ActionLatents,
    ElderActionAdvantageV2,
    ElderActorV2,
)
from anthropocene_rl.r6.r6_privileged import assert_actor_batch_isolated
from anthropocene_rl.r6.r6_stability import R6StabilityMonitor, StabilityVerdict

_scan: Final[Callable[[Any, str], None]] = cast(Callable[[Any, str], None], _raw_scan)

QPropMode = Literal["gae", "wp_a1", "wp_c"]


@dataclass(frozen=True)
class R6PPOConfig:
    """Hyperparameters governing Stage P4 recurrent PPO and Causal Q-Prop updates."""

    epochs: int = 4
    clip_eps: float = 0.2
    target_kl: float = 0.02
    max_grad_norm: float = 1.0
    bc_kl_coef_start: float = 0.05
    bc_kl_coef_end: float = 0.005
    bc_kl_decay_steps: int = 100
    head_entropy_floor: float = 0.01
    entropy_floor_coef: float = 0.05
    qprop_mode: QPropMode = "gae"
    qprop_config: CausalQPropConfig = field(default_factory=CausalQPropConfig)
    max_full_episode_len: int = 64
    burn_in_len: int = 8
    train_len: int = 32
    minibatch_chunks: int = 0
    seed: int = 0
    actor_optim: R6ActorOptimConfig = field(default_factory=R6ActorOptimConfig)

    def __post_init__(self) -> None:
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError(f"epochs must be int >= 1, got {self.epochs!r}")
        if not math.isfinite(self.clip_eps) or self.clip_eps <= 0.0:
            raise ValueError(f"clip_eps must be finite > 0, got {self.clip_eps!r}")
        if not math.isfinite(self.target_kl) or self.target_kl <= 0.0:
            raise ValueError(f"target_kl must be finite > 0, got {self.target_kl!r}")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be finite > 0, got {self.max_grad_norm!r}")
        if not math.isfinite(self.bc_kl_coef_start) or self.bc_kl_coef_start < 0.0:
            raise ValueError(f"bc_kl_coef_start must be >= 0, got {self.bc_kl_coef_start!r}")
        if not math.isfinite(self.bc_kl_coef_end) or self.bc_kl_coef_end < 0.0:
            raise ValueError(f"bc_kl_coef_end must be >= 0, got {self.bc_kl_coef_end!r}")
        if (
            isinstance(self.bc_kl_decay_steps, bool)
            or not isinstance(self.bc_kl_decay_steps, int)
            or self.bc_kl_decay_steps < 1
        ):
            raise ValueError(f"bc_kl_decay_steps must be int >= 1, got {self.bc_kl_decay_steps!r}")
        if not math.isfinite(self.head_entropy_floor) or self.head_entropy_floor < 0.0:
            raise ValueError(f"head_entropy_floor must be >= 0, got {self.head_entropy_floor!r}")
        if not math.isfinite(self.entropy_floor_coef) or self.entropy_floor_coef < 0.0:
            raise ValueError(f"entropy_floor_coef must be >= 0, got {self.entropy_floor_coef!r}")
        if self.qprop_mode not in ("gae", "wp_a1", "wp_c"):
            raise ValueError(f"unsupported qprop_mode {self.qprop_mode!r}")
        if self.max_full_episode_len < 1 or self.train_len < 1 or self.burn_in_len < 0:
            raise ValueError("invalid chunk length configuration")
        if (
            isinstance(self.minibatch_chunks, bool)
            or not isinstance(self.minibatch_chunks, int)
            or self.minibatch_chunks < 0
        ):
            raise ValueError(f"minibatch_chunks must be int >= 0, got {self.minibatch_chunks!r}")

    def bc_kl_coef(self, step_idx: int) -> float:
        """Compute decaying BC reverse-KL coefficient at outer PPO step ``step_idx``."""
        if step_idx <= 0:
            return float(self.bc_kl_coef_start)
        frac = min(1.0, float(step_idx) / float(self.bc_kl_decay_steps))
        return float(self.bc_kl_coef_start + frac * (self.bc_kl_coef_end - self.bc_kl_coef_start))

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs": self.epochs,
            "clip_eps": self.clip_eps,
            "target_kl": self.target_kl,
            "max_grad_norm": self.max_grad_norm,
            "bc_kl_coef_start": self.bc_kl_coef_start,
            "bc_kl_coef_end": self.bc_kl_coef_end,
            "bc_kl_decay_steps": self.bc_kl_decay_steps,
            "head_entropy_floor": self.head_entropy_floor,
            "entropy_floor_coef": self.entropy_floor_coef,
            "qprop_mode": self.qprop_mode,
            "qprop_config": self.qprop_config.to_dict(),
            "max_full_episode_len": self.max_full_episode_len,
            "burn_in_len": self.burn_in_len,
            "train_len": self.train_len,
            "minibatch_chunks": self.minibatch_chunks,
            "seed": self.seed,
            "actor_optim": self.actor_optim.to_dict(),
        }


@dataclass(frozen=True)
class QPropStagePayload:
    """Optional precomputed stage counterfactual payload for ``wp_a1`` / ``wp_c`` Q-Prop."""

    head_name: str
    head_kind: Literal["discrete", "continuous"]
    eta: float
    # Discrete stage payload: [N_chunks, T, K] counterfactual f_m(a_m=k) & optional legal_mask
    f_m_all: torch.Tensor | None = None
    legal_mask: torch.Tensor | None = None
    stage_log_probs_fn: Callable[[ElderActorV2, R6AttemptPolicyBatch], torch.Tensor] | None = None
    # Continuous stage payload: [N_chunks, T] f_m_sampled & [N_chunks, T, M] LOO draws
    f_m_sampled: torch.Tensor | None = None
    draw_logp_m: torch.Tensor | None = None
    draw_old_logp_m: torch.Tensor | None = None
    draw_f_m: torch.Tensor | None = None
    draw_logp_fn: Callable[[ElderActorV2, R6AttemptPolicyBatch], torch.Tensor] | None = None
    head_active: torch.Tensor | None = None  # [N_chunks, T] bool


@dataclass(frozen=True)
class R6AttemptPolicyBatch:
    """Contiguous sequence-chunk rollout batch ``[N_chunks, T, ...]`` for Stage P4 PPO."""

    obs_seq: Mapping[str, torch.Tensor]
    obs_masks_seq: Mapping[str, torch.Tensor]
    actions_seq: ActionSchema13Sample
    latents_seq: ActionLatents
    dt_prev_seq: torch.Tensor
    dt_next_seq: torch.Tensor
    season_phase_seq: torch.Tensor
    prev_executed_action_seq: torch.Tensor
    prev_feedback_seq: torch.Tensor
    valid_mask: torch.Tensor
    burn_in_mask: torch.Tensor
    is_retry: torch.Tensor
    is_dormant: torch.Tensor
    episode_start: torch.Tensor
    h_init_actor: torch.Tensor
    h_init_critic: torch.Tensor | None
    behavior_logp: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    personality_seq: torch.Tensor | None = None
    episodic_buf_init_actor: torch.Tensor | None = None
    episodic_valid_init_actor: torch.Tensor | None = None
    behavior_head_logp: Mapping[str, torch.Tensor] | None = None
    qprop_stage_payloads: tuple[QPropStagePayload, ...] = ()
    fixed_audit_chunk_indices: tuple[int, ...] | None = None
    chunk_episode_ids: tuple[int, ...] | None = None
    world_seeds: tuple[int, ...] = ()

    @property
    def num_chunks(self) -> int:
        return int(self.valid_mask.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.valid_mask.shape[1])

    def train_mask(self) -> torch.Tensor:
        """Boolean ``[N_chunks, T]`` mask excluding padding, burn-in, and dormant steps."""
        dev = self.valid_mask.device
        return (
            self.valid_mask.to(dtype=torch.bool)
            & (~self.burn_in_mask.to(device=dev, dtype=torch.bool))
            & (~self.is_dormant.to(device=dev, dtype=torch.bool))
        )

    def select_chunks(
        self,
        indices: Sequence[int],
        *,
        h_init_actor_override: torch.Tensor | None = None,
        episodic_buf_init_override: torch.Tensor | None = None,
        episodic_valid_init_override: torch.Tensor | None = None,
    ) -> R6AttemptPolicyBatch:
        """Slice whole contiguous chunks ``indices`` without ever permuting timesteps."""
        idx_t = torch.tensor(list(indices), dtype=torch.long, device=self.valid_mask.device)
        sel_obs = {k: v.index_select(0, idx_t) for k, v in self.obs_seq.items()}
        sel_masks = {k: v.index_select(0, idx_t) for k, v in self.obs_masks_seq.items()}
        sel_actions = ActionSchema13Sample.from_mapping(
            {
                h.name: getattr(self.actions_seq, h.name).index_select(0, idx_t)
                for h in ACTION_SCHEMA_13_HEADS
            }
        )
        sel_latents = ActionLatents(
            specialty_latent=self.latents_seq.specialty_latent.index_select(0, idx_t),
            activity_latent=self.latents_seq.activity_latent.index_select(0, idx_t),
            trade_value_latent=self.latents_seq.trade_value_latent.index_select(0, idx_t),
            log_gaussian_latents={
                k: v.index_select(0, idx_t)
                for k, v in self.latents_seq.log_gaussian_latents.items()
            },
        )
        h_src = self.h_init_actor if h_init_actor_override is None else h_init_actor_override
        ep_buf_src = (
            self.episodic_buf_init_actor
            if episodic_buf_init_override is None
            else episodic_buf_init_override
        )
        ep_val_src = (
            self.episodic_valid_init_actor
            if episodic_valid_init_override is None
            else episodic_valid_init_override
        )
        sel_beh_heads = (
            None
            if self.behavior_head_logp is None
            else {k: v.index_select(0, idx_t) for k, v in self.behavior_head_logp.items()}
        )
        sel_qprop: list[QPropStagePayload] = []
        for qp in self.qprop_stage_payloads:
            sel_qprop.append(
                QPropStagePayload(
                    head_name=qp.head_name,
                    head_kind=qp.head_kind,
                    eta=qp.eta,
                    f_m_all=None if qp.f_m_all is None else qp.f_m_all.index_select(0, idx_t),
                    legal_mask=(
                        None if qp.legal_mask is None else qp.legal_mask.index_select(0, idx_t)
                    ),
                    stage_log_probs_fn=qp.stage_log_probs_fn,
                    f_m_sampled=(
                        None if qp.f_m_sampled is None else qp.f_m_sampled.index_select(0, idx_t)
                    ),
                    draw_logp_m=(
                        None if qp.draw_logp_m is None else qp.draw_logp_m.index_select(0, idx_t)
                    ),
                    draw_old_logp_m=(
                        None
                        if qp.draw_old_logp_m is None
                        else qp.draw_old_logp_m.index_select(0, idx_t)
                    ),
                    draw_f_m=None if qp.draw_f_m is None else qp.draw_f_m.index_select(0, idx_t),
                    draw_logp_fn=qp.draw_logp_fn,
                    head_active=(
                        None if qp.head_active is None else qp.head_active.index_select(0, idx_t)
                    ),
                )
            )
        return R6AttemptPolicyBatch(
            obs_seq=sel_obs,
            obs_masks_seq=sel_masks,
            actions_seq=sel_actions,
            latents_seq=sel_latents,
            dt_prev_seq=self.dt_prev_seq.index_select(0, idx_t),
            dt_next_seq=self.dt_next_seq.index_select(0, idx_t),
            season_phase_seq=self.season_phase_seq.index_select(0, idx_t),
            prev_executed_action_seq=self.prev_executed_action_seq.index_select(0, idx_t),
            prev_feedback_seq=self.prev_feedback_seq.index_select(0, idx_t),
            valid_mask=self.valid_mask.index_select(0, idx_t),
            burn_in_mask=self.burn_in_mask.index_select(0, idx_t),
            is_retry=self.is_retry.index_select(0, idx_t),
            is_dormant=self.is_dormant.index_select(0, idx_t),
            episode_start=self.episode_start.index_select(0, idx_t),
            h_init_actor=h_src.index_select(0, idx_t),
            h_init_critic=(
                None if self.h_init_critic is None else self.h_init_critic.index_select(0, idx_t)
            ),
            behavior_logp=self.behavior_logp.index_select(0, idx_t),
            advantages=self.advantages.index_select(0, idx_t),
            returns=self.returns.index_select(0, idx_t),
            personality_seq=(
                None
                if self.personality_seq is None
                else self.personality_seq.index_select(0, idx_t)
            ),
            episodic_buf_init_actor=(
                None if ep_buf_src is None else ep_buf_src.index_select(0, idx_t)
            ),
            episodic_valid_init_actor=(
                None if ep_val_src is None else ep_val_src.index_select(0, idx_t)
            ),
            behavior_head_logp=sel_beh_heads,
            qprop_stage_payloads=tuple(sel_qprop),
            fixed_audit_chunk_indices=None,
            chunk_episode_ids=(
                None
                if self.chunk_episode_ids is None
                else tuple(self.chunk_episode_ids[int(i)] for i in indices)
            ),
            world_seeds=self.world_seeds,
        )


@dataclass(frozen=True)
class R6PPOUpdateResult:
    """Structured telemetry and rollback verdict from :func:`update_r6_policy`."""

    rolled_back: bool
    rollback_reason: str | None
    epochs_completed: int
    audit_kl: float
    policy_loss: float
    bc_kl_loss: float
    entropy_floor_loss: float
    mean_entropy: float
    clip_fraction: float
    bc_kl_coef: float
    warmup_factor: float
    group_grad_norms: dict[str, float]
    qprop_mode: QPropMode
    stability_verdict: StabilityVerdict | None = None


def compute_nonnegative_k3_kl(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    """Exact float64 Schulman ``k3`` nonnegative approximate KL ``E[expm1(r) - r]``.

    Evaluates ``r = new_logp - old_logp`` in ``float64`` strictly over ``mask == True``
    using ``torch.expm1(r) - r`` to avoid small-``r`` cancellation. Returns ``nan`` if
    any masked element is non-finite so callers fail closed and roll back.
    """
    if new_logp.shape != old_logp.shape or new_logp.shape != mask.shape:
        raise ValueError(
            f"k3 KL shape mismatch: new_logp={tuple(new_logp.shape)}, "
            f"old_logp={tuple(old_logp.shape)}, mask={tuple(mask.shape)}"
        )
    mask_b = mask.to(device=new_logp.device, dtype=torch.bool)
    if not bool(mask_b.any().item()):
        return 0.0

    new_f64 = new_logp.detach().double()[mask_b]
    old_f64 = old_logp.detach().double()[mask_b]
    if not (
        bool(torch.isfinite(new_f64).all().item())
        and bool(torch.isfinite(old_f64).all().item())
    ):
        return float("nan")

    log_r = new_f64 - old_f64
    # Guard expm1 overflow on extreme ratios while returning a large positive KL breach.
    log_r_safe = log_r.clamp(min=-40.0, max=40.0)
    k3 = torch.expm1(log_r_safe) - log_r_safe
    val = float(k3.mean().item())
    if not math.isfinite(val):
        return float("nan")
    return max(0.0, val)


def _refresh_chunk_recurrent_states(
    actor: ElderActorV2,
    batch: R6AttemptPolicyBatch,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Refresh per-chunk initial actor hidden states AND Option C1 episodic buffers."""
    n_chunks = batch.num_chunks
    device = batch.h_init_actor.device
    gru_dim = actor.config.gru_dim
    ep_win = actor.config.episodic_window
    refreshed = batch.h_init_actor.detach().clone()
    refreshed_ep_buf: torch.Tensor | None = (
        None
        if ep_win == 0
        else (
            torch.zeros((n_chunks, ep_win, gru_dim), dtype=torch.float32, device=device)
            if batch.episodic_buf_init_actor is None
            else batch.episodic_buf_init_actor.detach().clone()
        )
    )
    refreshed_ep_val: torch.Tensor | None = (
        None
        if ep_win == 0
        else (
            torch.zeros((n_chunks, ep_win), dtype=torch.bool, device=device)
            if batch.episodic_valid_init_actor is None
            else batch.episodic_valid_init_actor.detach().clone()
        )
    )

    was_training = actor.training
    actor.eval()
    try:
        with torch.no_grad():
            if batch.chunk_episode_ids is None:
                # Independent chunks: zero on episode_start[:, 0], keep provided init otherwise.
                ep0 = batch.episode_start[:, 0].to(device=device, dtype=torch.bool)
                refreshed = torch.where(
                    ep0.unsqueeze(-1), torch.zeros_like(refreshed), refreshed
                )
                if refreshed_ep_buf is not None and refreshed_ep_val is not None:
                    refreshed_ep_buf = torch.where(
                        ep0[:, None, None], torch.zeros_like(refreshed_ep_buf), refreshed_ep_buf
                    )
                    refreshed_ep_val = torch.where(
                        ep0[:, None], torch.zeros_like(refreshed_ep_val), refreshed_ep_val
                    )
            else:
                running_h: dict[int, torch.Tensor] = {}
                running_ep: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                for c_idx in range(n_chunks):
                    ep_id = int(batch.chunk_episode_ids[c_idx])
                    starts_ep = bool(batch.episode_start[c_idx, 0].item())
                    if starts_ep or ep_id not in running_h:
                        h_in = torch.zeros((1, gru_dim), dtype=torch.float32, device=device)
                    else:
                        h_in = running_h[ep_id]
                    refreshed[c_idx] = h_in.squeeze(0)

                    ep_buf_in: torch.Tensor | None = None
                    ep_val_in: torch.Tensor | None = None
                    if ep_win > 0:
                        assert refreshed_ep_buf is not None and refreshed_ep_val is not None
                        if starts_ep or ep_id not in running_ep:
                            ep_buf_in = torch.zeros(
                                (1, ep_win, gru_dim), dtype=torch.float32, device=device
                            )
                            ep_val_in = torch.zeros((1, ep_win), dtype=torch.bool, device=device)
                        else:
                            ep_buf_in, ep_val_in = running_ep[ep_id]
                        refreshed_ep_buf[c_idx] = ep_buf_in.squeeze(0)
                        refreshed_ep_val[c_idx] = ep_val_in.squeeze(0)

                    sub = batch.select_chunks(
                        [c_idx],
                        h_init_actor_override=refreshed,
                        episodic_buf_init_override=refreshed_ep_buf,
                        episodic_valid_init_override=refreshed_ep_val,
                    )
                    s_seq, h_last, _, _, _, _, ep_buf_last, ep_val_last = actor.forward_sequence(
                        sub.obs_seq,
                        dt_prev_seq=sub.dt_prev_seq,
                        dt_next_seq=sub.dt_next_seq,
                        season_phase_seq=sub.season_phase_seq,
                        prev_executed_action_seq=sub.prev_executed_action_seq,
                        prev_feedback_seq=sub.prev_feedback_seq,
                        personality_seq=sub.personality_seq,
                        h_init=h_in,
                        episode_start=sub.episode_start,
                        is_dormant=sub.is_dormant,
                        is_zero_time_retry=sub.is_retry,
                        episodic_buf_init=ep_buf_in,
                        episodic_valid_init=ep_val_in,
                        action_history_dropout=0.0,
                        return_episodic_next=True,
                    )
                    valid_row = sub.valid_mask[0].to(dtype=torch.bool)
                    if bool(valid_row.all().item()):
                        running_h[ep_id] = h_last.detach()
                        if ep_buf_last is not None and ep_val_last is not None:
                            running_ep[ep_id] = (ep_buf_last.detach(), ep_val_last.detach())
                    elif bool(valid_row.any().item()):
                        last_idx = int(torch.nonzero(valid_row, as_tuple=False)[-1].item())
                        running_h[ep_id] = s_seq[:, last_idx].detach()
                        if ep_buf_last is not None and ep_val_last is not None:
                            running_ep[ep_id] = (ep_buf_last.detach(), ep_val_last.detach())
                    else:
                        running_h[ep_id] = h_in.detach()
                        if ep_buf_in is not None and ep_val_in is not None:
                            running_ep[ep_id] = (ep_buf_in.detach(), ep_val_in.detach())
    finally:
        actor.train(was_training)
    return (
        refreshed.detach(),
        None if refreshed_ep_buf is None else refreshed_ep_buf.detach(),
        None if refreshed_ep_val is None else refreshed_ep_val.detach(),
    )


def refresh_chunk_hidden_states(
    actor: ElderActorV2,
    batch: R6AttemptPolicyBatch,
) -> torch.Tensor:
    """Refresh per-chunk initial actor hidden states via ``no_grad`` episode-ordered pass.

    For multi-chunk episodes (``L > 64``), chains consecutive chunks sharing an episode ID
    in order while keeping ``batch.behavior_logp`` strictly untouched/frozen.
    """
    refreshed_h, _, _ = _refresh_chunk_recurrent_states(actor, batch)
    return refreshed_h


def _resolve_audit_chunks(batch: R6AttemptPolicyBatch) -> tuple[int, ...]:
    n_chunks = batch.num_chunks
    if batch.fixed_audit_chunk_indices is not None:
        if not batch.fixed_audit_chunk_indices:
            raise ValueError("fixed_audit_chunk_indices must be non-empty when provided")
        for idx in batch.fixed_audit_chunk_indices:
            if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < n_chunks):
                raise ValueError(
                    f"fixed_audit_chunk_indices entry {idx!r} out of bounds [0, {n_chunks})"
                )
        return tuple(batch.fixed_audit_chunk_indices)
    audit_n = min(n_chunks, max(1, min(8, n_chunks)))
    return tuple(range(audit_n))


def _evaluate_stability_on_audit(
    actor: ElderActorV2,
    audit_out: Any,
    audit_mask: torch.Tensor,
    stability_monitor: R6StabilityMonitor,
    group_grad_norms: Mapping[str, float],
    hl_gauss_boundary_mass: float | None,
) -> StabilityVerdict:
    gru_r: torch.Tensor | None = None
    gru_z: torch.Tensor | None = None
    gru_h: torch.Tensor | None = None
    if audit_out.gru_gates is not None:
        r_raw = audit_out.gru_gates.get("r")
        z_raw = audit_out.gru_gates.get("z")
        h_raw = audit_out.gru_gates.get("h")
        if bool(audit_mask.any().item()):
            gru_r = None if r_raw is None else r_raw[audit_mask]
            gru_z = None if z_raw is None else z_raw[audit_mask]
            gru_h = None if h_raw is None else h_raw[audit_mask]

    min_attn_ent: float | None = None
    if audit_out.attn_entropy is not None and audit_out.attn_entropy:
        ent_vals: list[float] = []
        for ent_t in audit_out.attn_entropy.values():
            if ent_t.numel() > 0:
                ent_vals.append(float(ent_t.detach().double().min().item()))
        if ent_vals:
            min_attn_ent = min(ent_vals)

    z_feats = audit_out.z_seq[audit_mask] if bool(audit_mask.any().item()) else None
    h_feats = audit_out.s_seq[audit_mask] if bool(audit_mask.any().item()) else None
    decay_bias = actor.gru.b_lambda if actor.gru is not None else None

    return stability_monitor.evaluate(
        gru_r_gate=gru_r,
        gru_z_gate=gru_z,
        gru_h=gru_h,
        decay_rates=decay_bias,
        decay_from_bias=True,
        group_grad_norms=group_grad_norms,
        min_attn_entropy=min_attn_ent,
        z_features=z_feats if (z_feats is not None and z_feats.shape[0] >= 2) else None,
        h_features=h_feats if (h_feats is not None and h_feats.shape[0] >= 2) else None,
        hl_gauss_boundary_mass=hl_gauss_boundary_mass,
        mode="ppo",
    )


def update_r6_policy(
    actor: ElderActorV2,
    optimizer: torch.optim.Optimizer,
    batch: R6AttemptPolicyBatch,
    config: R6PPOConfig,
    *,
    bc_ref_actor: ElderActorV2 | None = None,
    advantage_head: ElderActionAdvantageV2 | None = None,
    stability_monitor: R6StabilityMonitor | None = None,
    step_idx: int = 0,
    hl_gauss_boundary_mass: float | None = None,
) -> R6PPOUpdateResult:
    """Execute transactional Stage P4 recurrent PPO + Causal Q-Prop update.

    Guarantees:
    - Refuses sealed confirmation seeds ``3000-3059`` via ``protocol.scan``.
    - Snapshots actor weights/buffers + 3-group AdamW state BEFORE any step.
    - Shuffles strictly across whole contiguous chunks (never timesteps).
    - Evaluates float64 nonnegative ``k3`` approx-KL over whole ``fixed_audit_chunks``
      and all 6 ``R6StabilityMonitor`` tripwires after every epoch.
    - Transactionally restores exact pre-update actor + AdamW state on any KL breach,
      non-finite loss/ratio/KL, or stability ``rollback`` / ``abort`` verdict.
    """
    _ = advantage_head  # Accepted for WP-A1/WP-C caller parity; payloads carry pre-scored f_m.
    if batch.world_seeds:
        _scan({"world_seeds": list(batch.world_seeds)}, "r6_ppo batch")
    assert_actor_batch_isolated(batch.obs_seq)

    pre_snapshot = snapshot_actor_and_optimizer(actor, optimizer)
    warmup_factor = apply_warmup_schedule(optimizer, step_idx, config.actor_optim.warmup_steps)
    bc_kl_coef = config.bc_kl_coef(step_idx)
    audit_indices = _resolve_audit_chunks(batch)
    n_chunks = batch.num_chunks
    mb_size = n_chunks if config.minibatch_chunks == 0 else min(n_chunks, config.minibatch_chunks)

    # Precompute frozen bc_ref_actor log-probs using its own independent hidden state h_ref.
    bc_ref_logp: torch.Tensor | None = None
    if bc_ref_actor is not None and bc_kl_coef > 0.0:
        ref_was_training = bc_ref_actor.training
        bc_ref_actor.eval()
        try:
            with torch.no_grad():
                if batch.chunk_episode_ids is not None:
                    ref_h_init, ref_ep_buf_init, ref_ep_val_init = _refresh_chunk_recurrent_states(
                        bc_ref_actor, batch
                    )
                else:
                    ref_h_init = torch.zeros_like(batch.h_init_actor)
                    ref_ep_buf_init = None
                    ref_ep_val_init = None
                ref_out = bc_ref_actor.evaluate_sequence(
                    batch.obs_seq,
                    batch.obs_masks_seq,
                    batch.actions_seq,
                    batch.latents_seq,
                    dt_prev_seq=batch.dt_prev_seq,
                    dt_next_seq=batch.dt_next_seq,
                    season_phase_seq=batch.season_phase_seq,
                    prev_executed_action_seq=batch.prev_executed_action_seq,
                    prev_feedback_seq=batch.prev_feedback_seq,
                    personality_seq=batch.personality_seq,
                    h_init=ref_h_init,
                    episode_start=batch.episode_start,
                    is_dormant=batch.is_dormant,
                    is_zero_time_retry=batch.is_retry,
                    episodic_buf_init=ref_ep_buf_init,
                    episodic_valid_init=ref_ep_val_init,
                    action_history_dropout=0.0,
                )
                bc_ref_logp = ref_out.total_log_prob.detach()
        finally:
            bc_ref_actor.train(ref_was_training)

    last_policy_loss = 0.0
    last_bc_kl_loss = 0.0
    last_ent_floor_loss = 0.0
    last_mean_entropy = 0.0
    last_clip_frac = 0.0
    last_grad_norms: dict[str, float] = {"encoder": 0.0, "gru": 0.0, "heads": 0.0}
    last_audit_kl = 0.0
    last_verdict: StabilityVerdict | None = None
    epochs_completed = 0

    def _rollback(
        reason: str, audit_kl_val: float, verdict: StabilityVerdict | None
    ) -> R6PPOUpdateResult:
        restore_actor_and_optimizer(actor, optimizer, pre_snapshot)
        return R6PPOUpdateResult(
            rolled_back=True,
            rollback_reason=reason,
            epochs_completed=epochs_completed,
            audit_kl=audit_kl_val,
            policy_loss=last_policy_loss,
            bc_kl_loss=last_bc_kl_loss,
            entropy_floor_loss=last_ent_floor_loss,
            mean_entropy=last_mean_entropy,
            clip_fraction=last_clip_frac,
            bc_kl_coef=bc_kl_coef,
            warmup_factor=warmup_factor,
            group_grad_norms=last_grad_norms,
            qprop_mode=config.qprop_mode,
            stability_verdict=verdict,
        )

    was_training = actor.training
    actor.train()
    h_init_cur = batch.h_init_actor.detach().clone()
    ep_buf_cur = (
        None
        if batch.episodic_buf_init_actor is None
        else batch.episodic_buf_init_actor.detach().clone()
    )
    ep_val_cur = (
        None
        if batch.episodic_valid_init_actor is None
        else batch.episodic_valid_init_actor.detach().clone()
    )

    try:
        for epoch in range(config.epochs):
            if epoch > 0 and batch.chunk_episode_ids is not None:
                h_init_cur, ep_buf_cur, ep_val_cur = _refresh_chunk_recurrent_states(actor, batch)

            # Shuffle strictly across chunks — NEVER across timesteps!
            rng = np.random.default_rng(config.seed + step_idx * 1009 + epoch)
            perm = [int(i) for i in rng.permutation(n_chunks).tolist()]

            for start in range(0, n_chunks, mb_size):
                mb_indices = perm[start : start + mb_size]
                mb = batch.select_chunks(
                    mb_indices,
                    h_init_actor_override=h_init_cur,
                    episodic_buf_init_override=ep_buf_cur,
                    episodic_valid_init_override=ep_val_cur,
                )
                train_mask = mb.train_mask()
                active_count = int(train_mask.sum().item())
                if active_count == 0:
                    continue

                out = actor.evaluate_sequence(
                    mb.obs_seq,
                    mb.obs_masks_seq,
                    mb.actions_seq,
                    mb.latents_seq,
                    dt_prev_seq=mb.dt_prev_seq,
                    dt_next_seq=mb.dt_next_seq,
                    season_phase_seq=mb.season_phase_seq,
                    prev_executed_action_seq=mb.prev_executed_action_seq,
                    prev_feedback_seq=mb.prev_feedback_seq,
                    personality_seq=mb.personality_seq,
                    h_init=mb.h_init_actor,
                    episode_start=mb.episode_start,
                    is_dormant=mb.is_dormant,
                    is_zero_time_retry=mb.is_retry,
                    episodic_buf_init=mb.episodic_buf_init_actor,
                    episodic_valid_init=mb.episodic_valid_init_actor,
                    action_history_dropout=0.0,
                    return_telemetry=False,
                )

                device = out.total_log_prob.device
                zeros_bt = torch.zeros_like(out.total_log_prob)

                # --- Policy surrogate (PPO or Causal Stage-by-Stage Q-Prop) ---
                if config.qprop_mode in ("wp_a1", "wp_c") and mb.qprop_stage_payloads:
                    stage_losses: list[torch.Tensor] = []
                    stage_clips: list[float] = []
                    qprop_heads_covered: set[str] = set()
                    flat_train = train_mask.reshape(-1)
                    flat_adv = mb.advantages.detach().reshape(-1)

                    for qp in mb.qprop_stage_payloads:
                        qprop_heads_covered.add(qp.head_name)
                        h_active = (
                            flat_train
                            if qp.head_active is None
                            else (flat_train & qp.head_active.to(device=device).reshape(-1))
                        )
                        old_h_lp = (
                            mb.behavior_head_logp[qp.head_name].detach().reshape(-1)
                            if (
                                mb.behavior_head_logp is not None
                                and qp.head_name in mb.behavior_head_logp
                            )
                            else out.head_log_probs[qp.head_name].detach().reshape(-1)
                        )
                        if qp.head_kind == "discrete":
                            if qp.f_m_all is None or qp.stage_log_probs_fn is None:
                                raise ValueError(
                                    f"discrete QPropStagePayload for {qp.head_name!r} requires "
                                    "f_m_all and stage_log_probs_fn"
                                )
                            stage_lp = qp.stage_log_probs_fn(actor, mb)
                            k_dim = stage_lp.shape[-1]
                            act_idx = getattr(mb.actions_seq, qp.head_name).reshape(-1)
                            legal_m = (
                                None
                                if qp.legal_mask is None
                                else qp.legal_mask.reshape(-1, k_dim)
                            )
                            if config.qprop_config.autoregressive:
                                q_res = causal_qprop_discrete_stage_loss(
                                    log_probs=stage_lp.reshape(-1, k_dim),
                                    a_m=act_idx,
                                    old_logp_m=old_h_lp,
                                    gae=flat_adv,
                                    head_active=h_active,
                                    eta_m=qp.eta,
                                    f_m_all=qp.f_m_all.reshape(-1, k_dim),
                                    legal_mask=legal_m,
                                    clip_eps=config.clip_eps,
                                )
                            else:
                                q_res = parallel_qprop_head_loss(
                                    head_kind="discrete",
                                    log_probs=stage_lp.reshape(-1, k_dim),
                                    actions=act_idx,
                                    old_logp=old_h_lp,
                                    gae=flat_adv,
                                    head_active=h_active,
                                    eta=qp.eta,
                                    a_scores_all=qp.f_m_all.reshape(-1, k_dim),
                                    legal_mask=legal_m,
                                    config=config.qprop_config,
                                )
                        else:
                            draw_lp = (
                                qp.draw_logp_fn(actor, mb)
                                if qp.draw_logp_fn is not None
                                else qp.draw_logp_m
                            )
                            if (
                                qp.f_m_sampled is None
                                or draw_lp is None
                                or qp.draw_old_logp_m is None
                                or qp.draw_f_m is None
                            ):
                                raise ValueError(
                                    f"continuous QPropStagePayload for {qp.head_name!r} requires "
                                    "f_m_sampled, draw_logp_m (or draw_logp_fn), "
                                    "draw_old_logp_m, and draw_f_m"
                                )
                            m_draws = qp.draw_f_m.shape[-1]
                            cur_h_lp = out.head_log_probs[qp.head_name].reshape(-1)
                            if config.qprop_config.autoregressive:
                                q_res = causal_qprop_continuous_stage_loss(
                                    logp_m=cur_h_lp,
                                    old_logp_m=old_h_lp,
                                    gae=flat_adv,
                                    head_active=h_active,
                                    eta_m=qp.eta,
                                    f_m_sampled=qp.f_m_sampled.reshape(-1),
                                    draw_logp_m=draw_lp.reshape(-1, m_draws),
                                    draw_old_logp_m=qp.draw_old_logp_m.reshape(-1, m_draws),
                                    draw_f_m=qp.draw_f_m.reshape(-1, m_draws),
                                    clip_eps=config.clip_eps,
                                )
                            else:
                                q_res = parallel_qprop_head_loss(
                                    head_kind="continuous",
                                    logp=cur_h_lp,
                                    old_logp=old_h_lp,
                                    gae=flat_adv,
                                    head_active=h_active,
                                    eta=qp.eta,
                                    a_sampled=qp.f_m_sampled.reshape(-1),
                                    draw_logp=draw_lp.reshape(-1, m_draws),
                                    draw_old_logp=qp.draw_old_logp_m.reshape(-1, m_draws),
                                    draw_scores=qp.draw_f_m.reshape(-1, m_draws),
                                    config=config.qprop_config,
                                )
                        stage_losses.append(q_res.loss)
                        stage_clips.append(q_res.clip_fraction)

                    # Standard PPO surrogate on heads not overridden by stage payloads.
                    remaining_cur = zeros_bt.clone()
                    remaining_old = zeros_bt.clone()
                    has_remaining = False
                    if mb.behavior_head_logp is not None:
                        for head in ACTION_SCHEMA_13_HEADS:
                            if head.name not in qprop_heads_covered:
                                remaining_cur = remaining_cur + out.head_log_probs[head.name]
                                remaining_old = remaining_old + mb.behavior_head_logp[
                                    head.name
                                ].detach()
                                has_remaining = True
                    if has_remaining:
                        rem_log_r = torch.where(train_mask, remaining_cur - remaining_old, zeros_bt)
                        rem_ratio = torch.exp(rem_log_r.clamp(-20.0, 20.0))
                        adv_m = torch.where(train_mask, mb.advantages.detach(), zeros_bt)
                        rem_s1 = rem_ratio * adv_m
                        rem_s2 = (
                            torch.clamp(rem_ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
                            * adv_m
                        )
                        rem_loss = -(
                            torch.where(train_mask, torch.minimum(rem_s1, rem_s2), zeros_bt).sum()
                            / float(active_count)
                        )
                        stage_losses.append(rem_loss)

                    policy_loss = torch.stack(stage_losses).sum()
                    clip_frac = sum(stage_clips) / float(len(stage_clips)) if stage_clips else 0.0
                else:
                    log_ratio = torch.where(
                        train_mask,
                        out.total_log_prob - mb.behavior_logp.detach(),
                        zeros_bt,
                    )
                    if not bool(torch.isfinite(log_ratio).all().item()):
                        return _rollback("non_finite_log_ratio", float("nan"), last_verdict)
                    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
                    adv = torch.where(train_mask, mb.advantages.detach(), zeros_bt)
                    surr1 = ratio * adv
                    surr2 = (
                        torch.clamp(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * adv
                    )
                    policy_loss = -(
                        torch.where(train_mask, torch.minimum(surr1, surr2), zeros_bt).sum()
                        / float(active_count)
                    )
                    clip_frac = float(
                        ((ratio.detach() - 1.0).abs() > config.clip_eps)[train_mask]
                        .double()
                        .mean()
                        .item()
                    )

                # --- Decaying reverse-KL anchor against frozen bc_ref_actor ---
                if bc_ref_logp is not None and bc_kl_coef > 0.0:
                    idx_t = torch.tensor(mb_indices, dtype=torch.long, device=device)
                    ref_mb_lp = bc_ref_logp.index_select(0, idx_t)
                    diff_bc = torch.where(train_mask, ref_mb_lp - out.total_log_prob, zeros_bt)
                    k3_bc = torch.expm1(diff_bc.clamp(-20.0, 20.0)) - diff_bc.clamp(-20.0, 20.0)
                    bc_kl_loss = (
                        torch.where(train_mask, k3_bc, zeros_bt).sum() / float(active_count)
                    )
                else:
                    bc_kl_loss = torch.zeros((), dtype=torch.float32, device=device)

                # --- Active-head entropy floor ---
                ent_penalties: list[torch.Tensor] = []
                if config.head_entropy_floor > 0.0 and config.entropy_floor_coef > 0.0:
                    for head in ACTION_SCHEMA_13_HEADS:
                        h_ent = out.head_entropies[head.name]
                        # Only penalize heads that are actually active (entropy > 0).
                        head_act = train_mask & (h_ent.detach() > 0.0)
                        if bool(head_act.any().item()):
                            shortfall = F.relu(config.head_entropy_floor - h_ent)
                            ent_penalties.append(shortfall[head_act].mean())
                ent_floor_loss = (
                    torch.stack(ent_penalties).mean()
                    if ent_penalties
                    else torch.zeros((), dtype=torch.float32, device=device)
                )

                total_loss = (
                    policy_loss
                    + bc_kl_coef * bc_kl_loss
                    + config.entropy_floor_coef * ent_floor_loss
                )
                if not bool(torch.isfinite(total_loss).item()):
                    return _rollback("non_finite_total_loss", float("nan"), last_verdict)

                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()  # type: ignore[no-untyped-call]
                last_grad_norms = measure_group_grad_norms(actor)
                if any(not math.isfinite(v) for v in last_grad_norms.values()):
                    return _rollback("non_finite_grad_norm", float("nan"), last_verdict)

                torch.nn.utils.clip_grad_norm_(actor.parameters(), config.max_grad_norm)
                optimizer.step()

                last_policy_loss = float(policy_loss.detach().double().item())
                last_bc_kl_loss = float(bc_kl_loss.detach().double().item())
                last_ent_floor_loss = float(ent_floor_loss.detach().double().item())
                last_mean_entropy = float(
                    out.total_entropy.detach()[train_mask].double().mean().item()
                )
                last_clip_frac = clip_frac

            epochs_completed = epoch + 1

            # --- Whole-chunk fixed_audit_chunks nonnegative k3-KL & 6-tripwire check ---
            if batch.chunk_episode_ids is not None:
                audit_h, audit_ep_buf, audit_ep_val = _refresh_chunk_recurrent_states(actor, batch)
            else:
                audit_h, audit_ep_buf, audit_ep_val = h_init_cur, ep_buf_cur, ep_val_cur
            audit_batch = batch.select_chunks(
                audit_indices,
                h_init_actor_override=audit_h,
                episodic_buf_init_override=audit_ep_buf,
                episodic_valid_init_override=audit_ep_val,
            )
            audit_mask = audit_batch.train_mask()
            actor.eval()
            with torch.no_grad():
                audit_out = actor.evaluate_sequence(
                    audit_batch.obs_seq,
                    audit_batch.obs_masks_seq,
                    audit_batch.actions_seq,
                    audit_batch.latents_seq,
                    dt_prev_seq=audit_batch.dt_prev_seq,
                    dt_next_seq=audit_batch.dt_next_seq,
                    season_phase_seq=audit_batch.season_phase_seq,
                    prev_executed_action_seq=audit_batch.prev_executed_action_seq,
                    prev_feedback_seq=audit_batch.prev_feedback_seq,
                    personality_seq=audit_batch.personality_seq,
                    h_init=audit_batch.h_init_actor,
                    episode_start=audit_batch.episode_start,
                    is_dormant=audit_batch.is_dormant,
                    is_zero_time_retry=audit_batch.is_retry,
                    episodic_buf_init=audit_batch.episodic_buf_init_actor,
                    episodic_valid_init=audit_batch.episodic_valid_init_actor,
                    action_history_dropout=0.0,
                    return_telemetry=True,
                )
            actor.train()

            last_audit_kl = compute_nonnegative_k3_kl(
                audit_out.total_log_prob, audit_batch.behavior_logp, audit_mask
            )
            if not math.isfinite(last_audit_kl):
                return _rollback("non_finite_audit_kl", last_audit_kl, last_verdict)
            if last_audit_kl > config.target_kl:
                return _rollback(
                    f"audit_kl_exceeded({last_audit_kl:.6f}>{config.target_kl:.6f})",
                    last_audit_kl,
                    last_verdict,
                )

            if stability_monitor is not None:
                last_verdict = _evaluate_stability_on_audit(
                    actor,
                    audit_out,
                    audit_mask,
                    stability_monitor,
                    last_grad_norms,
                    hl_gauss_boundary_mass,
                )
                if last_verdict.status in ("rollback", "abort"):
                    return _rollback(
                        f"stability_{last_verdict.status}({','.join(last_verdict.reasons)})",
                        last_audit_kl,
                        last_verdict,
                    )
    finally:
        actor.train(was_training)

    return R6PPOUpdateResult(
        rolled_back=False,
        rollback_reason=None,
        epochs_completed=epochs_completed,
        audit_kl=last_audit_kl,
        policy_loss=last_policy_loss,
        bc_kl_loss=last_bc_kl_loss,
        entropy_floor_loss=last_ent_floor_loss,
        mean_entropy=last_mean_entropy,
        clip_fraction=last_clip_frac,
        bc_kl_coef=bc_kl_coef,
        warmup_factor=warmup_factor,
        group_grad_norms=last_grad_norms,
        qprop_mode=config.qprop_mode,
        stability_verdict=last_verdict,
    )


__all__ = [
    "QPropMode",
    "QPropStagePayload",
    "R6AttemptPolicyBatch",
    "R6PPOConfig",
    "R6PPOUpdateResult",
    "compute_nonnegative_k3_kl",
    "refresh_chunk_hidden_states",
    "update_r6_policy",
]
