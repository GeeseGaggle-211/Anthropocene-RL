"""Stage P1 recurrent Behavioral Cloning (BC) and ``actor-from-reset`` DAgger for Round 6.

Implements the P1 supervised training contract from
``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md`` (§7.4 P1, ``IF-8``):

- Unrolls :class:`ElderActorV2` over contiguous sequence chunks with
  ``action_history_dropout = 0.25`` on ``prev_executed_action`` to prevent the
  recurrent copycat shortcut.
- Enforces strict DAgger executed-vs-teacher separation: ``GRU-dt`` always
  receives ``prev_executed_action`` (realized actions), while the stochastic NLL
  loss targets ``teacher_actions`` over active heads only (strict ``0.0`` on
  inactive heads, burn-in steps, padded suffix, and dormant steps).
- Enforces the continuous/ALN ``log_std >= -2.0`` floor, adds lightweight actor
  auxiliary ``delta_x[32]`` regression (``weight = 0.1``), applies grouped stage
  task balancing (``gradnorm_hold_below = 0.05``, ``inner_role_weight_cap = 100.0``),
  and provides :func:`run_copycat_stress_test` to detect GRU copycat collapse.
- Refuses sealed confirmation seeds ``3000-3059`` via ``autonomous_v7.protocol.scan``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

import torch
import torch.nn.functional as F

from anthropocene_rl.autonomous_v7.protocol import scan as _raw_scan
from anthropocene_rl.r6.r6_action_codec import (
    ACTION_SCHEMA_13_HEADS,
    ActionSchema13Sample,
)
from anthropocene_rl.r6.r6_model import (
    ALN_LOG_STD_MAX,
    ALN_LOG_STD_MIN,
    LOG_GAUSSIAN_LOG_STD_MAX,
    LOG_GAUSSIAN_LOG_STD_MIN,
    ActionLatents,
    ActorSequenceOutput,
    ElderActorV2,
)
from anthropocene_rl.r6.r6_privileged import assert_actor_batch_isolated
from anthropocene_rl.r6.r6_stability import compute_effective_rank

_scan: Final[Callable[[Any, str], None]] = cast(Callable[[Any, str], None], _raw_scan)

_STAGE_HEADS: Final[dict[str, tuple[str, ...]]] = {
    f"stage{stage}": tuple(h.name for h in ACTION_SCHEMA_13_HEADS if h.stage == stage)
    for stage in (1, 2, 3, 4)
}


@dataclass(frozen=True)
class R6BCConfig:
    """Hyperparameters for Stage P1 recurrent Behavioral Cloning and DAgger."""

    lr_peak: float = 3e-4
    lr_min: float = 3e-5
    warmup_fraction: float = 0.10
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    action_history_dropout: float = 0.25
    log_std_floor: float = -2.0
    aux_dynamics_weight: float = 0.1
    gradnorm_hold_below: float = 0.05
    inner_role_weight_cap: float = 100.0
    log_std_penalty_weight: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.lr_peak) or self.lr_peak <= 0.0:
            raise ValueError(f"lr_peak must be finite > 0, got {self.lr_peak!r}")
        if not math.isfinite(self.lr_min) or self.lr_min <= 0.0 or self.lr_min > self.lr_peak:
            raise ValueError(f"lr_min must be in (0, lr_peak], got {self.lr_min!r}")
        if not math.isfinite(self.warmup_fraction) or not (0.0 <= self.warmup_fraction < 1.0):
            raise ValueError(
                f"warmup_fraction must be in [0, 1), got {self.warmup_fraction!r}"
            )
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be finite >= 0, got {self.weight_decay!r}")
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be finite > 0, got {self.max_grad_norm!r}")
        if not math.isfinite(self.action_history_dropout) or not (
            0.0 <= self.action_history_dropout <= 1.0
        ):
            raise ValueError(
                f"action_history_dropout must be in [0, 1], got {self.action_history_dropout!r}"
            )
        if not math.isfinite(self.log_std_floor) or self.log_std_floor >= 1.0:
            raise ValueError(f"log_std_floor must be finite < 1.0, got {self.log_std_floor!r}")
        if not math.isfinite(self.aux_dynamics_weight) or self.aux_dynamics_weight < 0.0:
            raise ValueError(
                f"aux_dynamics_weight must be finite >= 0, got {self.aux_dynamics_weight!r}"
            )
        if not math.isfinite(self.gradnorm_hold_below) or self.gradnorm_hold_below < 0.0:
            raise ValueError(
                f"gradnorm_hold_below must be finite >= 0, got {self.gradnorm_hold_below!r}"
            )
        if not math.isfinite(self.inner_role_weight_cap) or self.inner_role_weight_cap < 1.0:
            raise ValueError(
                f"inner_role_weight_cap must be finite >= 1.0, got {self.inner_role_weight_cap!r}"
            )
        if not math.isfinite(self.log_std_penalty_weight) or self.log_std_penalty_weight < 0.0:
            raise ValueError(
                f"log_std_penalty_weight must be finite >= 0, got {self.log_std_penalty_weight!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lr_peak": self.lr_peak,
            "lr_min": self.lr_min,
            "warmup_fraction": self.warmup_fraction,
            "weight_decay": self.weight_decay,
            "max_grad_norm": self.max_grad_norm,
            "action_history_dropout": self.action_history_dropout,
            "log_std_floor": self.log_std_floor,
            "aux_dynamics_weight": self.aux_dynamics_weight,
            "gradnorm_hold_below": self.gradnorm_hold_below,
            "inner_role_weight_cap": self.inner_role_weight_cap,
            "log_std_penalty_weight": self.log_std_penalty_weight,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> R6BCConfig:
        return cls(**dict(payload))


@dataclass(frozen=True)
class R6BCBatch:
    """Contiguous sequence batch for Stage P1 recurrent BC and DAgger.

    Separates ``prev_executed_action_seq`` (fed to ``GRU-dt``) from
    ``teacher_actions`` / ``teacher_latents`` (supervised NLL targets) so DAgger
    on-policy executed trajectories never leak teacher actions into hidden memory.
    """

    obs_seq: Mapping[str, torch.Tensor]
    obs_masks_seq: Mapping[str, torch.Tensor]
    teacher_actions: ActionSchema13Sample
    teacher_latents: ActionLatents
    dt_prev_seq: torch.Tensor
    dt_next_seq: torch.Tensor
    season_phase_seq: torch.Tensor
    prev_executed_action_seq: torch.Tensor
    prev_feedback_seq: torch.Tensor
    valid_mask: torch.Tensor
    personality_seq: torch.Tensor | None = None
    burn_in_mask: torch.Tensor | None = None
    loss_valid_actor: torch.Tensor | None = None
    episode_start: torch.Tensor | None = None
    is_dormant: torch.Tensor | None = None
    is_zero_time_retry: torch.Tensor | None = None
    h_init: torch.Tensor | None = None
    episodic_buf_init: torch.Tensor | None = None
    episodic_valid_init: torch.Tensor | None = None
    aux_delta_targets: torch.Tensor | None = None
    role_weights: torch.Tensor | None = None
    world_seeds: tuple[int, ...] = ()

    def effective_loss_mask(self) -> torch.Tensor:
        """Boolean ``[B, T]`` mask selecting valid, non-burn-in, non-dormant actor steps."""
        mask = self.valid_mask.to(dtype=torch.bool)
        if self.burn_in_mask is not None:
            mask = mask & (~self.burn_in_mask.to(device=mask.device, dtype=torch.bool))
        if self.loss_valid_actor is not None:
            mask = mask & self.loss_valid_actor.to(device=mask.device, dtype=torch.bool)
        if self.is_dormant is not None:
            mask = mask & (~self.is_dormant.to(device=mask.device, dtype=torch.bool))
        return mask


@dataclass(frozen=True)
class R6BCLossResult:
    """Per-step P1 BC loss breakdown and telemetry."""

    loss: torch.Tensor
    nll_loss: torch.Tensor
    aux_loss: torch.Tensor
    log_std_penalty: torch.Tensor
    group_losses: dict[str, float]
    group_weights: dict[str, float]
    per_head_nll: dict[str, float]
    active_steps: int
    mean_entropy: float
    min_log_std: float
    actor_output: ActorSequenceOutput


@dataclass(frozen=True)
class R6BCEpochSummary:
    """Aggregate epoch metrics and P1 ``srank`` baselines from :func:`fit_r6_bc_epoch`."""

    steps: int
    mean_loss: float
    mean_nll: float
    mean_aux_loss: float
    mean_entropy: float
    min_log_std: float
    last_lr: float
    srank_z: float
    srank_h: float
    group_losses: dict[str, float]


@dataclass(frozen=True)
class CopycatStressReport:
    """Outcome of :func:`run_copycat_stress_test` holding ``prev_executed_action`` fixed."""

    passed: bool
    mean_abs_logp_shift: float
    mean_action_l1_shift: float
    max_head_shift: float
    per_head_shifts: dict[str, float]


def bc_warmup_cosine_lr(step: int, total_steps: int, config: R6BCConfig) -> float:
    """Linear warmup over ``warmup_fraction`` followed by cosine decay to ``lr_min``."""
    if step < 0 or total_steps <= 0:
        raise ValueError(f"invalid step={step} / total_steps={total_steps}")
    warmup_steps = (
        max(1, round(config.warmup_fraction * total_steps))
        if config.warmup_fraction > 0.0
        else 0
    )
    if warmup_steps > 0 and step < warmup_steps:
        frac = float(step + 1) / float(warmup_steps)
        return float(config.lr_min + (config.lr_peak - config.lr_min) * frac)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(config.lr_min + (config.lr_peak - config.lr_min) * cosine)


def enforce_actor_log_std_floor(actor: ElderActorV2, log_std_floor: float) -> float:
    """Clamp continuous/ALN log-std bias parameters to ``>= log_std_floor`` and report minimum."""
    min_bias = float("inf")
    with torch.no_grad():
        for linear in (
            actor.heads.spec_head,
            actor.heads.act_head,
            actor.heads.tv_head,
            actor.heads.log_gaussian_head,
        ):
            if linear.bias is not None:
                # Odd channels (1, 3, 5, ...) parameterize log_std in ElderActionDecoderV2.
                linear.bias[1::2].clamp_(min=log_std_floor)
                min_bias = min(min_bias, float(linear.bias[1::2].min().item()))
    return min_bias if math.isfinite(min_bias) else log_std_floor


def _compute_log_std_floor_penalty(
    actor: ElderActorV2,
    log_std_floor: float,
) -> tuple[torch.Tensor, float]:
    """Differentiable barrier penalizing any log_std head bias drifting below ``log_std_floor``."""
    penalties: list[torch.Tensor] = []
    min_val = float("inf")
    for linear, lo, hi in (
        (actor.heads.spec_head, ALN_LOG_STD_MIN, ALN_LOG_STD_MAX),
        (actor.heads.act_head, ALN_LOG_STD_MIN, ALN_LOG_STD_MAX),
        (actor.heads.tv_head, LOG_GAUSSIAN_LOG_STD_MIN, LOG_GAUSSIAN_LOG_STD_MAX),
        (actor.heads.log_gaussian_head, LOG_GAUSSIAN_LOG_STD_MIN, LOG_GAUSSIAN_LOG_STD_MAX),
    ):
        if linear.bias is not None:
            clamped = linear.bias[1::2].clamp(lo, hi)
            min_val = min(min_val, float(clamped.detach().min().item()))
            penalties.append(F.relu(log_std_floor - clamped).pow(2).mean())
    if not penalties:
        zero = torch.zeros((), dtype=torch.float32)
        return zero, log_std_floor
    return torch.stack(penalties).mean(), min_val


def compute_r6_bc_loss(
    actor: ElderActorV2,
    batch: R6BCBatch,
    config: R6BCConfig | None = None,
    *,
    group_weights: Mapping[str, float] | None = None,
    return_telemetry: bool = False,
) -> R6BCLossResult:
    """Compute P1 recurrent BC / DAgger loss over contiguous sequence chunks.

    Enforces:
    - Sealed confirmation seed refusal (``3000-3059``) via ``protocol.scan``.
    - Actor batch isolation (no privileged keys).
    - Strict DAgger separation: ``GRU-dt`` consumes ``batch.prev_executed_action_seq``
      with ``action_history_dropout``, while NLL targets ``batch.teacher_actions``.
    - Inactive heads contribute exact ``0.0`` loss; grouped stage balancing honors
      ``gradnorm_hold_below`` and ``inner_role_weight_cap``.
    """
    cfg = R6BCConfig() if config is None else config
    if batch.world_seeds:
        _scan({"world_seeds": list(batch.world_seeds)}, "r6_bc batch")
    assert_actor_batch_isolated(batch.obs_seq)

    out = actor.evaluate_sequence(
        batch.obs_seq,
        batch.obs_masks_seq,
        batch.teacher_actions,
        batch.teacher_latents,
        dt_prev_seq=batch.dt_prev_seq,
        dt_next_seq=batch.dt_next_seq,
        season_phase_seq=batch.season_phase_seq,
        prev_executed_action_seq=batch.prev_executed_action_seq,
        prev_feedback_seq=batch.prev_feedback_seq,
        personality_seq=batch.personality_seq,
        h_init=batch.h_init,
        episode_start=batch.episode_start,
        is_dormant=batch.is_dormant,
        is_zero_time_retry=batch.is_zero_time_retry,
        episodic_buf_init=batch.episodic_buf_init,
        episodic_valid_init=batch.episodic_valid_init,
        action_history_dropout=cfg.action_history_dropout,
        return_telemetry=return_telemetry,
    )

    device = out.total_log_prob.device
    loss_mask = batch.effective_loss_mask().to(device=device)
    active_steps = int(loss_mask.sum().item())

    if batch.role_weights is not None:
        step_w = batch.role_weights.to(device=device, dtype=torch.float32).clamp(
            min=0.0, max=cfg.inner_role_weight_cap
        )
        step_w = torch.where(loss_mask, step_w, torch.zeros_like(step_w))
    else:
        step_w = loss_mask.to(dtype=torch.float32)

    weight_denom = step_w.sum().clamp_min(1.0)

    # Per-head NLL (strictly 0.0 on inactive heads and masked steps)
    per_head_nll_tensors: dict[str, torch.Tensor] = {}
    per_head_nll: dict[str, float] = {}
    for head in ACTION_SCHEMA_13_HEADS:
        hlp = out.head_log_probs[head.name]
        masked_nll = torch.where(loss_mask, -hlp, torch.zeros_like(hlp))
        head_mean = (
            (masked_nll * step_w).sum() / weight_denom
            if active_steps > 0
            else torch.zeros((), dtype=torch.float32, device=device)
        )
        per_head_nll_tensors[head.name] = head_mean
        per_head_nll[head.name] = float(head_mean.detach().double().item())

    # Grouped stage losses & balanced weights honoring gradnorm_hold_below + inner_role_weight_cap
    group_tensors: dict[str, torch.Tensor] = {}
    group_losses: dict[str, float] = {}
    for stage_name, head_names in _STAGE_HEADS.items():
        stage_sum = torch.stack([per_head_nll_tensors[h] for h in head_names]).sum()
        group_tensors[stage_name] = stage_sum
        group_losses[stage_name] = float(stage_sum.detach().double().item())

    resolved_weights: dict[str, float] = {}
    if group_weights is not None:
        for stage_name in _STAGE_HEADS:
            raw_w = float(group_weights.get(stage_name, 1.0))
            if group_losses[stage_name] < cfg.gradnorm_hold_below:
                resolved_weights[stage_name] = 1.0
            else:
                resolved_weights[stage_name] = min(max(raw_w, 0.0), cfg.inner_role_weight_cap)
    else:
        active_vals = [v for v in group_losses.values() if v >= cfg.gradnorm_hold_below]
        ref_scale = (sum(active_vals) / len(active_vals)) if active_vals else 1.0
        for stage_name, val in group_losses.items():
            if val < cfg.gradnorm_hold_below:
                resolved_weights[stage_name] = 1.0
            else:
                balanced = ref_scale / max(val, cfg.gradnorm_hold_below)
                resolved_weights[stage_name] = min(max(balanced, 0.25), cfg.inner_role_weight_cap)

    nll_loss = sum(
        (resolved_weights[s] * group_tensors[s] for s in _STAGE_HEADS),
        torch.zeros((), dtype=torch.float32, device=device),
    )

    # Lightweight actor aux delta_x[32] regression (discarded at inference)
    if batch.aux_delta_targets is not None and active_steps > 0:
        targets = batch.aux_delta_targets.to(device=device, dtype=torch.float32)
        if targets.shape != out.aux_delta.shape:
            raise ValueError(
                f"aux_delta_targets shape {tuple(targets.shape)} != "
                f"actor aux_delta shape {tuple(out.aux_delta.shape)}"
            )
        per_step_aux = F.smooth_l1_loss(out.aux_delta, targets, reduction="none").mean(dim=-1)
        masked_aux = torch.where(loss_mask, per_step_aux, torch.zeros_like(per_step_aux))
        aux_loss = (masked_aux * step_w).sum() / weight_denom
    else:
        aux_loss = torch.zeros((), dtype=torch.float32, device=device)

    log_std_penalty, min_log_std = _compute_log_std_floor_penalty(actor, cfg.log_std_floor)
    log_std_penalty = log_std_penalty.to(device=device)

    total_loss = (
        nll_loss
        + cfg.aux_dynamics_weight * aux_loss
        + cfg.log_std_penalty_weight * log_std_penalty
    )

    masked_ent = torch.where(
        loss_mask, out.total_entropy.detach(), torch.zeros_like(out.total_entropy)
    )
    ent_num = float((masked_ent * step_w).sum().double().item())
    ent_den = float(weight_denom.detach().double().item())
    mean_entropy = ent_num / ent_den if active_steps > 0 else 0.0

    return R6BCLossResult(
        loss=total_loss,
        nll_loss=nll_loss,
        aux_loss=aux_loss,
        log_std_penalty=log_std_penalty,
        group_losses=group_losses,
        group_weights=resolved_weights,
        per_head_nll=per_head_nll,
        active_steps=active_steps,
        mean_entropy=mean_entropy,
        min_log_std=min_log_std,
        actor_output=out,
    )


def fit_r6_bc_epoch(
    actor: ElderActorV2,
    optimizer: torch.optim.Optimizer,
    batches: Sequence[R6BCBatch],
    config: R6BCConfig | None = None,
    *,
    start_step: int = 0,
    total_steps: int | None = None,
) -> R6BCEpochSummary:
    """Run one Stage P1 recurrent BC / DAgger epoch with warmup-cosine AdamW updates."""
    if not batches:
        raise ValueError("fit_r6_bc_epoch requires at least one R6BCBatch")
    cfg = R6BCConfig() if config is None else config
    eff_total = max(start_step + len(batches), 1) if total_steps is None else total_steps

    was_training = actor.training
    actor.train()

    total_loss_sum = 0.0
    nll_sum = 0.0
    aux_sum = 0.0
    ent_sum = 0.0
    min_log_std = float("inf")
    last_lr = cfg.lr_peak
    group_sums = {stage: 0.0 for stage in _STAGE_HEADS}
    z_samples: list[torch.Tensor] = []
    h_samples: list[torch.Tensor] = []

    try:
        for offset, batch in enumerate(batches):
            step = start_step + offset
            last_lr = bc_warmup_cosine_lr(step, eff_total, cfg)
            for group in optimizer.param_groups:
                group["lr"] = last_lr

            optimizer.zero_grad(set_to_none=True)
            res = compute_r6_bc_loss(actor, batch, cfg, return_telemetry=False)
            if not bool(torch.isfinite(res.loss).item()):
                raise FloatingPointError(f"non-finite P1 BC loss at step {step}: {res.loss.item()}")
            res.loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
            optimizer.step()
            clamped_min = enforce_actor_log_std_floor(actor, cfg.log_std_floor)

            total_loss_sum += float(res.loss.detach().double().item())
            nll_sum += float(res.nll_loss.detach().double().item())
            aux_sum += float(res.aux_loss.detach().double().item())
            ent_sum += res.mean_entropy
            min_log_std = min(min_log_std, res.min_log_std, clamped_min)
            for stage, val in res.group_losses.items():
                group_sums[stage] += val

            mask = batch.effective_loss_mask().to(device=res.actor_output.z_seq.device)
            if bool(mask.any().item()):
                z_samples.append(res.actor_output.z_seq.detach()[mask].cpu())
                h_samples.append(res.actor_output.s_seq.detach()[mask].cpu())
    finally:
        actor.train(was_training)

    n = float(len(batches))
    srank_z = (
        compute_effective_rank(torch.cat(z_samples, dim=0)) if z_samples else 1.0
    )
    srank_h = (
        compute_effective_rank(torch.cat(h_samples, dim=0)) if h_samples else 1.0
    )
    return R6BCEpochSummary(
        steps=len(batches),
        mean_loss=total_loss_sum / n,
        mean_nll=nll_sum / n,
        mean_aux_loss=aux_sum / n,
        mean_entropy=ent_sum / n,
        min_log_std=min_log_std,
        last_lr=last_lr,
        srank_z=srank_z,
        srank_h=srank_h,
        group_losses={stage: val / n for stage, val in group_sums.items()},
    )


def run_copycat_stress_test(
    actor: ElderActorV2,
    batch: R6BCBatch,
    *,
    perturb_std: float = 1.0,
    min_mean_logp_shift: float = 1e-4,
    seed: int = 0,
) -> CopycatStressReport:
    """Detect GRU copycat collapse by perturbing ``s_t`` with fixed ``prev_executed_action``."""
    if not math.isfinite(perturb_std) or perturb_std <= 0.0:
        raise ValueError(f"perturb_std must be finite > 0, got {perturb_std!r}")
    if not math.isfinite(min_mean_logp_shift) or min_mean_logp_shift < 0.0:
        raise ValueError(
            f"min_mean_logp_shift must be finite >= 0, got {min_mean_logp_shift!r}"
        )
    if batch.world_seeds:
        _scan({"world_seeds": list(batch.world_seeds)}, "r6_bc copycat_stress_test")
    assert_actor_batch_isolated(batch.obs_seq)

    was_training = actor.training
    actor.eval()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    try:
        with torch.no_grad():
            base_out = actor.evaluate_sequence(
                batch.obs_seq,
                batch.obs_masks_seq,
                batch.teacher_actions,
                batch.teacher_latents,
                dt_prev_seq=batch.dt_prev_seq,
                dt_next_seq=batch.dt_next_seq,
                season_phase_seq=batch.season_phase_seq,
                prev_executed_action_seq=batch.prev_executed_action_seq,
                prev_feedback_seq=batch.prev_feedback_seq,
                personality_seq=batch.personality_seq,
                h_init=batch.h_init,
                episode_start=batch.episode_start,
                is_dormant=batch.is_dormant,
                is_zero_time_retry=batch.is_zero_time_retry,
                episodic_buf_init=batch.episodic_buf_init,
                episodic_valid_init=batch.episodic_valid_init,
                action_history_dropout=0.0,
            )

            perturbed_obs: dict[str, torch.Tensor] = {}
            for key, tensor in batch.obs_seq.items():
                if key.endswith(("_present", "_mask")) or tensor.dtype == torch.bool:
                    perturbed_obs[key] = tensor
                elif torch.is_floating_point(tensor):
                    noise = torch.randn(tensor.shape, generator=gen, dtype=tensor.dtype).to(
                        device=tensor.device
                    )
                    perturbed_obs[key] = tensor + perturb_std * noise
                else:
                    perturbed_obs[key] = tensor

            pert_out = actor.evaluate_sequence(
                perturbed_obs,
                batch.obs_masks_seq,
                batch.teacher_actions,
                batch.teacher_latents,
                dt_prev_seq=batch.dt_prev_seq,
                dt_next_seq=batch.dt_next_seq,
                season_phase_seq=batch.season_phase_seq,
                # Hold prev_executed_action IDENTICALLY FIXED!
                prev_executed_action_seq=batch.prev_executed_action_seq,
                prev_feedback_seq=batch.prev_feedback_seq,
                personality_seq=batch.personality_seq,
                h_init=batch.h_init,
                episode_start=batch.episode_start,
                is_dormant=batch.is_dormant,
                is_zero_time_retry=batch.is_zero_time_retry,
                episodic_buf_init=batch.episodic_buf_init,
                episodic_valid_init=batch.episodic_valid_init,
                action_history_dropout=0.0,
            )

            # Also compare deterministic specialty shares at t=0 under base vs perturbed s_t
            first_obs_base = {k: v[:, 0] for k, v in batch.obs_seq.items()}
            first_obs_pert = {k: v[:, 0] for k, v in perturbed_obs.items()}
            first_masks = {k: v[:, 0] for k, v in batch.obs_masks_seq.items()}
            step_base = actor.sample_step(
                first_obs_base,
                first_masks,
                h_prev=batch.h_init,
                prev_executed_action=batch.prev_executed_action_seq[:, 0],
                prev_feedback=batch.prev_feedback_seq[:, 0],
                dt_prev=batch.dt_prev_seq[:, 0],
                dt_next=batch.dt_next_seq[:, 0],
                season_phase=batch.season_phase_seq[:, 0],
                personality=None if batch.personality_seq is None else batch.personality_seq[:, 0],
                episode_start=None if batch.episode_start is None else batch.episode_start[:, 0],
                episodic_memory=batch.episodic_buf_init,
                episodic_valid_mask=batch.episodic_valid_init,
                deterministic=True,
            )
            step_pert = actor.sample_step(
                first_obs_pert,
                first_masks,
                h_prev=batch.h_init,
                prev_executed_action=batch.prev_executed_action_seq[:, 0],
                prev_feedback=batch.prev_feedback_seq[:, 0],
                dt_prev=batch.dt_prev_seq[:, 0],
                dt_next=batch.dt_next_seq[:, 0],
                season_phase=batch.season_phase_seq[:, 0],
                personality=None if batch.personality_seq is None else batch.personality_seq[:, 0],
                episode_start=None if batch.episode_start is None else batch.episode_start[:, 0],
                episodic_memory=batch.episodic_buf_init,
                episodic_valid_mask=batch.episodic_valid_init,
                deterministic=True,
            )
            action_l1 = float(
                (
                    step_base.sample.labor_specialty_allocation
                    - step_pert.sample.labor_specialty_allocation
                )
                .abs()
                .double()
                .mean()
                .item()
            )
    finally:
        actor.train(was_training)

    mask = batch.effective_loss_mask().to(device=base_out.total_log_prob.device)
    if not bool(mask.any().item()):
        return CopycatStressReport(
            passed=False,
            mean_abs_logp_shift=0.0,
            mean_action_l1_shift=action_l1,
            max_head_shift=0.0,
            per_head_shifts={},
        )

    total_shift = float(
        (base_out.total_log_prob - pert_out.total_log_prob)[mask].abs().double().mean().item()
    )
    per_head_shifts: dict[str, float] = {}
    for head in ACTION_SCHEMA_13_HEADS:
        diff = (base_out.head_log_probs[head.name] - pert_out.head_log_probs[head.name])[mask]
        per_head_shifts[head.name] = float(diff.abs().double().mean().item())
    max_shift = max(per_head_shifts.values()) if per_head_shifts else 0.0

    return CopycatStressReport(
        passed=(total_shift >= min_mean_logp_shift),
        mean_abs_logp_shift=total_shift,
        mean_action_l1_shift=action_l1,
        max_head_shift=max_shift,
        per_head_shifts=per_head_shifts,
    )


__all__ = [
    "CopycatStressReport",
    "R6BCBatch",
    "R6BCConfig",
    "R6BCEpochSummary",
    "R6BCLossResult",
    "bc_warmup_cosine_lr",
    "compute_r6_bc_loss",
    "enforce_actor_log_std_floor",
    "fit_r6_bc_epoch",
    "run_copycat_stress_test",
]
