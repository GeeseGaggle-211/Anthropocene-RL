"""End-to-end Round 6 P0-P4 orchestrator, checkpoint composition, and head tempering.

Implements the Stage P0-P4 lifecycle from ``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md``
(§7.4-7.5, ``IF-8``) while strictly enforcing ``AGENTS.md`` sampling and seed guards:

- :func:`compose_r6_checkpoint`: validates model/support/normalizer consistency,
  scans metadata and fitting worlds against sealed confirmation seeds ``3000-3059``,
  and initializes a clean 3-group ``("encoder", "gru", "heads")`` actor ``AdamW`` state.
- :func:`temper_r6_actor_heads` & :func:`temper_beta_concentrations`: applies Beta
  concentration tempering ``alpha' = 1 + (alpha - 1) / T, beta' = 1 + (beta - 1) / T``
  and categorical logit scaling ``logits / T`` in-place while preserving exact
  3-group optimizer parameter layouts.
- :func:`run_p3_critic_warmup_gate`: freezes ``ElderActorV2`` (asserting bitwise
  ``torch.equal`` across every parameter) and calibrates all 4 critic heads
  (``qol``, ``pop``, ``feas``, ``guard``) before P4 actor step 0.
- :func:`run_r6_local_diagnostic_pipeline`: enforces ``AGENTS.md`` (at most 3 seeds
  locally; hard refusal of sealed ``3000-3059`` and reserved ``90154-90159`` worlds)
  and runs a complete smoke/diagnostic ``P0 -> P1 -> P2 -> P3 -> P4`` progression
  returning a strict JSON-serializable report.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

import numpy as np
import torch
import torch.nn.functional as F

from anthropocene_rl.autonomous_v7.labor_worlds import require_training_worlds
from anthropocene_rl.autonomous_v7.protocol import scan as _raw_scan
from anthropocene_rl.r6.r6_a_fit import (
    PairedBranchAdvantageSample,
    R6AFitConfig,
    fit_r6_advantage_wp_c_stage2,
)
from anthropocene_rl.r6.r6_action_codec import (
    ACTION_SCHEMA_13_HEADS,
    ActionSchema13Sample,
    build_entity_action_annotations,
)
from anthropocene_rl.r6.r6_actor_optim import (
    ACTOR_PARAM_GROUPS,
    R6ActorOptimConfig,
    build_r6_actor_optimizer,
)
from anthropocene_rl.r6.r6_bc import (
    R6BCBatch,
    R6BCConfig,
    fit_r6_bc_epoch,
    run_copycat_stress_test,
)
from anthropocene_rl.r6.r6_branches import (
    BranchSimStep,
    RecurrentBranchFork,
    RecurrentBranchRunner,
    RecurrentContinuationFn,
    run_paired_recurrent_branches,
)
from anthropocene_rl.r6.r6_contracts import (
    ACTIVITY_FEATURE_WIDTH,
    ACTIVITY_ROWS,
    CORE_WIDTH,
    RESOURCE_ROWS,
    ROLE_ROWS,
    SPECIALTY_ROWS,
    TRADE_GROUP_ROWS,
)
from anthropocene_rl.r6.r6_memory import (
    DEFAULT_PREV_ACTION_DIM,
    DEFAULT_PREV_FEEDBACK_DIM,
    DormantDecayRates,
    ElderMemorySpec,
    ElderMemoryState,
    RecurrentStateTable,
    advance_episodic_ring_buffer,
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
from anthropocene_rl.r6.r6_normalizer import FeatureSpec, R6FeatureNormalizer
from anthropocene_rl.r6.r6_ppo import (
    QPropStagePayload,
    R6AttemptPolicyBatch,
    R6PPOConfig,
    update_r6_policy,
)
from anthropocene_rl.r6.r6_privileged import PRIVILEGED_LAYOUT_V2
from anthropocene_rl.r6.r6_returns import (
    SymlogHLGaussSupport,
    compute_continuous_gae,
    hl_gauss_boundary_mass,
    hl_gauss_expected_value,
    hl_gauss_loss,
)
from anthropocene_rl.r6.r6_stability import R6StabilityMonitor, R6TripwireThresholds

_scan: Final[Callable[[Any, str], None]] = cast(Callable[[Any, str], None], _raw_scan)

R6_CHECKPOINT_SCHEMA: Final[str] = "elder-r6-checkpoint-v1"
MAX_LOCAL_DIAGNOSTIC_SEEDS: Final[int] = 3


def _guard_seeds_and_worlds(
    seeds: Sequence[int],
    worlds: Sequence[int],
    *,
    context: str,
    max_local_seeds: int | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if isinstance(seeds, (str, bytes)) or not seeds:
        raise ValueError(f"{context}: seeds must be a non-empty sequence of ints")
    if isinstance(worlds, (str, bytes)) or not worlds:
        raise ValueError(f"{context}: worlds must be a non-empty sequence of ints")
    seed_list: list[int] = []
    for s in seeds:
        if isinstance(s, bool) or not isinstance(s, int):
            raise ValueError(f"{context}: seed must be int, got {s!r}")
        seed_list.append(int(s))
    world_list: list[int] = []
    for w in worlds:
        if isinstance(w, bool) or not isinstance(w, int):
            raise ValueError(f"{context}: world must be int, got {w!r}")
        world_list.append(int(w))
    if max_local_seeds is not None and len(seed_list) > max_local_seeds:
        raise ValueError(
            f"{context}: local diagnostic pipeline allows at most {max_local_seeds} seeds "
            f"per AGENTS.md, got {len(seed_list)}"
        )
    # Refuse sealed confirmation seeds 3000-3059 in both optimizer seeds and world IDs.
    _scan({"seeds": seed_list, "world_seeds": world_list}, context)
    # Refuse reserved held-out test worlds 90154-90159.
    require_training_worlds(world_list, context)
    return tuple(seed_list), tuple(world_list)


def compose_r6_checkpoint(
    actor: ElderActorV2,
    task_critic: ElderTaskCriticV2,
    cost_critics: ElderCostCriticsV2,
    advantage_head: ElderActionAdvantageV2,
    normalizer: R6FeatureNormalizer,
    qol_support: SymlogHLGaussSupport,
    pop_support: SymlogHLGaussSupport,
    config: R6ModelConfig | Mapping[str, Any],
    *,
    actor_optim_config: R6ActorOptimConfig | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compose and validate a unified Round-6 checkpoint with clean 3-group actor AdamW state."""
    model_cfg = config if isinstance(config, R6ModelConfig) else R6ModelConfig.from_dict(config)
    for name, module in (
        ("actor", actor),
        ("task_critic", task_critic),
        ("cost_critics", cost_critics),
        ("advantage_head", advantage_head),
    ):
        if module.config != model_cfg:
            raise ValueError(f"{name}.config differs from declared checkpoint R6ModelConfig")
    if qol_support.num_bins != model_cfg.hl_gauss_bins:
        raise ValueError(
            f"qol_support.num_bins ({qol_support.num_bins}) != "
            f"hl_gauss_bins ({model_cfg.hl_gauss_bins})"
        )
    if pop_support.num_bins != model_cfg.hl_gauss_bins:
        raise ValueError(
            f"pop_support.num_bins ({pop_support.num_bins}) != "
            f"hl_gauss_bins ({model_cfg.hl_gauss_bins})"
        )

    meta_dict: dict[str, Any] = {} if metadata is None else dict(metadata)
    _scan(meta_dict, "compose_r6_checkpoint metadata")
    if normalizer.manifest.fit_worlds:
        _scan(
            {"world_seeds": list(normalizer.manifest.fit_worlds)},
            "compose_r6_checkpoint normalizer",
        )
        require_training_worlds(list(normalizer.manifest.fit_worlds), "compose_r6_checkpoint")

    opt_cfg = R6ActorOptimConfig() if actor_optim_config is None else actor_optim_config
    clean_actor_opt = build_r6_actor_optimizer(actor, opt_cfg)

    return {
        "schema": R6_CHECKPOINT_SCHEMA,
        "model_config": model_cfg.to_dict(),
        "actor": {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()},
        "task_critic": {k: v.detach().cpu().clone() for k, v in task_critic.state_dict().items()},
        "cost_critics": {k: v.detach().cpu().clone() for k, v in cost_critics.state_dict().items()},
        "advantage_head": {
            k: v.detach().cpu().clone() for k, v in advantage_head.state_dict().items()
        },
        "normalizer": normalizer.to_state_dict(),
        "qol_support": qol_support.to_dict(),
        "pop_support": pop_support.to_dict(),
        "actor_optim_config": opt_cfg.to_dict(),
        "actor_optimizer": clean_actor_opt.state_dict(),
        "actor_param_groups": list(ACTOR_PARAM_GROUPS),
        "metadata": meta_dict,
    }


def temper_beta_concentrations(
    alpha: torch.Tensor,
    beta: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact Beta concentration tempering ``alpha' = 1 + (alpha - 1) / T``."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite > 0, got {temperature!r}")
    if temperature == 1.0:
        return alpha.clone(), beta.clone()
    inv_t = 1.0 / float(temperature)
    return 1.0 + (alpha - 1.0) * inv_t, 1.0 + (beta - 1.0) * inv_t


def _inv_softplus(y: torch.Tensor) -> torch.Tensor:
    y64 = y.to(dtype=torch.float64).clamp_min(1e-7)
    # Numerically stable inverse of softplus: log(expm1(y)) for small y, y + log(-expm1(-y)) large.
    large = y64 > 20.0
    small_val = torch.log(torch.expm1(y64.clamp_max(20.0)))
    large_val = y64 + torch.log(-torch.expm1(-y64.clamp_min(20.0)))
    return torch.where(large, large_val, small_val).to(dtype=y.dtype)


def temper_r6_actor_heads(
    actor: ElderActorV2,
    temperature: float,
    *,
    temper_categoricals: bool = True,
    temper_betas: bool = True,
) -> dict[str, Any]:
    """Temper categorical logits and Beta concentrations in-place while preserving optimizer layout.

    - Categorical heads (``stage1_head``, ``species_head``, ``trade_gate_head``, and
      Stage-2 QK-Norm pointer ``q_norm`` scales): scales weights/biases (or ``q_norm.weight``)
      by ``1 / temperature`` so pointer and categorical logits divide cleanly by ``temperature``.
    - Beta heads (``beta_head``): scales weight by ``1 / temperature`` and maps bias via
      ``inv_softplus(softplus(bias) / temperature)`` so ``alpha' = 1 + (alpha - 1) / T``
      and ``beta' = 1 + (beta - 1) / T`` cleanly converge toward ``Uniform(0, 1)``.
    """
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite > 0, got {temperature!r}")

    tempered_modules: list[str] = []
    if temperature == 1.0:
        return {
            "temperature": 1.0,
            "tempered_modules": tempered_modules,
            "temper_categoricals": temper_categoricals,
            "temper_betas": temper_betas,
        }

    inv_t = 1.0 / float(temperature)
    with torch.no_grad():
        if temper_categoricals:
            for mod_name, linear in (
                ("heads.stage1_head", actor.heads.stage1_head),
                ("heads.species_head", actor.heads.species_head),
                ("heads.trade_gate_head", actor.heads.trade_gate_head),
            ):
                linear.weight.mul_(inv_t)
                if linear.bias is not None:
                    linear.bias.mul_(inv_t)
                tempered_modules.append(mod_name)
            for ptr_name, ptr_mod in actor.heads.pointers.items():
                # Pointer queries pass through RMSNorm (q_norm) before dot-product with keys,
                # so scaling q_norm.weight scales the resulting pointer logits by exact 1 / T.
                q_norm = ptr_mod.q_norm
                assert isinstance(q_norm, torch.nn.Module)
                q_norm_weight = q_norm.weight
                assert isinstance(q_norm_weight, torch.Tensor)
                q_norm_weight.mul_(inv_t)
                tempered_modules.append(f"heads.pointers.{ptr_name}.q_norm")

        if temper_betas:
            beta_lin = actor.heads.beta_head
            beta_lin.weight.mul_(inv_t)
            if beta_lin.bias is not None:
                excess = F.softplus(beta_lin.bias.to(dtype=torch.float64)) * inv_t
                beta_lin.bias.copy_(_inv_softplus(excess).to(dtype=beta_lin.bias.dtype))
            tempered_modules.append("heads.beta_head")

    return {
        "temperature": float(temperature),
        "tempered_modules": tempered_modules,
        "temper_categoricals": temper_categoricals,
        "temper_betas": temper_betas,
    }


@dataclass(frozen=True)
class P3CriticWarmupBatch:
    """Contiguous sequence batch for Stage P3 frozen-actor critic warmup."""

    obs_seq: Mapping[str, torch.Tensor]
    dt_prev_seq: torch.Tensor
    dt_next_seq: torch.Tensor
    season_phase_seq: torch.Tensor
    prev_executed_action_seq: torch.Tensor
    prev_feedback_seq: torch.Tensor
    valid_mask: torch.Tensor
    qol_targets: torch.Tensor
    pop_targets: torch.Tensor
    feas_targets: torch.Tensor
    guard_targets: torch.Tensor
    personality_seq: torch.Tensor | None = None
    burn_in_mask: torch.Tensor | None = None
    episode_start: torch.Tensor | None = None
    is_dormant: torch.Tensor | None = None
    is_zero_time_retry: torch.Tensor | None = None
    episodic_buf_init_task: torch.Tensor | None = None
    episodic_valid_init_task: torch.Tensor | None = None
    world_seeds: tuple[int, ...] = ()

    def effective_mask(self) -> torch.Tensor:
        mask = self.valid_mask.to(dtype=torch.bool)
        if self.burn_in_mask is not None:
            mask = mask & (~self.burn_in_mask.to(device=mask.device, dtype=torch.bool))
        if self.is_dormant is not None:
            mask = mask & (~self.is_dormant.to(device=mask.device, dtype=torch.bool))
        return mask


@dataclass(frozen=True)
class P3WarmupGateResult:
    """Outcome of Stage P3 frozen-actor critic warmup calibration gate."""

    passed: bool
    steps_run: int
    head_mae: dict[str, float]
    thresholds: dict[str, float]
    hl_gauss_boundary_mass: float
    actor_unchanged: bool


def run_p3_critic_warmup_gate(
    actor: ElderActorV2,
    task_critic: ElderTaskCriticV2,
    cost_critics: ElderCostCriticsV2,
    qol_support: SymlogHLGaussSupport,
    pop_support: SymlogHLGaussSupport,
    batches: Sequence[P3CriticWarmupBatch],
    *,
    max_steps: int = 8,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    max_grad_norm: float = 1.0,
    mae_thresholds: Mapping[str, float] | None = None,
) -> P3WarmupGateResult:
    """Freeze ``actor`` (verified bitwise unchanged) and calibrate all 4 critic heads before P4."""
    if not batches:
        raise ValueError("run_p3_critic_warmup_gate requires at least one P3CriticWarmupBatch")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError(f"max_steps must be int >= 1, got {max_steps!r}")

    for b in batches:
        if b.world_seeds:
            _scan({"world_seeds": list(b.world_seeds)}, "p3_critic_warmup batch")

    default_thresh = {"qol": 5.0, "pop": 5.0, "feas": 0.5, "guard": 0.5}
    thresholds = dict(default_thresh)
    if mae_thresholds is not None:
        thresholds.update({str(k): float(v) for k, v in mae_thresholds.items()})

    # Freeze actor and snapshot EVERY state tensor (parameters + buffers) for bitwise verification.
    actor_orig_req_grad = {name: p.requires_grad for name, p in actor.named_parameters()}
    actor_orig_state = {name: v.detach().clone() for name, v in actor.state_dict().items()}
    for param in actor.parameters():
        param.requires_grad_(False)

    critic_params = [*task_critic.parameters(), *cost_critics.parameters()]
    critic_opt = torch.optim.AdamW(critic_params, lr=lr, weight_decay=weight_decay)

    task_was_training = task_critic.training
    cost_was_training = cost_critics.training
    task_critic.train()
    cost_critics.train()

    def _evaluate_post_step() -> tuple[dict[str, float], float]:
        task_critic.eval()
        cost_critics.eval()
        err_sums = {"qol": 0.0, "pop": 0.0, "feas": 0.0, "guard": 0.0}
        count = 0
        bm_qol_sum = 0.0
        bm_pop_sum = 0.0
        try:
            with torch.no_grad():
                for eval_batch in batches:
                    eval_mask = eval_batch.effective_mask()
                    n_valid = int(eval_mask.sum().item())
                    if n_valid == 0:
                        continue
                    et_out = task_critic.forward_sequence(
                        eval_batch.obs_seq,
                        dt_prev_seq=eval_batch.dt_prev_seq,
                        dt_next_seq=eval_batch.dt_next_seq,
                        season_phase_seq=eval_batch.season_phase_seq,
                        prev_executed_action_seq=eval_batch.prev_executed_action_seq,
                        prev_feedback_seq=eval_batch.prev_feedback_seq,
                        personality_seq=eval_batch.personality_seq,
                        episode_start=eval_batch.episode_start,
                        is_dormant=eval_batch.is_dormant,
                        is_zero_time_retry=eval_batch.is_zero_time_retry,
                        episodic_buf_init=eval_batch.episodic_buf_init_task,
                        episodic_valid_init=eval_batch.episodic_valid_init_task,
                    )
                    ec_out = cost_critics.forward_sequence(
                        eval_batch.obs_seq,
                        dt_prev_seq=eval_batch.dt_prev_seq,
                        dt_next_seq=eval_batch.dt_next_seq,
                        season_phase_seq=eval_batch.season_phase_seq,
                        prev_executed_action_seq=eval_batch.prev_executed_action_seq,
                        prev_feedback_seq=eval_batch.prev_feedback_seq,
                        personality_seq=eval_batch.personality_seq,
                        episode_start=eval_batch.episode_start,
                        is_dormant=eval_batch.is_dormant,
                        is_zero_time_retry=eval_batch.is_zero_time_retry,
                    )
                    pred_qol = hl_gauss_expected_value(
                        et_out.qol_logits[eval_mask], qol_support, from_logits=True
                    )
                    pred_pop = hl_gauss_expected_value(
                        et_out.pop_logits[eval_mask], pop_support, from_logits=True
                    )
                    err_sums["qol"] += float(
                        (pred_qol - eval_batch.qol_targets[eval_mask]).abs().double().sum().item()
                    )
                    err_sums["pop"] += float(
                        (pred_pop - eval_batch.pop_targets[eval_mask]).abs().double().sum().item()
                    )
                    err_sums["feas"] += float(
                        (ec_out.feasibility[eval_mask] - eval_batch.feas_targets[eval_mask])
                        .abs()
                        .double()
                        .sum()
                        .item()
                    )
                    err_sums["guard"] += float(
                        (ec_out.settlement_guard[eval_mask] - eval_batch.guard_targets[eval_mask])
                        .abs()
                        .double()
                        .sum()
                        .item()
                    )
                    bm_qol_sum += float(
                        hl_gauss_boundary_mass(
                            et_out.qol_logits[eval_mask], from_logits=True, reduction="none"
                        )
                        .double()
                        .sum()
                        .item()
                    )
                    bm_pop_sum += float(
                        hl_gauss_boundary_mass(
                            et_out.pop_logits[eval_mask], from_logits=True, reduction="none"
                        )
                        .double()
                        .sum()
                        .item()
                    )
                    count += n_valid
        finally:
            task_critic.train()
            cost_critics.train()
        if count == 0:
            return {k: float("inf") for k in err_sums}, 0.0
        denom = float(count)
        return {k: v / denom for k, v in err_sums.items()}, max(
            bm_qol_sum / denom, bm_pop_sum / denom
        )

    steps_run = 0
    head_mae: dict[str, float] = {
        "qol": float("inf"),
        "pop": float("inf"),
        "feas": float("inf"),
        "guard": float("inf"),
    }
    boundary_mass = 0.0
    passed = False

    try:
        for step in range(max_steps):
            batch = batches[step % len(batches)]
            mask = batch.effective_mask()
            if not bool(mask.any().item()):
                continue

            critic_opt.zero_grad(set_to_none=True)
            t_out = task_critic.forward_sequence(
                batch.obs_seq,
                dt_prev_seq=batch.dt_prev_seq,
                dt_next_seq=batch.dt_next_seq,
                season_phase_seq=batch.season_phase_seq,
                prev_executed_action_seq=batch.prev_executed_action_seq,
                prev_feedback_seq=batch.prev_feedback_seq,
                personality_seq=batch.personality_seq,
                episode_start=batch.episode_start,
                is_dormant=batch.is_dormant,
                is_zero_time_retry=batch.is_zero_time_retry,
                episodic_buf_init=batch.episodic_buf_init_task,
                episodic_valid_init=batch.episodic_valid_init_task,
            )
            c_out = cost_critics.forward_sequence(
                batch.obs_seq,
                dt_prev_seq=batch.dt_prev_seq,
                dt_next_seq=batch.dt_next_seq,
                season_phase_seq=batch.season_phase_seq,
                prev_executed_action_seq=batch.prev_executed_action_seq,
                prev_feedback_seq=batch.prev_feedback_seq,
                personality_seq=batch.personality_seq,
                episode_start=batch.episode_start,
                is_dormant=batch.is_dormant,
                is_zero_time_retry=batch.is_zero_time_retry,
            )

            loss_qol = hl_gauss_loss(t_out.qol_logits[mask], batch.qol_targets[mask], qol_support)
            loss_pop = hl_gauss_loss(t_out.pop_logits[mask], batch.pop_targets[mask], pop_support)
            loss_feas = F.smooth_l1_loss(c_out.feasibility[mask], batch.feas_targets[mask])
            loss_guard = F.smooth_l1_loss(c_out.settlement_guard[mask], batch.guard_targets[mask])

            total_loss = loss_qol + loss_pop + loss_feas + loss_guard
            total_loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(critic_params, max_grad_norm)
            critic_opt.step()
            steps_run = step + 1

            head_mae, boundary_mass = _evaluate_post_step()
            passed = all(head_mae[h] <= thresholds[h] for h in ("qol", "pop", "feas", "guard"))
            if passed:
                break
    finally:
        for name, param in actor.named_parameters():
            param.requires_grad_(actor_orig_req_grad[name])
        task_critic.train(task_was_training)
        cost_critics.train(cost_was_training)

    # Assert exact bitwise actor immutability across all parameters and buffers.
    for name, tensor in actor.state_dict().items():
        if not torch.equal(tensor.detach(), actor_orig_state[name]):
            raise AssertionError(f"P3 critic warmup unexpectedly mutated actor state {name!r}")

    return P3WarmupGateResult(
        passed=passed,
        steps_run=steps_run,
        head_mae=head_mae,
        thresholds=thresholds,
        hl_gauss_boundary_mass=boundary_mass,
        actor_unchanged=True,
    )


# ---------------------------------------------------------------------------
# Self-Contained P0 -> P4 Local Diagnostic Pipeline (AGENTS.md <= 3 seeds)
# ---------------------------------------------------------------------------


def _make_synthetic_obs_and_masks(
    bsz: int,
    seq_len: int,
    gen: torch.Generator,
    *,
    include_privileged: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    obs: dict[str, torch.Tensor] = {
        "village_core": torch.randn((bsz, seq_len, CORE_WIDTH), generator=gen, dtype=torch.float32)
        * 0.25,
        "specialties": torch.randn(
            (bsz, seq_len, SPECIALTY_ROWS, 36), generator=gen, dtype=torch.float32
        )
        * 0.25,
        "specialties_present": torch.ones((bsz, seq_len, SPECIALTY_ROWS), dtype=torch.bool),
        "activities": torch.randn(
            (bsz, seq_len, ROLE_ROWS, ACTIVITY_ROWS, ACTIVITY_FEATURE_WIDTH),
            generator=gen,
            dtype=torch.float32,
        )
        * 0.25,
        "activities_present": torch.zeros(
            (bsz, seq_len, ROLE_ROWS, ACTIVITY_ROWS), dtype=torch.bool
        ),
        "resources_commodities": torch.randn(
            (bsz, seq_len, RESOURCE_ROWS, 26), generator=gen, dtype=torch.float32
        )
        * 0.25,
        "resources_commodities_present": torch.ones(
            (bsz, seq_len, RESOURCE_ROWS), dtype=torch.bool
        ),
        "trade_groups": torch.randn(
            (bsz, seq_len, TRADE_GROUP_ROWS, 10), generator=gen, dtype=torch.float32
        )
        * 0.25,
        "trade_groups_present": torch.ones((bsz, seq_len, TRADE_GROUP_ROWS), dtype=torch.bool),
    }
    # Activate idle + first 3 activities per role so ALN masks are non-degenerate.
    obs["activities_present"][:, :, :, :4] = True

    if include_privileged:
        for fam in PRIVILEGED_LAYOUT_V2.families:
            obs[f"privileged__{fam.name}"] = (
                torch.randn((bsz, seq_len, fam.rows, fam.width), generator=gen, dtype=torch.float32)
                * 0.2
            )
            obs[f"privileged__{fam.name}_present"] = torch.ones(
                (bsz, seq_len, fam.rows), dtype=torch.bool
            )

    masks: dict[str, torch.Tensor] = {
        "movement_mode_mask": torch.ones((bsz, seq_len, 4), dtype=torch.bool),
        "fission_policy_mask": torch.ones((bsz, seq_len, 3), dtype=torch.bool),
        "civic_enabled": torch.ones((bsz, seq_len), dtype=torch.bool),
        "subsistence_enabled": torch.ones((bsz, seq_len), dtype=torch.bool),
        "pasture_enabled": torch.zeros((bsz, seq_len), dtype=torch.bool),
        "livestock_enabled": torch.zeros((bsz, seq_len), dtype=torch.bool),
        "expeditions_enabled": torch.zeros((bsz, seq_len), dtype=torch.bool),
        "local_site_mask": torch.zeros((bsz, seq_len, 7), dtype=torch.bool),
        "regional_mask": torch.zeros((bsz, seq_len, 12), dtype=torch.bool),
        "weir_target_mask": torch.zeros((bsz, seq_len, 9), dtype=torch.bool),
        "irrigation_target_mask": torch.zeros((bsz, seq_len, 8), dtype=torch.bool),
        "pasture_destination_mask": torch.zeros((bsz, seq_len, 8), dtype=torch.bool),
        "expedition_site_mask": torch.zeros((bsz, seq_len, 12), dtype=torch.bool),
        "livestock_species_mask": torch.zeros((bsz, seq_len, 6), dtype=torch.bool),
        "trade_eligible": torch.ones((bsz, seq_len), dtype=torch.bool),
        "trade_group_mask": torch.ones((bsz, seq_len, TRADE_GROUP_ROWS), dtype=torch.bool),
        "specialty_mask": torch.ones((bsz, seq_len, SPECIALTY_ROWS), dtype=torch.bool),
        "activity_mask": obs["activities_present"].clone(),
        "population": torch.full((bsz, seq_len), 40, dtype=torch.int64),
    }
    masks["local_site_mask"][:, :, :3] = True
    return obs, masks


class _DiagnosticBranchSim:
    """Tiny deterministic simulator used inside the local P4 WP-B smoke check."""

    def __init__(self, world_days: float) -> None:
        self._root_days = world_days
        self._days = world_days
        self._score = 1.0

    def restore(self, sim_fork_handle: Any, *, stream_idx: int) -> BranchSimStep:
        self._days = self._root_days
        self._score = 1.0 + 0.05 * float(stream_idx)
        return BranchSimStep(
            world_days=self._days,
            villages=(),
            observations={0: self._score},
            rewards={},
            active_camp_ids=frozenset({0}),
            dormant_camp_ids=frozenset(),
            dt_prev_years=0.0,
            step_digest="diag-restore",
        )

    def step(
        self, actions: Mapping[int, Any], *, decision_idx: int, stream_idx: int
    ) -> BranchSimStep:
        self._days += 365.0
        self._score += float(actions[0]) + 0.01 * stream_idx
        return BranchSimStep(
            world_days=self._days,
            villages=(
                {
                    "campId": 0,
                    "parentCampId": -1,
                    "isDormant": False,
                    "episodeStart": False,
                    "dtPrevYears": 1.0,
                    "isZeroTimeRetry": False,
                    "terminated": False,
                    "founded": False,
                },
            ),
            observations={0: self._score},
            rewards={0: self._score},
            active_camp_ids=frozenset({0}),
            dormant_camp_ids=frozenset(),
            dt_prev_years=1.0,
            step_digest=f"diag-step-{decision_idx}",
        )


def run_r6_local_diagnostic_pipeline(
    *,
    seeds: Sequence[int] = (0,),
    worlds: Sequence[int] = (90100, 90101),
    model_config: R6ModelConfig | None = None,
    bc_steps: int = 3,
    p3_max_steps: int = 4,
    ppo_epochs: int = 2,
    temperature: float = 1.25,
) -> dict[str, Any]:
    """Run a complete local diagnostic ``P0 -> P1 -> P2 -> P3 -> P4`` pipeline smoke.

    Strictly enforces ``AGENTS.md``:
    - At most 3 seeds locally (diagnostic only; never substitutes for 3x5 VM scaleout).
    - Refuses sealed confirmation seeds ``3000-3059`` and reserved worlds ``90154-90159``.
    """
    seed_tuple, world_tuple = _guard_seeds_and_worlds(
        seeds,
        worlds,
        context="run_r6_local_diagnostic_pipeline",
        max_local_seeds=MAX_LOCAL_DIAGNOSTIC_SEEDS,
    )
    cfg = (
        R6ModelConfig(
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
            hl_gauss_bins=21,
        )
        if model_config is None
        else model_config
    )

    seed_reports: list[dict[str, Any]] = []
    for seed in seed_tuple:
        torch.manual_seed(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed + 17)
        bsz, seq_len = 2, 6

        actor_obs, obs_masks = _make_synthetic_obs_and_masks(
            bsz, seq_len, gen, include_privileged=False
        )
        critic_obs, _ = _make_synthetic_obs_and_masks(
            bsz, seq_len, gen, include_privileged=True
        )
        # Share the exact actor observation tensors inside critic_obs.
        for key, val in actor_obs.items():
            critic_obs[key] = val

        # --- P0: Normalizer fit + dynamic Symlog HL-Gauss supports ---
        core_specs = tuple(FeatureSpec(f"c{i}", "symlog") for i in range(CORE_WIDTH))
        normalizer = R6FeatureNormalizer.fit(
            {"village_core": core_specs},
            {"village_core": actor_obs["village_core"].reshape(-1, CORE_WIDTH).numpy()},
            fit_worlds=world_tuple,
        )
        rail_clip_audit = normalizer.audit_rail_clipping(
            {"village_core": actor_obs["village_core"].reshape(-1, CORE_WIDTH)}
        )
        qol_support = SymlogHLGaussSupport.fit_qol(
            ref_scale=25.0, num_bins=cfg.hl_gauss_bins
        )
        pop_returns = np.array([12.0, 28.0, 45.0, 80.0, 120.0], dtype=np.float64)
        pop_support = SymlogHLGaussSupport.fit_population(
            ref_scale=25.0, train_returns=pop_returns, num_bins=cfg.hl_gauss_bins
        )

        # Instantiate Option C1 models & apply dead-column weight zeroing.
        actor = ElderActorV2(cfg)
        task_critic = ElderTaskCriticV2(cfg)
        cost_critics = ElderCostCriticsV2(cfg)
        advantage_head = ElderActionAdvantageV2(cfg)
        actor.encoder.zero_dead_input_columns(
            {"village_core": normalizer.dead_mask_tensor("village_core")}
        )

        # Build synthetic teacher targets & contiguous step timing (with a dormant step!).
        dt_prev = torch.tensor([[0.0, 1.0, 0.25, 1.0, 5.0, 1.0]] * bsz, dtype=torch.float32)
        dt_next = torch.tensor([[1.0, 0.25, 1.0, 5.0, 1.0, 1.0]] * bsz, dtype=torch.float32)
        season_phase = torch.tensor([[0.0, 0.25, 0.5, 0.75, 0.0, 0.25]] * bsz, dtype=torch.float32)
        prev_exec = torch.randn(
            (bsz, seq_len, DEFAULT_PREV_ACTION_DIM), generator=gen, dtype=torch.float32
        ) * 0.2
        prev_fb = torch.randn(
            (bsz, seq_len, DEFAULT_PREV_FEEDBACK_DIM), generator=gen, dtype=torch.float32
        ) * 0.2
        valid_mask = torch.ones((bsz, seq_len), dtype=torch.bool)
        burn_in_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
        burn_in_mask[:, 0] = False
        episode_start = torch.zeros((bsz, seq_len), dtype=torch.bool)
        episode_start[:, 0] = True
        is_dormant = torch.zeros((bsz, seq_len), dtype=torch.bool)
        is_dormant[1, 3] = True
        is_retry = torch.zeros((bsz, seq_len), dtype=torch.bool)

        # Sample realistic teacher targets & latents from a fixed synthetic teacher.
        with torch.no_grad():
            step_samples: list[ActionSchema13Sample] = []
            step_latents: list[ActionLatents] = []
            h_t = torch.zeros((bsz, cfg.gru_dim), dtype=torch.float32)
            ep_buf_t: torch.Tensor | None = None
            ep_val_t: torch.Tensor | None = None
            for t_idx in range(seq_len):
                s_out = actor.sample_step(
                    {k: v[:, t_idx] for k, v in actor_obs.items()},
                    {k: v[:, t_idx] for k, v in obs_masks.items()},
                    h_prev=h_t,
                    prev_executed_action=prev_exec[:, t_idx],
                    prev_feedback=prev_fb[:, t_idx],
                    dt_prev=dt_prev[:, t_idx],
                    dt_next=dt_next[:, t_idx],
                    season_phase=season_phase[:, t_idx],
                    episode_start=episode_start[:, t_idx],
                    is_dormant=is_dormant[:, t_idx],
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
                    head.name: torch.stack([getattr(s, head.name) for s in step_samples], dim=1)
                    for head in ACTION_SCHEMA_13_HEADS
                }
            )
            teacher_latents = ActionLatents(
                specialty_latent=torch.stack([la.specialty_latent for la in step_latents], dim=1),
                activity_latent=torch.stack([la.activity_latent for la in step_latents], dim=1),
                trade_value_latent=torch.stack(
                    [la.trade_value_latent for la in step_latents], dim=1
                ),
                log_gaussian_latents={
                    k: torch.stack([la.log_gaussian_latents[k] for la in step_latents], dim=1)
                    for k in step_latents[0].log_gaussian_latents
                },
            )

        aux_targets = torch.randn(
            (bsz, seq_len, ACTOR_AUX_DELTA_DIM), generator=gen, dtype=torch.float32
        ) * 0.1
        bc_batch = R6BCBatch(
            obs_seq=actor_obs,
            obs_masks_seq=obs_masks,
            teacher_actions=teacher_actions,
            teacher_latents=teacher_latents,
            dt_prev_seq=dt_prev,
            dt_next_seq=dt_next,
            season_phase_seq=season_phase,
            prev_executed_action_seq=prev_exec,
            prev_feedback_seq=prev_fb,
            valid_mask=valid_mask,
            burn_in_mask=burn_in_mask,
            episode_start=episode_start,
            is_dormant=is_dormant,
            is_zero_time_retry=is_retry,
            aux_delta_targets=aux_targets,
            world_seeds=world_tuple,
        )

        # --- P1: Recurrent BC + Copycat stress test ---
        bc_cfg = R6BCConfig(lr_peak=1e-3, lr_min=1e-4)
        bc_opt = torch.optim.AdamW(actor.parameters(), lr=bc_cfg.lr_peak, weight_decay=1e-4)
        bc_summary = fit_r6_bc_epoch(actor, bc_opt, [bc_batch] * bc_steps, bc_cfg)
        copycat_report = run_copycat_stress_test(actor, bc_batch, seed=seed)

        # Freeze a BC reference actor for P4 reverse-KL anchor.
        bc_ref_actor = copy.deepcopy(actor)
        for p in bc_ref_actor.parameters():
            p.requires_grad_(False)

        # --- P2: Recurrent Privileged v2 V-fit + Stage-1 AdvantageV2 fit ---
        qol_targets = torch.full((bsz, seq_len), 18.0, dtype=torch.float32)
        pop_targets = torch.full((bsz, seq_len), 32.0, dtype=torch.float32)
        feas_targets = torch.full((bsz, seq_len), 0.1, dtype=torch.float32)
        guard_targets = torch.full((bsz, seq_len), 0.05, dtype=torch.float32)
        dyn_cont_tgt = torch.zeros((bsz, seq_len, AUX_DYNAMICS_CONT_DIM), dtype=torch.float32)
        dyn_ev_tgt = torch.zeros((bsz, seq_len, AUX_DYNAMICS_EVENT_DIM), dtype=torch.float32)

        p2_opt = torch.optim.AdamW(
            [*task_critic.parameters(), *cost_critics.parameters()], lr=5e-4
        )
        p2_mask = valid_mask & (~is_dormant)
        t_out = task_critic.forward_sequence(
            critic_obs,
            dt_prev_seq=dt_prev,
            dt_next_seq=dt_next,
            season_phase_seq=season_phase,
            prev_executed_action_seq=prev_exec,
            prev_feedback_seq=prev_fb,
            episode_start=episode_start,
            is_dormant=is_dormant,
            executed_action_summary_seq=prev_exec,
        )
        c_out = cost_critics.forward_sequence(
            critic_obs,
            dt_prev_seq=dt_prev,
            dt_next_seq=dt_next,
            season_phase_seq=season_phase,
            prev_executed_action_seq=prev_exec,
            prev_feedback_seq=prev_fb,
            episode_start=episode_start,
            is_dormant=is_dormant,
        )
        assert t_out.aux_dynamics_cont is not None and t_out.aux_dynamics_events is not None
        p2_loss = (
            hl_gauss_loss(t_out.qol_logits[p2_mask], qol_targets[p2_mask], qol_support)
            + hl_gauss_loss(t_out.pop_logits[p2_mask], pop_targets[p2_mask], pop_support)
            + F.smooth_l1_loss(c_out.feasibility[p2_mask], feas_targets[p2_mask])
            + F.smooth_l1_loss(c_out.settlement_guard[p2_mask], guard_targets[p2_mask])
            + 0.25
            * (
                F.smooth_l1_loss(t_out.aux_dynamics_cont[p2_mask], dyn_cont_tgt[p2_mask])
                + F.binary_cross_entropy_with_logits(
                    t_out.aux_dynamics_events[p2_mask], dyn_ev_tgt[p2_mask]
                )
            )
        )
        p2_opt.zero_grad(set_to_none=True)
        p2_loss.backward()  # type: ignore[no-untyped-call]
        p2_opt.step()

        # Stage-1 A-fit step on detached critic tokens.
        a_opt = torch.optim.AdamW(advantage_head.parameters(), lr=3e-4)
        with torch.no_grad():
            step0_critic = task_critic.forward_step(
                {k: v[:, 0] for k, v in critic_obs.items()},
                dt_prev=dt_prev[:, 0],
                dt_next=dt_next[:, 0],
                season_phase=season_phase[:, 0],
            )
            step0_act = ActionSchema13Sample.from_mapping(
                {h.name: getattr(teacher_actions, h.name)[:, 0] for h in ACTION_SCHEMA_13_HEADS}
            )
            ann = build_entity_action_annotations(
                step0_act, population=torch.full((bsz,), 40.0, dtype=torch.float32)
            )
        adv_preds = advantage_head(step0_critic.encoded, step0_critic.h_next, ann)
        a_loss = F.huber_loss(adv_preds["qol"], torch.ones((bsz,), dtype=torch.float32))
        a_opt.zero_grad(set_to_none=True)
        a_loss.backward()  # type: ignore[no-untyped-call]
        a_opt.step()

        p2_bm = max(
            float(hl_gauss_boundary_mass(t_out.qol_logits[p2_mask], from_logits=True).item()),
            float(hl_gauss_boundary_mass(t_out.pop_logits[p2_mask], from_logits=True).item()),
        )

        # --- P3: Frozen-actor critic warmup gate ---
        p3_batch = P3CriticWarmupBatch(
            obs_seq=critic_obs,
            dt_prev_seq=dt_prev,
            dt_next_seq=dt_next,
            season_phase_seq=season_phase,
            prev_executed_action_seq=prev_exec,
            prev_feedback_seq=prev_fb,
            valid_mask=valid_mask,
            qol_targets=qol_targets,
            pop_targets=pop_targets,
            feas_targets=feas_targets,
            guard_targets=guard_targets,
            episode_start=episode_start,
            is_dormant=is_dormant,
            is_zero_time_retry=is_retry,
            world_seeds=world_tuple,
        )
        p3_res = run_p3_critic_warmup_gate(
            actor,
            task_critic,
            cost_critics,
            qol_support,
            pop_support,
            [p3_batch],
            max_steps=p3_max_steps,
            lr=5e-3,
            mae_thresholds={"qol": 50.0, "pop": 50.0, "feas": 5.0, "guard": 5.0},
        )

        # --- Checkpoint Composition + Optional Head Tempering + P4 PPO + Causal Q-Prop + WP-B ---
        ckpt = compose_r6_checkpoint(
            actor,
            task_critic,
            cost_critics,
            advantage_head,
            normalizer,
            qol_support,
            pop_support,
            cfg,
            metadata={"seed": seed, "worlds": list(world_tuple), "stage": "p3_composed"},
        )
        temper_info = temper_r6_actor_heads(actor, temperature)

        ppo_cfg = R6PPOConfig(
            epochs=ppo_epochs,
            qprop_mode="wp_a1",
            seed=seed,
            actor_optim=R6ActorOptimConfig(encoder_lr=1e-6, gru_lr=1e-5, head_lr=3e-5),
        )
        actor_opt = build_r6_actor_optimizer(actor, ppo_cfg.actor_optim)

        with torch.no_grad():
            beh_out = actor.evaluate_sequence(
                actor_obs,
                obs_masks,
                teacher_actions,
                teacher_latents,
                dt_prev_seq=dt_prev,
                dt_next_seq=dt_next,
                season_phase_seq=season_phase,
                prev_executed_action_seq=prev_exec,
                prev_feedback_seq=prev_fb,
                episode_start=episode_start,
                is_dormant=is_dormant,
                is_zero_time_retry=is_retry,
            )
            gae_res = compute_continuous_gae(
                rewards=torch.full((bsz, seq_len), 0.8, dtype=torch.float32),
                values=torch.full((bsz, seq_len), 10.0, dtype=torch.float32),
                dt_years=dt_next,
                is_dormant=is_dormant,
                terminated=torch.zeros((bsz, seq_len), dtype=torch.bool),
                valid_mask=valid_mask,
                bootstrap_value=torch.full((bsz,), 10.0, dtype=torch.float32),
            )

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
            f_m_all=torch.zeros((bsz, seq_len, 3), dtype=torch.float32),
            legal_mask=obs_masks["fission_policy_mask"],
            stage_log_probs_fn=_fission_log_probs_fn,
        )
        ppo_batch = R6AttemptPolicyBatch(
            obs_seq=actor_obs,
            obs_masks_seq=obs_masks,
            actions_seq=teacher_actions,
            latents_seq=teacher_latents,
            dt_prev_seq=dt_prev,
            dt_next_seq=dt_next,
            season_phase_seq=season_phase,
            prev_executed_action_seq=prev_exec,
            prev_feedback_seq=prev_fb,
            valid_mask=valid_mask,
            burn_in_mask=burn_in_mask,
            is_retry=is_retry,
            is_dormant=is_dormant,
            episode_start=episode_start,
            h_init_actor=torch.zeros((bsz, cfg.gru_dim), dtype=torch.float32),
            h_init_critic=torch.zeros((bsz, cfg.gru_dim), dtype=torch.float32),
            behavior_logp=beh_out.total_log_prob.detach(),
            advantages=gae_res.advantages.detach(),
            returns=gae_res.returns.detach(),
            behavior_head_logp={k: v.detach() for k, v in beh_out.head_log_probs.items()},
            qprop_stage_payloads=(qprop_payload,),
            fixed_audit_chunk_indices=(0, 1),
            world_seeds=world_tuple,
        )

        monitor = R6StabilityMonitor(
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
            stability_monitor=monitor,
            step_idx=0,
            hl_gauss_boundary_mass=p3_res.hl_gauss_boundary_mass,
        )

        # WP-B shared_a paired branch smoke
        mem_spec = ElderMemorySpec(
            actor_h_dim=cfg.gru_dim,
            task_critic_h_dim=cfg.gru_dim,
            cost_critic_h_dim=cfg.cost_gru_dim,
            episodic_window=cfg.episodic_window,
            episodic_dim=cfg.gru_dim,
        )
        mem_table = RecurrentStateTable(mem_spec)
        mem_table.reset_camp(world_tuple[0], "diag", 0, last_days=0.0)
        fork = RecurrentBranchFork(
            fork_id=f"diag-s{seed}",
            sim_fork_handle=0,
            mem_snapshot=mem_table.snapshot(world_tuple[0], "diag"),
            fork_digest=f"sha256:diag-{seed}",
        )

        def _make_diag_policy(val: float) -> RecurrentContinuationFn:
            def _fn(
                decision: int, camp_id: int, obs: Any, state: ElderMemoryState
            ) -> tuple[float, ElderMemoryState]:
                nxt_actor_h = state.actor_h * 0.9 + 0.1 * val
                nxt_tc_h = state.task_critic_h.clone()
                ep_buf_n: torch.Tensor | None = None
                ep_val_n: torch.Tensor | None = None
                tc_ep_buf_n: torch.Tensor | None = None
                tc_ep_val_n: torch.Tensor | None = None
                if (
                    state.episodic_buf is not None
                    and state.episodic_valid is not None
                    and state.task_critic_episodic_buf is not None
                    and state.task_critic_episodic_valid is not None
                ):
                    ep_buf_n, ep_val_n = advance_episodic_ring_buffer(
                        state.episodic_buf, state.episodic_valid, nxt_actor_h
                    )
                    tc_ep_buf_n, tc_ep_val_n = advance_episodic_ring_buffer(
                        state.task_critic_episodic_buf,
                        state.task_critic_episodic_valid,
                        nxt_tc_h,
                    )
                nxt = ElderMemoryState(
                    actor_h=nxt_actor_h,
                    task_critic_h=nxt_tc_h,
                    cost_feas_h=state.cost_feas_h.clone(),
                    cost_guard_h=state.cost_guard_h.clone(),
                    prev_executed_action=state.prev_executed_action.clone(),
                    prev_feedback=state.prev_feedback.clone(),
                    last_days=state.last_days + 365.0,
                    dormant_elapsed_years=0.0,
                    camp_id=state.camp_id,
                    parent_camp_id=state.parent_camp_id,
                    is_dormant=False,
                    episodic_buf=ep_buf_n,
                    episodic_valid=ep_val_n,
                    task_critic_episodic_buf=tc_ep_buf_n,
                    task_critic_episodic_valid=tc_ep_val_n,
                )
                return val, nxt

            return _fn

        branch_runner = RecurrentBranchRunner(
            _DiagnosticBranchSim(0.0),
            mem_spec,
            decay_rates=DormantDecayRates.log_spaced(mem_spec),
        )
        branch_records = run_paired_recurrent_branches(
            branch_runner,
            fork,
            focal_camp_ids=[0],
            continuation_fn=_make_diag_policy(0.5),
            a_first_fns={0: _make_diag_policy(1.0)},
            b_first_fns={0: _make_diag_policy(2.0)},
            k=2,
            streams=(0,),
        )

        # WP-C online Stage-2 A-refit smoke with strict bitwise v_guard
        wpc_action_a = ActionSchema13Sample.from_mapping(
            {h.name: getattr(teacher_actions, h.name)[:1, 0] for h in ACTION_SCHEMA_13_HEADS}
        )
        wpc_action_b = ActionSchema13Sample.from_mapping(
            {h.name: getattr(teacher_actions, h.name)[1:2, 0] for h in ACTION_SCHEMA_13_HEADS}
        )
        wpc_sample = PairedBranchAdvantageSample(
            record=branch_records[0],
            root_obs={k: v[:1, 0] for k, v in critic_obs.items()},
            action_a=wpc_action_a,
            action_b=wpc_action_b,
            population=torch.tensor([40], dtype=torch.int64),
        )
        wpc_opt = torch.optim.AdamW(advantage_head.parameters(), lr=3e-4, weight_decay=1e-4)
        wpc_res = fit_r6_advantage_wp_c_stage2(
            advantage_head,
            task_critic,
            [wpc_sample],
            R6AFitConfig(),
            optimizer=wpc_opt,
            cost_critics=cost_critics,
        )

        stability_status = (
            None if ppo_res.stability_verdict is None else ppo_res.stability_verdict.status
        )
        seed_reports.append(
            {
                "seed": seed,
                "p0": {
                    "rail_clip_audit": rail_clip_audit,
                    "qol_high": qol_support.high,
                    "pop_high": pop_support.high,
                },
                "p1": {
                    "mean_loss": bc_summary.mean_loss,
                    "mean_nll": bc_summary.mean_nll,
                    "min_log_std": bc_summary.min_log_std,
                    "srank_z": bc_summary.srank_z,
                    "srank_h": bc_summary.srank_h,
                    "copycat_passed": copycat_report.passed,
                    "copycat_logp_shift": copycat_report.mean_abs_logp_shift,
                },
                "p2": {
                    "v_loss": float(p2_loss.detach().double().item()),
                    "a_loss": float(a_loss.detach().double().item()),
                    "hl_gauss_boundary_mass": p2_bm,
                },
                "p3": {
                    "passed": p3_res.passed,
                    "steps_run": p3_res.steps_run,
                    "actor_unchanged": p3_res.actor_unchanged,
                    "head_mae": p3_res.head_mae,
                },
                "p4": {
                    "checkpoint_schema": ckpt["schema"],
                    "temperature": temper_info["temperature"],
                    "rolled_back": ppo_res.rolled_back,
                    "rollback_reason": ppo_res.rollback_reason,
                    "audit_kl": ppo_res.audit_kl,
                    "policy_loss": ppo_res.policy_loss,
                    "bc_kl_loss": ppo_res.bc_kl_loss,
                    "epochs_completed": ppo_res.epochs_completed,
                    "stability_status": stability_status,
                    "wpb_records": len(branch_records),
                    "wpb_a_return": branch_records[0].a_return,
                    "wpb_b_return": branch_records[0].b_return,
                    "wpc_v_guard_passed": wpc_res.v_guard_passed,
                    "wpc_total_loss": wpc_res.total_loss,
                },
            }
        )

    report: dict[str, Any] = {
        "schema": "elder-r6-local-diagnostic-report-v1",
        "diagnostic_only": True,
        "seeds": list(seed_tuple),
        "worlds": list(world_tuple),
        "model_config": cfg.to_dict(),
        "runs": seed_reports,
    }
    # Assert strict JSON-serializability (no NaN/Inf/Tensor leakage).
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report


__all__ = [
    "MAX_LOCAL_DIAGNOSTIC_SEEDS",
    "R6_CHECKPOINT_SCHEMA",
    "P3CriticWarmupBatch",
    "P3WarmupGateResult",
    "compose_r6_checkpoint",
    "run_p3_critic_warmup_gate",
    "run_r6_local_diagnostic_pipeline",
    "temper_beta_concentrations",
    "temper_r6_actor_heads",
]
