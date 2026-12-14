"""Tests for Round 6 P1 BC/DAgger, P3 critic warmup, P4 PPO/rollback, tempering, and P0-P4 smoke."""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from anthropocene_rl.autonomous_v7.provenance import ProvenanceError
from anthropocene_rl.r6.r6_action_codec import (
    ACTION_SCHEMA_13_HEADS,
    BETA_LEVER_HEADS,
    ActionSchema13Sample,
    beta_concentration_from_logits,
    masked_beta_log_prob_and_entropy,
)
from anthropocene_rl.r6.r6_actor_optim import (
    ACTOR_PARAM_GROUPS,
    R6ActorOptimConfig,
    adam_steps_taken,
    build_r6_actor_optimizer,
)
from anthropocene_rl.r6.r6_bc import (
    R6BCBatch,
    R6BCConfig,
    compute_r6_bc_loss,
    enforce_actor_log_std_floor,
    fit_r6_bc_epoch,
    run_copycat_stress_test,
)
from anthropocene_rl.r6.r6_contracts import CORE_WIDTH
from anthropocene_rl.r6.r6_memory import DEFAULT_PREV_ACTION_DIM, DEFAULT_PREV_FEEDBACK_DIM
from anthropocene_rl.r6.r6_model import (
    ACTOR_AUX_DELTA_DIM,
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
    compute_nonnegative_k3_kl,
    refresh_chunk_hidden_states,
    update_r6_policy,
)
from anthropocene_rl.r6.r6_returns import SymlogHLGaussSupport
from anthropocene_rl.r6.r6_stability import R6StabilityMonitor, R6TripwireThresholds
from anthropocene_rl.r6.r6_training import (
    R6_CHECKPOINT_SCHEMA,
    P3CriticWarmupBatch,
    _make_synthetic_obs_and_masks,
    compose_r6_checkpoint,
    run_p3_critic_warmup_gate,
    run_r6_local_diagnostic_pipeline,
    temper_beta_concentrations,
    temper_r6_actor_heads,
)


def _tiny_model_config() -> R6ModelConfig:
    return R6ModelConfig(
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


def _build_synthetic_batches(
    actor: ElderActorV2,
    *,
    bsz: int = 2,
    seq_len: int = 5,
    seed: int = 11,
    include_privileged: bool = False,
) -> tuple[R6BCBatch, R6AttemptPolicyBatch, dict[str, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    obs, masks = _make_synthetic_obs_and_masks(bsz, seq_len, gen, include_privileged=False)
    critic_obs, _ = _make_synthetic_obs_and_masks(
        bsz, seq_len, gen, include_privileged=include_privileged
    )
    for k, v in obs.items():
        critic_obs[k] = v

    dt_pattern = [1.0, 0.5, 2.0, 1.0, 0.25]
    dt_next_row = [dt_pattern[t % len(dt_pattern)] for t in range(seq_len)]
    dt_prev_row = [0.0, *dt_next_row[:-1]]
    season_row = [(0.25 * t) % 1.0 for t in range(seq_len)]
    dt_prev = torch.tensor([dt_prev_row] * bsz, dtype=torch.float32)
    dt_next = torch.tensor([dt_next_row] * bsz, dtype=torch.float32)
    season_phase = torch.tensor([season_row] * bsz, dtype=torch.float32)
    prev_exec = torch.randn(
        (bsz, seq_len, DEFAULT_PREV_ACTION_DIM), generator=gen, dtype=torch.float32
    ) * 0.3
    prev_fb = torch.randn(
        (bsz, seq_len, DEFAULT_PREV_FEEDBACK_DIM), generator=gen, dtype=torch.float32
    ) * 0.2
    valid_mask = torch.ones((bsz, seq_len), dtype=torch.bool)
    burn_in_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    episode_start = torch.zeros((bsz, seq_len), dtype=torch.bool)
    episode_start[:, 0] = True
    is_dormant = torch.zeros((bsz, seq_len), dtype=torch.bool)
    if bsz > 1 and seq_len > 2:
        is_dormant[1, 2] = True
    is_retry = torch.zeros((bsz, seq_len), dtype=torch.bool)

    was_train = actor.training
    actor.eval()
    with torch.no_grad():
        samples: list[ActionSchema13Sample] = []
        latents: list[ActionLatents] = []
        h_t = torch.zeros((bsz, actor.config.gru_dim), dtype=torch.float32)
        ep_buf_t: torch.Tensor | None = None
        ep_val_t: torch.Tensor | None = None
        for t_idx in range(seq_len):
            s_out = actor.sample_step(
                {k: v[:, t_idx] for k, v in obs.items()},
                {k: v[:, t_idx] for k, v in masks.items()},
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
            samples.append(s_out.sample)
            latents.append(s_out.latents)

        teacher_actions = ActionSchema13Sample.from_mapping(
            {
                h.name: torch.stack([getattr(s, h.name) for s in samples], dim=1)
                for h in ACTION_SCHEMA_13_HEADS
            }
        )
        teacher_latents = ActionLatents(
            specialty_latent=torch.stack([la.specialty_latent for la in latents], dim=1),
            activity_latent=torch.stack([la.activity_latent for la in latents], dim=1),
            trade_value_latent=torch.stack([la.trade_value_latent for la in latents], dim=1),
            log_gaussian_latents={
                k: torch.stack([la.log_gaussian_latents[k] for la in latents], dim=1)
                for k in latents[0].log_gaussian_latents
            },
        )
        beh_out = actor.evaluate_sequence(
            obs,
            masks,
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
    actor.train(was_train)

    aux_targets = torch.randn(
        (bsz, seq_len, ACTOR_AUX_DELTA_DIM), generator=gen, dtype=torch.float32
    ) * 0.1

    bc_batch = R6BCBatch(
        obs_seq=obs,
        obs_masks_seq=masks,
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
        world_seeds=(90100, 90101),
    )

    advantages = torch.randn((bsz, seq_len), generator=gen, dtype=torch.float32)
    returns = torch.full((bsz, seq_len), 15.0, dtype=torch.float32)
    ppo_batch = R6AttemptPolicyBatch(
        obs_seq=obs,
        obs_masks_seq=masks,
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
        h_init_actor=torch.zeros((bsz, actor.config.gru_dim), dtype=torch.float32),
        h_init_critic=torch.zeros((bsz, actor.config.gru_dim), dtype=torch.float32),
        behavior_logp=beh_out.total_log_prob.detach(),
        advantages=advantages,
        returns=returns,
        behavior_head_logp={k: v.detach() for k, v in beh_out.head_log_probs.items()},
        fixed_audit_chunk_indices=(0, 1),
        world_seeds=(90100, 90101),
    )
    return bc_batch, ppo_batch, critic_obs


# ---------------------------------------------------------------------------
# 1. Stage P1 Recurrent BC, Action-History Dropout, DAgger Isolation & Copycat
# ---------------------------------------------------------------------------


def test_p1_bc_loss_decrease_log_std_floor_dagger_isolation_and_copycat() -> None:
    torch.manual_seed(7)
    cfg = _tiny_model_config()
    actor = ElderActorV2(cfg)
    bc_batch, _, _ = _build_synthetic_batches(actor, bsz=2, seq_len=5, seed=13)

    # Push spec_head log_std bias below -2.0 and confirm floor enforcement restores >= -2.0
    with torch.no_grad():
        actor.heads.spec_head.bias[1] = -3.5
    bc_cfg = R6BCConfig(lr_peak=2e-3, lr_min=2e-4, action_history_dropout=0.25, log_std_floor=-2.0)

    # Inactive heads (pasture/livestock/expeditions disabled in masks) contribute exact 0.0
    actor.eval()
    init_res = compute_r6_bc_loss(actor, bc_batch, bc_cfg)
    assert init_res.per_head_nll["pasture_mode"] == 0.0
    assert init_res.per_head_nll["livestock_buy"] == 0.0
    assert init_res.per_head_nll["expedition_mode"] == 0.0
    assert init_res.log_std_penalty.item() > 0.0

    # Grouped stage balancing honors gradnorm_hold_below and inner_role_weight_cap
    capped_res = compute_r6_bc_loss(
        actor,
        bc_batch,
        bc_cfg,
        group_weights={"stage1": 500.0, "stage2": 500.0, "stage3": 500.0, "stage4": 500.0},
    )
    for stage_name, w_val in capped_res.group_weights.items():
        if capped_res.group_losses[stage_name] < bc_cfg.gradnorm_hold_below:
            assert w_val == 1.0
        else:
            assert w_val <= bc_cfg.inner_role_weight_cap

    # Sealed confirmation seeds 3000-3059 refused in P1 BC and copycat stress test
    sealed_bc = R6BCBatch(**{**bc_batch.__dict__, "world_seeds": (3012,)})
    with pytest.raises(ProvenanceError, match="confirmation seed denied"):
        compute_r6_bc_loss(actor, sealed_bc, bc_cfg)
    with pytest.raises(ProvenanceError, match="confirmation seed denied"):
        run_copycat_stress_test(actor, sealed_bc)

    # DAgger separation: changing teacher_actions changes NLL without changing GRU state s_seq,
    # while changing prev_executed_action_seq DOES change GRU state s_seq!
    alt_teacher = ActionSchema13Sample.from_mapping(
        {
            h.name: (
                (getattr(bc_batch.teacher_actions, h.name) + 1) % 3
                if h.name == "fission_policy"
                else getattr(bc_batch.teacher_actions, h.name)
            )
            for h in ACTION_SCHEMA_13_HEADS
        }
    )
    dagger_diff_teacher = R6BCBatch(
        **{**bc_batch.__dict__, "teacher_actions": alt_teacher}
    )
    dagger_diff_exec = R6BCBatch(
        **{
            **bc_batch.__dict__,
            "prev_executed_action_seq": bc_batch.prev_executed_action_seq + 2.5,
        }
    )
    res_alt_teacher = compute_r6_bc_loss(actor, dagger_diff_teacher, bc_cfg)
    res_alt_exec = compute_r6_bc_loss(actor, dagger_diff_exec, bc_cfg)
    assert torch.equal(init_res.actor_output.s_seq, res_alt_teacher.actor_output.s_seq)
    assert not math.isclose(
        init_res.per_head_nll["fission_policy"],
        res_alt_teacher.per_head_nll["fission_policy"],
    )
    assert not torch.equal(init_res.actor_output.s_seq, res_alt_exec.actor_output.s_seq)

    # action_history_dropout=0.25 is no-op in eval() and stochastic in train(); 1.0 zeroes prev_exec
    no_drop_cfg = R6BCConfig(action_history_dropout=0.0)
    actor.eval()
    r_eval_0 = compute_r6_bc_loss(actor, bc_batch, no_drop_cfg)
    r_eval_25 = compute_r6_bc_loss(actor, bc_batch, bc_cfg)
    assert torch.equal(r_eval_0.actor_output.s_seq, r_eval_25.actor_output.s_seq)

    actor.train()
    torch.manual_seed(123)
    saw_drop_shift = False
    for _ in range(6):
        r_train_25 = compute_r6_bc_loss(actor, bc_batch, bc_cfg)
        if not torch.equal(r_train_25.actor_output.s_seq, r_eval_0.actor_output.s_seq):
            saw_drop_shift = True
            break
    assert saw_drop_shift

    drop_cfg = R6BCConfig(action_history_dropout=1.0)
    zero_exec = torch.zeros_like(bc_batch.prev_executed_action_seq)
    zero_exec_batch = R6BCBatch(**{**bc_batch.__dict__, "prev_executed_action_seq": zero_exec})
    r_drop = compute_r6_bc_loss(actor, bc_batch, drop_cfg)
    r_zero = compute_r6_bc_loss(actor, zero_exec_batch, drop_cfg)
    assert torch.allclose(r_drop.actor_output.s_seq, r_zero.actor_output.s_seq, atol=1e-6)

    # Fit P1 BC for 6 steps -> loss strictly decreases & log_std bias floor >= -2.0 enforced
    opt = torch.optim.AdamW(actor.parameters(), lr=bc_cfg.lr_peak, weight_decay=bc_cfg.weight_decay)
    ep1 = fit_r6_bc_epoch(actor, opt, [bc_batch] * 3, bc_cfg, start_step=0, total_steps=6)
    ep2 = fit_r6_bc_epoch(actor, opt, [bc_batch] * 3, bc_cfg, start_step=3, total_steps=6)
    assert ep2.mean_loss < ep1.mean_loss
    assert enforce_actor_log_std_floor(actor, bc_cfg.log_std_floor) >= bc_cfg.log_std_floor
    assert ep2.srank_z > 0.0 and ep2.srank_h > 0.0

    # Copycat stress test: healthy actor passes, encoder-blind copycat actor fails!
    healthy_report = run_copycat_stress_test(actor, bc_batch, perturb_std=1.0, seed=5)
    assert healthy_report.passed is True
    assert healthy_report.mean_abs_logp_shift > 1e-3

    blind_actor = copy.deepcopy(actor)
    with torch.no_grad():
        for p in blind_actor.encoder.parameters():
            p.zero_()
    blind_report = run_copycat_stress_test(
        blind_actor, bc_batch, perturb_std=1.0, min_mean_logp_shift=1e-4, seed=5
    )
    assert blind_report.passed is False
    assert blind_report.mean_abs_logp_shift < 1e-6


# ---------------------------------------------------------------------------
# 2. Stage P3 Frozen-Actor Critic Warmup Gate
# ---------------------------------------------------------------------------


def test_p3_frozen_actor_critic_warmup_preserves_actor_bitwise() -> None:
    torch.manual_seed(19)
    cfg = _tiny_model_config()
    actor = ElderActorV2(cfg)
    task_critic = ElderTaskCriticV2(cfg)
    cost_critics = ElderCostCriticsV2(cfg)
    qol_sup = SymlogHLGaussSupport.fit_qol(ref_scale=20.0, num_bins=cfg.hl_gauss_bins)
    pop_sup = SymlogHLGaussSupport.fit_population(
        ref_scale=20.0, train_returns=np.array([10.0, 40.0, 80.0]), num_bins=cfg.hl_gauss_bins
    )

    bc_batch, _, critic_obs = _build_synthetic_batches(
        actor, bsz=2, seq_len=4, seed=21, include_privileged=True
    )
    actor_before = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    critic_before = {k: v.detach().clone() for k, v in task_critic.named_parameters()}

    p3_batch = P3CriticWarmupBatch(
        obs_seq=critic_obs,
        dt_prev_seq=bc_batch.dt_prev_seq,
        dt_next_seq=bc_batch.dt_next_seq,
        season_phase_seq=bc_batch.season_phase_seq,
        prev_executed_action_seq=bc_batch.prev_executed_action_seq,
        prev_feedback_seq=bc_batch.prev_feedback_seq,
        valid_mask=bc_batch.valid_mask,
        qol_targets=torch.full((2, 4), 15.0, dtype=torch.float32),
        pop_targets=torch.full((2, 4), 25.0, dtype=torch.float32),
        feas_targets=torch.full((2, 4), 0.1, dtype=torch.float32),
        guard_targets=torch.full((2, 4), 0.05, dtype=torch.float32),
        episode_start=bc_batch.episode_start,
        is_dormant=bc_batch.is_dormant,
        world_seeds=(90100,),
    )

    # Sealed confirmation seeds 3000-3059 refused in P3 warmup
    sealed_p3 = P3CriticWarmupBatch(**{**p3_batch.__dict__, "world_seeds": (3033,)})
    with pytest.raises(ProvenanceError, match="confirmation seed denied"):
        run_p3_critic_warmup_gate(
            actor, task_critic, cost_critics, qol_sup, pop_sup, [sealed_p3], max_steps=1
        )

    res = run_p3_critic_warmup_gate(
        actor,
        task_critic,
        cost_critics,
        qol_sup,
        pop_sup,
        [p3_batch],
        max_steps=10,
        lr=5e-3,
        mae_thresholds={"qol": 30.0, "pop": 30.0, "feas": 2.0, "guard": 2.0},
    )
    assert res.actor_unchanged is True
    assert res.passed is True
    assert res.steps_run >= 1
    for head in ("qol", "pop", "feas", "guard"):
        assert res.head_mae[head] <= res.thresholds[head]
    # Bitwise unchanged actor state (parameters + buffers) & original requires_grad restored
    for k, v in actor.state_dict().items():
        assert torch.equal(v.detach(), actor_before[k])
    for p in actor.parameters():
        assert p.requires_grad is True
    # Critic parameters actually updated
    assert any(
        not torch.equal(p.detach(), critic_before[k]) for k, p in task_critic.named_parameters()
    )


# ---------------------------------------------------------------------------
# 3. Stage P4 PPO, k3-KL, L>64 Hidden Refresh, Causal Q-Prop & Transactional Rollback
# ---------------------------------------------------------------------------


def test_p4_ppo_update_hidden_refresh_k3_kl_and_transactional_rollback() -> None:
    # Exact nonnegative k3-KL properties
    lp_old = torch.tensor([[-1.0, -2.0], [-0.5, -1.5]], dtype=torch.float32)
    mask = torch.tensor([[True, True], [True, False]], dtype=torch.bool)
    assert compute_nonnegative_k3_kl(lp_old, lp_old, mask) == 0.0
    for delta in (-0.4, 0.4, -1e-5, 1e-5):
        kl = compute_nonnegative_k3_kl(lp_old + delta, lp_old, mask)
        expected = math.expm1(delta) - delta
        assert kl >= 0.0
        assert math.isclose(kl, expected, rel_tol=1e-5, abs_tol=1e-10)
    assert math.isnan(
        compute_nonnegative_k3_kl(
            torch.tensor([[float("nan"), -2.0], [-0.5, -1.5]]), lp_old, mask
        )
    )

    torch.manual_seed(31)
    cfg = _tiny_model_config()
    actor = ElderActorV2(cfg)
    bc_ref = copy.deepcopy(actor)
    for p in bc_ref.parameters():
        p.requires_grad_(False)
    bc_ref_before = {k: v.detach().clone() for k, v in bc_ref.state_dict().items()}

    # 1. Epoch-start h refresh for real L > 64 episode (2 chunks x 36 = 72 > 64)
    _, long_batch, _ = _build_synthetic_batches(actor, bsz=2, seq_len=36, seed=39)
    orig_long_beh = long_batch.behavior_logp.clone()
    long_ep_start = torch.zeros_like(long_batch.episode_start)
    long_ep_start[0, 0] = True
    long_chained = R6AttemptPolicyBatch(
        **{
            **long_batch.__dict__,
            "episode_start": long_ep_start,
            "chunk_episode_ids": (0, 0),
        }
    )
    assert long_chained.num_chunks * long_chained.seq_len == 72 > 64
    refreshed_h = refresh_chunk_hidden_states(actor, long_chained)
    assert torch.equal(refreshed_h[0], torch.zeros(cfg.gru_dim, dtype=torch.float32))
    assert not torch.equal(refreshed_h[1], torch.zeros(cfg.gru_dim, dtype=torch.float32))
    assert torch.equal(long_chained.behavior_logp, orig_long_beh)

    # Pure PPO ("gae") over L > 64 chunk-shuffled minibatches runs epoch-start refresh cleanly
    optim_cfg = R6ActorOptimConfig(encoder_lr=1e-5, gru_lr=5e-5, head_lr=1e-4, warmup_steps=4)
    gae_opt = build_r6_actor_optimizer(actor, optim_cfg)
    gae_cfg = R6PPOConfig(
        epochs=2,
        target_kl=0.5,
        qprop_mode="gae",
        minibatch_chunks=1,
        bc_kl_coef_start=0.05,
        bc_kl_coef_end=0.005,
        bc_kl_decay_steps=10,
        actor_optim=optim_cfg,
    )
    assert math.isclose(gae_cfg.bc_kl_coef(0), 0.05)
    assert math.isclose(gae_cfg.bc_kl_coef(5), 0.0275)
    assert math.isclose(gae_cfg.bc_kl_coef(10), 0.005)
    res_gae = update_r6_policy(
        actor, gae_opt, long_chained, gae_cfg, bc_ref_actor=bc_ref, step_idx=0
    )
    assert res_gae.rolled_back is False
    assert res_gae.qprop_mode == "gae"
    assert res_gae.epochs_completed == 2
    assert torch.equal(long_chained.behavior_logp, orig_long_beh)
    for k, v in bc_ref.state_dict().items():
        assert torch.equal(v, bc_ref_before[k])

    # 2. Compact 2-chunk batch for wp_a1 (discrete), wp_c (discrete + continuous), & rollbacks
    _, ppo_batch, _ = _build_synthetic_batches(actor, bsz=2, seq_len=5, seed=33)

    # Sealed confirmation seed 3000-3059 refused in update_r6_policy
    sealed_ppo = R6AttemptPolicyBatch(**{**ppo_batch.__dict__, "world_seeds": (3055,)})
    with pytest.raises(ProvenanceError, match="confirmation seed denied"):
        update_r6_policy(actor, gae_opt, sealed_ppo, gae_cfg)

    def _fission_lp_fn(cur_actor: ElderActorV2, mb: R6AttemptPolicyBatch) -> torch.Tensor:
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

    fish_idx = BETA_LEVER_HEADS.index("fish_home_percent")
    m_draws = 4
    fixed_draws = torch.linspace(0.15, 0.85, m_draws, dtype=torch.float32)

    def _fish_draw_logp_fn(cur_actor: ElderActorV2, mb: R6AttemptPolicyBatch) -> torch.Tensor:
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
        beta_raw = cur_actor.heads.beta_head(s_seq).view(
            mb.num_chunks, mb.seq_len, len(BETA_LEVER_HEADS), 2
        )
        a_logit = beta_raw[..., fish_idx, 0].unsqueeze(-1).expand(-1, -1, m_draws)
        b_logit = beta_raw[..., fish_idx, 1].unsqueeze(-1).expand(-1, -1, m_draws)
        vals = fixed_draws.to(device=s_seq.device).view(1, 1, m_draws).expand_as(a_logit)
        lp, _ = masked_beta_log_prob_and_entropy(
            a_logit, b_logit, vals, torch.ones_like(a_logit, dtype=torch.bool)
        )
        return lp

    qp_disc = QPropStagePayload(
        head_name="fission_policy",
        head_kind="discrete",
        eta=0.75,
        f_m_all=torch.zeros((2, 5, 3), dtype=torch.float32),
        legal_mask=ppo_batch.obs_masks_seq["fission_policy_mask"],
        stage_log_probs_fn=_fission_lp_fn,
    )
    with torch.no_grad():
        fish_old_draw_lp = _fish_draw_logp_fn(actor, ppo_batch).detach()
    qp_cont = QPropStagePayload(
        head_name="fish_home_percent",
        head_kind="continuous",
        eta=0.5,
        f_m_sampled=torch.zeros((2, 5), dtype=torch.float32),
        draw_old_logp_m=fish_old_draw_lp,
        draw_f_m=torch.linspace(-0.2, 0.2, m_draws).view(1, 1, m_draws).expand(2, 5, m_draws),
        draw_logp_fn=_fish_draw_logp_fn,
    )
    wp_a1_batch = R6AttemptPolicyBatch(
        **{**ppo_batch.__dict__, "qprop_stage_payloads": (qp_disc,)}
    )
    wp_c_batch = R6AttemptPolicyBatch(
        **{**ppo_batch.__dict__, "qprop_stage_payloads": (qp_disc, qp_cont)}
    )

    opt = build_r6_actor_optimizer(actor, optim_cfg)
    monitor = R6StabilityMonitor(thresholds=R6TripwireThresholds(gru_norm_min=0.01))

    # wp_a1 update succeeds without rollback
    res_a1 = update_r6_policy(
        actor,
        opt,
        wp_a1_batch,
        R6PPOConfig(epochs=2, target_kl=0.5, qprop_mode="wp_a1", actor_optim=optim_cfg),
        bc_ref_actor=bc_ref,
        stability_monitor=monitor,
        step_idx=1,
    )
    assert res_a1.rolled_back is False
    assert res_a1.qprop_mode == "wp_a1"
    assert res_a1.epochs_completed == 2
    assert res_a1.audit_kl >= 0.0
    assert adam_steps_taken(opt) == 2

    # wp_c update (discrete + continuous LOO draw_logp_fn) succeeds over 2 epochs
    res_wpc = update_r6_policy(
        actor,
        opt,
        wp_c_batch,
        R6PPOConfig(
            epochs=2, target_kl=0.5, qprop_mode="wp_c", minibatch_chunks=1, actor_optim=optim_cfg
        ),
        bc_ref_actor=bc_ref,
        stability_monitor=monitor,
        step_idx=2,
    )
    assert res_wpc.rolled_back is False
    assert res_wpc.qprop_mode == "wp_c"
    assert res_wpc.epochs_completed == 2
    assert adam_steps_taken(opt) == 6

    # 3. Transactional k3-KL rollback restores EXACT actor state + ALL 3-group AdamW state!
    pre_weights = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    pre_steps = adam_steps_taken(opt)
    pre_group_lrs = [float(g["lr"]) for g in opt.param_groups]
    pre_opt_tensors = {
        p: {
            sk: sv.detach().clone()
            for sk, sv in st.items()
            if isinstance(sv, torch.Tensor)
        }
        for p, st in opt.state.items()
    }

    res_rb = update_r6_policy(
        actor,
        opt,
        ppo_batch,
        R6PPOConfig(epochs=3, target_kl=1e-9, actor_optim=optim_cfg),
        bc_ref_actor=bc_ref,
        step_idx=3,
    )
    assert res_rb.rolled_back is True
    assert res_rb.rollback_reason is not None and "audit_kl_exceeded" in res_rb.rollback_reason
    assert adam_steps_taken(opt) == pre_steps
    assert [float(g["lr"]) for g in opt.param_groups] == pre_group_lrs
    assert set(opt.state.keys()) == set(pre_opt_tensors.keys())
    for opt_param, saved in pre_opt_tensors.items():
        for sk, sv in saved.items():
            assert torch.equal(opt.state[opt_param][sk], sv)
    for k, v in actor.state_dict().items():
        assert torch.equal(v, pre_weights[k])

    # 4. Stability tripwire abort (HL-Gauss boundary mass > 2%) triggers transactional rollback!
    res_trip = update_r6_policy(
        actor,
        opt,
        ppo_batch,
        R6PPOConfig(epochs=2, target_kl=10.0, actor_optim=optim_cfg),
        stability_monitor=monitor,
        hl_gauss_boundary_mass=0.05,
        step_idx=3,
    )
    assert res_trip.rolled_back is True
    assert res_trip.stability_verdict is not None
    assert res_trip.stability_verdict.status == "abort"
    assert adam_steps_taken(opt) == pre_steps
    for k, v in actor.state_dict().items():
        assert torch.equal(v, pre_weights[k])


# ---------------------------------------------------------------------------
# 4. Checkpoint Composition, Beta/Categorical Tempering & Sealed-Seed Refusal
# ---------------------------------------------------------------------------


def test_checkpoint_composition_head_tempering_and_sealed_seed_guards() -> None:
    torch.manual_seed(41)
    cfg = _tiny_model_config()
    actor = ElderActorV2(cfg)
    task_critic = ElderTaskCriticV2(cfg)
    cost_critics = ElderCostCriticsV2(cfg)
    advantage_head = ElderActionAdvantageV2(cfg)
    qol_sup = SymlogHLGaussSupport.fit_qol(ref_scale=25.0, num_bins=cfg.hl_gauss_bins)
    pop_sup = SymlogHLGaussSupport.fit_population(
        ref_scale=25.0, train_returns=np.array([10.0, 50.0]), num_bins=cfg.hl_gauss_bins
    )
    core_specs = tuple(FeatureSpec(f"c{i}", "symlog") for i in range(CORE_WIDTH))
    norm = R6FeatureNormalizer.fit(
        {"village_core": core_specs},
        {"village_core": np.random.default_rng(0).standard_normal((8, CORE_WIDTH))},
        fit_worlds=(90100, 90101),
    )

    ckpt = compose_r6_checkpoint(
        actor,
        task_critic,
        cost_critics,
        advantage_head,
        norm,
        qol_sup,
        pop_sup,
        cfg,
        metadata={"world_seed": 90100},
    )
    assert ckpt["schema"] == R6_CHECKPOINT_SCHEMA
    assert ckpt["actor_param_groups"] == list(ACTOR_PARAM_GROUPS)
    assert len(ckpt["actor_optimizer"]["param_groups"]) == 6

    # Sealed confirmation seed 3000-3059 refused everywhere
    with pytest.raises(ProvenanceError, match="confirmation seed denied"):
        compose_r6_checkpoint(
            actor,
            task_critic,
            cost_critics,
            advantage_head,
            norm,
            qol_sup,
            pop_sup,
            cfg,
            metadata={"world_seed": 3005},
        )

    # Exact closed-form Beta concentration tempering
    a_in = torch.tensor([3.0, 5.0])
    b_in = torch.tensor([2.0, 9.0])
    a_t, b_t = temper_beta_concentrations(a_in, b_in, temperature=2.0)
    assert torch.allclose(a_t, torch.tensor([2.0, 3.0]))
    assert torch.allclose(b_t, torch.tensor([1.5, 5.0]))

    # Actor head tempering: T=1.0 is exact no-op; T=2.0 scales categoricals, QK-Norm pointers,
    # and flattens Beta concentrations cleanly while keeping 6-bucket 3-group AdamW layout.
    before_state = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    temper_r6_actor_heads(actor, 1.0)
    for k, v in actor.state_dict().items():
        assert torch.equal(v, before_state[k])

    gen = torch.Generator(device="cpu").manual_seed(77)
    probe_obs, _ = _make_synthetic_obs_and_masks(2, 1, gen, include_privileged=False)
    probe_step_obs = {k: v[:, 0] for k, v in probe_obs.items()}
    with torch.no_grad():
        actor.heads.beta_head.bias.fill_(2.0)
        alpha_before, beta_before = beta_concentration_from_logits(
            actor.heads.beta_head.bias[0::2], actor.heads.beta_head.bias[1::2]
        )
        orig_s1_w = actor.heads.stage1_head.weight.detach().clone()
        enc_probe = actor.encoder(probe_step_obs)
        c1_probe = torch.randn((2, cfg.gru_dim), generator=gen)
        ptr_before, sp_before, tg_before, _ = actor.heads._stage2_logits(
            c1_probe, enc_probe.family_tokens
        )

    info = temper_r6_actor_heads(actor, 2.0)
    assert info["temperature"] == 2.0
    assert torch.allclose(actor.heads.stage1_head.weight, orig_s1_w * 0.5)
    with torch.no_grad():
        ptr_after, sp_after, tg_after, _ = actor.heads._stage2_logits(
            c1_probe, enc_probe.family_tokens
        )
        for ptr_name in ptr_before:
            assert torch.allclose(ptr_after[ptr_name], ptr_before[ptr_name] * 0.5, atol=1e-5)
        assert torch.allclose(sp_after, sp_before * 0.5, atol=1e-5)
        assert torch.allclose(tg_after, tg_before * 0.5, atol=1e-5)
    alpha_after, beta_after = beta_concentration_from_logits(
        actor.heads.beta_head.bias[0::2], actor.heads.beta_head.bias[1::2]
    )
    assert torch.allclose(alpha_after, 1.0 + (alpha_before - 1.0) / 2.0, atol=1e-5)
    assert torch.allclose(beta_after, 1.0 + (beta_before - 1.0) / 2.0, atol=1e-5)
    # 3-group optimizer layout still builds identically with all 6 groups
    opt_after = build_r6_actor_optimizer(actor, R6ActorOptimConfig())
    assert len(opt_after.param_groups) == 6

    # Local pipeline refuses >3 seeds (AGENTS.md), sealed 3000-3059, and reserved 90154-90159
    with pytest.raises(ValueError, match="at most 3 seeds"):
        run_r6_local_diagnostic_pipeline(seeds=(0, 1, 2, 3), worlds=(90100,))
    with pytest.raises(ProvenanceError, match="confirmation seed denied"):
        run_r6_local_diagnostic_pipeline(seeds=(3000,), worlds=(90100,))
    with pytest.raises(ProvenanceError, match="confirmation seed denied"):
        run_r6_local_diagnostic_pipeline(seeds=(0,), worlds=(3059,))
    with pytest.raises(ValueError, match="reserved held-out worlds"):
        run_r6_local_diagnostic_pipeline(seeds=(0,), worlds=(90155,))


# ---------------------------------------------------------------------------
# 5. End-to-End P0 -> P4 Local Diagnostic Pipeline Smoke (<= 3 seeds)
# ---------------------------------------------------------------------------


def test_full_p0_to_p4_local_diagnostic_pipeline_smoke() -> None:
    report = run_r6_local_diagnostic_pipeline(
        seeds=(0, 1),
        worlds=(90100, 90101),
        bc_steps=2,
        p3_max_steps=6,
        ppo_epochs=2,
        temperature=1.5,
    )
    assert report["diagnostic_only"] is True
    assert report["seeds"] == [0, 1]
    assert report["worlds"] == [90100, 90101]
    assert len(report["runs"]) == 2

    for run_entry in report["runs"]:
        assert run_entry["p0"]["rail_clip_audit"]["village_core"] == 0.0
        assert run_entry["p1"]["copycat_passed"] is True
        assert run_entry["p1"]["min_log_std"] >= -2.0
        assert run_entry["p3"]["passed"] is True
        assert run_entry["p3"]["actor_unchanged"] is True
        assert run_entry["p4"]["checkpoint_schema"] == R6_CHECKPOINT_SCHEMA
        assert run_entry["p4"]["wpb_records"] == 1
        assert run_entry["p4"]["wpb_b_return"] > run_entry["p4"]["wpb_a_return"]
        assert run_entry["p4"]["wpc_v_guard_passed"] is True
        assert math.isfinite(run_entry["p4"]["wpc_total_loss"])
    # Strict JSON round-trip check
    dumped = json.dumps(report, allow_nan=False)
    assert json.loads(dumped)["schema"] == "elder-r6-local-diagnostic-report-v1"
