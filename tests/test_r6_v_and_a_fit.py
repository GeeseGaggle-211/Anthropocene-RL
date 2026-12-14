"""Comprehensive tests for Round 6 P2 V-fit, Stage-1 A-fit, WP-C Stage-2, and Amendment-B."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from anthropocene_rl.r6.r6_a_fit import (
    WARMUP_KL_CAP,
    PairedBranchAdvantageSample,
    R6AFitConfig,
    Stage1AnchorBatch,
    UnbranchedSingleBatch,
    evaluate_amendment_a_gates,
    fit_r6_advantage_stage1,
    fit_r6_advantage_wp_c_stage2,
    warmup_actor_update,
)
from anthropocene_rl.r6.r6_action_codec import ACTION_SCHEMA_13_HEADS, ActionSchema13Sample
from anthropocene_rl.r6.r6_actor_optim import R6ActorOptimConfig, build_r6_actor_optimizer
from anthropocene_rl.r6.r6_branches import PairedBranchRecord
from anthropocene_rl.r6.r6_contracts import (
    ACTIVITY_FEATURE_WIDTH,
    ACTIVITY_ROWS,
    ACTOR_MODEL_GLOBAL_SETS,
    CORE_WIDTH,
    ROLE_ROWS,
    SPECIALTY_ROWS,
    TRADE_GROUP_ROWS,
)
from anthropocene_rl.r6.r6_memory import (
    ElderMemorySpec,
    ElderMemoryState,
    RecurrentStateSnapshot,
)
from anthropocene_rl.r6.r6_model import (
    AUX_DYNAMICS_CONT_DIM,
    AUX_DYNAMICS_EVENT_DIM,
    AUX_VIABILITY_DIM,
    ActionLatents,
    ElderActionAdvantageV2,
    ElderActorV2,
    ElderCostCriticsV2,
    ElderTaskCriticV2,
    R6ModelConfig,
)
from anthropocene_rl.r6.r6_privileged import PRIVILEGED_CRITIC_PREFIX, PRIVILEGED_LAYOUT_V2
from anthropocene_rl.r6.r6_returns import SymlogHLGaussSupport, discounted_interval_reward
from anthropocene_rl.r6.r6_trajectory_data import (
    EPISODE_INDEX_DTYPE,
    SequenceChunkBatch,
    SequenceChunkSpec,
)
from anthropocene_rl.r6.r6_v_fit import (
    GradNormState,
    R6CriticChunkBatch,
    R6VFitConfig,
    critic_batch_from_sequence_chunk,
    evaluate_r6_critics,
    fit_r6_critics_epoch,
)


def _small_config() -> R6ModelConfig:
    return R6ModelConfig(
        d_model=24,
        num_heads=4,
        d_ff=36,
        actor_loc_layers=1,
        actor_glob_layers=1,
        critic_loc_layers=1,
        critic_glob_layers=1,
        cost_d_model=18,
        cost_heads=3,
        cost_d_ff=24,
        cost_loc_layers=1,
        cost_glob_layers=1,
        gru_dim=32,
        cost_gru_dim=24,
        num_registers=4,
        hl_gauss_bins=101,
    )


def _make_obs(
    bsz: int,
    *,
    seq_len: int | None = None,
    include_privileged: bool = True,
    signal_scale: torch.Tensor | None = None,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    lead = (bsz,) if seq_len is None else (bsz, seq_len)
    core = torch.randn((*lead, CORE_WIDTH), generator=g) * 0.2
    if signal_scale is not None:
        core[..., 0] = signal_scale
        core[..., 1] = -signal_scale
    obs: dict[str, torch.Tensor] = {
        "village_core": core,
        "activities": torch.randn(
            (*lead, ROLE_ROWS, ACTIVITY_ROWS, ACTIVITY_FEATURE_WIDTH), generator=g
        )
        * 0.1,
        "activities_present": torch.ones((*lead, ROLE_ROWS, ACTIVITY_ROWS), dtype=torch.bool),
    }
    for spec in ACTOR_MODEL_GLOBAL_SETS:
        obs[spec.name] = torch.randn((*lead, spec.max_rows, spec.width), generator=g) * 0.1
        obs[f"{spec.name}_present"] = torch.ones((*lead, spec.max_rows), dtype=torch.bool)
    if include_privileged:
        for fam in PRIVILEGED_LAYOUT_V2.families:
            key = f"{PRIVILEGED_CRITIC_PREFIX}{fam.name}"
            obs[key] = torch.randn((*lead, fam.rows, fam.width), generator=g) * 0.1
            obs[f"{key}_present"] = torch.ones((*lead, fam.rows), dtype=torch.bool)
    return obs


def _make_obs_masks(bsz: int, *, seq_len: int | None = None) -> dict[str, torch.Tensor]:
    lead = (bsz,) if seq_len is None else (bsz, seq_len)
    spec_mask = torch.zeros((*lead, SPECIALTY_ROWS), dtype=torch.bool)
    spec_mask[..., 0:4] = True
    act_mask = torch.zeros((*lead, ROLE_ROWS, ACTIVITY_ROWS), dtype=torch.bool)
    act_mask[..., :, 0] = True
    act_mask[..., 0:3, 1:4] = True
    weir_mask = torch.zeros((*lead, 9), dtype=torch.bool)
    weir_mask[..., 0:2] = True
    weir_mask[..., 8] = True
    irrig_mask = torch.zeros((*lead, 8), dtype=torch.bool)
    irrig_mask[..., 0:2] = True
    irrig_mask[..., 7] = True
    return {
        "movement_mode_mask": torch.ones((*lead, 4), dtype=torch.bool),
        "fission_policy_mask": torch.ones((*lead, 3), dtype=torch.bool),
        "civic_enabled": torch.ones(lead, dtype=torch.bool),
        "subsistence_enabled": torch.ones(lead, dtype=torch.bool),
        "pasture_enabled": torch.ones(lead, dtype=torch.bool),
        "livestock_enabled": torch.ones(lead, dtype=torch.bool),
        "expeditions_enabled": torch.ones(lead, dtype=torch.bool),
        "scouting_enabled": torch.ones(lead, dtype=torch.bool),
        "clothing_protection_enabled": torch.ones(lead, dtype=torch.bool),
        "local_site_mask": torch.ones((*lead, 7), dtype=torch.bool),
        "regional_mask": torch.ones((*lead, 12), dtype=torch.bool),
        "weir_target_mask": weir_mask,
        "irrigation_target_mask": irrig_mask,
        "pasture_destination_mask": torch.ones((*lead, 8), dtype=torch.bool),
        "expedition_site_mask": torch.ones((*lead, 12), dtype=torch.bool),
        "livestock_species_mask": torch.ones((*lead, 6), dtype=torch.bool),
        "trade_eligible": torch.ones(lead, dtype=torch.bool),
        "trade_group_mask": torch.ones((*lead, TRADE_GROUP_ROWS), dtype=torch.bool),
        "specialty_mask": spec_mask,
        "activity_mask": act_mask,
        "population": torch.full(lead, 20, dtype=torch.int64),
        "scout_dispatch_population": torch.full(lead, 2, dtype=torch.int64),
    }


def _make_action_sample(bsz: int, *, mode_idx: int, spec_farmer: float) -> ActionSchema13Sample:
    spec = torch.zeros((bsz, SPECIALTY_ROWS), dtype=torch.float32)
    spec[:, 0] = 1.0 - spec_farmer
    spec[:, 2] = spec_farmer  # Farmer
    act = torch.zeros((bsz, ROLE_ROWS, ACTIVITY_ROWS), dtype=torch.float32)
    act[:, :, 0] = 1.0
    return ActionSchema13Sample(
        movement_mode=torch.full((bsz,), mode_idx, dtype=torch.int64),
        fission_policy=torch.zeros((bsz,), dtype=torch.int64),
        immigration_policy=torch.zeros((bsz,), dtype=torch.int64),
        civic_focus=torch.zeros((bsz,), dtype=torch.int64),
        pasture_mode=torch.zeros((bsz,), dtype=torch.int64),
        expedition_mode=torch.zeros((bsz,), dtype=torch.int64),
        subsistence_overuse_fish=torch.zeros((bsz,), dtype=torch.float32),
        subsistence_overuse_pasture=torch.zeros((bsz,), dtype=torch.float32),
        pasture_accept_paid=torch.zeros((bsz,), dtype=torch.float32),
        livestock_use_traction=torch.zeros((bsz,), dtype=torch.float32),
        livestock_buy=torch.zeros((bsz,), dtype=torch.float32),
        livestock_sell=torch.zeros((bsz,), dtype=torch.float32),
        allow_scouting=torch.zeros((bsz,), dtype=torch.float32),
        local_site_ptr=torch.zeros((bsz,), dtype=torch.int64),
        regional_ptr=torch.zeros((bsz,), dtype=torch.int64),
        weir_target_row=torch.full((bsz,), 8, dtype=torch.int64),
        irrigation_target_row=torch.full((bsz,), 7, dtype=torch.int64),
        pasture_destination_row=torch.zeros((bsz,), dtype=torch.int64),
        expedition_site_row=torch.zeros((bsz,), dtype=torch.int64),
        livestock_species_index=torch.zeros((bsz,), dtype=torch.int64),
        trade_gate=torch.zeros((bsz, TRADE_GROUP_ROWS), dtype=torch.int64),
        labor_specialty_allocation=spec,
        labor_activity_allocation=act,
        trade_value=torch.ones((bsz, TRADE_GROUP_ROWS), dtype=torch.float32),
        trade_export_share=torch.full((bsz,), 0.5, dtype=torch.float32),
        fish_home_percent=torch.full((bsz,), 0.5, dtype=torch.float32),
        pasture_home_percent=torch.full((bsz,), 0.5, dtype=torch.float32),
        pasture_away_percent=torch.full((bsz,), 0.5, dtype=torch.float32),
        livestock_max_sale_percent=torch.full((bsz,), 0.5, dtype=torch.float32),
        expedition_max_crew_fraction=torch.full((bsz,), 0.5, dtype=torch.float32),
        protected_clothing_fraction=torch.full((bsz,), 0.5, dtype=torch.float32),
        livestock_savings_fraction=torch.full((bsz,), 0.5, dtype=torch.float32),
        pasture_max_price=torch.ones((bsz,), dtype=torch.float32),
        livestock_min_price=torch.ones((bsz,), dtype=torch.float32),
        livestock_max_price=torch.ones((bsz,), dtype=torch.float32),
        livestock_target_animals=torch.full((bsz,), 10.0, dtype=torch.float32),
    )


def test_config_roundtrips_and_sequence_chunk_conversion() -> None:
    v_cfg = R6VFitConfig()
    assert R6VFitConfig.from_dict(json.loads(json.dumps(v_cfg.to_dict()))) == v_cfg
    a_cfg = R6AFitConfig()
    assert R6AFitConfig.from_dict(json.loads(json.dumps(a_cfg.to_dict()))) == a_cfg
    assert a_cfg.warmup_kl_cap == WARMUP_KL_CAP == 0.005

    # Verify SequenceChunkBatch -> R6CriticChunkBatch conversion preserves burn-in & masks.
    spec = SequenceChunkSpec(0, 0, 0, 0, 0, 0, burn_len=2, train_len=4)
    ep = np.zeros((1,), dtype=EPISODE_INDEX_DTYPE)
    seq_chunk = SequenceChunkBatch(
        chunks=(spec,),
        episodes=ep,
        lengths=np.array([6], dtype=np.int32),
        burn_lengths=np.array([2], dtype=np.int32),
        train_lengths=np.array([4], dtype=np.int32),
        valid_mask=np.ones((1, 6), dtype=np.bool_),
        burn_in_mask=np.array([[True, True, False, False, False, False]], dtype=np.bool_),
        loss_valid_actor=np.array([[False, False, True, True, True, True]], dtype=np.bool_),
        loss_valid_critic=np.array([[False, False, True, False, True, True]], dtype=np.bool_),
        step_arrays={
            "dt_prev_years": np.full((1, 6), 5.0, dtype=np.float32),
            "dt_next_years": np.full((1, 6), 5.0, dtype=np.float32),
            "season_phase": np.zeros((1, 6), dtype=np.float32),
            "episode_start": np.array([[True, False, False, False, False, False]], dtype=np.bool_),
            "terminated": np.zeros((1, 6), dtype=np.bool_),
            "is_dormant": np.array([[False, False, False, True, False, False]], dtype=np.bool_),
            "is_retry": np.zeros((1, 6), dtype=np.bool_),
        },
        payload_arrays={
            "village_core": np.zeros((1, 6, CORE_WIDTH), dtype=np.float32),
            "rewards_qol": np.ones((1, 6), dtype=np.float32),
        },
    )
    cb = critic_batch_from_sequence_chunk(seq_chunk)
    assert cb.supervision_mask.tolist() == [[False, False, True, False, True, True]]


def test_p2_v_fit_convergence_hl_gauss_gate_and_aux_dynamics_r2() -> None:
    torch.manual_seed(17)
    cfg = _small_config()
    tc = ElderTaskCriticV2(cfg)
    cc = ElderCostCriticsV2(cfg)

    bsz, seq_len = 3, 8
    # Construct structured signal so critic learns calibrated returns & aux_dynamics cleanly.
    latent_sig = torch.linspace(-1.0, 1.0, bsz).unsqueeze(1).expand(bsz, seq_len).clone()
    obs_seq = _make_obs(
        bsz, seq_len=seq_len, include_privileged=True, signal_scale=latent_sig, seed=5
    )
    dt_next_seq = torch.tensor(
        [[20.0, 5.0, 1.0, 5.0, 5.0, 1.0, 0.25, 20.0] for _ in range(bsz)],
        dtype=torch.float32,
    )
    dt_prev_seq = torch.roll(dt_next_seq, shifts=1, dims=1)
    dt_prev_seq[:, 0] = 0.0
    season_seq = torch.linspace(0.0, 1.0, seq_len).unsqueeze(0).expand(bsz, -1).contiguous()

    ep_start = torch.zeros((bsz, seq_len), dtype=torch.bool)
    ep_start[:, 0] = True
    terminated = torch.zeros((bsz, seq_len), dtype=torch.bool)
    terminated[:, -1] = True
    is_dormant = torch.zeros((bsz, seq_len), dtype=torch.bool)
    is_dormant[:, 4] = True  # Mid-episode dormant step preserved (never dropped!)
    is_retry = torch.zeros((bsz, seq_len), dtype=torch.bool)
    valid_mask = torch.ones((bsz, seq_len), dtype=torch.bool)
    burn_in_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    burn_in_mask[:, :2] = True  # 2 burn-in steps
    loss_valid_critic = valid_mask & (~burn_in_mask) & (~is_dormant)

    qol_rates = (0.5 + 0.35 * latent_sig).clamp(0.1, 0.95)
    pop_rates = 30.0 + 20.0 * latent_sig
    rewards_qol = discounted_interval_reward(qol_rates, dt_next_seq).to(torch.float32)
    rewards_pop = discounted_interval_reward(pop_rates, dt_next_seq).to(torch.float32)
    costs_feas = (0.2 + 0.1 * (1.0 - latent_sig)) * (dt_next_seq / 20.0)
    costs_guard = (0.3 + 0.15 * (1.0 - latent_sig)) * (dt_next_seq / 20.0)

    exec_action = torch.zeros((bsz, seq_len, 64), dtype=torch.float32)
    exec_action[..., 0] = latent_sig
    aux_cont = latent_sig.unsqueeze(-1).expand(bsz, seq_len, AUX_DYNAMICS_CONT_DIM).clone()
    aux_events = (latent_sig > 0.0).to(torch.float32).unsqueeze(-1).expand(
        bsz, seq_len, AUX_DYNAMICS_EVENT_DIM
    )
    aux_viab = (latent_sig > 0.0).to(torch.float32).unsqueeze(-1).expand(
        bsz, seq_len, AUX_VIABILITY_DIM
    )

    batch = R6CriticChunkBatch(
        obs_seq=obs_seq,
        dt_prev_seq=dt_prev_seq,
        dt_next_seq=dt_next_seq,
        season_phase_seq=season_seq,
        episode_start=ep_start,
        terminated=terminated,
        is_dormant=is_dormant,
        is_retry=is_retry,
        valid_mask=valid_mask,
        burn_in_mask=burn_in_mask,
        loss_valid_critic=loss_valid_critic,
        rewards_qol=rewards_qol,
        rewards_pop=rewards_pop,
        costs_feas=costs_feas,
        costs_guard=costs_guard,
        executed_action_summary_seq=exec_action,
        aux_dynamics_cont_targets=aux_cont,
        aux_dynamics_event_targets=aux_events,
        aux_viability_targets=aux_viab,
    )

    qol_support = SymlogHLGaussSupport.fit_qol(ref_scale=20.0)
    pop_support = SymlogHLGaussSupport.fit_population(
        ref_scale=500.0, train_returns=torch.tensor([0.0, 5000.0])
    )
    v_cfg = R6VFitConfig(lr=6e-3, aux_dynamics_weight=0.5, aux_viability_weight=0.1, epochs=4)
    task_opt = torch.optim.AdamW(tc.parameters(), lr=v_cfg.lr, weight_decay=v_cfg.weight_decay)
    cost_opt = torch.optim.AdamW(cc.parameters(), lr=v_cfg.lr, weight_decay=v_cfg.weight_decay)
    gn_state = GradNormState()

    eval_before = evaluate_r6_critics(tc, cc, [batch], qol_support, pop_support, v_cfg)
    history = [
        fit_r6_critics_epoch(
            tc,
            cc,
            [batch],
            qol_support,
            pop_support,
            v_cfg,
            task_optimizer=task_opt,
            cost_optimizer=cost_opt,
            gradnorm_state=gn_state,
            refresh_targets=True,
        )
        for _ in range(5)
    ]
    eval_after = evaluate_r6_critics(tc, cc, [batch], qol_support, pop_support, v_cfg)

    # Losses decrease cleanly and GradNorm keeps w_qol + w_pop == 2.0.
    assert history[-1].loss_qol < history[0].loss_qol
    assert history[-1].loss_pop < history[0].loss_pop
    assert history[-1].total_cost_loss < history[0].total_cost_loss
    assert history[-1].loss_aux_dynamics < history[0].loss_aux_dynamics
    assert math.isclose(gn_state.w_qol + gn_state.w_pop, 2.0, rel_tol=1e-12, abs_tol=1e-12)

    # aux_dynamics R^2 improves dramatically.
    assert eval_after.aux_dynamics_r2 > eval_before.aux_dynamics_r2 + 0.3

    # HL-Gauss < 0.1% boundary-bin gate fails cleanly when logits saturate a boundary bin.
    with torch.no_grad():
        tc.qol_head.bias.zero_()
        tc.qol_head.bias[-1] = 20.0  # force mass into top boundary bin K-1
    eval_clipped = evaluate_r6_critics(tc, cc, [batch], qol_support, pop_support, v_cfg)
    assert not eval_clipped.hl_gauss_gate_passed
    assert eval_clipped.hl_gauss_boundary_mass > 0.001
    assert eval_clipped.stability_verdict.status == "abort"
    assert not eval_clipped.passed

    # Conversely, well-centered interior logits pass the < 0.1% P2 boundary-bin gate cleanly!
    with torch.no_grad():
        tc.qol_head.weight.zero_()
        tc.qol_head.bias.fill_(-10.0)
        tc.qol_head.bias[50] = 10.0
        tc.pop_head.weight.zero_()
        tc.pop_head.bias.fill_(-10.0)
        tc.pop_head.bias[50] = 10.0
    eval_clean = evaluate_r6_critics(tc, cc, [batch], qol_support, pop_support, v_cfg)
    assert eval_clean.hl_gauss_gate_passed
    assert eval_clean.hl_gauss_boundary_mass < 0.001


def test_stage1_a_fit_ranking_and_amendment_a_gates() -> None:
    torch.manual_seed(33)
    cfg = _small_config()
    tc = ElderTaskCriticV2(cfg)
    adv = ElderActionAdvantageV2(cfg)

    bsz = 6
    obs = _make_obs(bsz, include_privileged=True, seed=33)
    with torch.no_grad():
        tc_out = tc.forward_step(obs)

    # Candidate actions vary Farmer specialty allocation monotonically with target advantage.
    shares = torch.linspace(0.05, 0.90, bsz)
    cand_dict = _make_action_sample(bsz, mode_idx=1, spec_farmer=0.5).as_dict()
    cand_spec = torch.zeros((bsz, SPECIALTY_ROWS), dtype=torch.float32)
    cand_spec[:, 0] = 1.0 - shares
    cand_spec[:, 2] = shares
    cand_dict["labor_specialty_allocation"] = cand_spec
    cand_action = ActionSchema13Sample.from_mapping(cand_dict)
    anchor_action = _make_action_sample(bsz, mode_idx=0, spec_farmer=0.25)

    true_delta = 1.2 * (shares - 0.25)
    target_diff = {
        "qol": true_delta,
        "pop": 1.5 * true_delta,
        "feas": -0.8 * true_delta,
        "guard": -0.6 * true_delta,
    }
    se_diff = {
        "qol": torch.full((bsz,), 0.25),
        "pop": torch.full((bsz,), 0.35),
        "feas": torch.full((bsz,), 0.20),
        "guard": torch.full((bsz,), 0.20),
    }

    batch = Stage1AnchorBatch(
        encoded_critic=tc_out.encoded,
        critic_h_t=tc_out.h_next,
        candidate_action=cand_action,
        anchor_action=anchor_action,
        population=torch.full((bsz,), 20, dtype=torch.int64),
        target_diff=target_diff,
        se_diff=se_diff,
    )

    a_cfg = R6AFitConfig(lr=3e-3)
    opt = torch.optim.AdamW(adv.parameters(), lr=a_cfg.lr, weight_decay=a_cfg.weight_decay)

    # At zero-init, Amendment-A gates fail cleanly (signal=0, ordering=0.5, slope=0).
    init_preds = {h: torch.zeros(bsz) for h in target_diff}
    init_report = evaluate_amendment_a_gates(init_preds, target_diff, a_cfg)
    assert not init_report.all_passed

    m1 = fit_r6_advantage_stage1(adv, [batch], a_cfg, optimizer=opt, epochs=1)
    m_end = fit_r6_advantage_stage1(adv, [batch], a_cfg, optimizer=opt, epochs=25)

    assert m_end.total_loss < m1.total_loss
    assert m_end.gate_report.all_passed
    for head in ("qol", "pop", "feas", "guard"):
        hm = m_end.gate_report.per_head[head]
        assert hm.signal >= a_cfg.min_signal
        assert hm.ordering >= a_cfg.min_ordering
        assert a_cfg.slope_bounds[0] <= hm.slope <= a_cfg.slope_bounds[1]

    # Out-of-bounds calibration slope (10x scaled predictions) fails Amendment-A gate.
    bad_slope = evaluate_amendment_a_gates(
        {"qol": 0.1 * true_delta}, {"qol": true_delta}, a_cfg
    )
    assert bad_slope.per_head["qol"].slope > a_cfg.slope_bounds[1]
    assert not bad_slope.all_passed


def test_wp_c_stage2_a_refit_and_strict_bitwise_v_guard() -> None:
    torch.manual_seed(44)
    cfg = _small_config()
    tc = ElderTaskCriticV2(cfg)
    cc = ElderCostCriticsV2(cfg)
    adv = ElderActionAdvantageV2(cfg)

    mem_spec = ElderMemorySpec(
        actor_h_dim=cfg.gru_dim,
        task_critic_h_dim=cfg.gru_dim,
        cost_critic_h_dim=cfg.cost_gru_dim,
        episodic_window=cfg.episodic_window,
        episodic_dim=cfg.gru_dim,
    )
    root_state = ElderMemoryState.zeros(mem_spec, camp_id=10)
    root_snap = RecurrentStateSnapshot(
        world_seed=90100, branch_id="main", spec=mem_spec, entries={10: root_state}
    )

    paired_samples: list[PairedBranchAdvantageSample] = []
    for idx in range(3):
        root_obs = _make_obs(1, include_privileged=True, seed=100 + idx)
        act_a = _make_action_sample(1, mode_idx=1, spec_farmer=0.75)
        act_b = _make_action_sample(1, mode_idx=0, spec_farmer=0.10)
        rec = PairedBranchRecord(
            root_mem_snapshot=root_snap,
            a_return=50.0 + 5.0 * idx,
            b_return=42.0 + 4.0 * idx,
            branch_prob=0.25,
            inv_var_weight=1.0 / (1.0 + 0.1 * idx),
            focal_camp_id=10,
            decision_idx=idx,
            stream_idx=0,
            a_first_matches_rollout=True,
        )
        paired_samples.append(
            PairedBranchAdvantageSample(
                record=rec,
                root_obs=root_obs,
                action_a=act_a,
                action_b=act_b,
                population=torch.tensor([20], dtype=torch.int64),
                return_diffs={"qol": rec.return_difference, "pop": 2.0 * rec.return_difference},
            )
        )

    unbr_obs = _make_obs(2, include_privileged=True, seed=200)
    with torch.no_grad():
        tc_u = tc.forward_step(unbr_obs)
    unbranched = UnbranchedSingleBatch(
        encoded_critic=tc_u.encoded,
        critic_h_t=tc_u.h_next,
        action=_make_action_sample(2, mode_idx=1, spec_farmer=0.6),
        population=torch.tensor([20, 20], dtype=torch.int64),
        target_advantages={"qol": torch.tensor([1.5, -1.0]), "pop": torch.tensor([3.0, -2.0])},
    )

    tc_before = {k: p.detach().clone() for k, p in tc.named_parameters()}
    cc_before = {k: p.detach().clone() for k, p in cc.named_parameters()}

    a_cfg = R6AFitConfig(lr=6e-3)
    opt = torch.optim.AdamW(adv.parameters(), lr=a_cfg.lr, weight_decay=a_cfg.weight_decay)

    m0 = fit_r6_advantage_wp_c_stage2(
        adv, tc, paired_samples, a_cfg, optimizer=opt, unbranched_batch=unbranched, cost_critics=cc
    )
    m_last = m0
    for _ in range(4):
        m_last = fit_r6_advantage_wp_c_stage2(
            adv,
            tc,
            paired_samples,
            a_cfg,
            optimizer=opt,
            unbranched_batch=unbranched,
            cost_critics=cc,
        )

    assert m0.v_guard_passed and m_last.v_guard_passed
    assert m_last.total_loss < m0.total_loss
    assert m_last.paired_loss < m0.paired_loss
    # Bitwise critic V immutability verification!
    for k, p in tc.named_parameters():
        assert torch.equal(p.detach(), tc_before[k])
    for k, p in cc.named_parameters():
        assert torch.equal(p.detach(), cc_before[k])

    # Verify v_guard raises RuntimeError immediately if an optimizer ever mutates critic V!
    class _CriticMutatingOpt(torch.optim.SGD):
        def step(self, closure: object = None) -> None:  # type: ignore[override]
            super().step()
            with torch.no_grad():
                tc.qol_head.bias.add_(1e-6)

    bad_opt = _CriticMutatingOpt(adv.parameters(), lr=1e-3)
    with pytest.raises(RuntimeError, match="v_guard violation"):
        fit_r6_advantage_wp_c_stage2(
            adv, tc, paired_samples[:1], a_cfg, optimizer=bad_opt
        )


def test_amendment_b_warmup_actor_update_kl_cap_rollback_and_accept() -> None:
    torch.manual_seed(88)
    cfg = _small_config()
    actor = ElderActorV2(cfg)

    bsz, seq_len = 2, 4
    obs_seq = _make_obs(bsz, seq_len=seq_len, include_privileged=False, seed=88)
    masks_seq = _make_obs_masks(bsz, seq_len=seq_len)
    dt_prev_seq = torch.full((bsz, seq_len), 5.0)
    dt_prev_seq[:, 0] = 0.0
    dt_next_seq = torch.full((bsz, seq_len), 5.0)
    season_seq = torch.zeros((bsz, seq_len))
    ep_start = torch.zeros((bsz, seq_len), dtype=torch.bool)
    ep_start[:, 0] = True

    # Sample actions & latents from the current actor.
    h = torch.zeros(bsz, cfg.gru_dim)
    ep_buf: torch.Tensor | None = None
    ep_val: torch.Tensor | None = None
    samples = []
    latents = []
    gen = torch.Generator().manual_seed(88)
    with torch.no_grad():
        for t in range(seq_len):
            out = actor.sample_step(
                {k: v[:, t] for k, v in obs_seq.items()},
                {k: v[:, t] for k, v in masks_seq.items()},
                h_prev=h,
                dt_prev=dt_prev_seq[:, t],
                dt_next=dt_next_seq[:, t],
                season_phase=season_seq[:, t],
                episode_start=ep_start[:, t],
                episodic_memory=ep_buf,
                episodic_valid_mask=ep_val,
                generator=gen,
            )
            h = out.h_next
            ep_buf = out.episodic_buf_next
            ep_val = out.episodic_valid_next
            samples.append(out.sample)
            latents.append(out.latents)
    actions_seq = ActionSchema13Sample.from_mapping(
        {
            head.name: torch.stack([getattr(s, head.name) for s in samples], dim=1)
            for head in ACTION_SCHEMA_13_HEADS
        }
    )
    latents_seq = ActionLatents(
        specialty_latent=torch.stack([x.specialty_latent for x in latents], dim=1),
        activity_latent=torch.stack([x.activity_latent for x in latents], dim=1),
        trade_value_latent=torch.stack([x.trade_value_latent for x in latents], dim=1),
        log_gaussian_latents={
            k: torch.stack([x.log_gaussian_latents[k] for x in latents], dim=1)
            for k in latents[0].log_gaussian_latents
        },
    )
    advantages = torch.tensor([[3.0, -2.0, 2.5, -1.5], [-2.5, 3.0, -1.0, 2.0]])
    a_cfg = R6AFitConfig(warmup_kl_cap=WARMUP_KL_CAP)

    # 1. Aggressive LR triggers approx_kl > 0.005 -> automatic transactional rollback!
    big_opt = build_r6_actor_optimizer(
        actor, R6ActorOptimConfig(encoder_lr=5e-2, gru_lr=5e-2, head_lr=1e-1)
    )
    weights_before = {k: p.detach().clone() for k, p in actor.named_parameters()}
    res_rb = warmup_actor_update(
        actor,
        big_opt,
        obs_seq,
        masks_seq,
        actions_seq,
        latents_seq,
        advantages,
        dt_prev_seq=dt_prev_seq,
        dt_next_seq=dt_next_seq,
        season_phase_seq=season_seq,
        config=a_cfg,
        episode_start=ep_start,
    )
    assert not res_rb.applied
    assert res_rb.rolled_back
    assert res_rb.approx_kl > WARMUP_KL_CAP
    assert len(big_opt.state) == 0
    for k, p in actor.named_parameters():
        assert torch.equal(p.detach(), weights_before[k])

    # 2. Conservative LR stays strictly below WARMUP_KL_CAP -> update accepted!
    small_opt = build_r6_actor_optimizer(
        actor, R6ActorOptimConfig(encoder_lr=1e-6, gru_lr=1e-5, head_lr=3e-5)
    )
    res_ok = warmup_actor_update(
        actor,
        small_opt,
        obs_seq,
        masks_seq,
        actions_seq,
        latents_seq,
        advantages,
        dt_prev_seq=dt_prev_seq,
        dt_next_seq=dt_next_seq,
        season_phase_seq=season_seq,
        config=a_cfg,
        episode_start=ep_start,
    )
    assert res_ok.applied
    assert not res_ok.rolled_back
    assert 0.0 <= res_ok.approx_kl <= WARMUP_KL_CAP
    assert any(not torch.equal(p.detach(), weights_before[k]) for k, p in actor.named_parameters())
