"""Comprehensive tests for the Round 6 Option A1 + C1-hook model suite."""

from __future__ import annotations

import torch

from anthropocene_rl.r6.r6_action_codec import (
    ACTION_SCHEMA_13_HEADS,
    RETRY_FROZEN_HEADS,
    RETRY_RESAMPLED_HEADS,
    ActionSchema13Sample,
)
from anthropocene_rl.r6.r6_actor_optim import (
    ACTOR_PARAM_GROUPS,
    R6ActorOptimConfig,
    build_r6_actor_optimizer,
    classify_actor_param_group,
)
from anthropocene_rl.r6.r6_contracts import (
    ACTIVITY_FEATURE_WIDTH,
    ACTIVITY_ROWS,
    ACTOR_GLOBAL_TOKEN_CAP,
    ACTOR_MODEL_GLOBAL_SETS,
    CORE_WIDTH,
    CRITIC_GLOBAL_TOKEN_CAP,
    R5_COMPAT_ADAPTER_SPEC,
    ROLE_ROWS,
    SPECIALTY_ROWS,
    TRADE_GROUP_ROWS,
)
from anthropocene_rl.r6.r6_model import (
    ACTOR_AUX_DELTA_DIM,
    AUX_DYNAMICS_CONT_DIM,
    AUX_DYNAMICS_EVENT_DIM,
    AUX_VIABILITY_DIM,
    ActionLatents,
    ElderActionAdvantageV2,
    ElderActorV2,
    ElderCostCriticsV2,
    ElderObservationEncoderV2,
    ElderTaskCriticV2,
    R6ModelConfig,
    build_causal_episodic_windows,
)
from anthropocene_rl.r6.r6_privileged import PRIVILEGED_CRITIC_PREFIX, PRIVILEGED_LAYOUT_V2


def _count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _small_config(**overrides: object) -> R6ModelConfig:
    base: dict[str, object] = {
        "d_model": 32,
        "num_heads": 4,
        "d_ff": 48,
        "actor_loc_layers": 1,
        "actor_glob_layers": 1,
        "critic_loc_layers": 1,
        "critic_glob_layers": 1,
        "cost_d_model": 24,
        "cost_heads": 3,
        "cost_d_ff": 36,
        "cost_loc_layers": 1,
        "cost_glob_layers": 1,
        "gru_dim": 48,
        "cost_gru_dim": 32,
        "num_registers": 4,
        "hl_gauss_bins": 101,
    }
    base.update(overrides)
    return R6ModelConfig(**base)  # type: ignore[arg-type]


def _make_r6_obs(
    bsz: int,
    *,
    seq_len: int | None = None,
    include_privileged: bool = False,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    lead = (bsz,) if seq_len is None else (bsz, seq_len)
    obs: dict[str, torch.Tensor] = {
        "village_core": torch.randn((*lead, CORE_WIDTH), generator=g),
        "activities": torch.randn(
            (*lead, ROLE_ROWS, ACTIVITY_ROWS, ACTIVITY_FEATURE_WIDTH), generator=g
        ),
        "activities_present": torch.ones((*lead, ROLE_ROWS, ACTIVITY_ROWS), dtype=torch.bool),
    }
    for spec in ACTOR_MODEL_GLOBAL_SETS:
        obs[spec.name] = torch.randn((*lead, spec.max_rows, spec.width), generator=g)
        present = torch.ones((*lead, spec.max_rows), dtype=torch.bool)
        if spec.max_rows > 2 and spec.name != "specialties":
            present[..., -1] = False
        obs[f"{spec.name}_present"] = present

    if include_privileged:
        for fam in PRIVILEGED_LAYOUT_V2.families:
            key = f"{PRIVILEGED_CRITIC_PREFIX}{fam.name}"
            obs[key] = torch.randn((*lead, fam.rows, fam.width), generator=g)
            obs[f"{key}_present"] = torch.ones((*lead, fam.rows), dtype=torch.bool)
    return obs


def _make_obs_masks(
    bsz: int,
    *,
    seq_len: int | None = None,
    all_inactive_optional: bool = False,
) -> dict[str, torch.Tensor]:
    lead = (bsz,) if seq_len is None else (bsz, seq_len)
    opt = not all_inactive_optional

    mov_mask = torch.zeros((*lead, 4), dtype=torch.bool)
    mov_mask[..., 0] = True  # Stay always legal
    if opt:
        mov_mask[..., 1:] = True

    fission_mask = torch.ones((*lead, 3), dtype=torch.bool)
    spec_mask = torch.zeros((*lead, SPECIALTY_ROWS), dtype=torch.bool)
    spec_mask[..., 0] = True  # idle
    spec_mask[..., 1:4] = True  # 3 active roles

    act_mask = torch.zeros((*lead, ROLE_ROWS, ACTIVITY_ROWS), dtype=torch.bool)
    act_mask[..., :, 0] = True  # idle activity legal for every role
    act_mask[..., 0:3, 1:4] = True

    weir_mask = torch.zeros((*lead, 9), dtype=torch.bool)
    irrig_mask = torch.zeros((*lead, 8), dtype=torch.bool)
    if opt:
        weir_mask[..., 0:3] = True
        weir_mask[..., 8] = True
        irrig_mask[..., 0:2] = True
        irrig_mask[..., 7] = True

    return {
        "movement_mode_mask": mov_mask,
        "fission_policy_mask": fission_mask,
        "civic_enabled": torch.full(lead, opt, dtype=torch.bool),
        "subsistence_enabled": torch.full(lead, opt, dtype=torch.bool),
        "pasture_enabled": torch.full(lead, opt, dtype=torch.bool),
        "livestock_enabled": torch.full(lead, opt, dtype=torch.bool),
        "expeditions_enabled": torch.full(lead, opt, dtype=torch.bool),
        "scouting_enabled": torch.full(lead, opt, dtype=torch.bool),
        "clothing_protection_enabled": torch.full(lead, opt, dtype=torch.bool),
        "local_site_mask": torch.full((*lead, 7), opt, dtype=torch.bool),
        "regional_mask": torch.full((*lead, 12), opt, dtype=torch.bool),
        "weir_target_mask": weir_mask,
        "irrigation_target_mask": irrig_mask,
        "pasture_destination_mask": torch.full((*lead, 8), opt, dtype=torch.bool),
        "expedition_site_mask": torch.full((*lead, 12), opt, dtype=torch.bool),
        "livestock_species_mask": torch.full((*lead, 6), opt, dtype=torch.bool),
        "trade_eligible": torch.full(lead, opt, dtype=torch.bool),
        "trade_group_mask": torch.full((*lead, TRADE_GROUP_ROWS), opt, dtype=torch.bool),
        "specialty_mask": spec_mask,
        "activity_mask": act_mask,
        "population": torch.full(lead, 20, dtype=torch.int64),
        "scout_dispatch_population": torch.full(lead, 2, dtype=torch.int64),
    }


def _slice_mapping(data: dict[str, torch.Tensor], t: int) -> dict[str, torch.Tensor]:
    return {k: v[:, t] for k, v in data.items()}


def _stack_samples(samples: list[ActionSchema13Sample]) -> ActionSchema13Sample:
    stacked = {
        head.name: torch.stack([getattr(s, head.name) for s in samples], dim=1)
        for head in ACTION_SCHEMA_13_HEADS
    }
    return ActionSchema13Sample.from_mapping(stacked)


def _stack_latents(latents: list[ActionLatents]) -> ActionLatents:
    lg_keys = tuple(latents[0].log_gaussian_latents.keys())
    return ActionLatents(
        specialty_latent=torch.stack([item.specialty_latent for item in latents], dim=1),
        activity_latent=torch.stack([item.activity_latent for item in latents], dim=1),
        trade_value_latent=torch.stack([item.trade_value_latent for item in latents], dim=1),
        log_gaussian_latents={
            k: torch.stack([item.log_gaussian_latents[k] for item in latents], dim=1)
            for k in lg_keys
        },
    )


def test_default_parameter_counts_zero_k_bias_and_optimizer_partition() -> None:
    # Default R6ModelConfig is Option C1: episodic_window=16, cost_episodic_window=0.
    cfg = R6ModelConfig()
    assert cfg.episodic_window == 16
    assert cfg.cost_episodic_window == 0
    assert R6ModelConfig.from_dict(cfg.to_dict()) == cfg

    actor = ElderActorV2(cfg)
    task_critic = ElderTaskCriticV2(cfg)
    task_critic_split = ElderTaskCriticV2(R6ModelConfig(split_task_gru=True))
    cost_critics = ElderCostCriticsV2(cfg)
    advantage = ElderActionAdvantageV2(cfg)

    # Exact token caps (189 actor / 260 critic).
    assert actor.encoder.global_token_cap == ACTOR_GLOBAL_TOKEN_CAP == 189
    assert task_critic.encoder.global_token_cap == CRITIC_GLOBAL_TOKEN_CAP == 260
    assert cost_critics.feasibility.encoder.global_token_cap == CRITIC_GLOBAL_TOKEN_CAP == 260

    # Exact core sub-block single-parameter checks (including GTrXL episodic attention = 656,256).
    assert _count_params(actor.encoder.register_readout) == 131_840
    assert _count_params(actor.temporal_fuse) == 95_232
    assert actor.gru is not None and _count_params(actor.gru) == 397_312
    assert actor.episodic_attn is not None and _count_params(actor.episodic_attn) == 656_256
    assert _count_params(actor.m2e_film) == 82_432
    assert _count_params(task_critic.temporal_fuse) == 128_000
    assert task_critic.gru is not None and _count_params(task_critic.gru) == 397_312
    assert (
        task_critic.episodic_attn is not None
        and _count_params(task_critic.episodic_attn) == 656_256
    )
    assert cost_critics.feasibility.gru is not None
    assert _count_params(cost_critics.feasibility.gru) == 100_352
    assert cost_critics.feasibility.episodic_attn is None
    assert cost_critics.settlement_guard.episodic_attn is None

    # Exact Option C1 network budgets + exact +397,312 split-GRU delta.
    n_actor = _count_params(actor)
    n_tc = _count_params(task_critic)
    n_tc_split = _count_params(task_critic_split)
    n_cc = _count_params(cost_critics)
    n_adv = _count_params(advantage)

    assert n_actor == 2_508_353
    assert n_tc == 2_588_394
    assert n_tc_split - n_tc == 397_312
    assert n_cc == 1_129_858
    assert n_actor + n_tc + n_cc == 6_226_605
    assert n_adv == 604_676
    assert n_actor + n_tc + n_cc + n_adv == 6_831_281

    # Option A1 ablation (episodic_window=0) matches exact baseline counts cleanly.
    cfg_a1 = R6ModelConfig(episodic_window=0)
    actor_a1 = ElderActorV2(cfg_a1)
    tc_a1 = ElderTaskCriticV2(cfg_a1)
    assert actor_a1.episodic_attn is None and tc_a1.episodic_attn is None
    assert _count_params(actor_a1) == 1_852_097
    assert _count_params(tc_a1) == 1_932_138
    assert _count_params(actor_a1) + _count_params(tc_a1) + n_cc == 4_914_093

    # Zero K-bias parameters anywhere across all 5 models (including GTrXL episodic cross-attn).
    for mod in (actor, task_critic, task_critic_split, cost_critics, advantage):
        k_biases = [name for name, _ in mod.named_parameters() if "k_proj.bias" in name]
        assert k_biases == []

    # 3-group actor AdamW partitions 100% of Option C1 actor parameters cleanly across
    # encoder / gru (incl. episodic_attn) / heads, and excludes b_g / norms from weight decay.
    opt = build_r6_actor_optimizer(actor, R6ActorOptimConfig())
    group_totals = {name: 0 for name in ACTOR_PARAM_GROUPS}
    by_name: dict[str, set[str]] = {}
    for group in opt.param_groups:
        group_totals[str(group["group_name"])] += sum(p.numel() for p in group["params"])
        by_name[str(group["name"])] = set(group["param_names"])
    assert sum(group_totals.values()) == n_actor
    assert group_totals["encoder"] == _count_params(actor.encoder)
    assert group_totals["gru"] == (
        _count_params(actor.temporal_fuse)
        + _count_params(actor.gru)
        + _count_params(actor.episodic_attn)
        + _count_params(actor.m2e_film)
    )
    assert group_totals["heads"] == _count_params(actor.heads)
    assert "episodic_attn.b_g" in by_name["gru:no_decay"]
    assert "episodic_attn.norm_q.weight" in by_name["gru:no_decay"]
    assert "episodic_attn.cross_attn.q_proj.weight" in by_name["gru:decay"]
    for name, _ in actor.named_parameters():
        assert classify_actor_param_group(name) in ACTOR_PARAM_GROUPS


def test_actor_rejects_privileged_keys_and_encoder_dead_column_zeroing() -> None:
    cfg = _small_config()
    actor = ElderActorV2(cfg)
    obs = _make_r6_obs(2, include_privileged=True)
    masks = _make_obs_masks(2)

    try:
        actor.forward_step(obs)
        raise AssertionError("ElderActorV2 must reject privileged keys")
    except ValueError as exc:
        assert "privileged" in str(exc).lower()

    try:
        actor.sample_step(obs, masks)
        raise AssertionError("ElderActorV2.sample_step must reject privileged keys")
    except ValueError as exc:
        assert "privileged" in str(exc).lower()

    # zero_dead_input_columns zeroes first-layer projection weights across actor & critic families.
    enc = ElderObservationEncoderV2(cfg, include_privileged=True)
    core_dead = torch.zeros(CORE_WIDTH, dtype=torch.bool)
    core_dead[:5] = True
    unlocks_dead = torch.zeros(54, dtype=torch.bool)
    unlocks_dead[-3:] = True
    counts = enc.zero_dead_input_columns(
        {"village_core": core_dead, "privileged__unlocks": unlocks_dead}
    )
    assert counts == {"village_core": 5, "privileged__unlocks": 3}
    assert bool((enc.core_proj.weight[:, core_dead] == 0.0).all().item())
    unlocks_proj = enc.priv_projs["unlocks"]
    assert isinstance(unlocks_proj, torch.nn.Linear)
    assert bool((unlocks_proj.weight[:, unlocks_dead] == 0.0).all().item())

    # Wire-level unjoined labor_resources + commodities join works cleanly.
    wire_obs = _make_r6_obs(2, include_privileged=False)
    wire_obs.pop("resources_commodities")
    wire_obs.pop("resources_commodities_present")
    wire_obs["labor_resources"] = torch.randn(2, 28, 10)
    wire_obs["commodities"] = torch.randn(2, 23, 10)
    encoded_wire = actor.encoder(wire_obs, return_attn_entropy=True)
    assert encoded_wire.global_tokens.shape == (2, ACTOR_GLOBAL_TOKEN_CAP, cfg.d_model)
    assert encoded_wire.attn_entropy is not None
    assert set(encoded_wire.attn_entropy) == {"local_0", "global_0"}


def test_actor_step_vs_sequence_parity_retry_dormant_and_inactive_zero() -> None:
    torch.manual_seed(123)
    cfg = _small_config()
    assert cfg.episodic_window == 16
    actor = ElderActorV2(cfg)
    actor.eval()

    bsz, seq_len = 3, 6
    obs_seq = _make_r6_obs(bsz, seq_len=seq_len, include_privileged=False, seed=3)
    masks_seq = _make_obs_masks(bsz, seq_len=seq_len)
    dt_prev_seq = torch.tensor(
        [
            [0.0, 20.0, 0.0, 5.0, 5.0, 1.0],
            [0.0, 10.0, 10.0, 0.0, 20.0, 0.5],
            [0.0, 1.0, 0.0, 0.25, 0.25, 0.25],
        ],
        dtype=torch.float32,
    )
    dt_next_seq = torch.full((bsz, seq_len), 5.0, dtype=torch.float32)
    season_seq = torch.linspace(0.0, 0.75, seq_len).unsqueeze(0).expand(bsz, -1).contiguous()
    prev_act_seq = torch.randn(bsz, seq_len, 64)
    prev_fb_seq = torch.randn(bsz, seq_len, 24)
    pers_base = torch.tensor([[0.5, 0.5], [0.9, 0.1], [0.1, 0.9]])
    pers_seq = pers_base.unsqueeze(1).expand(-1, seq_len, -1)

    episode_start = torch.zeros((bsz, seq_len), dtype=torch.bool)
    episode_start[:, 0] = True
    episode_start[1, 4] = True

    is_dormant = torch.zeros((bsz, seq_len), dtype=torch.bool)
    is_dormant[0, 3:5] = True

    is_retry = torch.zeros((bsz, seq_len), dtype=torch.bool)
    is_retry[0, 2] = True
    is_retry[1, 3] = True
    is_retry[2, 2] = True

    h = torch.zeros(bsz, cfg.gru_dim)
    ep_buf = torch.zeros(bsz, cfg.episodic_window, cfg.gru_dim)
    ep_valid = torch.zeros(bsz, cfg.episodic_window, dtype=torch.bool)
    gen = torch.Generator().manual_seed(77)
    samples: list[ActionSchema13Sample] = []
    latents_list: list[ActionLatents] = []
    step_lps: list[torch.Tensor] = []
    step_ents: list[torch.Tensor] = []
    step_s: list[torch.Tensor] = []
    step_aux: list[torch.Tensor] = []

    prev_sample: ActionSchema13Sample | None = None
    prev_latents: ActionLatents | None = None
    for t in range(seq_len):
        h_before = h.clone()
        ep_buf_before = ep_buf.clone()
        ep_val_before = ep_valid.clone()
        out = actor.sample_step(
            _slice_mapping(obs_seq, t),
            _slice_mapping(masks_seq, t),
            h_prev=h,
            prev_executed_action=prev_act_seq[:, t],
            prev_feedback=prev_fb_seq[:, t],
            dt_prev=dt_prev_seq[:, t],
            dt_next=dt_next_seq[:, t],
            season_phase=season_seq[:, t],
            personality=pers_seq[:, t],
            episode_start=episode_start[:, t],
            is_dormant=is_dormant[:, t],
            is_zero_time_retry=is_retry[:, t],
            frozen_sample=prev_sample,
            frozen_latents=prev_latents,
            episodic_memory=ep_buf,
            episodic_valid_mask=ep_valid,
            generator=gen,
        )
        assert out.episodic_buf_next is not None and out.episodic_valid_next is not None
        # Verify retry/dormant NEVER mutate episodic ring buffers, and retry never mutates h.
        for b in range(bsz):
            if bool(is_retry[b, t].item()):
                torch.testing.assert_close(out.h_next[b], h_before[b], rtol=0.0, atol=0.0)
                assert torch.equal(out.episodic_buf_next[b], ep_buf_before[b])
                assert torch.equal(out.episodic_valid_next[b], ep_val_before[b])
                for hname in RETRY_FROZEN_HEADS:
                    assert float(out.head_log_probs[hname][b].item()) == 0.0
                    assert float(out.head_entropies[hname][b].item()) == 0.0
                expected_retry_lp = sum(
                    out.head_log_probs[hname][b] for hname in RETRY_RESAMPLED_HEADS
                )
                torch.testing.assert_close(
                    out.total_log_prob[b], expected_retry_lp, rtol=0.0, atol=1e-6
                )
            elif bool(is_dormant[b, t].item()):
                assert torch.equal(out.episodic_buf_next[b], ep_buf_before[b])
                assert torch.equal(out.episodic_valid_next[b], ep_val_before[b])
            elif bool(episode_start[b, t].item()):
                assert int(out.episodic_valid_next[b].sum().item()) == 1
                assert bool(out.episodic_valid_next[b, -1].item()) is True
                assert torch.equal(out.episodic_buf_next[b, -1], out.h_next[b])
        h = out.h_next
        ep_buf = out.episodic_buf_next
        ep_valid = out.episodic_valid_next
        samples.append(out.sample)
        latents_list.append(out.latents)
        zero_lp = torch.zeros_like(out.total_log_prob)
        step_lps.append(torch.where(is_dormant[:, t], zero_lp, out.total_log_prob))
        step_ents.append(torch.where(is_dormant[:, t], zero_lp, out.total_entropy))
        step_s.append(out.s_t)
        step_aux.append(out.aux_delta)
        prev_sample = out.sample
        prev_latents = out.latents

    seq_out = actor.evaluate_sequence(
        obs_seq,
        masks_seq,
        _stack_samples(samples),
        _stack_latents(latents_list),
        dt_prev_seq=dt_prev_seq,
        dt_next_seq=dt_next_seq,
        season_phase_seq=season_seq,
        prev_executed_action_seq=prev_act_seq,
        prev_feedback_seq=prev_fb_seq,
        personality_seq=pers_seq,
        episode_start=episode_start,
        is_dormant=is_dormant,
        is_zero_time_retry=is_retry,
        return_telemetry=True,
    )
    torch.testing.assert_close(
        seq_out.total_log_prob, torch.stack(step_lps, dim=1), rtol=1e-6, atol=1e-5
    )
    torch.testing.assert_close(
        seq_out.total_entropy, torch.stack(step_ents, dim=1), rtol=1e-6, atol=1e-5
    )
    torch.testing.assert_close(seq_out.s_seq, torch.stack(step_s, dim=1), rtol=0, atol=1e-5)
    torch.testing.assert_close(seq_out.h_last, h, rtol=0, atol=1e-5)
    assert seq_out.episodic_buf_last is not None and seq_out.episodic_valid_last is not None
    torch.testing.assert_close(seq_out.episodic_buf_last, ep_buf, rtol=0, atol=1e-5)
    assert torch.equal(seq_out.episodic_valid_last, ep_valid)
    torch.testing.assert_close(seq_out.aux_delta, torch.stack(step_aux, dim=1), rtol=0, atol=1e-5)
    assert seq_out.aux_delta.shape == (bsz, seq_len, ACTOR_AUX_DELTA_DIM)
    assert seq_out.gru_gates is not None and seq_out.attn_entropy is not None

    # Inactive optional heads contribute exact 0.0 log-prob and 0.0 entropy (zero NaNs).
    inact_obs = _make_r6_obs(2, include_privileged=False, seed=9)
    inact_masks = _make_obs_masks(2, all_inactive_optional=True)
    inact_out = actor.sample_step(inact_obs, inact_masks, deterministic=True)
    assert bool(torch.isfinite(inact_out.total_log_prob).all().item())
    assert bool(torch.isfinite(inact_out.total_entropy).all().item())
    for hname in (
        "movement_mode",
        "immigration_policy",
        "civic_focus",
        "pasture_mode",
        "expedition_mode",
        "local_site_ptr",
        "regional_ptr",
        "weir_target_row",
        "irrigation_target_row",
        "pasture_destination_row",
        "expedition_site_row",
        "livestock_species_index",
        "trade_gate",
        "trade_value",
        "trade_export_share",
        "fish_home_percent",
        "pasture_max_price",
        "livestock_target_animals",
    ):
        assert bool((inact_out.head_log_probs[hname] == 0.0).all().item())
        assert bool((inact_out.head_entropies[hname] == 0.0).all().item())

    # Action-history dropout=1.0 zeroes prev_executed_action in train() mode only.
    actor.train()
    pa = torch.randn(2, 64)
    s_drop_a, *_ = actor.forward_step(
        inact_obs, prev_executed_action=pa, action_history_dropout=1.0
    )
    s_drop_b, *_ = actor.forward_step(
        inact_obs, prev_executed_action=torch.zeros_like(pa), action_history_dropout=0.0
    )
    torch.testing.assert_close(s_drop_a, s_drop_b, rtol=0.0, atol=0.0)


def test_task_and_cost_critics_step_vs_sequence_parity_and_retry_value() -> None:
    torch.manual_seed(55)
    for split_gru in (False, True):
        cfg = _small_config(split_task_gru=split_gru)
        assert cfg.episodic_window == 16 and cfg.cost_episodic_window == 0
        tc = ElderTaskCriticV2(cfg)
        cc = ElderCostCriticsV2(cfg)
        tc.eval()
        cc.eval()

        bsz, seq_len = 2, 5
        obs_seq = _make_r6_obs(bsz, seq_len=seq_len, include_privileged=True, seed=11)
        dt_prev_seq = torch.tensor(
            [[0.0, 20.0, 0.0, 5.0, 1.0], [0.0, 5.0, 5.0, 0.0, 20.0]], dtype=torch.float32
        )
        dt_next_seq = torch.full((bsz, seq_len), 5.0, dtype=torch.float32)
        season_seq = torch.zeros((bsz, seq_len), dtype=torch.float32)
        exec_summary_seq = torch.randn(bsz, seq_len, 64)

        ep_start = torch.tensor(
            [[True, False, False, False, False], [True, False, False, False, False]]
        )
        dorm = torch.tensor(
            [[False, False, False, True, False], [False, True, False, False, False]]
        )
        retry = torch.tensor(
            [[False, False, True, False, False], [False, False, False, True, False]]
        )

        h_tc = torch.zeros(bsz, cfg.gru_dim)
        h_pop = torch.zeros(bsz, cfg.gru_dim) if split_gru else None
        ep_buf_tc = torch.zeros(bsz, cfg.episodic_window, cfg.gru_dim)
        ep_val_tc = torch.zeros(bsz, cfg.episodic_window, dtype=torch.bool)
        h_f = torch.zeros(bsz, cfg.cost_gru_dim)
        h_g = torch.zeros(bsz, cfg.cost_gru_dim)

        qol_steps, pop_steps, feas_steps, guard_steps = [], [], [], []
        for t in range(seq_len):
            h_tc_prev = h_tc.clone()
            h_pop_prev = None if h_pop is None else h_pop.clone()
            ep_buf_prev = ep_buf_tc.clone()
            ep_val_prev = ep_val_tc.clone()
            h_f_prev, h_g_prev = h_f.clone(), h_g.clone()

            tc_out = tc.forward_step(
                _slice_mapping(obs_seq, t),
                h_prev=h_tc,
                h_pop_prev=h_pop,
                dt_prev=dt_prev_seq[:, t],
                dt_next=dt_next_seq[:, t],
                season_phase=season_seq[:, t],
                episode_start=ep_start[:, t],
                is_dormant=dorm[:, t],
                is_zero_time_retry=retry[:, t],
                executed_action_summary=exec_summary_seq[:, t],
                episodic_memory=ep_buf_tc,
                episodic_valid_mask=ep_val_tc,
            )
            assert tc_out.episodic_buf_next is not None and tc_out.episodic_valid_next is not None
            cc_out = cc.forward_step(
                _slice_mapping(obs_seq, t),
                h_feas_prev=h_f,
                h_guard_prev=h_g,
                dt_prev=dt_prev_seq[:, t],
                dt_next=dt_next_seq[:, t],
                season_phase=season_seq[:, t],
                episode_start=ep_start[:, t],
                is_dormant=dorm[:, t],
                is_zero_time_retry=retry[:, t],
            )
            for b in range(bsz):
                if bool(retry[b, t].item()):
                    torch.testing.assert_close(tc_out.h_next[b], h_tc_prev[b], rtol=0, atol=0)
                    assert torch.equal(tc_out.episodic_buf_next[b], ep_buf_prev[b])
                    assert torch.equal(tc_out.episodic_valid_next[b], ep_val_prev[b])
                    if split_gru:
                        assert tc_out.h_pop_next is not None and h_pop_prev is not None
                        torch.testing.assert_close(
                            tc_out.h_pop_next[b], h_pop_prev[b], rtol=0, atol=0
                        )
                    torch.testing.assert_close(cc_out.h_feas_next[b], h_f_prev[b], rtol=0, atol=0)
                    torch.testing.assert_close(cc_out.h_guard_next[b], h_g_prev[b], rtol=0, atol=0)
                elif bool(dorm[b, t].item()):
                    assert torch.equal(tc_out.episodic_buf_next[b], ep_buf_prev[b])
                    assert torch.equal(tc_out.episodic_valid_next[b], ep_val_prev[b])

            h_tc = tc_out.h_next
            h_pop = tc_out.h_pop_next
            ep_buf_tc = tc_out.episodic_buf_next
            ep_val_tc = tc_out.episodic_valid_next
            h_f, h_g = cc_out.h_feas_next, cc_out.h_guard_next
            qol_steps.append(tc_out.qol_logits)
            pop_steps.append(tc_out.pop_logits)
            feas_steps.append(cc_out.feasibility)
            guard_steps.append(cc_out.settlement_guard)

        tc_seq = tc.forward_sequence(
            obs_seq,
            dt_prev_seq=dt_prev_seq,
            dt_next_seq=dt_next_seq,
            season_phase_seq=season_seq,
            episode_start=ep_start,
            is_dormant=dorm,
            is_zero_time_retry=retry,
            executed_action_summary_seq=exec_summary_seq,
            return_telemetry=True,
        )
        cc_seq = cc.forward_sequence(
            obs_seq,
            dt_prev_seq=dt_prev_seq,
            dt_next_seq=dt_next_seq,
            season_phase_seq=season_seq,
            episode_start=ep_start,
            is_dormant=dorm,
            is_zero_time_retry=retry,
        )
        torch.testing.assert_close(
            tc_seq.qol_logits, torch.stack(qol_steps, dim=1), rtol=0, atol=1e-5
        )
        torch.testing.assert_close(
            tc_seq.pop_logits, torch.stack(pop_steps, dim=1), rtol=0, atol=1e-5
        )
        torch.testing.assert_close(tc_seq.h_next, h_tc, rtol=0, atol=1e-5)
        assert tc_seq.episodic_buf_next is not None and tc_seq.episodic_valid_next is not None
        torch.testing.assert_close(tc_seq.episodic_buf_next, ep_buf_tc, rtol=0, atol=1e-5)
        assert torch.equal(tc_seq.episodic_valid_next, ep_val_tc)
        if split_gru:
            assert tc_seq.h_pop_next is not None and h_pop is not None
            torch.testing.assert_close(tc_seq.h_pop_next, h_pop, rtol=0, atol=1e-5)
        assert tc_seq.aux_dynamics_cont is not None
        assert tc_seq.aux_dynamics_cont.shape == (bsz, seq_len, AUX_DYNAMICS_CONT_DIM)
        assert tc_seq.aux_dynamics_events is not None
        assert tc_seq.aux_dynamics_events.shape == (bsz, seq_len, AUX_DYNAMICS_EVENT_DIM)
        assert tc_seq.aux_viability is not None
        assert tc_seq.aux_viability.shape == (bsz, seq_len, AUX_VIABILITY_DIM)

        torch.testing.assert_close(
            cc_seq.feasibility, torch.stack(feas_steps, dim=1), rtol=0, atol=1e-5
        )
        torch.testing.assert_close(
            cc_seq.settlement_guard, torch.stack(guard_steps, dim=1), rtol=0, atol=1e-5
        )
        torch.testing.assert_close(cc_seq.h_feas_next, h_f, rtol=0, atol=1e-5)
        torch.testing.assert_close(cc_seq.h_guard_next, h_g, rtol=0, atol=1e-5)


def test_option_c1_strict_causality_init_continuation_and_grad_flow() -> None:
    torch.manual_seed(303)
    # 1. Direct build_causal_episodic_windows causality, episode_start, dormant, and retry checks
    h_seq = torch.arange(1, 1 + 2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    ep_start = torch.tensor(
        [[True, False, False, True, False], [True, False, False, False, False]]
    )
    dorm = torch.tensor(
        [[False, False, True, False, False], [False, False, False, False, False]]
    )
    retry = torch.tensor(
        [[False, False, False, False, False], [False, False, True, False, False]]
    )
    mem_seq, valid_seq, next_buf, next_valid = build_causal_episodic_windows(
        h_seq,
        window=3,
        episode_start=ep_start,
        is_dormant=dorm,
        is_zero_time_retry=retry,
    )
    assert mem_seq.shape == (2, 5, 3, 3) and valid_seq.shape == (2, 5, 3)
    # t=0: episode_start -> strictly empty mask before step 0 attends
    assert not bool(valid_seq[:, 0].any().item())
    # Row 0: t=1 sees [h0], t=2 sees [h0, h1] (dormant so h2 NOT pushed), t=3 episode_start clears!
    assert valid_seq[0, 1].tolist() == [False, False, True]
    assert torch.equal(mem_seq[0, 1, 2], h_seq[0, 0])
    assert valid_seq[0, 2].tolist() == [False, True, True]
    assert torch.equal(mem_seq[0, 2, 1], h_seq[0, 0])
    assert torch.equal(mem_seq[0, 2, 2], h_seq[0, 1])
    assert not bool(valid_seq[0, 3].any().item())
    assert valid_seq[0, 4].tolist() == [False, False, True]
    assert torch.equal(mem_seq[0, 4, 2], h_seq[0, 3])
    # Row 1: t=2 is retry -> h2 NOT pushed, so t=3 STILL sees only [h0, h1]!
    assert valid_seq[1, 3].tolist() == [False, True, True]
    assert torch.equal(mem_seq[1, 3, 1], h_seq[1, 0])
    assert torch.equal(mem_seq[1, 3, 2], h_seq[1, 1])
    assert next_valid[1].tolist() == [True, True, True]
    assert torch.equal(next_buf[1, 0], h_seq[1, 1])
    assert torch.equal(next_buf[1, 1], h_seq[1, 3])
    assert torch.equal(next_buf[1, 2], h_seq[1, 4])

    # 2. Strict causality + non-zero init_buf continuation parity + end-to-end gradient flow
    cfg = _small_config(episodic_window=4)
    actor = ElderActorV2(cfg)
    tc = ElderTaskCriticV2(cfg)
    actor.eval()
    tc.eval()

    bsz, seq_len = 2, 6
    obs_seq = _make_r6_obs(bsz, seq_len=seq_len, include_privileged=False, seed=41)
    priv_seq = _make_r6_obs(bsz, seq_len=seq_len, include_privileged=True, seed=41)
    dt_prev = torch.full((bsz, seq_len), 2.0, dtype=torch.float32)
    dt_next = torch.full((bsz, seq_len), 2.0, dtype=torch.float32)
    season = torch.zeros((bsz, seq_len), dtype=torch.float32)
    init_h = torch.randn(bsz, cfg.gru_dim) * 0.3
    init_buf = torch.randn(bsz, cfg.episodic_window, cfg.gru_dim) * 0.3
    init_valid = torch.tensor([[False, True, True, True], [True, True, True, True]])

    # Perturb future observation at t=4 -> steps 0..3 MUST be bit-for-bit invariant!
    obs_future_pert = {k: v.clone() for k, v in obs_seq.items()}
    obs_future_pert["village_core"][:, 4, :] += 5.0
    priv_future_pert = {k: v.clone() for k, v in priv_seq.items()}
    priv_future_pert["village_core"][:, 4, :] += 5.0

    with torch.no_grad():
        s_a1, *_ = actor.forward_sequence(
            obs_seq,
            dt_prev_seq=dt_prev,
            dt_next_seq=dt_next,
            season_phase_seq=season,
            h_init=init_h,
            episodic_buf_init=init_buf,
            episodic_valid_init=init_valid,
        )
        s_a2, *_ = actor.forward_sequence(
            obs_future_pert,
            dt_prev_seq=dt_prev,
            dt_next_seq=dt_next,
            season_phase_seq=season,
            h_init=init_h,
            episodic_buf_init=init_buf,
            episodic_valid_init=init_valid,
        )
        assert torch.equal(s_a1[:, :4], s_a2[:, :4])
        assert not torch.equal(s_a1[:, 4:], s_a2[:, 4:])

        tc_1 = tc.forward_sequence(
            priv_seq,
            dt_prev_seq=dt_prev,
            dt_next_seq=dt_next,
            season_phase_seq=season,
            h_init=init_h,
            episodic_buf_init=init_buf,
            episodic_valid_init=init_valid,
        )
        tc_2 = tc.forward_sequence(
            priv_future_pert,
            dt_prev_seq=dt_prev,
            dt_next_seq=dt_next,
            season_phase_seq=season,
            h_init=init_h,
            episodic_buf_init=init_buf,
            episodic_valid_init=init_valid,
        )
        assert torch.equal(tc_1.qol_logits[:, :4], tc_2.qol_logits[:, :4])
        assert not torch.equal(tc_1.qol_logits[:, 4:], tc_2.qol_logits[:, 4:])

        # Step-by-step unroll starting from non-zero (init_h, init_buf, init_valid) matches <1e-5!
        cur_h = init_h.clone()
        cur_buf = init_buf.clone()
        cur_val = init_valid.clone()
        s_steps = []
        for t in range(seq_len):
            s_t, cur_h, _, _, _, _, next_b, next_v = actor.forward_step(
                _slice_mapping(obs_seq, t),
                h_prev=cur_h,
                dt_prev=dt_prev[:, t],
                dt_next=dt_next[:, t],
                season_phase=season[:, t],
                episodic_memory=cur_buf,
                episodic_valid_mask=cur_val,
                return_episodic_next=True,
            )
            assert next_b is not None and next_v is not None
            cur_buf, cur_val = next_b, next_v
            s_steps.append(s_t)
        torch.testing.assert_close(s_a1, torch.stack(s_steps, dim=1), rtol=0, atol=1e-5)

    # 3. End-to-end gradient flow into actor.episodic_attn and task_critic.episodic_attn
    actor.train()
    tc.train()
    s_seq_g, *_ = actor.forward_sequence(
        obs_seq,
        dt_prev_seq=dt_prev,
        dt_next_seq=dt_next,
        season_phase_seq=season,
        episode_start=torch.tensor(
            [[True, False, False, False, False, False]] * bsz, dtype=torch.bool
        ),
    )
    torch.autograd.backward(s_seq_g.pow(2).mean())
    assert actor.episodic_attn is not None
    for pname, param in actor.episodic_attn.named_parameters():
        assert param.grad is not None, f"actor.episodic_attn.{pname} received no gradient"
        assert bool(torch.isfinite(param.grad).all().item())
        assert float(param.grad.abs().sum().item()) > 0.0

    tc_g = tc.forward_sequence(
        priv_seq,
        dt_prev_seq=dt_prev,
        dt_next_seq=dt_next,
        season_phase_seq=season,
        episode_start=torch.tensor(
            [[True, False, False, False, False, False]] * bsz, dtype=torch.bool
        ),
    )
    torch.autograd.backward(tc_g.qol_logits.pow(2).mean() + tc_g.pop_logits.pow(2).mean())
    assert tc.episodic_attn is not None
    for pname, param in tc.episodic_attn.named_parameters():
        assert param.grad is not None, f"tc.episodic_attn.{pname} received no gradient"
        assert bool(torch.isfinite(param.grad).all().item())
        assert float(param.grad.abs().sum().item()) > 0.0


def test_permutation_equivariance_toggles_c1_hook_and_advantage_zero_init() -> None:
    torch.manual_seed(21)
    cfg = _small_config()
    enc = ElderObservationEncoderV2(cfg, include_privileged=False)
    obs = _make_r6_obs(2, include_privileged=False, seed=21)
    perm_sites = torch.tensor([4, 1, 6, 0, 5, 2, 3], dtype=torch.long)
    inv_perm_sites = torch.argsort(perm_sites)

    obs_perm = dict(obs)
    obs_perm["local_sites"] = obs["local_sites"][:, perm_sites, :]
    obs_perm["local_sites_present"] = obs["local_sites_present"][:, perm_sites]

    e1 = enc(obs)
    e2 = enc(obs_perm)
    torch.testing.assert_close(e1.z_t, e2.z_t, rtol=0.0, atol=1e-5)
    valid_sites = obs["local_sites_present"]
    for b in range(2):
        m = valid_sites[b]
        torch.testing.assert_close(
            e1.family_tokens["local_sites"][b, m],
            e2.family_tokens["local_sites"][b, inv_perm_sites][m],
            rtol=0.0,
            atol=1e-5,
        )

    # 1. Stateless toggle (use_gru=False, W=0) & parallel toggle (autoregressive=False).
    cfg_stateless = _small_config(use_gru=False, episodic_window=0, autoregressive=False)
    actor_sl = ElderActorV2(cfg_stateless)
    tc_sl = ElderTaskCriticV2(cfg_stateless)
    cc_sl = ElderCostCriticsV2(cfg_stateless)
    assert actor_sl.gru is None and tc_sl.gru is None and cc_sl.feasibility.gru is None
    assert actor_sl.episodic_attn is None and tc_sl.episodic_attn is None
    masks = _make_obs_masks(2)
    out_sl = actor_sl.sample_step(obs, masks, deterministic=True)
    assert bool((out_sl.h_next == 0.0).all().item())
    assert out_sl.episodic_buf_next is None and out_sl.episodic_valid_next is None
    priv_obs = _make_r6_obs(2, include_privileged=True, seed=21)
    tc_sl_out = tc_sl.forward_step(priv_obs)
    cc_sl_out = cc_sl.forward_step(priv_obs)
    assert tc_sl_out.qol_logits.shape == (2, 101)
    assert cc_sl_out.feasibility.shape == (2,)

    # 2. Option C1 episodic_window=16 default smoke test (with and without memory).
    cfg_c1 = _small_config(episodic_window=16)
    actor_c1 = ElderActorV2(cfg_c1)
    tc_c1 = ElderTaskCriticV2(cfg_c1)
    assert actor_c1.episodic_attn is not None and tc_c1.episodic_attn is not None
    ep_mem = torch.randn(2, 16, cfg_c1.gru_dim)
    ep_mask = torch.ones((2, 16), dtype=torch.bool)
    out_c1_none = actor_c1.sample_step(obs, masks, deterministic=True)
    out_c1_mem = actor_c1.sample_step(
        obs, masks, episodic_memory=ep_mem, episodic_valid_mask=ep_mask, deterministic=True
    )
    assert bool(torch.isfinite(out_c1_none.total_log_prob).all().item())
    assert bool(torch.isfinite(out_c1_mem.total_log_prob).all().item())
    assert out_c1_mem.episodic_buf_next is not None and out_c1_mem.episodic_valid_next is not None
    tc_c1_out = tc_c1.forward_step(priv_obs, episodic_memory=ep_mem, episodic_valid_mask=ep_mask)
    assert bool(torch.isfinite(tc_c1_out.qol_logits).all().item())
    assert tc_c1_out.episodic_buf_next is not None and tc_c1_out.episodic_valid_next is not None

    # 3. r5_compat contract mode smoke test (exact 94 actor / 125 critic global tokens).
    cfg_r5 = _small_config(contract_mode="r5_compat", autoregressive=False)
    actor_r5 = ElderActorV2(cfg_r5)
    tc_r5 = ElderTaskCriticV2(cfg_r5)
    assert actor_r5.encoder.global_token_cap == R5_COMPAT_ADAPTER_SPEC.actor_global_token_cap == 94
    assert tc_r5.encoder.global_token_cap == R5_COMPAT_ADAPTER_SPEC.critic_global_token_cap == 125
    obs_r5 = {"village_core": torch.randn(2, cfg_r5.r5_core_width)}
    assert actor_r5.encoder(obs_r5).global_tokens.shape == (2, 94, cfg_r5.d_model)
    assert tc_r5.encoder(obs_r5).global_tokens.shape == (2, 125, cfg_r5.d_model)

    # 4. ElderActionAdvantageV2: exact 0.0 at init (Q === V) & critic detachment.
    tc_full = ElderTaskCriticV2(cfg)
    adv = ElderActionAdvantageV2(cfg)
    tc_step = tc_full.forward_step(priv_obs)
    act_step = ElderActorV2(cfg).sample_step(obs, masks, deterministic=True)
    adv_out = adv(
        tc_step.encoded,
        tc_step.h_next,
        act_step.sample,
        population=masks["population"],
        horizon_years=400.0,
    )
    assert set(adv_out) == {"qol", "pop", "feas", "guard"}
    for name, val in adv_out.items():
        assert val.shape == (2,)
        assert bool((val == 0.0).all().item()), f"{name} must be exact 0.0 at init"

    # After non-zero head weights, unstaffed role activity perturbation leaves output unchanged!
    with torch.no_grad():
        adv.head_qol.weight.normal_(std=0.1)
    adv_1 = adv(tc_step.encoded, tc_step.h_next, act_step.sample, population=masks["population"])
    # Role 13 (Steward, specialty 14) is unstaffed in masks -> perturb its activities.
    pert_dict = act_step.sample.as_dict()
    pert_act = pert_dict["labor_activity_allocation"].clone()
    pert_act[:, 13, :] = 0.0
    pert_act[:, 13, 31] = 1.0
    pert_dict["labor_activity_allocation"] = pert_act
    adv_2 = adv(
        tc_step.encoded,
        tc_step.h_next,
        ActionSchema13Sample.from_mapping(pert_dict),
        population=masks["population"],
    )
    torch.testing.assert_close(adv_1["qol"], adv_2["qol"], rtol=0.0, atol=0.0)
