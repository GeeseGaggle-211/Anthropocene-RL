"""Unit tests for Round-6 actor optimizer and stability tripwire modules."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
from torch import nn

from anthropocene_rl.r6.r6_actor_optim import (
    ACTOR_OPTIMIZER_SCHEMA,
    ACTOR_PARAM_GROUPS,
    DEFAULT_ENCODER_LR,
    DEFAULT_GRU_LR,
    DEFAULT_HEAD_LR,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    R6ActorOptimConfig,
    adam_steps_taken,
    apply_warmup_schedule,
    build_r6_actor_optimizer,
    classify_actor_param_group,
    measure_group_grad_norms,
    restore_actor_and_optimizer,
    should_apply_weight_decay,
    snapshot_actor_and_optimizer,
)
from anthropocene_rl.r6.r6_memory import log_spaced_decay_rates
from anthropocene_rl.r6.r6_stability import (
    STABILITY_MONITOR_SCHEMA,
    R6StabilityMonitor,
    R6TripwireThresholds,
    compute_attention_normalized_entropy,
    compute_dormant_fraction,
    compute_effective_rank,
    compute_gru_gate_saturation,
    compute_gru_half_lives_years,
    compute_gru_hidden_rms_norm,
    evaluate_temporal_memory_utility,
    gtrxl_warrant_check,
)


class _ToyR6Actor(nn.Module):
    """Minimal module mirroring ElderActorV2 encoder/gru/heads + norm/embedding/buffer layout."""

    step_counter_buf: torch.Tensor

    def __init__(self, d: int = 8) -> None:
        super().__init__()
        self.encoder = nn.ModuleDict(
            {
                "proj": nn.Linear(d, d, bias=False),
                "norm": nn.LayerNorm(d),
                "emb": nn.Embedding(4, d),
            }
        )
        self.encoder.register_parameter("global_registers", nn.Parameter(torch.randn(4, d)))
        self.gru = nn.ModuleDict(
            {
                "w_r": nn.Linear(d, d, bias=False),
                "ln_r": nn.LayerNorm(d),
            }
        )
        self.gru.register_parameter("b_lambda", nn.Parameter(torch.zeros(d)))
        self.gru.register_parameter("alpha", nn.Parameter(torch.full((d,), 0.25)))
        self.m2e_film = nn.Linear(d, d, bias=True)
        self.decoder = nn.ModuleDict(
            {
                "stage1": nn.Linear(d, d, bias=True),
                "stage3": nn.Linear(d, d, bias=False),
            }
        )
        self.register_buffer("step_counter_buf", torch.tensor(0, dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj: nn.Module = self.encoder["proj"]
        norm: nn.Module = self.encoder["norm"]
        emb: nn.Module = self.encoder["emb"]
        w_r: nn.Module = self.gru["w_r"]
        ln_r: nn.Module = self.gru["ln_r"]
        stage1: nn.Module = self.decoder["stage1"]
        stage3: nn.Module = self.decoder["stage3"]

        regs = self.encoder.get_parameter("global_registers")
        b_lambda = self.gru.get_parameter("b_lambda")
        alpha = self.gru.get_parameter("alpha")

        idx = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        z = norm(proj(x)) + emb(idx) + regs.mean(dim=0)
        decay = torch.exp(-torch.nn.functional.softplus(b_lambda))
        h = ln_r(w_r(z)) * decay
        s = z + alpha * h
        m = self.m2e_film(s)
        out: torch.Tensor = stage3(torch.tanh(stage1(m)))
        return out


# ---------------------------------------------------------------------------
# r6_actor_optim tests
# ---------------------------------------------------------------------------


def test_actor_optim_constants_config_validation_and_roundtrip() -> None:
    assert ACTOR_OPTIMIZER_SCHEMA == "elder-r6-actor-optimizer-v1"
    assert ACTOR_PARAM_GROUPS == ("encoder", "gru", "heads")
    assert DEFAULT_ENCODER_LR == 1e-6
    assert DEFAULT_GRU_LR == 1e-5
    assert DEFAULT_HEAD_LR == 3e-5
    assert DEFAULT_WEIGHT_DECAY == 1e-4
    assert DEFAULT_WARMUP_STEPS == 12

    cfg = R6ActorOptimConfig()
    assert cfg.base_lr("encoder") == 1e-6
    assert cfg.base_lr("gru") == 1e-5
    assert cfg.base_lr("heads") == 3e-5
    assert R6ActorOptimConfig.from_dict(cfg.to_dict()) == cfg

    with pytest.raises(FrozenInstanceError):
        cfg.gru_lr = 2e-5  # type: ignore[misc]
    with pytest.raises(KeyError):
        cfg.base_lr("unknown")

    bad_configs: tuple[dict[str, Any], ...] = (
        {"encoder_lr": -1e-6},
        {"gru_lr": float("nan")},
        {"head_lr": float("inf")},
        {"encoder_lr": 0.0, "gru_lr": 0.0, "head_lr": 0.0},
        {"weight_decay": -1e-4},
        {"warmup_steps": -1},
        {"warmup_steps": True},
        {"betas": (0.0, 0.999)},
        {"betas": (0.9, 1.0)},
        {"eps": 0.0},
    )
    for kwargs in bad_configs:
        with pytest.raises(ValueError):
            R6ActorOptimConfig(**kwargs)


def test_classify_actor_param_group_and_weight_decay_split() -> None:
    assert classify_actor_param_group("encoder.layers.0.attn.q_proj.weight") == "encoder"
    assert classify_actor_param_group("spatial_encoder.core_proj.weight") == "encoder"
    assert classify_actor_param_group("global_registers") == "encoder"
    assert classify_actor_param_group("register_readout.weight") == "encoder"

    assert classify_actor_param_group("gru.w_r.weight") == "gru"
    assert classify_actor_param_group("gru.b_lambda") == "gru"
    assert classify_actor_param_group("gru.alpha") == "gru"
    assert classify_actor_param_group("gru_dt.ln_z_x.weight") == "gru"
    assert classify_actor_param_group("temporal_fuse.weight") == "gru"
    assert classify_actor_param_group("m2e_film.weight") == "gru"
    assert classify_actor_param_group("episodic_attn.proj.weight") == "gru"
    assert classify_actor_param_group("episodic_attn.b_g") == "gru"
    assert classify_actor_param_group("episodic_attn.cross_attn.q_proj.weight") == "gru"
    assert classify_actor_param_group("episodic_attn.norm_q.weight") == "gru"
    assert classify_actor_param_group("gtrxl_episodic.q_proj.weight") == "gru"

    assert classify_actor_param_group("decoder.stage1.movement.weight") == "heads"
    assert classify_actor_param_group("heads.specialty_mu.bias") == "heads"
    assert classify_actor_param_group("trade_gate_head.weight") == "heads"

    with pytest.raises(ValueError):
        classify_actor_param_group("")

    # Weight decay exclusions (including Option C1 GTrXL gate bias b_g / gate_bias / norms)
    w2d = torch.zeros(8, 8)
    v1d = torch.zeros(8)
    assert should_apply_weight_decay("encoder.proj.weight", w2d) is True
    assert should_apply_weight_decay("encoder.register_readout.weight", w2d) is True
    assert should_apply_weight_decay("gru.w_r.weight", w2d) is True
    assert should_apply_weight_decay("episodic_attn.cross_attn.q_proj.weight", w2d) is True
    assert should_apply_weight_decay("episodic_attn.w_z.weight", w2d) is True
    assert should_apply_weight_decay("decoder.stage1.weight", w2d) is True

    assert should_apply_weight_decay("decoder.stage1.bias", v1d) is False
    assert should_apply_weight_decay("encoder.norm.weight", v1d) is False
    assert should_apply_weight_decay("encoder.emb.weight", w2d) is False
    assert should_apply_weight_decay("encoder.global_registers", w2d) is False
    assert should_apply_weight_decay("encoder.register_readout.registers", w2d) is False
    assert should_apply_weight_decay("gru.b_lambda", v1d) is False
    assert should_apply_weight_decay("gru.alpha", v1d) is False
    assert should_apply_weight_decay("gru.b_lambda", w2d) is False
    assert should_apply_weight_decay("gru.alpha", w2d) is False
    assert should_apply_weight_decay("episodic_attn.b_g", v1d) is False
    assert should_apply_weight_decay("episodic_attn.b_g", w2d) is False
    assert should_apply_weight_decay("episodic_attn.gate_bias", w2d) is False
    assert should_apply_weight_decay("episodic_attn.norm_q.weight", w2d) is False
    assert should_apply_weight_decay("episodic_attn.norm_kv.weight", w2d) is False
    assert should_apply_weight_decay("episodic_attn.cross_attn.q_norm.weight", w2d) is False
    assert should_apply_weight_decay("episodic_attn.cross_attn.k_norm.weight", w2d) is False


def test_build_optimizer_layout_zero_lr_freeze_and_warmup_rollback() -> None:
    torch.manual_seed(0)
    actor = _ToyR6Actor(d=8)
    cfg = R6ActorOptimConfig(
        encoder_lr=0.0,
        gru_lr=1e-5,
        head_lr=3e-5,
        weight_decay=1e-2,
        warmup_steps=12,
    )
    opt = build_r6_actor_optimizer(actor, cfg)

    # Exact deterministic 6-group layout: 3 groups x (decay, no_decay)
    assert len(opt.param_groups) == 6
    expected_layout = [
        ("encoder", True, 0.0, 1e-2),
        ("encoder", False, 0.0, 0.0),
        ("gru", True, 1e-5, 1e-2),
        ("gru", False, 1e-5, 0.0),
        ("heads", True, 3e-5, 1e-2),
        ("heads", False, 3e-5, 0.0),
    ]
    for group, (gname, decay, base_lr, wd) in zip(opt.param_groups, expected_layout, strict=True):
        assert group["group_name"] == gname
        assert group["decay"] is decay
        assert group["base_lr"] == pytest.approx(base_lr)
        assert group["weight_decay"] == pytest.approx(wd)
        # Initial warmup at step 0 applied
        assert group["lr"] == pytest.approx(base_lr * (1.0 / 12.0))

    # Verify parameter assignment to decay vs no_decay
    by_name = {group["name"]: set(group["param_names"]) for group in opt.param_groups}
    assert "encoder.proj.weight" in by_name["encoder:decay"]
    assert "encoder.emb.weight" in by_name["encoder:no_decay"]
    assert "encoder.norm.weight" in by_name["encoder:no_decay"]
    assert "encoder.global_registers" in by_name["encoder:no_decay"]
    assert "gru.w_r.weight" in by_name["gru:decay"]
    assert "m2e_film.weight" in by_name["gru:decay"]
    assert "gru.b_lambda" in by_name["gru:no_decay"]
    assert "gru.alpha" in by_name["gru:no_decay"]
    assert "gru.ln_r.weight" in by_name["gru:no_decay"]
    assert "m2e_film.bias" in by_name["gru:no_decay"]
    assert "decoder.stage1.weight" in by_name["heads:decay"]
    assert "decoder.stage1.bias" in by_name["heads:no_decay"]

    # Frozen encoder (lr=0.0, weight_decay=1e-2) stays bitwise unchanged across AdamW step
    enc_before = {
        name: p.detach().clone()
        for name, p in actor.named_parameters()
        if classify_actor_param_group(name) == "encoder"
    }
    stage1_mod = actor.decoder["stage1"]
    assert isinstance(stage1_mod, nn.Linear)
    head_before = stage1_mod.weight.detach().clone()

    x = torch.randn(4, 8)
    loss = actor(x).pow(2).mean()
    loss.backward()

    grad_norms = measure_group_grad_norms(actor)
    assert set(grad_norms.keys()) == set(ACTOR_PARAM_GROUPS)
    assert all(val > 0.0 and math.isfinite(val) for val in grad_norms.values())
    total_direct = math.sqrt(
        sum(
            float(p.grad.detach().double().pow(2).sum().item())
            for p in actor.parameters()
            if p.grad is not None
        )
    )
    assert math.hypot(
        grad_norms["encoder"], grad_norms["gru"], grad_norms["heads"]
    ) == pytest.approx(total_direct, rel=1e-12, abs=1e-12)

    opt.step()
    assert adam_steps_taken(opt) == 1
    for name, before_tensor in enc_before.items():
        current = dict(actor.named_parameters())[name]
        assert torch.equal(current.detach(), before_tensor)
        # Optimizer state layout still populated for frozen params
        assert current in opt.state
    assert not torch.equal(stage1_mod.weight.detach(), head_before)

    # Rollback-safe warmup schedule
    assert apply_warmup_schedule(opt, 5, 12) == pytest.approx(6.0 / 12.0)
    assert opt.param_groups[0]["lr"] == 0.0
    assert opt.param_groups[2]["lr"] == pytest.approx(1e-5 * 0.5)
    assert opt.param_groups[4]["lr"] == pytest.approx(3e-5 * 0.5)

    # Rolling back to step 2 restores exact 3/12 factor without cumulative drift
    assert apply_warmup_schedule(opt, 2, 12) == pytest.approx(3.0 / 12.0)
    assert opt.param_groups[2]["lr"] == pytest.approx(1e-5 * 0.25)
    assert opt.param_groups[4]["lr"] == pytest.approx(3e-5 * 0.25)

    # Past warmup clamps to 1.0; warmup_steps=0 gives 1.0
    assert apply_warmup_schedule(opt, 15, 12) == 1.0
    assert opt.param_groups[4]["lr"] == pytest.approx(3e-5)
    assert apply_warmup_schedule(opt, 0, 0) == 1.0


def test_transactional_snapshot_restore_and_double_rollback_parity() -> None:
    torch.manual_seed(123)
    actor = _ToyR6Actor(d=8)
    cfg = R6ActorOptimConfig(encoder_lr=1e-4, gru_lr=2e-4, head_lr=3e-4, warmup_steps=4)
    opt = build_r6_actor_optimizer(actor, cfg)

    # Warm up AdamW state for 2 steps
    for step_idx in range(2):
        apply_warmup_schedule(opt, step_idx, cfg.warmup_steps)
        opt.zero_grad()
        actor(torch.randn(4, 8)).pow(2).mean().backward()
        actor.step_counter_buf.add_(1)
        opt.step()

    snap = snapshot_actor_and_optimizer(actor, opt)
    assert snap.steps_taken == 2

    # Run a reference step from snapshot
    x_probe = torch.randn(4, 8)
    apply_warmup_schedule(opt, adam_steps_taken(opt), cfg.warmup_steps)
    opt.zero_grad()
    actor(x_probe).pow(2).mean().backward()
    actor.step_counter_buf.add_(1)
    opt.step()
    ref_weights = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    assert adam_steps_taken(opt) == 3

    # Take an extra unwanted step, then restore #1
    opt.zero_grad()
    actor(torch.randn(4, 8)).pow(2).mean().backward()
    actor.step_counter_buf.add_(99)
    opt.step()
    assert adam_steps_taken(opt) == 4

    restore_actor_and_optimizer(actor, opt, snap)
    assert adam_steps_taken(opt) == 2
    assert int(actor.step_counter_buf.item()) == 2
    for key, snap_val in snap.actor_state.items():
        assert torch.equal(actor.state_dict()[key], snap_val)

    # Re-running the exact same probe step matches ref_weights bitwise (proves moments restored!)
    apply_warmup_schedule(opt, adam_steps_taken(opt), cfg.warmup_steps)
    opt.zero_grad()
    actor(x_probe).pow(2).mean().backward()
    actor.step_counter_buf.add_(1)
    opt.step()
    for key, ref_val in ref_weights.items():
        assert torch.equal(actor.state_dict()[key], ref_val)

    # Double-restore from the SAME snapshot still restores exact initial state
    restore_actor_and_optimizer(actor, opt, snap)
    assert adam_steps_taken(opt) == 2
    for key, snap_val in snap.actor_state.items():
        assert torch.equal(actor.state_dict()[key], snap_val)


# ---------------------------------------------------------------------------
# r6_stability pure calculators tests
# ---------------------------------------------------------------------------


def test_thresholds_defaults_validation_and_roundtrip() -> None:
    t = R6TripwireThresholds()
    assert t.gru_sat_margin == 0.49
    assert t.gru_sat_warn == 0.25
    assert t.gru_sat_warn_consecutive == 3
    assert t.gru_sat_abort == 0.70
    assert t.gru_norm_min == 0.1
    assert t.gru_norm_max == 8.0
    assert t.attn_entropy_warn == 0.05
    assert t.dormant_ratio_threshold == 0.01
    assert t.dormant_warn == 0.20
    assert t.srank_drop_warn == 0.50
    assert t.hl_gauss_p2_gate == 0.001
    assert t.hl_gauss_ppo_warn == 0.005
    assert t.hl_gauss_ppo_abort == 0.02
    assert R6TripwireThresholds.from_dict(t.to_dict()) == t

    with pytest.raises(ValueError):
        R6TripwireThresholds(gru_sat_margin=0.5)
    with pytest.raises(ValueError):
        R6TripwireThresholds(gru_sat_abort=0.20)
    with pytest.raises(ValueError):
        R6TripwireThresholds(gru_norm_min=9.0, gru_norm_max=8.0)
    with pytest.raises(ValueError):
        R6TripwireThresholds(hl_gauss_ppo_abort=0.004)


def test_gru_saturation_hidden_norm_and_half_lives() -> None:
    # 2 of 8 entries strictly exceed |g - 0.5| > 0.49 -> 0.25
    r_gate = torch.tensor([0.005, 0.50, 0.50, 0.98], dtype=torch.float32)
    z_gate = torch.tensor([0.995, 0.50, 0.02, 0.50], dtype=torch.float32)
    assert compute_gru_gate_saturation(r_gate, z_gate, margin=0.49) == pytest.approx(0.25)
    assert compute_gru_gate_saturation(r_gate, margin=0.49) == pytest.approx(0.25)
    # Exact float64 boundary 0.01 / 0.99 does not strictly exceed margin 0.49
    exact_boundary = torch.tensor([0.01, 0.99, 0.009, 0.991], dtype=torch.float64)
    assert compute_gru_gate_saturation(exact_boundary, margin=0.49) == pytest.approx(0.50)
    assert math.isnan(compute_gru_gate_saturation(torch.tensor([float("nan"), 0.5])))

    # RMS norm ||h||_2 / sqrt(D)
    h_const = torch.full((2, 4, 16), 2.5, dtype=torch.float32)
    assert compute_gru_hidden_rms_norm(h_const) == pytest.approx(2.5)
    h_vec = torch.tensor([3.0, 4.0], dtype=torch.float32)
    assert compute_gru_hidden_rms_norm(h_vec) == pytest.approx(5.0 / math.sqrt(2.0))
    assert math.isnan(compute_gru_hidden_rms_norm(torch.tensor([1.0, float("nan")])))
    assert math.isinf(compute_gru_hidden_rms_norm(torch.tensor([1.0, float("inf")])))

    # Half-lives matching log-spaced [0.25y, 200y]
    rates = log_spaced_decay_rates(256, min_half_life_years=0.25, max_half_life_years=200.0)
    hl = compute_gru_half_lives_years(rates)
    assert hl["min"] == pytest.approx(0.25, rel=1e-5)
    assert hl["max"] == pytest.approx(200.0, rel=1e-5)
    assert hl["median"] == pytest.approx(math.sqrt(0.25 * 200.0), rel=1e-2)

    # from_bias=True computes softplus(b_lambda)
    b_lambda = torch.zeros(16, dtype=torch.float32)
    hl_bias = compute_gru_half_lives_years(b_lambda, from_bias=True)
    # softplus(0) = ln(2) => ln(2) / ln(2) == 1.0 year
    assert hl_bias["median"] == pytest.approx(1.0, rel=1e-6)


def test_attention_normalized_entropy_dormant_and_effective_rank() -> None:
    # [B=2, H=3, Q=4, K=5]: head 0 uniform (1.0), head 1 collapsed (0.0), head 2 uniform over 2 keys
    attn = torch.zeros((2, 3, 4, 5), dtype=torch.float32)
    attn[:, 0, :, :] = 0.2
    attn[:, 1, :, 0] = 1.0
    attn[:, 2, :, 0] = 0.5
    attn[:, 2, :, 1] = 0.5
    ent = compute_attention_normalized_entropy(attn)
    assert tuple(ent.shape) == (3,)
    assert ent[0].item() == pytest.approx(1.0, abs=1e-12)
    assert ent[1].item() == pytest.approx(0.0, abs=1e-12)
    assert ent[2].item() == pytest.approx(math.log(2.0) / math.log(5.0), abs=1e-6)

    # Key mask: batch 0 has 2 valid keys, batch 1 has 1 valid key (excluded from average!)
    key_mask = torch.tensor(
        [
            [True, True, False, False, False],
            [True, False, False, False, False],
        ]
    )
    attn_masked = torch.zeros((2, 2, 3, 5), dtype=torch.float32)
    attn_masked[0, 0, :, 0:2] = 0.5  # uniform over 2 valid keys -> 1.0
    attn_masked[0, 1, :, 0] = 1.0  # collapsed on 2 valid keys -> 0.0
    attn_masked[1, :, :, 0] = 1.0  # only 1 valid key -> excluded
    ent_masked = compute_attention_normalized_entropy(attn_masked, key_mask)
    assert ent_masked[0].item() == pytest.approx(1.0, abs=1e-12)
    assert ent_masked[1].item() == pytest.approx(0.0, abs=1e-12)

    # Dormant fraction (ReDo < 0.01 * layer_mean)
    # 3 units at 0.0, 7 units at 1.0 -> layer_mean=0.7 -> 3/10 = 0.30 dormant
    acts = torch.cat([torch.zeros((16, 3)), torch.ones((16, 7))], dim=1)
    assert compute_dormant_fraction(acts, ratio_threshold=0.01) == pytest.approx(0.30)
    assert compute_dormant_fraction(torch.zeros((8, 4))) == 1.0
    assert math.isnan(compute_dormant_fraction(torch.tensor([[1.0, float("nan")]])))

    # Effective rank (float64 SVD srank)
    eye16 = torch.eye(16, dtype=torch.float32)
    assert compute_effective_rank(eye16) == pytest.approx(16.0, rel=1e-6)
    assert compute_effective_rank(50.0 * eye16) == pytest.approx(16.0, rel=1e-6)

    rank1 = torch.ones((32, 16), dtype=torch.float32)
    assert compute_effective_rank(rank1) == pytest.approx(1.0, rel=1e-6)

    # Orthogonal rank-4 matrix in R^{32 x 16} -> exact srank 4.0
    q, _ = torch.linalg.qr(torch.randn((32, 4), dtype=torch.float64))
    rank4 = torch.cat([q, torch.zeros((32, 12), dtype=torch.float64)], dim=1).float()
    assert compute_effective_rank(rank4) == pytest.approx(4.0, rel=1e-5)

    assert compute_effective_rank(torch.zeros((8, 8))) == 0.0
    assert math.isnan(compute_effective_rank(torch.tensor([[1.0, float("nan")], [0.0, 1.0]])))


# ---------------------------------------------------------------------------
# Tripwire #6 (Astra Section 41) & Option C1 GTrXL Warrant Gate tests
# ---------------------------------------------------------------------------


def test_temporal_memory_utility_gate_and_gtrxl_warrant_check() -> None:
    # Astra Section 41: passes with 5 paired seeds beating stateless on both cal & welfare
    res_pass = evaluate_temporal_memory_utility(
        gru_calibration_scores=[0.74, 0.76, 0.73, 0.75, 0.77],
        stateless_calibration_scores=[0.69, 0.71, 0.70, 0.72, 0.71],
        gru_welfare_scores=[1.05, 1.08, 1.04, 1.06, 1.09],
        stateless_welfare_scores=[0.98, 1.00, 0.99, 1.01, 1.00],
    )
    assert res_pass.passed is True
    assert res_pass.n_seeds == 5
    assert res_pass.mean_calibration_gain > 0.0
    assert res_pass.mean_welfare_gain > 0.0
    assert res_pass.calibration_win_rate == 1.0
    assert res_pass.welfare_win_rate == 1.0

    # Underpowered (<5 seeds) fails gate
    res_small = evaluate_temporal_memory_utility(
        [0.80, 0.81, 0.82],
        [0.70, 0.71, 0.72],
        [1.10, 1.11, 1.12],
        [1.00, 1.00, 1.00],
    )
    assert res_small.passed is False
    assert any("insufficient_paired_seeds" in r for r in res_small.reasons)

    # Lower-is-better calibration (MAE) fails when welfare regresses
    res_reg = evaluate_temporal_memory_utility(
        gru_calibration_scores=[0.05, 0.06, 0.05, 0.04, 0.05],
        stateless_calibration_scores=[0.09, 0.10, 0.08, 0.09, 0.08],
        gru_welfare_scores=[0.95, 0.96, 0.94, 0.95, 0.96],
        stateless_welfare_scores=[1.00, 1.00, 1.00, 1.00, 1.00],
        calibration_higher_is_better=False,
    )
    assert res_reg.passed is False
    assert res_reg.mean_calibration_gain > 0.0
    assert res_reg.mean_welfare_gain < 0.0

    # GTrXL warrant check: short lag (<= 8 turns) is NEVER warranted
    short_lag = gtrxl_warrant_check(
        [0.09, 0.08, 0.10, 0.09, 0.08],
        [0.08, 0.08, 0.09, 0.08, 0.08],
        lag_turns=8,
    )
    assert short_lag.warranted is False
    assert any("lag_not_long_enough" in r for r in short_lag.reasons)

    # GTrXL warrant check: D_gru 256 -> 512 scaling closes gap -> NOT warranted
    scaled_away = gtrxl_warrant_check(
        [0.08, 0.09, 0.07, 0.08, 0.09],
        [0.015, 0.012, 0.010, 0.014, 0.011],
        lag_turns=12,
    )
    assert scaled_away.warranted is False
    assert scaled_away.scaling_closure_fraction > 0.50

    # GTrXL warrant check: persistent significant >8-turn recall gap across D=256->512 -> warranted!
    persistent = gtrxl_warrant_check(
        [0.085, 0.090, 0.080, 0.088, 0.092],
        [0.075, 0.078, 0.072, 0.076, 0.080],
        lag_turns=12,
    )
    assert persistent.warranted is True
    assert persistent.lag_turns == 12
    assert persistent.t_stat_d512 > 2.0
    assert persistent.scaling_closure_fraction < 0.50


# ---------------------------------------------------------------------------
# Stateful R6StabilityMonitor tests
# ---------------------------------------------------------------------------


def test_stability_monitor_all_six_tripwires_and_state_roundtrip() -> None:
    monitor = R6StabilityMonitor(p1_baseline_srank_z=20.0, p1_baseline_srank_h=16.0)

    # Healthy baseline -> ok
    v_ok = monitor.evaluate(
        gru_gate_saturation=0.10,
        gru_hidden_rms_norm=1.2,
        min_attn_entropy=0.45,
        dormant_fraction=0.05,
        srank_z=18.0,
        srank_h=15.0,
        hl_gauss_boundary_mass=0.0005,
        mode="ppo",
    )
    assert v_ok.status == "ok"
    assert v_ok.reasons == ()
    assert monitor.consecutive_gru_sat_warns == 0

    # Tripwire #1: >25% saturation warns ONLY on 3rd consecutive check, then resets on healthy check
    v1 = monitor.evaluate(gru_gate_saturation=0.30)
    assert v1.status == "ok" and monitor.consecutive_gru_sat_warns == 1
    v2 = monitor.evaluate(gru_gate_saturation=0.32)
    assert v2.status == "ok" and monitor.consecutive_gru_sat_warns == 2
    v3 = monitor.evaluate(gru_gate_saturation=0.35)
    assert v3.status == "warn" and monitor.consecutive_gru_sat_warns == 3
    assert any("gru_gate_saturation_warn" in r for r in v3.reasons)

    # Save & restore monitor state_dict mid-streak
    saved = monitor.state_dict()
    assert saved["schema"] == STABILITY_MONITOR_SCHEMA
    restored = R6StabilityMonitor()
    restored.load_state_dict(saved)
    assert restored.consecutive_gru_sat_warns == 3
    assert restored.p1_baseline_srank_z == 20.0
    assert restored.p1_baseline_srank_h == 16.0
    assert restored.checks_run == monitor.checks_run

    # Healthy check resets streak; >70% triggers immediate abort
    v_reset = monitor.evaluate(gru_gate_saturation=0.15)
    assert v_reset.status == "ok" and monitor.consecutive_gru_sat_warns == 0
    v_abort = monitor.evaluate(gru_gate_saturation=0.75)
    assert v_abort.status == "abort"

    # Tripwire #2: hidden norm outside [0.1, 8.0] or non-finite -> rollback
    assert monitor.evaluate(gru_hidden_rms_norm=0.05).status == "rollback"
    assert monitor.evaluate(gru_hidden_rms_norm=8.5).status == "rollback"
    assert monitor.evaluate(gru_hidden_rms_norm=float("nan")).status == "rollback"
    grad_verdict = monitor.evaluate(
        group_grad_norms={"encoder": 0.1, "gru": float("inf"), "heads": 0.2}
    )
    assert grad_verdict.status == "rollback"

    # Tripwire #3: attention entropy collapse < 0.05 -> warn
    v_attn = monitor.evaluate(min_attn_entropy=0.03)
    assert v_attn.status == "warn"
    assert any("attn_entropy_collapse" in r for r in v_attn.reasons)

    # Tripwire #4: dormant > 20% OR srank drop > 50% -> warn
    assert monitor.evaluate(dormant_fraction=0.25).status == "warn"
    v_rank_z = monitor.evaluate(srank_z=9.0)  # 55% drop from 20.0
    assert v_rank_z.status == "warn"
    assert any("srank_z_drop_warn" in r for r in v_rank_z.reasons)
    v_rank_h = monitor.evaluate(srank_h=7.0)  # 56.25% drop from 16.0
    assert v_rank_h.status == "warn"
    assert any("srank_h_drop_warn" in r for r in v_rank_h.reasons)

    # Tripwire #5: HL-Gauss P2 hard gate (<0.1%) vs online PPO (warn >0.5%, abort >2.0%)
    assert monitor.evaluate(hl_gauss_boundary_mass=0.0009, mode="p2").status == "ok"
    assert monitor.evaluate(hl_gauss_boundary_mass=0.001, mode="p2").status == "abort"
    assert monitor.evaluate(hl_gauss_boundary_mass=0.004, mode="ppo").status == "ok"
    assert monitor.evaluate(hl_gauss_boundary_mass=0.006, mode="ppo").status == "warn"
    assert monitor.evaluate(hl_gauss_boundary_mass=0.025, mode="ppo").status == "abort"

    # Tripwire #6: failed temporal memory utility -> abort; escalation abort > rollback > warn
    failed_util = evaluate_temporal_memory_utility(
        [0.60, 0.60, 0.60, 0.60, 0.60],
        [0.70, 0.70, 0.70, 0.70, 0.70],
        [0.90, 0.90, 0.90, 0.90, 0.90],
        [1.00, 1.00, 1.00, 1.00, 1.00],
    )
    v_esc = monitor.evaluate(
        gru_hidden_rms_norm=9.5,  # rollback
        min_attn_entropy=0.01,  # warn
        memory_utility=failed_util,  # abort
    )
    assert v_esc.status == "abort"
    assert len(v_esc.reasons) == 3


def test_stability_monitor_tensor_inputs_end_to_end() -> None:
    monitor = R6StabilityMonitor(p1_baseline_srank_z=16.0, p1_baseline_srank_h=16.0)
    rates = log_spaced_decay_rates(16, min_half_life_years=0.25, max_half_life_years=200.0)
    healthy = monitor.evaluate(
        gru_r_gate=torch.full((4, 16), 0.5),
        gru_z_gate=torch.full((4, 16), 0.4),
        gru_h=torch.ones((4, 16)),
        decay_rates=rates,
        attn_weights=torch.full((2, 4, 3, 5), 0.2),
        layer_activations=torch.ones((16, 16)),
        z_features=torch.eye(16),
        h_features=torch.eye(16),
        hl_gauss_boundary_mass=0.0002,
        mode="p2",
    )
    assert healthy.status == "ok"
    assert healthy.metrics["gru_gate_saturation"] == 0.0
    assert healthy.metrics["gru_hidden_rms_norm"] == pytest.approx(1.0)
    assert healthy.metrics["gru_half_life_min_y"] == pytest.approx(0.25, rel=1e-5)
    assert healthy.metrics["gru_half_life_max_y"] == pytest.approx(200.0, rel=1e-5)
    assert healthy.metrics["min_attn_entropy"] == pytest.approx(1.0, abs=1e-12)
    assert healthy.metrics["dormant_fraction"] == 0.0
    assert healthy.metrics["srank_z"] == pytest.approx(16.0, rel=1e-6)
    assert healthy.metrics["srank_h"] == pytest.approx(16.0, rel=1e-6)

