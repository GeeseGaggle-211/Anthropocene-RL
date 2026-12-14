"""Tests for Round 6 unbiased Causal Stage-by-Stage Q-Prop and B2 parallel parity mode."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from anthropocene_rl.r6.r6_a_ppo import (
    CausalQPropConfig,
    QPropStageLoss,
    causal_qprop_continuous_stage_loss,
    causal_qprop_discrete_stage_loss,
    lagged_d7_variance_gate,
    leave_one_out_centred,
    parallel_qprop_head_loss,
)


def _backward(scalar: torch.Tensor) -> None:
    scalar.backward()  # type: ignore[no-untyped-call]


# ---------------------------------------------------------------------------
# 1. Config & D7 Lagged Variance Gate
# ---------------------------------------------------------------------------


def test_causal_qprop_config_roundtrip_and_validation() -> None:
    cfg = CausalQPropConfig()
    assert cfg.autoregressive is True
    assert cfg.eta_max == 1.0
    assert cfg.variance_gate_min_corr_sq == 0.25
    assert cfg.continuous_loo_draws == 16
    assert cfg.clip_eps == 0.2
    assert CausalQPropConfig.from_dict(cfg.to_dict()) == cfg

    with pytest.raises(ValueError, match="eta_max"):
        CausalQPropConfig(eta_max=-0.1)
    with pytest.raises(ValueError, match="variance_gate_min_corr_sq"):
        CausalQPropConfig(variance_gate_min_corr_sq=1.2)
    with pytest.raises(ValueError, match="continuous_loo_draws"):
        CausalQPropConfig(continuous_loo_draws=1)
    with pytest.raises(ValueError, match="clip_eps"):
        CausalQPropConfig(clip_eps=0.0)


def test_lagged_d7_variance_gate_activation_and_refusal() -> None:
    rng = np.random.default_rng(7)
    n = 4000
    g = rng.standard_normal(n)

    # Exact linear relationship f = 2 * G + 5 -> Cov(G, f) / Var(f) = 0.5, R^2 = 1.0
    eta, r2 = lagged_d7_variance_gate(2.0 * g + 5.0, g, min_r2=0.25, eta_max=1.0)
    assert math.isclose(r2, 1.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(eta, 0.5, rel_tol=0.0, abs_tol=1e-12)

    # Clamped at eta_max when f is scaled smaller than G (Cov/Var = 4.0 -> eta_max)
    eta_cap, r2_cap = lagged_d7_variance_gate(0.25 * g, g, min_r2=0.25, eta_max=0.75)
    assert math.isclose(r2_cap, 1.0, abs_tol=1e-12)
    assert math.isclose(eta_cap, 0.75, abs_tol=1e-12)

    # Anti-correlated predictor: R^2 == 1.0, raw_eta < 0 -> clipped to 0.0
    eta_neg, r2_neg = lagged_d7_variance_gate(-g, g, min_r2=0.25, eta_max=1.0)
    assert math.isclose(r2_neg, 1.0, abs_tol=1e-12)
    assert eta_neg == 0.0

    # Controlled R^2 just below vs just above min_r2 = 0.25 using exact centered orthogonal noise
    g_c = g - np.mean(g)
    noise = rng.standard_normal(n)
    noise = noise - np.mean(noise)
    noise = noise - (np.dot(noise, g_c) / np.dot(g_c, g_c)) * g_c
    noise = noise * (np.std(g_c) / np.std(noise))

    # Target R^2 = 0.20 < 0.25 -> gated to 0.0
    rho_lo = math.sqrt(0.20)
    f_lo = rho_lo * g_c + math.sqrt(1.0 - 0.20) * noise
    eta_lo, r2_lo = lagged_d7_variance_gate(f_lo, g_c, min_r2=0.25, eta_max=1.0)
    assert math.isclose(r2_lo, 0.20, abs_tol=1e-12)
    assert eta_lo == 0.0

    # Target R^2 = 0.30 >= 0.25 -> active
    rho_hi = math.sqrt(0.30)
    f_hi = rho_hi * g_c + math.sqrt(1.0 - 0.30) * noise
    eta_hi, r2_hi = lagged_d7_variance_gate(
        torch.from_numpy(f_hi.astype(np.float32)),
        torch.from_numpy(g_c.astype(np.float32)),
        min_r2=0.25,
        eta_max=1.0,
    )
    assert math.isclose(r2_hi, 0.30, abs_tol=1e-5)
    assert math.isclose(eta_hi, rho_hi, abs_tol=1e-4)

    # Zero-variance predictor (Var(f) <= 1e-12) and tiny sample (< 2) gate to (0.0, 0.0)
    assert lagged_d7_variance_gate(np.full(n, 3.14), g) == (0.0, 0.0)
    assert lagged_d7_variance_gate(g, np.full(n, 1.0)) == (0.0, 0.0)
    assert lagged_d7_variance_gate([1.0], [1.0]) == (0.0, 0.0)

    # active_mask excludes inactive rows (even if inactive rows hold NaN)
    f_masked = np.array([1.0, 2.0, 3.0, np.nan])
    g_masked = np.array([1.0, 2.0, 3.0, np.nan])
    eta_m, r2_m = lagged_d7_variance_gate(
        f_masked, g_masked, active_mask=np.array([True, True, True, False])
    )
    assert math.isclose(eta_m, 1.0, abs_tol=1e-12)
    assert math.isclose(r2_m, 1.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. Analytical Zero-Bias Proof on Coupled 2-Stage Binary Policy (verifier-audit)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "atol"),
    [
        (torch.float64, 1e-12),
        (torch.float32, 1e-6),
    ],
)
def test_discrete_causal_qprop_exact_zero_bias_and_variance_reduction(
    dtype: torch.dtype,
    atol: float,
) -> None:
    """Exact 2-stage coupled binary proof from verifier-audit.md [BLOCKER-14].

    pi_1(1) = sigmoid(0.3)
    pi_2(1 | a_1) = sigmoid(-0.4 + 2.0 * a_1)
    G = [[1, 4], [2, 10]], A = [[0.8, 3.5], [1.5, 9.0]]
    Exact analytical grad_{theta_1} J = +1.5772963801476444.
    """
    theta1_val = 0.3
    g_table = [[1.0, 4.0], [2.0, 10.0]]
    a_table = [[0.8, 3.5], [1.5, 9.0]]

    # Exact analytical gradient in Python float64
    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    p1_1 = sigmoid(theta1_val)
    p1 = [1.0 - p1_1, p1_1]
    p2_given_1 = [
        [1.0 - sigmoid(-0.4), sigmoid(-0.4)],
        [1.0 - sigmoid(1.6), sigmoid(1.6)],
    ]
    eg_0 = p2_given_1[0][0] * g_table[0][0] + p2_given_1[0][1] * g_table[0][1]
    eg_1 = p2_given_1[1][0] * g_table[1][0] + p2_given_1[1][1] * g_table[1][1]
    exact_grad_theta1 = p1_1 * (1.0 - p1_1) * (eg_1 - eg_0)
    assert math.isclose(exact_grad_theta1, 1.57729638, abs_tol=1e-8)

    # Frozen reference deterministic downstream continuation a2_det(a1) = argmax pi_2(. | a1):
    # a1=0 -> sigmoid(-0.4) < 0.5 -> a2_det=0 -> f1(0) = A[0, 0] = 0.8
    # a1=1 -> sigmoid(1.6)  > 0.5 -> a2_det=1 -> f1(1) = A[1, 1] = 9.0
    a2_det = [int(p2_given_1[0][1] >= 0.5), int(p2_given_1[1][1] >= 0.5)]
    assert a2_det == [0, 1]
    f1_causal = [a_table[0][a2_det[0]], a_table[1][a2_det[1]]]

    v_baseline = p1[0] * eg_0 + p1[1] * eg_1

    def outcome_grads(
        eta: float,
        *,
        baseline: float = 0.0,
        use_biased_fixed_a2: bool = False,
    ) -> tuple[float, float]:
        """Compute exact expected gradient and variance across all 4 (a1, a2) outcomes."""
        grads: list[float] = []
        probs: list[float] = []
        for a1 in (0, 1):
            for a2 in (0, 1):
                theta1 = torch.tensor(theta1_val, dtype=dtype, requires_grad=True)
                logits = torch.stack([torch.zeros_like(theta1), theta1]).unsqueeze(0)
                log_probs = F.log_softmax(logits, dim=-1)
                old_logp = log_probs.detach()[0, a1].unsqueeze(0)
                f_row = [a_table[0][a2], a_table[1][a2]] if use_biased_fixed_a2 else f1_causal
                f_all = torch.tensor([f_row], dtype=dtype)
                res = causal_qprop_discrete_stage_loss(
                    log_probs=log_probs,
                    a_m=torch.tensor([a1], dtype=torch.long),
                    old_logp_m=old_logp,
                    gae=torch.tensor([g_table[a1][a2] - baseline], dtype=dtype),
                    head_active=torch.tensor([True], dtype=torch.bool),
                    eta_m=eta,
                    f_m_all=f_all,
                    clip_eps=0.2,
                )
                assert isinstance(res, QPropStageLoss)
                _backward(res.loss)
                assert theta1.grad is not None
                # Objective gradient is -d(loss)/d(theta1)
                grads.append(float(-theta1.grad.item()))
                probs.append(p1[a1] * p2_given_1[a1][a2])

        mean_g = sum(p * g for p, g in zip(probs, grads, strict=True))
        var_g = sum(p * (g - mean_g) ** 2 for p, g in zip(probs, grads, strict=True))
        return mean_g, var_g

    # Exact zero bias on raw G across all eta values (verifier-audit exact spec)
    mean_raw_gae, _ = outcome_grads(eta=0.0)
    mean_raw_qprop, _ = outcome_grads(eta=1.0)
    mean_raw_half, _ = outcome_grads(eta=0.5)
    assert abs(mean_raw_gae - exact_grad_theta1) < atol
    assert abs(mean_raw_qprop - exact_grad_theta1) < atol
    assert abs(mean_raw_half - exact_grad_theta1) < atol

    # Exact zero bias AND strict variance reduction on zero-mean advantage GAE = G - V
    mean_adv_gae, var_adv_gae = outcome_grads(eta=0.0, baseline=v_baseline)
    mean_adv_qprop, var_adv_qprop = outcome_grads(eta=1.0, baseline=v_baseline)
    mean_adv_half, var_adv_half = outcome_grads(eta=0.5, baseline=v_baseline)
    assert abs(mean_adv_gae - exact_grad_theta1) < atol
    assert abs(mean_adv_qprop - exact_grad_theta1) < atol
    assert abs(mean_adv_half - exact_grad_theta1) < atol
    assert var_adv_qprop < var_adv_gae
    assert var_adv_half < var_adv_gae

    # Regression proof: holding realized a2 fixed induces the exact +0.075245 (+4.8%) bias!
    mean_biased, _ = outcome_grads(eta=1.0, use_biased_fixed_a2=True)
    assert math.isclose(mean_biased - exact_grad_theta1, 0.07524507, abs_tol=1e-5)


def test_discrete_stage2_exact_zero_bias_and_ppo_clipping() -> None:
    """Verify downstream Stage 2 also has exact zero bias and PPO clipping works cleanly."""
    # Conditioned on a1 = 1: pi_2(1 | a1=1) = sigmoid(1.6), G = [2, 10], A = [1.5, 9.0]
    theta2_val = 1.6
    p2_1 = 1.0 / (1.0 + math.exp(-theta2_val))
    exact_grad_theta2 = p2_1 * (1.0 - p2_1) * (10.0 - 2.0)

    grads = []
    probs = [1.0 - p2_1, p2_1]
    for a2, g_val in enumerate((2.0, 10.0)):
        theta2 = torch.tensor(theta2_val, dtype=torch.float64, requires_grad=True)
        logits = torch.stack([torch.zeros_like(theta2), theta2]).unsqueeze(0)
        log_probs = F.log_softmax(logits, dim=-1)
        res = causal_qprop_discrete_stage_loss(
            log_probs=log_probs,
            a_m=torch.tensor([a2], dtype=torch.long),
            old_logp_m=log_probs.detach()[0, a2].unsqueeze(0),
            gae=torch.tensor([g_val], dtype=torch.float64),
            head_active=torch.tensor([True], dtype=torch.bool),
            eta_m=1.0,
            f_m_all=torch.tensor([[1.5, 9.0]], dtype=torch.float64),
        )
        _backward(res.loss)
        assert theta2.grad is not None
        grads.append(float(-theta2.grad.item()))

    expected_g = probs[0] * grads[0] + probs[1] * grads[1]
    assert abs(expected_g - exact_grad_theta2) < 1e-12

    # Off-policy clipping test: ratio = exp(0.5) ~ 1.649 > 1.2 -> clipped
    logits = torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float32, requires_grad=True)
    log_probs = F.log_softmax(logits, dim=-1)
    actions = torch.tensor([1, 0], dtype=torch.long)
    old_logp = log_probs.detach().gather(1, actions.unsqueeze(-1)).squeeze(-1) - 0.5
    res_clip = causal_qprop_discrete_stage_loss(
        log_probs=log_probs,
        a_m=actions,
        old_logp_m=old_logp,
        gae=torch.tensor([2.0, -2.0], dtype=torch.float32),
        head_active=torch.tensor([True, True], dtype=torch.bool),
        eta_m=0.0,
        f_m_all=torch.zeros((2, 2), dtype=torch.float32),
        clip_eps=0.2,
    )
    assert res_clip.clip_fraction == 1.0
    assert res_clip.active_count == 2


# ---------------------------------------------------------------------------
# 3. Inactive-Head Exact Zero Loss/Gradient & All-Masked NaN Immunity
# ---------------------------------------------------------------------------


def test_discrete_inactive_heads_and_all_masked_rows_exact_zero_no_nan() -> None:
    # Row 0: active, option 2 illegal (-1e9)
    # Row 1: INACTIVE, ALL options masked to -1e9, f_m_all has NaN/inf, gae has NaN, a_m = -1
    # Row 2: INACTIVE, ALL options -inf, f_m_all has inf
    raw_logits = torch.tensor(
        [
            [0.4, -0.2, 5.0],
            [1.0, 2.0, 3.0],
            [-1.0, 0.5, 0.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    legal_mask = torch.tensor(
        [
            [True, True, False],
            [False, False, False],
            [False, False, False],
        ],
        dtype=torch.bool,
    )
    masked_logits = torch.where(legal_mask, raw_logits, torch.full_like(raw_logits, -1e9))
    log_probs = F.log_softmax(masked_logits, dim=-1)
    # Overwrite row 2 with literal -inf and row 0 illegal slot with -1e9
    log_probs = torch.where(legal_mask, log_probs, torch.full_like(log_probs, -1e9))
    row2_mask = torch.tensor([[False, False, False], [False, False, False], [True, True, True]])
    log_probs = torch.where(row2_mask, torch.full_like(log_probs, float("-inf")), log_probs)

    a_m = torch.tensor([1, -1, 99], dtype=torch.long)
    old_logp = torch.tensor(
        [log_probs.detach()[0, 1].item(), float("-inf"), -1e9], dtype=torch.float64
    )
    gae = torch.tensor([3.0, float("nan"), float("inf")], dtype=torch.float64)
    head_active = torch.tensor([True, False, False], dtype=torch.bool)
    f_m_all = torch.tensor(
        [
            [1.0, 2.5, float("nan")],
            [float("nan"), float("inf"), float("-inf")],
            [float("inf"), 1.0, float("nan")],
        ],
        dtype=torch.float64,
    )

    res = causal_qprop_discrete_stage_loss(
        log_probs=log_probs,
        a_m=a_m,
        old_logp_m=old_logp,
        gae=gae,
        head_active=head_active,
        eta_m=1.0,
        f_m_all=f_m_all,
        legal_mask=legal_mask,
    )
    assert res.active_count == 1
    assert torch.isfinite(res.loss)
    assert res.per_row_loss[1].item() == 0.0
    assert res.per_row_loss[2].item() == 0.0
    assert res.expectation[1].item() == 0.0
    assert res.expectation[2].item() == 0.0
    assert res.residual_advantage[1].item() == 0.0
    assert res.residual_advantage[2].item() == 0.0

    _backward(res.loss)
    assert raw_logits.grad is not None
    assert torch.isfinite(raw_logits.grad).all()
    # Exact 0.0 gradient on illegal option (row 0, col 2) and on ALL inactive rows (1, 2)
    assert raw_logits.grad[0, 2].item() == 0.0
    assert torch.equal(raw_logits.grad[1], torch.zeros(3, dtype=torch.float64))
    assert torch.equal(raw_logits.grad[2], torch.zeros(3, dtype=torch.float64))

    # All-inactive batch produces exact 0.0 loss and 0.0 gradient without error
    logits_zero = torch.zeros((2, 3), dtype=torch.float32, requires_grad=True)
    res_none = causal_qprop_discrete_stage_loss(
        log_probs=torch.full_like(logits_zero, -1e9) + 0.0 * logits_zero,
        a_m=torch.tensor([-1, -1], dtype=torch.long),
        old_logp_m=torch.zeros(2, dtype=torch.float32),
        gae=torch.tensor([float("nan"), float("nan")], dtype=torch.float32),
        head_active=torch.tensor([False, False], dtype=torch.bool),
        eta_m=1.0,
        f_m_all=torch.full((2, 3), float("nan"), dtype=torch.float32),
    )
    assert res_none.active_count == 0
    assert res_none.loss.item() == 0.0
    _backward(res_none.loss)
    assert logits_zero.grad is not None
    assert torch.equal(logits_zero.grad, torch.zeros_like(logits_zero))

    # Active row with no legal options or illegal a_m raises ValueError
    with pytest.raises(ValueError, match="no legal options"):
        causal_qprop_discrete_stage_loss(
            log_probs=torch.full((1, 2), -1e9),
            a_m=torch.tensor([0]),
            old_logp_m=torch.zeros(1),
            gae=torch.ones(1),
            head_active=torch.tensor([True]),
            eta_m=0.5,
            f_m_all=torch.zeros((1, 2)),
        )
    with pytest.raises(ValueError, match="illegal option"):
        causal_qprop_discrete_stage_loss(
            log_probs=torch.tensor([[0.0, -1e9]]),
            a_m=torch.tensor([1]),
            old_logp_m=torch.zeros(1),
            gae=torch.ones(1),
            head_active=torch.tensor([True]),
            eta_m=0.5,
            f_m_all=torch.zeros((1, 2)),
        )


# ---------------------------------------------------------------------------
# 4. Continuous LOO Importance-Weighted Causal Q-Prop
# ---------------------------------------------------------------------------


def _gaussian_logp(x: torch.Tensor, mu: torch.Tensor, sigma: float) -> torch.Tensor:
    return -0.5 * (((x - mu) / sigma) ** 2 + math.log(2.0 * math.pi * sigma * sigma))


def test_continuous_loo_causal_qprop_unbiased_and_variance_reduction() -> None:
    """Coupled 2-stage Gaussian policy unbiasedness (|est - exact| < 3*SE) & variance drop.

    Stage 1: a1 ~ N(mu1=0.5, sigma1=1.0)
    Stage 2: a2 | a1 ~ N(1.5 * a1 - 0.3, sigma2=0.8)
    Return:  G(a1, a2) = a1 + 2*a2 + 0.5*a1*a2
    Exact analytical grad_{mu1} E[G] = (1 + 2*1.5 + 0.5*(-0.3)) + 2*0.5*1.5*0.5 = 4.60.
    Frozen det continuation: a2_det(a1) = 1.5 * a1 - 0.3.
    """
    torch.manual_seed(2026)
    n_samples = 8192
    num_draws = 16
    mu1_val = 0.5
    sigma1 = 1.0
    sigma2 = 0.8
    exact_grad = 4.60

    a1 = mu1_val + sigma1 * torch.randn(n_samples, dtype=torch.float64)
    a2 = (1.5 * a1 - 0.3) + sigma2 * torch.randn(n_samples, dtype=torch.float64)
    gae = a1 + 2.0 * a2 + 0.5 * a1 * a2

    # Imperfect advantage predictor evaluated via frozen deterministic continuation a2_det(a1)
    def f1_causal(x1: torch.Tensor) -> torch.Tensor:
        a2_det = 1.5 * x1 - 0.3
        g_det = x1 + 2.0 * a2_det + 0.5 * x1 * a2_det
        return 0.85 * g_det + 0.4

    draws = mu1_val + sigma1 * torch.randn((n_samples, num_draws), dtype=torch.float64)
    f_sampled = f1_causal(a1)
    draw_f = f1_causal(draws)
    active = torch.ones(n_samples, dtype=torch.bool)

    def per_sample_grads(eta: float) -> torch.Tensor:
        mu_vec = torch.full((n_samples,), mu1_val, dtype=torch.float64, requires_grad=True)
        logp_m = _gaussian_logp(a1, mu_vec, sigma1)
        draw_logp_m = _gaussian_logp(draws, mu_vec.unsqueeze(-1), sigma1)
        res = causal_qprop_continuous_stage_loss(
            logp_m=logp_m,
            old_logp_m=logp_m.detach(),
            gae=gae,
            head_active=active,
            eta_m=eta,
            f_m_sampled=f_sampled,
            draw_logp_m=draw_logp_m,
            draw_old_logp_m=draw_logp_m.detach(),
            draw_f_m=draw_f,
            reduction="sum",
        )
        _backward(res.loss)
        assert mu_vec.grad is not None
        return -mu_vec.grad.detach()

    grads_gae = per_sample_grads(eta=0.0)
    grads_qprop = per_sample_grads(eta=1.0)

    mean_qprop = float(grads_qprop.mean().item())
    se_qprop = float(grads_qprop.std(unbiased=True).item() / math.sqrt(n_samples))
    var_gae = float(grads_gae.var(unbiased=True).item())
    var_qprop = float(grads_qprop.var(unbiased=True).item())

    assert abs(mean_qprop - exact_grad) < 3.0 * se_qprop
    assert var_qprop < 0.4 * var_gae


def test_continuous_loo_off_policy_importance_weight_unbiased_and_inactive_zero() -> None:
    """Off-policy (mu_theta != mu_old) LOO importance weights stay unbiased even at M=4."""
    torch.manual_seed(99)
    n_samples = 16384
    num_draws = 4  # Small M exposes naive SNIS's (M-1)/M = -25% bias; LOO has 0% bias!
    mu_old = 0.2
    mu_cur = 0.45
    sigma = 1.0

    # f(x) = 3 * x + 1 -> E_{N(mu_cur, 1)}[f(x)] = 3*mu_cur + 1, exact grad_{mu_cur} E = 3.0
    draws = mu_old + sigma * torch.randn((n_samples, num_draws), dtype=torch.float64)
    draw_f = 3.0 * draws + 1.0
    mu_vec = torch.full((n_samples,), mu_cur, dtype=torch.float64, requires_grad=True)
    draw_logp = _gaussian_logp(draws, mu_vec.unsqueeze(-1), sigma)
    draw_old_logp = _gaussian_logp(
        draws, torch.full_like(draws, mu_old), sigma
    )

    # Zero GAE, eta=1, isolate the expectation gradient term via expectation_loss
    res = causal_qprop_continuous_stage_loss(
        logp_m=torch.zeros(n_samples, dtype=torch.float64),
        old_logp_m=torch.zeros(n_samples, dtype=torch.float64),
        gae=torch.zeros(n_samples, dtype=torch.float64),
        head_active=torch.ones(n_samples, dtype=torch.bool),
        eta_m=1.0,
        f_m_sampled=torch.zeros(n_samples, dtype=torch.float64),
        draw_logp_m=draw_logp,
        draw_old_logp_m=draw_old_logp,
        draw_f_m=draw_f,
        reduction="sum",
    )
    _backward(res.expectation_loss)
    assert mu_vec.grad is not None
    per_row_grad = -mu_vec.grad.detach()
    mean_g = float(per_row_grad.mean().item())
    se_g = float(per_row_grad.std(unbiased=True).item() / math.sqrt(n_samples))
    assert abs(mean_g - 3.0) < 3.0 * se_g

    # Inactive rows contribute exact 0.0 loss and 0.0 gradient even with NaN/inf scores & old_logp
    mu_inact = torch.tensor([0.5, 0.5], dtype=torch.float64, requires_grad=True)
    a_inact = torch.tensor([0.3, 0.7], dtype=torch.float64)
    lp_inact = _gaussian_logp(a_inact, mu_inact, 1.0)
    d_inact = torch.tensor([[0.1, 0.9, -0.2, 0.4], [0.0, 0.1, 0.2, 0.3]], dtype=torch.float64)
    dlp_inact = _gaussian_logp(d_inact, mu_inact.unsqueeze(-1), 1.0)
    res_inact = causal_qprop_continuous_stage_loss(
        logp_m=lp_inact,
        old_logp_m=torch.tensor([lp_inact.detach()[0].item(), float("-inf")], dtype=torch.float64),
        gae=torch.tensor([1.5, float("nan")], dtype=torch.float64),
        head_active=torch.tensor([True, False], dtype=torch.bool),
        eta_m=1.0,
        f_m_sampled=torch.tensor([1.0, float("inf")], dtype=torch.float64),
        draw_logp_m=dlp_inact,
        draw_old_logp_m=torch.tensor(
            [dlp_inact.detach()[0].tolist(), [float("-inf")] * 4], dtype=torch.float64
        ),
        draw_f_m=torch.tensor([[0.5, 1.5, 0.2, 1.2], [float("nan")] * 4], dtype=torch.float64),
    )
    assert res_inact.active_count == 1
    assert torch.isfinite(res_inact.loss)
    assert res_inact.per_row_loss[1].item() == 0.0
    _backward(res_inact.loss)
    assert mu_inact.grad is not None
    assert torch.isfinite(mu_inact.grad).all()
    assert mu_inact.grad[1].item() == 0.0

    # Even leaf logp_m / draw_logp_m holding literal -inf / NaN on inactive rows get exact 0.0 grad
    leaf_lp = torch.tensor([-0.5, float("-inf")], dtype=torch.float64, requires_grad=True)
    leaf_dlp = torch.tensor(
        [[-0.4, -0.6, -0.5, -0.3], [float("nan"), float("-inf"), -1e9, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    res_leaf = causal_qprop_continuous_stage_loss(
        logp_m=leaf_lp,
        old_logp_m=torch.tensor([-0.5, float("-inf")], dtype=torch.float64),
        gae=torch.tensor([1.5, float("nan")], dtype=torch.float64),
        head_active=torch.tensor([True, False], dtype=torch.bool),
        eta_m=1.0,
        f_m_sampled=torch.tensor([1.0, float("nan")], dtype=torch.float64),
        draw_logp_m=leaf_dlp,
        draw_old_logp_m=torch.tensor(
            [[-0.4, -0.6, -0.5, -0.3], [float("-inf")] * 4], dtype=torch.float64
        ),
        draw_f_m=torch.tensor([[0.5, 1.5, 0.2, 1.2], [float("nan")] * 4], dtype=torch.float64),
    )
    _backward(res_leaf.loss)
    assert leaf_lp.grad is not None and leaf_dlp.grad is not None
    assert leaf_lp.grad[1].item() == 0.0
    assert torch.equal(leaf_dlp.grad[1], torch.zeros(4, dtype=torch.float64))

    with pytest.raises(ValueError, match="M >= 2"):
        leave_one_out_centred(torch.ones((2, 1)))


# ---------------------------------------------------------------------------
# 5. Parallel B2 Parity Mode (autoregressive=False)
# ---------------------------------------------------------------------------


def test_parallel_b2_parity_mode_discrete_continuous_and_fail_closed() -> None:
    # Fail-closed refusal when autoregressive=True
    with pytest.raises(ValueError, match="autoregressive=False"):
        parallel_qprop_head_loss(
            head_kind="discrete",
            log_probs=torch.zeros((1, 2)),
            actions=torch.tensor([0]),
            old_logp=torch.zeros(1),
            gae=torch.ones(1),
            head_active=torch.tensor([True]),
            eta=1.0,
            a_scores_all=torch.zeros((1, 2)),
            config=CausalQPropConfig(autoregressive=True),
        )

    par_cfg = CausalQPropConfig(autoregressive=False, clip_eps=0.2)

    # Independent factorized 2-head discrete policy: pi(a1, a2) = pi1(a1) * pi2(a2)
    # Holding realized a2 fixed IS exact zero-bias under autoregressive=False!
    theta1_val = 0.3
    p1_1 = 1.0 / (1.0 + math.exp(-theta1_val))
    p2_1 = 1.0 / (1.0 + math.exp(0.4))
    p1 = [1.0 - p1_1, p1_1]
    p2 = [1.0 - p2_1, p2_1]
    g_table = [[1.0, 4.0], [2.0, 10.0]]
    a_table = [[0.8, 3.5], [1.5, 9.0]]
    eg_0 = p2[0] * g_table[0][0] + p2[1] * g_table[0][1]
    eg_1 = p2[0] * g_table[1][0] + p2[1] * g_table[1][1]
    exact_grad_indep = p1_1 * (1.0 - p1_1) * (eg_1 - eg_0)

    mean_par = 0.0
    for a1 in (0, 1):
        for a2 in (0, 1):
            theta1 = torch.tensor(theta1_val, dtype=torch.float64, requires_grad=True)
            logits = torch.stack([torch.zeros_like(theta1), theta1]).unsqueeze(0)
            log_probs = F.log_softmax(logits, dim=-1)
            res = parallel_qprop_head_loss(
                head_kind="discrete",
                log_probs=log_probs,
                actions=torch.tensor([a1], dtype=torch.long),
                old_logp=log_probs.detach()[0, a1].unsqueeze(0),
                gae=torch.tensor([g_table[a1][a2]], dtype=torch.float64),
                head_active=torch.tensor([True], dtype=torch.bool),
                eta=1.0,
                a_scores_all=torch.tensor([[a_table[0][a2], a_table[1][a2]]], dtype=torch.float64),
                config=par_cfg,
            )
            _backward(res.loss)
            assert theta1.grad is not None
            mean_par += p1[a1] * p2[a2] * float(-theta1.grad.item())
    assert abs(mean_par - exact_grad_indep) < 1e-12

    # Continuous parity mode matches causal_qprop_continuous_stage_loss bit-for-bit
    # (including explicit start_expectation fixed at iteration start).
    logp = torch.tensor([-0.5, -1.2], dtype=torch.float32, requires_grad=True)
    old_logp = torch.tensor([-0.4, -1.1], dtype=torch.float32)
    gae = torch.tensor([2.0, -1.0], dtype=torch.float32)
    active = torch.tensor([True, True], dtype=torch.bool)
    a_sampled = torch.tensor([1.5, -0.5], dtype=torch.float32)
    draw_logp = torch.tensor([[-0.3, -0.7, -0.5], [-1.0, -1.3, -0.9]], dtype=torch.float32)
    draw_old_logp = draw_logp.detach().clone()
    draw_scores = torch.tensor([[1.0, 2.0, 1.5], [-0.2, -0.8, -0.5]], dtype=torch.float32)
    start_e = torch.tensor([1.2, -0.4], dtype=torch.float32)

    res_par = parallel_qprop_head_loss(
        head_kind="continuous",
        logp=logp,
        old_logp=old_logp,
        gae=gae,
        head_active=active,
        eta=0.8,
        a_sampled=a_sampled,
        draw_logp=draw_logp,
        draw_old_logp=draw_old_logp,
        draw_scores=draw_scores,
        start_expectation=start_e,
        config=par_cfg,
    )
    res_direct = causal_qprop_continuous_stage_loss(
        logp_m=logp,
        old_logp_m=old_logp,
        gae=gae,
        head_active=active,
        eta_m=0.8,
        f_m_sampled=a_sampled,
        draw_logp_m=draw_logp,
        draw_old_logp_m=draw_old_logp,
        draw_f_m=draw_scores,
        start_expectation=start_e,
        clip_eps=0.2,
    )
    assert torch.equal(res_par.per_row_loss, res_direct.per_row_loss)
    assert torch.equal(res_par.residual_advantage, res_direct.residual_advantage)
    assert torch.equal(res_par.expectation, res_direct.expectation)
