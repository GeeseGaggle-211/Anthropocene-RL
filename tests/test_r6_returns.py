"""Comprehensive tests for Round 6 continuous-time returns, GAE, and HL-Gauss."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from anthropocene_rl.r6.r6_normalizer import symexp, symlog
from anthropocene_rl.r6.r6_returns import (
    DEFAULT_GAE_LAMBDA_REF,
    DEFAULT_HL_GAUSS_BINS,
    DEFAULT_HL_GAUSS_SIGMA_RATIO,
    HORIZON_YEARS,
    REFERENCE_TURN_YEARS,
    YOUNG_DAUGHTER_YEARS,
    SymlogHLGaussSupport,
    compute_continuous_gae,
    continuous_discount,
    continuous_gae_lambda,
    discounted_interval_reward,
    hl_gauss_boundary_mass,
    hl_gauss_expected_value,
    hl_gauss_loss,
    hl_gauss_target_probs,
    scale_feasibility_cost,
    scale_settlement_guard_cost,
)

SMOOTH_CALENDAR_DTS = (
    20.0,
    5.0,
    1.0,
    100.0 / 365.0,
    10.0 / 365.0,
    1.0 / 365.0,
)


def test_locked_constants() -> None:
    assert HORIZON_YEARS == 400.0
    assert REFERENCE_TURN_YEARS == 20.0
    assert DEFAULT_GAE_LAMBDA_REF == 0.95
    assert YOUNG_DAUGHTER_YEARS == 40.0
    assert DEFAULT_HL_GAUSS_BINS == 101
    assert DEFAULT_HL_GAUSS_SIGMA_RATIO == 0.75


@pytest.mark.parametrize("dt", SMOOTH_CALENDAR_DTS)
def test_smooth_calendar_exact_infinite_and_finite_horizon_bound(dt: float) -> None:
    # 1. Exact infinite-horizon geometric bound = 400.0y for QoL (rate=1.0)
    #    and rate * 400.0y for population_years (rate=75.0).
    for rate in (1.0, 75.0):
        step_r = discounted_interval_reward(rate, dt, horizon_years=HORIZON_YEARS)
        gamma = continuous_discount(dt, horizon_years=HORIZON_YEARS)
        # Cancellation-free 1 - gamma = -expm1(-dt / H) matches exact rate * 400.0y to machine tol.
        one_minus_gamma = -math.expm1(-dt / HORIZON_YEARS)
        inf_return = step_r / one_minus_gamma
        expected_inf = rate * HORIZON_YEARS
        assert abs(inf_return - expected_inf) < 1e-10
        # Even with direct (1.0 - gamma) division, relative error stays < 1e-12.
        assert abs(step_r / (1.0 - gamma) - expected_inf) / expected_inf < 1e-12
        if rate == 1.0:
            assert abs(step_r / (1.0 - gamma) - HORIZON_YEARS) < 1e-10

    # 2. Exact finite-horizon summation over T = 400.0y across all dt steps down to 1d.
    n_steps = round(400.0 / dt)
    total_years = n_steps * dt
    t_starts = np.arange(n_steps, dtype=np.float64) * dt
    discounts = continuous_discount(t_starts, horizon_years=HORIZON_YEARS)
    step_rewards = discounted_interval_reward(
        np.ones(n_steps, dtype=np.float64),
        np.full(n_steps, dt, dtype=np.float64),
        horizon_years=HORIZON_YEARS,
    )
    empirical_sum = float(np.sum(discounts * step_rewards))
    exact_integral = HORIZON_YEARS * (1.0 - math.exp(-total_years / HORIZON_YEARS))
    assert abs(empirical_sum - exact_integral) < 1e-10

    # Verify torch tensor parity for the same dt.
    t_rew = discounted_interval_reward(
        torch.tensor([1.0, 75.0], dtype=torch.float64),
        torch.tensor([dt, dt], dtype=torch.float64),
    )
    assert t_rew.dtype == torch.float64
    assert abs(float(t_rew[0].item()) - discounted_interval_reward(1.0, dt)) < 1e-15
    assert abs(float(t_rew[1].item()) - discounted_interval_reward(75.0, dt)) < 1e-13


def test_discount_and_gae_lambda_semigroup_and_edge_cases() -> None:
    dt1, dt2 = 3.5, 16.5
    assert math.isclose(
        continuous_discount(dt1) * continuous_discount(dt2),
        continuous_discount(dt1 + dt2),
        rel_tol=1e-15,
        abs_tol=1e-15,
    )
    assert math.isclose(
        continuous_gae_lambda(dt1) * continuous_gae_lambda(dt2),
        continuous_gae_lambda(dt1 + dt2),
        rel_tol=1e-15,
        abs_tol=1e-15,
    )
    assert continuous_discount(0.0) == 1.0
    assert continuous_gae_lambda(0.0) == 1.0
    assert math.isclose(continuous_gae_lambda(20.0), 0.95, rel_tol=1e-15)
    assert continuous_gae_lambda(0.0, lam_ref=0.0) == 1.0
    assert continuous_gae_lambda(1.0, lam_ref=0.0) == 0.0

    # Vectorized numpy & torch parity with lam_ref=0.0 edge case.
    dts_np = np.array([0.0, 1.0, 20.0], dtype=np.float64)
    np.testing.assert_allclose(continuous_gae_lambda(dts_np, lam_ref=0.0), [1.0, 0.0, 0.0])
    torch.testing.assert_close(
        continuous_gae_lambda(torch.tensor(dts_np), lam_ref=0.0),
        torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
    )

    with pytest.raises(ValueError):
        continuous_discount(-0.1)
    with pytest.raises(ValueError):
        continuous_discount(1.0, horizon_years=0.0)
    with pytest.raises(ValueError):
        continuous_gae_lambda(1.0, lam_ref=1.1)


def test_settlement_guard_and_feasibility_dt_invariance_and_young_daughter() -> None:
    # Young daughter grace: exact 0.0 for age <= 40.0y, active for age > 40.0y.
    assert (
        scale_settlement_guard_cost(1.0, 20.0, is_dormant=False, age_years=0.0) == 0.0
    )
    assert (
        scale_settlement_guard_cost(1.0, 20.0, is_dormant=False, age_years=YOUNG_DAUGHTER_YEARS)
        == 0.0
    )
    assert (
        scale_settlement_guard_cost(
            1.0, 20.0, is_dormant=False, age_years=YOUNG_DAUGHTER_YEARS + 1e-3
        )
        > 0.0
    )
    # Dormant camp always emits exact 0.0 settlement_guard cost.
    assert scale_settlement_guard_cost(1.0, 20.0, is_dormant=True, age_years=200.0) == 0.0

    # Discounted settlement_guard sum over 20.0y is invariant across all SmoothCalendar dts.
    ref_guard = scale_settlement_guard_cost(1.0, 20.0, is_dormant=False, age_years=100.0)
    for dt in SMOOTH_CALENDAR_DTS:
        n_steps = round(20.0 / dt)
        total_years = n_steps * dt
        t_starts = np.arange(n_steps, dtype=np.float64) * dt
        disc = continuous_discount(t_starts, horizon_years=HORIZON_YEARS)
        costs = scale_settlement_guard_cost(
            np.ones(n_steps, dtype=np.float64),
            np.full(n_steps, dt, dtype=np.float64),
            is_dormant=np.zeros(n_steps, dtype=np.bool_),
            age_years=np.full(n_steps, 100.0, dtype=np.float64),
        )
        expected = (
            HORIZON_YEARS * (1.0 - math.exp(-total_years / HORIZON_YEARS)) / REFERENCE_TURN_YEARS
        )
        assert abs(float(np.sum(disc * costs)) - expected) < 1e-11
        if math.isclose(total_years, 20.0, abs_tol=1e-12):
            assert abs(float(np.sum(disc * costs)) - ref_guard) < 1e-11

    # Torch vectorized parity on mixed dormant/young/mature rows.
    t_guard = scale_settlement_guard_cost(
        torch.ones(4, dtype=torch.float64),
        torch.tensor([20.0, 1.0, 1.0, 1.0], dtype=torch.float64),
        is_dormant=torch.tensor([False, True, False, False], dtype=torch.bool),
        age_years=torch.tensor([100.0, 100.0, 40.0, 60.0], dtype=torch.float64),
    )
    assert float(t_guard[0].item()) == pytest.approx(ref_guard, abs=1e-15)
    assert float(t_guard[1].item()) == 0.0
    assert float(t_guard[2].item()) == 0.0
    assert float(t_guard[3].item()) == pytest.approx(
        scale_settlement_guard_cost(1.0, 1.0, is_dormant=False, age_years=60.0), abs=1e-15
    )

    # Undiscounted feasibility sum over 20.0y is invariant across all SmoothCalendar dts.
    raw_violation = 2.5
    ref_feas = scale_feasibility_cost(raw_violation, 20.0)
    assert math.isclose(ref_feas, raw_violation, rel_tol=1e-15)
    for dt in SMOOTH_CALENDAR_DTS:
        n_steps = round(20.0 / dt)
        total_years = n_steps * dt
        feas_steps = scale_feasibility_cost(
            np.full(n_steps, raw_violation, dtype=np.float64),
            np.full(n_steps, dt, dtype=np.float64),
        )
        assert abs(float(np.sum(feas_steps)) - raw_violation * (total_years / 20.0)) < 1e-11
    t_feas = scale_feasibility_cost(
        torch.tensor([raw_violation], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
    )
    assert abs(float(t_feas.item()) - raw_violation / 20.0) < 1e-15


def test_continuous_gae_dormant_gap_semigroup_equivalence() -> None:
    # Active step 0 (dt=5y) -> 4 dormant steps (dt=5y each, garbage values ignored!)
    # -> Active step 5 (dt=10y). Compare against:
    #   (A) Single lumped dormant step of 20y
    #   (B) Direct active-to-active transition of dt=25y with folded discounted lineage reward.
    dorm_rate = 0.75
    r_active_0 = discounted_interval_reward(0.9, 5.0)
    r_dorm_5 = discounted_interval_reward(dorm_rate, 5.0)
    r_dorm_20 = discounted_interval_reward(dorm_rate, 20.0)
    r_active_next = discounted_interval_reward(0.8, 10.0)
    v_0 = 120.0
    v_next = 140.0
    v_boot = 150.0

    # Sequence 1: 4 subdivided dormant steps with NaN / extreme garbage in dormant value slots.
    res_sub = compute_continuous_gae(
        rewards=np.array([r_active_0, r_dorm_5, r_dorm_5, r_dorm_5, r_dorm_5, r_active_next]),
        values=np.array([v_0, np.nan, -9999.0, 1e8, 0.0, v_next]),
        dt_years=np.array([5.0, 5.0, 5.0, 5.0, 5.0, 10.0]),
        is_dormant=np.array([False, True, True, True, True, False]),
        is_retry=np.zeros(6, dtype=np.bool_),
        terminated=np.zeros(6, dtype=np.bool_),
        valid_mask=np.ones(6, dtype=np.bool_),
        bootstrap_value=v_boot,
    )

    # Sequence 2: 1 lumped dormant step of 20y.
    res_lumped_dorm = compute_continuous_gae(
        rewards=np.array([r_active_0, r_dorm_20, r_active_next]),
        values=np.array([v_0, np.nan, v_next]),
        dt_years=np.array([5.0, 20.0, 10.0]),
        is_dormant=np.array([False, True, False]),
        is_retry=np.zeros(3, dtype=np.bool_),
        terminated=np.zeros(3, dtype=np.bool_),
        valid_mask=np.ones(3, dtype=np.bool_),
        bootstrap_value=v_boot,
    )

    # Sequence 3: direct active-to-active bridged transition of 25y.
    r_folded = r_active_0 + continuous_discount(5.0) * r_dorm_20
    res_direct = compute_continuous_gae(
        rewards=np.array([r_folded, r_active_next]),
        values=np.array([v_0, v_next]),
        dt_years=np.array([25.0, 10.0]),
        is_dormant=np.array([False, False]),
        is_retry=np.zeros(2, dtype=np.bool_),
        terminated=np.zeros(2, dtype=np.bool_),
        valid_mask=np.ones(2, dtype=np.bool_),
        bootstrap_value=v_boot,
    )

    assert res_sub.advantages.dtype == torch.float32
    assert res_sub.returns.dtype == torch.float32
    # Dormant slots emit exact 0.0.
    assert bool((res_sub.advantages[1:5] == 0.0).all().item())
    assert bool((res_sub.returns[1:5] == 0.0).all().item())
    assert res_sub.diagnostics["bridged_gaps"] == 1.0
    assert res_sub.diagnostics["dormant_steps"] == 4.0
    assert res_sub.diagnostics["max_gap_years"] == 25.0

    # Semigroup equivalence in float32 outputs AND exact float64 diagnostics (< 1e-12).
    torch.testing.assert_close(
        res_sub.advantages[0], res_lumped_dorm.advantages[0], rtol=0, atol=1e-5
    )
    torch.testing.assert_close(res_sub.advantages[0], res_direct.advantages[0], rtol=0, atol=1e-5)
    torch.testing.assert_close(res_sub.returns[0], res_direct.returns[0], rtol=0, atol=1e-5)
    assert (
        abs(
            res_sub.diagnostics["first_active_return_mean"]
            - res_lumped_dorm.diagnostics["first_active_return_mean"]
        )
        < 1e-12
    )
    assert (
        abs(
            res_sub.diagnostics["first_active_return_mean"]
            - res_direct.diagnostics["first_active_return_mean"]
        )
        < 1e-12
    )


def test_continuous_gae_dormant_termination_and_truncation() -> None:
    # Case 1: Extinction occurs during a dormant step -> zero bootstrap, lineage rewards preserved.
    r0 = discounted_interval_reward(1.0, 5.0)
    rd1 = discounted_interval_reward(0.5, 5.0)
    rd2 = discounted_interval_reward(0.2, 5.0)
    res_term = compute_continuous_gae(
        rewards=np.array([r0, rd1, rd2]),
        values=np.array([50.0, np.nan, np.nan]),
        dt_years=np.array([5.0, 5.0, 5.0]),
        is_dormant=np.array([False, True, True]),
        is_retry=np.array([False, False, False]),
        terminated=np.array([False, False, True]),
        valid_mask=np.array([True, True, True]),
        bootstrap_value=999.0,  # must be ignored because dormant step 2 terminated
    )
    expected_ret = r0 + continuous_discount(5.0) * rd1 + continuous_discount(10.0) * rd2
    assert abs(res_term.diagnostics["first_active_return_mean"] - expected_ret) < 1e-12
    assert abs(float(res_term.advantages[0].item()) - (expected_ret - 50.0)) < 1e-5

    # Case 2: Sequence truncates while dormant -> bootstraps with compounded gamma_gap.
    v_boot = 200.0
    res_trunc = compute_continuous_gae(
        rewards=np.array([r0, rd1, rd2]),
        values=np.array([50.0, np.nan, np.nan]),
        dt_years=np.array([5.0, 5.0, 5.0]),
        is_dormant=np.array([False, True, True]),
        is_retry=np.array([False, False, False]),
        terminated=np.array([False, False, False]),
        valid_mask=np.array([True, True, True]),
        bootstrap_value=v_boot,
    )
    expected_trunc = expected_ret + continuous_discount(15.0) * v_boot
    assert abs(res_trunc.diagnostics["first_active_return_mean"] - expected_trunc) < 1e-12


def test_continuous_gae_retry_edge_exact_r5_parity() -> None:
    # Zero-time retry edge (is_retry=True) must enforce gamma=1.0, lam=1.0, dt=0.0,
    # matching r5's two_attempt_gae even when lam_ref=0.0 and regardless of V_retry.
    r_init = -0.25  # e.g., feasibility rejection penalty
    r_exec = 12.0
    r_next = 10.0
    v_init = 80.0
    v_next = 95.0
    v_boot = 100.0

    for lam_ref in (0.95, 0.0):
        returns_init: list[float] = []
        for v_retry in (10.0, 85.0, 500.0):
            res = compute_continuous_gae(
                rewards=np.array([r_init, r_exec, r_next]),
                values=np.array([v_init, v_retry, v_next]),
                # Even if dt_years[0] is non-zero, is_retry=True enforces dt=0, gamma=1, lam=1.
                dt_years=np.array([20.0, 20.0, 10.0]),
                is_dormant=np.array([False, False, False]),
                is_retry=np.array([True, False, False]),
                terminated=np.array([False, False, False]),
                valid_mask=np.array([True, True, True]),
                bootstrap_value=v_boot,
                lam_ref=lam_ref,
            )
            # Manual r5 two_attempt_gae verification:
            g2 = continuous_discount(10.0)
            a2 = r_next + g2 * v_boot - v_next

            g1 = continuous_discount(20.0)
            l1 = continuous_gae_lambda(20.0, lam_ref=lam_ref)
            a1 = (r_exec + g1 * v_next - v_retry) + g1 * l1 * a2
            ret1 = v_retry + a1

            # Internal zero-time retry edge: gamma=1.0, lam=1.0
            a0 = (r_init + v_retry - v_init) + a1
            ret0 = v_init + a0
            assert math.isclose(ret0, r_init + ret1, rel_tol=1e-14)
            assert abs(float(res.advantages[0].item()) - a0) < 1e-4
            assert abs(float(res.advantages[1].item()) - a1) < 1e-4
            assert abs(float(res.advantages[2].item()) - a2) < 1e-4
            assert abs(res.diagnostics["first_active_return_mean"] - ret0) < 1e-12
            assert res.diagnostics["retry_steps"] == 1.0
            returns_init.append(res.diagnostics["first_active_return_mean"])
        # Because gamma=lambda=1 on the retry edge, initial return is independent of v_retry
        # whenever lam_ref=1, and for fixed a1's dependence on v_retry at lam_ref<1 it still
        # satisfies ret0 == r_init + ret1 identically.
        assert len(returns_init) == 3

    # Dormant + retry simultaneously is invalid.
    with pytest.raises(ValueError, match="simultaneously dormant"):
        compute_continuous_gae(
            rewards=np.zeros(2),
            values=np.zeros(2),
            dt_years=np.ones(2),
            is_dormant=np.array([True, False]),
            is_retry=np.array([True, False]),
        )


def test_continuous_gae_batched_padding_and_terminal_zero_bootstrap() -> None:
    rewards = torch.tensor([[10.0, 20.0, 999.0], [5.0, 15.0, 25.0]], dtype=torch.float32)
    values = torch.tensor([[30.0, 40.0, 999.0], [10.0, 20.0, 30.0]], dtype=torch.float32)
    dt_years = torch.tensor([[20.0, 20.0, 20.0], [5.0, 5.0, 5.0]], dtype=torch.float32)
    terminated = torch.tensor([[False, False, False], [False, True, False]], dtype=torch.bool)
    valid_mask = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)
    boot = torch.tensor([50.0, 1000.0], dtype=torch.float32)

    res = compute_continuous_gae(
        rewards,
        values,
        dt_years,
        terminated=terminated,
        valid_mask=valid_mask,
        bootstrap_value=boot,
    )
    assert res.advantages.shape == (2, 3)
    assert res.returns.shape == (2, 3)
    # Padded step [0, 2] is exact 0.0; step [0, 1] bootstraps from boot[0]=50.0.
    assert float(res.advantages[0, 2].item()) == 0.0
    assert float(res.returns[0, 2].item()) == 0.0
    expected_01 = 20.0 + continuous_discount(20.0) * 50.0 - 40.0
    assert abs(float(res.advantages[0, 1].item()) - expected_01) < 1e-5
    # Terminal step [1, 1] has zero bootstrap (ignores step [1, 2] and boot[1]=1000.0).
    assert abs(float(res.returns[1, 1].item()) - 15.0) < 1e-5
    assert abs(float(res.advantages[1, 1].item()) - (15.0 - 20.0)) < 1e-5


def test_dynamic_p0_hl_gauss_qol_bounds_never_clip_for_small_sq() -> None:
    # r5 hardcoded high=2.75 clipped whenever s_q < 400 / expm1(2.75) = 27.317.
    for s_q in (1.0, 5.0, 10.0, 20.0, 27.0, 27.3, 50.0, 100.0):
        support = SymlogHLGaussSupport.fit_qol(s_q)
        assert support.low == -0.25
        assert math.isclose(support.high, symlog(HORIZON_YEARS / s_q) + 0.35, rel_tol=1e-15)
        if s_q < 27.31:
            assert support.high > 2.75

        # Full physical QoL return range [0.0, 400.0] must have << 0.1% boundary-bin mass.
        grid = torch.linspace(0.0, HORIZON_YEARS, 41, dtype=torch.float64)
        probs = hl_gauss_target_probs(grid, support)
        assert probs.dtype == torch.float64
        torch.testing.assert_close(
            probs.sum(dim=-1), torch.ones_like(grid), rtol=0.0, atol=1e-12
        )
        assert bool((probs >= 0.0).all().item())
        max_b_mass = float(hl_gauss_boundary_mass(probs, reduction="max").item())
        mean_b_mass = float(hl_gauss_boundary_mass(probs, reduction="mean").item())
        assert max_b_mass < 1e-3  # P2 hard < 0.1% gate even at G=0 and G=400!
        assert mean_b_mass < 1e-4

        # Dict JSON serialization round-trip.
        roundtrip = SymlogHLGaussSupport.from_dict(json.loads(json.dumps(support.to_dict())))
        assert roundtrip == support


def test_dynamic_p0_hl_gauss_population_bounds() -> None:
    # Small returns hit the min_high=3.5 floor.
    small_returns = np.array([0.0, 50.0, 200.0], dtype=np.float64)
    sup_small = SymlogHLGaussSupport.fit_population(100.0, small_returns)
    assert sup_small.low == -0.25
    assert sup_small.high == 3.5

    # Large returns expand high = max_train_symlog + 0.50 above min_high=3.5 with < 0.1% mass.
    large_returns = np.array([0.0, 1000.0, 50000.0, 250000.0], dtype=np.float64)
    sup_large = SymlogHLGaussSupport.fit_population(5000.0, large_returns)
    expected_high = symlog(250000.0 / 5000.0) + 0.50
    assert math.isclose(sup_large.high, expected_high, rel_tol=1e-15)
    assert sup_large.high > 3.5
    probs = hl_gauss_target_probs(large_returns, sup_large)
    assert float(hl_gauss_boundary_mass(probs, reduction="max").item()) < 1e-3

    # Even with tiny ref_scale (5000x ratio), upper boundary bin mass stays < 1e-6 (no clip!).
    sup_extreme = SymlogHLGaussSupport.fit_population(50.0, large_returns)
    probs_extreme = hl_gauss_target_probs(large_returns, sup_extreme)
    assert float(probs_extreme[:, -1].max().item()) < 1e-6


def test_hl_gauss_exact_cdf_roundtrip_loss_and_boundary_alarm() -> None:
    support = SymlogHLGaussSupport.fit_qol(15.0)

    # 1. Analytical erf check on one scalar return.
    g_val = 123.45
    probs = hl_gauss_target_probs(torch.tensor([g_val], dtype=torch.float64), support)[0]
    z = symlog(g_val / support.ref_scale)
    edges = np.linspace(support.low, support.high, support.num_bins + 1)
    denom = math.sqrt(2.0) * support.sigma
    ref_raw = np.array(
        [
            0.5 * (math.erf((edges[k + 1] - z) / denom) - math.erf((edges[k] - z) / denom))
            for k in range(support.num_bins)
        ],
        dtype=np.float64,
    )
    ref_probs = ref_raw / ref_raw.sum()
    np.testing.assert_allclose(probs.numpy(), ref_probs, rtol=1e-13, atol=1e-14)

    # 2. Expected value round-trip accuracy across [0, 400] (< 0.1% of max(G, ref_scale)).
    test_vals = torch.tensor([0.0, 1.0, 10.0, 50.0, 200.0, 400.0], dtype=torch.float64)
    test_probs = hl_gauss_target_probs(test_vals, support)
    decoded = hl_gauss_expected_value(test_probs, support)
    assert decoded.dtype == torch.float64
    for g, d in zip(test_vals.tolist(), decoded.tolist(), strict=True):
        assert abs(d - g) / max(g, support.ref_scale) < 1e-3

    # On a symmetric support around 0, symexp is odd so G=0.0 decodes to exact 0.0.
    sym_support = SymlogHLGaussSupport(low=-2.0, high=2.0, num_bins=101, ref_scale=15.0)
    sym_zero = hl_gauss_expected_value(
        hl_gauss_target_probs(torch.tensor([0.0], dtype=torch.float64), sym_support), sym_support
    )
    assert abs(float(sym_zero[0].item())) < 1e-12

    # Also verify float32 probs decoding preserves float32 dtype.
    decoded_f32 = hl_gauss_expected_value(test_probs.to(torch.float32), support)
    assert decoded_f32.dtype == torch.float32

    # 3. Cross-entropy loss & exact analytical gradient (softmax(logits) - target_probs).
    torch.manual_seed(0)
    logits = torch.randn((6, support.num_bins), dtype=torch.float32, requires_grad=True)
    loss = hl_gauss_loss(logits, test_vals, support, reduction="mean")
    assert loss.dtype == torch.float32
    (logits_grad,) = torch.autograd.grad(loss, (logits,))
    expected_grad = (
        torch.softmax(logits.detach().to(torch.float64), dim=-1) - test_probs
    ) / float(len(test_vals))
    torch.testing.assert_close(
        logits_grad, expected_grad.to(torch.float32), rtol=1e-5, atol=1e-5
    )

    # Optimal logits minimize loss to exact target entropy H(p).
    opt_logits = torch.log(test_probs.clamp_min(1e-30))
    opt_loss = hl_gauss_loss(opt_logits, test_vals, support, reduction="none")
    entropy = -(test_probs * torch.log(test_probs.clamp_min(1e-30))).sum(dim=-1)
    torch.testing.assert_close(opt_loss, entropy, rtol=1e-10, atol=1e-10)

    # 4. Boundary-bin mass alarm (P2 < 0.1%, PPO warn > 0.5%, PPO abort > 2.0%).
    # Interior batch -> well below 0.1%.
    assert float(hl_gauss_boundary_mass(test_probs).item()) < 0.001

    # 1 out of 100 extreme samples triggers > 0.5% warn but < 2.0% abort.
    warn_targets = torch.full((100,), 100.0, dtype=torch.float64)
    warn_targets[0] = support.ref_scale * symexp(support.high + 5.0)
    warn_probs = hl_gauss_target_probs(warn_targets, support)
    warn_mass = float(hl_gauss_boundary_mass(warn_probs).item())
    assert 0.005 < warn_mass < 0.02

    # 5 out of 100 extreme samples triggers > 2.0% abort (and stays strictly finite).
    abort_targets = torch.full((100,), 100.0, dtype=torch.float64)
    abort_targets[:3] = support.ref_scale * symexp(support.high + 10.0)
    abort_targets[3:5] = -support.ref_scale * symexp(abs(support.low) + 10.0)
    abort_probs = hl_gauss_target_probs(abort_targets, support)
    assert bool(torch.isfinite(abort_probs).all().item())
    abort_mass = float(hl_gauss_boundary_mass(abort_probs).item())
    assert abort_mass > 0.02

    # from_logits=True matches softmax probabilities.
    logits_b = torch.randn((4, support.num_bins), dtype=torch.float32)
    torch.testing.assert_close(
        hl_gauss_boundary_mass(logits_b, from_logits=True),
        hl_gauss_boundary_mass(torch.softmax(logits_b.to(torch.float64), dim=-1)),
        rtol=1e-12,
        atol=1e-12,
    )
