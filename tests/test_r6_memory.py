"""Unit tests for Round-6 recurrent memory state and lifecycle table (r6_memory)."""

from __future__ import annotations

import io
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch

from anthropocene_rl.r6.r6_memory import (
    DEFAULT_ACTOR_H_DIM,
    DEFAULT_COST_CRITIC_H_DIM,
    DEFAULT_EPISODIC_DIM,
    DEFAULT_EPISODIC_WINDOW,
    DEFAULT_PREV_ACTION_DIM,
    DEFAULT_PREV_FEEDBACK_DIM,
    DEFAULT_TASK_CRITIC_H_DIM,
    MEMORY_STATE_SCHEMA,
    METADATA_NBYTES,
    DormantDecayRates,
    ElderMemorySpec,
    ElderMemoryState,
    RecurrentStateTable,
    advance_episodic_ring_buffer,
    apply_semigroup_decay,
    log_spaced_decay_rates,
)


def _rand_tensors(
    spec: ElderMemorySpec,
    *,
    seed: int = 0,
    requires_grad: bool = False,
) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(seed)
    has_ep = spec.episodic_window > 0
    out: dict[str, Any] = {
        "actor_h": torch.randn((1, spec.actor_h_dim), generator=gen, dtype=torch.float32),
        "task_critic_h": torch.randn(
            (1, spec.task_critic_h_dim), generator=gen, dtype=torch.float32
        ),
        "cost_feas_h": torch.randn(
            (1, spec.cost_critic_h_dim), generator=gen, dtype=torch.float32
        ),
        "cost_guard_h": torch.randn(
            (1, spec.cost_critic_h_dim), generator=gen, dtype=torch.float32
        ),
        "executed_action": torch.randn((spec.prev_action_dim,), generator=gen, dtype=torch.float32),
        "feedback": torch.randn((spec.prev_feedback_dim,), generator=gen, dtype=torch.float32),
        "task_critic_pop_h": (
            torch.randn((1, spec.task_critic_h_dim), generator=gen, dtype=torch.float32)
            if spec.split_task_gru
            else None
        ),
        "episodic_buf": (
            torch.randn(
                (spec.episodic_window, spec.episodic_dim), generator=gen, dtype=torch.float32
            )
            if has_ep
            else None
        ),
        "episodic_valid": (
            (torch.rand((spec.episodic_window,), generator=gen) > 0.3) if has_ep else None
        ),
        "task_critic_episodic_buf": (
            torch.randn(
                (spec.episodic_window, spec.episodic_dim), generator=gen, dtype=torch.float32
            )
            if has_ep
            else None
        ),
        "task_critic_episodic_valid": (
            (torch.rand((spec.episodic_window,), generator=gen) > 0.3) if has_ep else None
        ),
    }
    if requires_grad:
        for key, val in out.items():
            if isinstance(val, torch.Tensor) and val.is_floating_point():
                out[key] = val.requires_grad_(True)
    return out


def _assert_states_bitwise_equal(a: ElderMemoryState, b: ElderMemoryState) -> None:
    assert torch.equal(a.actor_h, b.actor_h)
    assert torch.equal(a.task_critic_h, b.task_critic_h)
    assert torch.equal(a.cost_feas_h, b.cost_feas_h)
    assert torch.equal(a.cost_guard_h, b.cost_guard_h)
    assert torch.equal(a.prev_executed_action, b.prev_executed_action)
    assert torch.equal(a.prev_feedback, b.prev_feedback)
    for field_name in (
        "task_critic_pop_h",
        "episodic_buf",
        "episodic_valid",
        "task_critic_episodic_buf",
        "task_critic_episodic_valid",
    ):
        va = getattr(a, field_name)
        vb = getattr(b, field_name)
        if va is None:
            assert vb is None, f"{field_name} mismatch: None vs Tensor"
        else:
            assert vb is not None, f"{field_name} mismatch: Tensor vs None"
            assert torch.equal(va, vb), f"{field_name} not bitwise equal"
    assert a.last_days == b.last_days
    assert a.dormant_elapsed_years == b.dormant_elapsed_years
    assert a.camp_id == b.camp_id
    assert a.parent_camp_id == b.parent_camp_id
    assert a.is_dormant == b.is_dormant


# ---------------------------------------------------------------------------
# Constants, ElderMemorySpec & Exact Byte Footprints
# ---------------------------------------------------------------------------


def test_constants_and_spec_defaults() -> None:
    assert MEMORY_STATE_SCHEMA == "elder-r6-memory-state-v1"
    assert DEFAULT_ACTOR_H_DIM == 256
    assert DEFAULT_TASK_CRITIC_H_DIM == 256
    assert DEFAULT_COST_CRITIC_H_DIM == 128
    assert DEFAULT_PREV_ACTION_DIM == 64
    assert DEFAULT_PREV_FEEDBACK_DIM == 24
    assert DEFAULT_EPISODIC_WINDOW == 16
    assert DEFAULT_EPISODIC_DIM == 256
    assert METADATA_NBYTES == 33

    spec = ElderMemorySpec()
    assert spec.actor_h_dim == 256
    assert spec.task_critic_h_dim == 256
    assert spec.cost_critic_h_dim == 128
    assert spec.prev_action_dim == 64
    assert spec.prev_feedback_dim == 24
    assert spec.split_task_gru is False
    assert spec.episodic_window == 16
    assert spec.episodic_dim == 256

    with pytest.raises(FrozenInstanceError):
        spec.actor_h_dim = 128  # type: ignore[misc]


def test_spec_validation_and_dict_roundtrip() -> None:
    bad_cases: tuple[dict[str, Any], ...] = (
        {"actor_h_dim": 0},
        {"actor_h_dim": -4},
        {"actor_h_dim": True},
        {"task_critic_h_dim": 0},
        {"cost_critic_h_dim": 0},
        {"prev_action_dim": 0},
        {"prev_feedback_dim": 0},
        {"episodic_window": -1},
        {"episodic_window": False},
        {"episodic_dim": 0},
        {"split_task_gru": 1},
    )
    for bad_kwargs in bad_cases:
        with pytest.raises(ValueError):
            ElderMemorySpec(**bad_kwargs)

    for spec in (
        ElderMemorySpec(),
        ElderMemorySpec(split_task_gru=True),
        ElderMemorySpec(episodic_window=0),
        ElderMemorySpec(
            actor_h_dim=64,
            task_critic_h_dim=96,
            cost_critic_h_dim=32,
            prev_action_dim=16,
            prev_feedback_dim=12,
            split_task_gru=True,
            episodic_window=16,
            episodic_dim=48,
        ),
    ):
        assert ElderMemorySpec.from_dict(spec.to_dict()) == spec

    with pytest.raises(ValueError, match="Unknown ElderMemorySpec keys"):
        ElderMemorySpec.from_dict({"unknown_field": 123})


def test_exact_byte_footprints_default_split_and_episodic() -> None:
    # Default Option C1 (episodic_window=16, episodic_dim=256, split_task_gru=False):
    # 3,457 + 2 * (16 * 256 * 4 + 16) = 36,257 B (~35.4 KiB/camp)
    c1_spec = ElderMemorySpec()
    c1_state = ElderMemoryState.zeros(c1_spec, camp_id=0)
    assert c1_state.nbytes() == 36_257
    assert c1_spec.expected_nbytes() == 36_257
    assert c1_state.task_critic_pop_h is None
    assert c1_state.episodic_buf is not None
    assert tuple(c1_state.episodic_buf.shape) == (16, 256)
    assert c1_state.episodic_valid is not None
    assert tuple(c1_state.episodic_valid.shape) == (16,)
    assert not bool(c1_state.episodic_valid.any().item())
    assert c1_state.task_critic_episodic_buf is not None
    assert tuple(c1_state.task_critic_episodic_buf.shape) == (16, 256)
    assert c1_state.task_critic_episodic_valid is not None
    assert tuple(c1_state.task_critic_episodic_valid.shape) == (16,)

    c1_split_spec = ElderMemorySpec(split_task_gru=True)
    c1_split_state = ElderMemoryState.zeros(c1_split_spec, camp_id=0)
    assert c1_split_state.nbytes() == 37_281
    assert c1_split_spec.expected_nbytes() == 37_281
    assert c1_split_state.task_critic_pop_h is not None

    # Option A1 ablation (episodic_window=0) preserves exact 3,457 B / 4,481 B footprints!
    a1_spec = ElderMemorySpec(episodic_window=0)
    a1_state = ElderMemoryState.zeros(a1_spec, camp_id=0)
    assert a1_state.nbytes() == 3_457
    assert a1_spec.expected_nbytes() == 3_457
    assert a1_state.task_critic_pop_h is None
    assert a1_state.episodic_buf is None
    assert a1_state.episodic_valid is None
    assert a1_state.task_critic_episodic_buf is None
    assert a1_state.task_critic_episodic_valid is None

    a1_split_spec = ElderMemorySpec(episodic_window=0, split_task_gru=True)
    a1_split_state = ElderMemoryState.zeros(a1_split_spec, camp_id=0)
    assert a1_split_state.nbytes() == 4_481
    assert a1_split_spec.expected_nbytes() == 4_481
    assert a1_split_state.task_critic_pop_h is not None
    assert a1_split_state.episodic_buf is None

    # 16 camps * 14 branches = 224 entries:
    # C1 default = 8,121,568 B (~7.75 MiB), A1 = 774,368 B, A1 split-GRU = 1,003,744 B
    c1_table = RecurrentStateTable(c1_spec)
    a1_table = RecurrentStateTable(a1_spec)
    a1_split_table = RecurrentStateTable(a1_split_spec)
    for branch_idx in range(14):
        for camp_id in range(16):
            c1_table.reset_camp(90100, f"b{branch_idx}", camp_id)
            a1_table.reset_camp(90100, f"b{branch_idx}", camp_id)
            a1_split_table.reset_camp(90100, f"b{branch_idx}", camp_id)
    assert c1_table.nbytes() == 224 * 36_257 == 8_121_568
    assert a1_table.nbytes() == 224 * 3_457 == 774_368
    assert a1_split_table.nbytes() == 224 * 4_481 == 1_003_744


# ---------------------------------------------------------------------------
# ElderMemoryState validation & isolation
# ---------------------------------------------------------------------------


def test_memory_state_validation_errors() -> None:
    spec = ElderMemorySpec()
    a1_spec = ElderMemorySpec(episodic_window=0)
    base = ElderMemoryState.zeros(spec, camp_id=2, parent_camp_id=1, last_days=120.0)
    base.validate(spec)
    a1_base = ElderMemoryState.zeros(a1_spec, camp_id=2, parent_camp_id=1, last_days=120.0)
    a1_base.validate(a1_spec)

    # Wrong dtype (float64)
    bad_dtype = ElderMemoryState(
        actor_h=base.actor_h.double(),
        task_critic_h=base.task_critic_h,
        cost_feas_h=base.cost_feas_h,
        cost_guard_h=base.cost_guard_h,
        prev_executed_action=base.prev_executed_action,
        prev_feedback=base.prev_feedback,
        last_days=base.last_days,
        dormant_elapsed_years=base.dormant_elapsed_years,
        camp_id=base.camp_id,
        parent_camp_id=base.parent_camp_id,
        is_dormant=base.is_dormant,
        episodic_buf=base.episodic_buf,
        episodic_valid=base.episodic_valid,
        task_critic_episodic_buf=base.task_critic_episodic_buf,
        task_critic_episodic_valid=base.task_critic_episodic_valid,
    )
    with pytest.raises(ValueError, match="dtype float32"):
        bad_dtype.validate(spec)

    # Wrong shape
    bad_shape = ElderMemoryState(
        actor_h=torch.zeros((2, spec.actor_h_dim), dtype=torch.float32),
        task_critic_h=base.task_critic_h,
        cost_feas_h=base.cost_feas_h,
        cost_guard_h=base.cost_guard_h,
        prev_executed_action=base.prev_executed_action,
        prev_feedback=base.prev_feedback,
        last_days=base.last_days,
        dormant_elapsed_years=base.dormant_elapsed_years,
        camp_id=base.camp_id,
        parent_camp_id=base.parent_camp_id,
        is_dormant=base.is_dormant,
        episodic_buf=base.episodic_buf,
        episodic_valid=base.episodic_valid,
        task_critic_episodic_buf=base.task_critic_episodic_buf,
        task_critic_episodic_valid=base.task_critic_episodic_valid,
    )
    with pytest.raises(ValueError, match="shape"):
        bad_shape.validate(spec)

    # Non-finite tensor value
    nan_h = base.actor_h.clone()
    nan_h[0, 0] = float("nan")
    bad_nan = ElderMemoryState(
        actor_h=nan_h,
        task_critic_h=base.task_critic_h,
        cost_feas_h=base.cost_feas_h,
        cost_guard_h=base.cost_guard_h,
        prev_executed_action=base.prev_executed_action,
        prev_feedback=base.prev_feedback,
        last_days=base.last_days,
        dormant_elapsed_years=base.dormant_elapsed_years,
        camp_id=base.camp_id,
        parent_camp_id=base.parent_camp_id,
        is_dormant=base.is_dormant,
        episodic_buf=base.episodic_buf,
        episodic_valid=base.episodic_valid,
        task_critic_episodic_buf=base.task_critic_episodic_buf,
        task_critic_episodic_valid=base.task_critic_episodic_valid,
    )
    with pytest.raises(ValueError, match="non-finite"):
        bad_nan.validate(spec)

    # Spurious / missing optional tensors (split_task_gru + episodic ring buffers)
    split_spec = ElderMemorySpec(split_task_gru=True)
    with pytest.raises(ValueError, match="task_critic_pop_h is required"):
        base.validate(split_spec)

    split_state = ElderMemoryState.zeros(split_spec, camp_id=2)
    with pytest.raises(ValueError, match="task_critic_pop_h must be None"):
        split_state.validate(spec)

    c1_small_spec = ElderMemorySpec(episodic_window=4, episodic_dim=16)
    with pytest.raises(ValueError, match="episodic_buf is required"):
        a1_base.validate(c1_small_spec)

    with pytest.raises(ValueError, match="episodic_buf must be None"):
        base.validate(a1_spec)

    # Missing episodic_valid / task_critic_episodic_buf / task_critic_episodic_valid
    assert base.episodic_buf is not None and base.episodic_valid is not None
    assert base.task_critic_episodic_buf is not None and base.task_critic_episodic_valid is not None
    missing_valid = ElderMemoryState(
        actor_h=base.actor_h,
        task_critic_h=base.task_critic_h,
        cost_feas_h=base.cost_feas_h,
        cost_guard_h=base.cost_guard_h,
        prev_executed_action=base.prev_executed_action,
        prev_feedback=base.prev_feedback,
        last_days=base.last_days,
        dormant_elapsed_years=base.dormant_elapsed_years,
        camp_id=base.camp_id,
        parent_camp_id=base.parent_camp_id,
        is_dormant=base.is_dormant,
        episodic_buf=base.episodic_buf,
        episodic_valid=None,
        task_critic_episodic_buf=base.task_critic_episodic_buf,
        task_critic_episodic_valid=base.task_critic_episodic_valid,
    )
    with pytest.raises(ValueError, match="episodic_valid is required"):
        missing_valid.validate(spec)

    bad_valid_dtype = ElderMemoryState(
        actor_h=base.actor_h,
        task_critic_h=base.task_critic_h,
        cost_feas_h=base.cost_feas_h,
        cost_guard_h=base.cost_guard_h,
        prev_executed_action=base.prev_executed_action,
        prev_feedback=base.prev_feedback,
        last_days=base.last_days,
        dormant_elapsed_years=base.dormant_elapsed_years,
        camp_id=base.camp_id,
        parent_camp_id=base.parent_camp_id,
        is_dormant=base.is_dormant,
        episodic_buf=base.episodic_buf,
        episodic_valid=torch.zeros((spec.episodic_window,), dtype=torch.float32),
        task_critic_episodic_buf=base.task_critic_episodic_buf,
        task_critic_episodic_valid=base.task_critic_episodic_valid,
    )
    with pytest.raises(ValueError, match="dtype bool"):
        bad_valid_dtype.validate(spec)

    # Negative dormant_elapsed_years
    bad_dormant = ElderMemoryState(
        actor_h=base.actor_h,
        task_critic_h=base.task_critic_h,
        cost_feas_h=base.cost_feas_h,
        cost_guard_h=base.cost_guard_h,
        prev_executed_action=base.prev_executed_action,
        prev_feedback=base.prev_feedback,
        last_days=base.last_days,
        dormant_elapsed_years=-0.5,
        camp_id=base.camp_id,
        parent_camp_id=base.parent_camp_id,
        is_dormant=base.is_dormant,
        episodic_buf=base.episodic_buf,
        episodic_valid=base.episodic_valid,
        task_critic_episodic_buf=base.task_critic_episodic_buf,
        task_critic_episodic_valid=base.task_critic_episodic_valid,
    )
    with pytest.raises(ValueError, match="dormant_elapsed_years"):
        bad_dormant.validate(spec)


def test_clone_detached_breaks_grad_and_aliases() -> None:
    spec = ElderMemorySpec(split_task_gru=True, episodic_window=4, episodic_dim=16)
    tensors = _rand_tensors(spec, seed=7, requires_grad=True)
    original = ElderMemoryState(
        actor_h=tensors["actor_h"],
        task_critic_h=tensors["task_critic_h"],
        cost_feas_h=tensors["cost_feas_h"],
        cost_guard_h=tensors["cost_guard_h"],
        prev_executed_action=tensors["executed_action"],
        prev_feedback=tensors["feedback"],
        last_days=730.0,
        dormant_elapsed_years=2.5,
        camp_id=3,
        parent_camp_id=1,
        is_dormant=True,
        task_critic_pop_h=tensors["task_critic_pop_h"],
        episodic_buf=tensors["episodic_buf"],
        episodic_valid=tensors["episodic_valid"],
        task_critic_episodic_buf=tensors["task_critic_episodic_buf"],
        task_critic_episodic_valid=tensors["task_critic_episodic_valid"],
    )
    cloned = original.clone_detached()
    _assert_states_bitwise_equal(original, cloned)

    assert cloned.actor_h.requires_grad is False
    assert cloned.task_critic_h.requires_grad is False
    assert cloned.task_critic_pop_h is not None and cloned.task_critic_pop_h.requires_grad is False
    assert cloned.episodic_buf is not None and cloned.episodic_buf.requires_grad is False
    assert (
        cloned.task_critic_episodic_buf is not None
        and cloned.task_critic_episodic_buf.requires_grad is False
    )

    before = cloned.actor_h.clone()
    before_ep = cloned.episodic_buf.clone()
    with torch.no_grad():
        original.actor_h.fill_(999.0)
        original.prev_executed_action.fill_(-123.0)
        assert original.episodic_buf is not None
        original.episodic_buf.fill_(777.0)
    assert torch.equal(cloned.actor_h, before)
    assert torch.equal(cloned.episodic_buf, before_ep)
    assert not torch.equal(cloned.actor_h, original.actor_h)


# ---------------------------------------------------------------------------
# Semigroup Decay Invariance & DormantDecayRates
# ---------------------------------------------------------------------------


def test_semigroup_decay_invariance_subdivisions_and_dt_zero() -> None:
    gen = torch.Generator().manual_seed(42)
    rates = log_spaced_decay_rates(
        DEFAULT_ACTOR_H_DIM, min_half_life_years=0.25, max_half_life_years=200.0
    )
    h0 = torch.randn((1, DEFAULT_ACTOR_H_DIM), generator=gen, dtype=torch.float32)

    # dt == 0 returns an exact clone with distinct storage
    h_zero = apply_semigroup_decay(h0, rates, 0.0)
    assert torch.equal(h_zero, h0)
    assert h_zero.data_ptr() != h0.data_ptr()

    # Exact half-life boundary check
    ones = torch.ones((1, DEFAULT_ACTOR_H_DIM), dtype=torch.float32)
    h_quarter = apply_semigroup_decay(ones, rates, 0.25)
    h_200 = apply_semigroup_decay(ones, rates, 200.0)
    assert torch.isclose(h_quarter[0, 0], torch.tensor(0.5), rtol=1e-6, atol=1e-7)
    assert torch.isclose(h_200[0, -1], torch.tensor(0.5), rtol=1e-6, atol=1e-7)

    # Semigroup invariance in float32 across 20y == 2*10y == 4*5y == 20*1y
    h_1x20 = apply_semigroup_decay(h0, rates, 20.0)

    h_2x10 = h0
    for _ in range(2):
        h_2x10 = apply_semigroup_decay(h_2x10, rates, 10.0)

    h_4x5 = h0
    for _ in range(4):
        h_4x5 = apply_semigroup_decay(h_4x5, rates, 5.0)

    h_20x1 = h0
    for _ in range(20):
        h_20x1 = apply_semigroup_decay(h_20x1, rates, 1.0)

    assert torch.allclose(h_1x20, h_2x10, rtol=1e-5, atol=1e-6)
    assert torch.allclose(h_1x20, h_4x5, rtol=1e-5, atol=1e-6)
    assert torch.allclose(h_1x20, h_20x1, rtol=1e-5, atol=1e-6)

    # Float64 semigroup identity holds to machine precision across all subdivisions
    h0_f64 = h0.double()
    f64_1x20 = apply_semigroup_decay(h0_f64, rates, 20.0)
    f64_2x10 = apply_semigroup_decay(apply_semigroup_decay(h0_f64, rates, 10.0), rates, 10.0)
    f64_4x5 = h0_f64
    for _ in range(4):
        f64_4x5 = apply_semigroup_decay(f64_4x5, rates, 5.0)
    f64_20x1 = h0_f64
    for _ in range(20):
        f64_20x1 = apply_semigroup_decay(f64_20x1, rates, 1.0)

    assert torch.allclose(f64_1x20, f64_2x10, rtol=1e-13, atol=1e-14)
    assert torch.allclose(f64_1x20, f64_4x5, rtol=1e-13, atol=1e-14)
    assert torch.allclose(f64_1x20, f64_20x1, rtol=1e-13, atol=1e-14)


def test_semigroup_decay_and_rates_validation() -> None:
    h = torch.ones((1, 8), dtype=torch.float32)
    valid_rates = torch.full((8,), 0.1, dtype=torch.float32)

    with pytest.raises(ValueError, match=r">= 0\.0"):
        apply_semigroup_decay(h, valid_rates, -0.1)
    with pytest.raises(ValueError, match="finite"):
        apply_semigroup_decay(h, valid_rates, float("nan"))
    with pytest.raises(ValueError, match="finite"):
        apply_semigroup_decay(h, valid_rates, float("inf"))

    # Zero, negative, or non-finite decay rates fail even when dt_years == 0.0
    zero_rates = valid_rates.clone()
    zero_rates[3] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        apply_semigroup_decay(h, zero_rates, 0.0)

    neg_rates = valid_rates.clone()
    neg_rates[0] = -0.01
    with pytest.raises(ValueError, match="strictly positive"):
        apply_semigroup_decay(h, neg_rates, 1.0)

    nan_rates = valid_rates.clone()
    nan_rates[0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        apply_semigroup_decay(h, nan_rates, 1.0)

    with pytest.raises(ValueError, match="incompatible"):
        apply_semigroup_decay(h, torch.ones((4,), dtype=torch.float32), 1.0)

    # DormantDecayRates spec validation
    default_spec = ElderMemorySpec()
    split_spec = ElderMemorySpec(split_task_gru=True)
    default_rates = DormantDecayRates.log_spaced(default_spec)
    split_rates = DormantDecayRates.log_spaced(split_spec)
    default_rates.validate(default_spec)
    split_rates.validate(split_spec)

    with pytest.raises(ValueError, match="task_critic_pop is required"):
        default_rates.validate(split_spec)
    with pytest.raises(ValueError, match="task_critic_pop must be None"):
        split_rates.validate(default_spec)


# ---------------------------------------------------------------------------
# Zero-Time Retry Refusal
# ---------------------------------------------------------------------------


def test_zero_time_retry_refused_without_mutation() -> None:
    spec = ElderMemorySpec()
    table = RecurrentStateTable(spec)
    rates = DormantDecayRates.log_spaced(spec)

    table.reset_camp(90100, "main", 1, last_days=0.0)
    t0 = _rand_tensors(spec, seed=10)
    committed = table.commit_step(
        90100,
        "main",
        1,
        actor_h=t0["actor_h"],
        task_critic_h=t0["task_critic_h"],
        cost_feas_h=t0["cost_feas_h"],
        cost_guard_h=t0["cost_guard_h"],
        executed_action=t0["executed_action"],
        feedback=t0["feedback"],
        world_days=365.0,
    )
    baseline = committed.clone_detached()

    # commit_step with is_zero_time_retry=True refuses and leaves state untouched
    t1 = _rand_tensors(spec, seed=11)
    with pytest.raises(ValueError, match="zero-time"):
        table.commit_step(
            90100,
            "main",
            1,
            actor_h=t1["actor_h"],
            task_critic_h=t1["task_critic_h"],
            cost_feas_h=t1["cost_feas_h"],
            cost_guard_h=t1["cost_guard_h"],
            executed_action=t1["executed_action"],
            feedback=t1["feedback"],
            world_days=365.0,
            is_zero_time_retry=True,
        )
    _assert_states_bitwise_equal(table.get(90100, "main", 1), baseline)

    # apply_dormant_step with is_zero_time_retry=True refuses and leaves state untouched
    with pytest.raises(ValueError, match="zero-time"):
        table.apply_dormant_step(
            90100,
            "main",
            1,
            dt_prev_years=5.0,
            world_days=365.0,
            decay_rates=rates,
            is_zero_time_retry=True,
        )
    _assert_states_bitwise_equal(table.get(90100, "main", 1), baseline)

    # on_step_villages refuses atomically if ANY village has isZeroTimeRetry=True
    table.reset_camp(90100, "main", 2, last_days=365.0)
    camp2_baseline = table.get(90100, "main", 2).clone_detached()
    with pytest.raises(ValueError, match="isZeroTimeRetry"):
        table.on_step_villages(
            90100,
            "main",
            [
                {"campId": 2, "terminated": True, "isZeroTimeRetry": False},
                {"campId": 3, "founded": True, "parentCampId": 1, "episodeStart": True},
                {"campId": 1, "isZeroTimeRetry": True, "dtPrevYears": 0.0},
            ],
            world_days=365.0,
            decay_rates=rates,
        )
    # Neither camp 2 was dropped nor camp 3 founded nor camp 1 modified
    assert table.has(90100, "main", 2)
    assert not table.has(90100, "main", 3)
    _assert_states_bitwise_equal(table.get(90100, "main", 1), baseline)
    _assert_states_bitwise_equal(table.get(90100, "main", 2), camp2_baseline)


# ---------------------------------------------------------------------------
# Dormant Decay & Reactivation
# ---------------------------------------------------------------------------


def test_dormant_decay_semigroup_and_reactivation() -> None:
    spec = ElderMemorySpec(split_task_gru=True)
    rates = DormantDecayRates.log_spaced(spec)

    t0 = _rand_tensors(spec, seed=21)
    table_lumped = RecurrentStateTable(spec)
    table_sub = RecurrentStateTable(spec)

    for tbl in (table_lumped, table_sub):
        tbl.reset_camp(90101, "main", 5, parent_camp_id=0, last_days=100.0)
        tbl.commit_step(
            90101,
            "main",
            5,
            actor_h=t0["actor_h"],
            task_critic_h=t0["task_critic_h"],
            cost_feas_h=t0["cost_feas_h"],
            cost_guard_h=t0["cost_guard_h"],
            executed_action=t0["executed_action"],
            feedback=t0["feedback"],
            world_days=100.0,
            task_critic_pop_h=t0["task_critic_pop_h"],
        )

    pre_dormant = table_lumped.get(90101, "main", 5).clone_detached()

    # Lumped 20y dormant step vs 4 * 5y subdivided dormant steps via on_step_villages
    table_lumped.on_step_villages(
        90101,
        "main",
        [{"campId": 5, "isDormant": True, "dtPrevYears": 20.0, "isZeroTimeRetry": False}],
        world_days=100.0 + 20.0 * 365.0,
        decay_rates=rates,
    )
    for step_idx in range(1, 5):
        table_sub.on_step_villages(
            90101,
            "main",
            [{"campId": 5, "isDormant": True, "dtPrevYears": 5.0, "isZeroTimeRetry": False}],
            world_days=100.0 + step_idx * 5.0 * 365.0,
            decay_rates=rates,
        )

    st_lumped = table_lumped.get(90101, "main", 5)
    st_sub = table_sub.get(90101, "main", 5)

    assert st_lumped.is_dormant is True
    assert st_sub.is_dormant is True
    assert st_lumped.dormant_elapsed_years == pytest.approx(20.0)
    assert st_sub.dormant_elapsed_years == pytest.approx(20.0)
    assert st_lumped.last_days == pytest.approx(100.0 + 20.0 * 365.0)
    assert st_sub.last_days == pytest.approx(100.0 + 20.0 * 365.0)
    assert st_lumped.parent_camp_id == 0
    assert table_sub.camp_ids(90101, "main") == (frozenset(), frozenset({5}))

    # prev_executed_action and prev_feedback MUST stay bitwise identical while dormant
    assert torch.equal(st_lumped.prev_executed_action, pre_dormant.prev_executed_action)
    assert torch.equal(st_lumped.prev_feedback, pre_dormant.prev_feedback)
    assert torch.equal(st_sub.prev_executed_action, pre_dormant.prev_executed_action)
    assert torch.equal(st_sub.prev_feedback, pre_dormant.prev_feedback)

    # All decayed hidden tensors match closely between lumped and subdivided paths
    assert torch.allclose(st_lumped.actor_h, st_sub.actor_h, rtol=1e-5, atol=1e-6)
    assert torch.allclose(st_lumped.task_critic_h, st_sub.task_critic_h, rtol=1e-5, atol=1e-6)
    assert st_lumped.task_critic_pop_h is not None and st_sub.task_critic_pop_h is not None
    assert torch.allclose(
        st_lumped.task_critic_pop_h, st_sub.task_critic_pop_h, rtol=1e-5, atol=1e-6
    )
    assert torch.allclose(st_lumped.cost_feas_h, st_sub.cost_feas_h, rtol=1e-5, atol=1e-6)
    assert torch.allclose(st_lumped.cost_guard_h, st_sub.cost_guard_h, rtol=1e-5, atol=1e-6)
    assert not torch.equal(st_lumped.actor_h, pre_dormant.actor_h)

    # Reactivation via commit_step resets is_dormant and dormant_elapsed_years
    t1 = _rand_tensors(spec, seed=22)
    reactivated = table_sub.commit_step(
        90101,
        "main",
        5,
        actor_h=t1["actor_h"],
        task_critic_h=t1["task_critic_h"],
        cost_feas_h=t1["cost_feas_h"],
        cost_guard_h=t1["cost_guard_h"],
        executed_action=t1["executed_action"],
        feedback=t1["feedback"],
        world_days=100.0 + 21.0 * 365.0,
        task_critic_pop_h=t1["task_critic_pop_h"],
    )
    assert reactivated.is_dormant is False
    assert reactivated.dormant_elapsed_years == 0.0
    assert reactivated.last_days == pytest.approx(100.0 + 21.0 * 365.0)
    assert reactivated.parent_camp_id == 0
    assert torch.equal(reactivated.prev_executed_action, t1["executed_action"])
    assert torch.equal(reactivated.prev_feedback, t1["feedback"])
    assert table_sub.camp_ids(90101, "main") == (frozenset({5}), frozenset())

    # Missing decay_rates on dormant village raises ValueError
    with pytest.raises(ValueError, match="decay_rates is required"):
        table_sub.on_step_villages(
            90101,
            "main",
            [{"campId": 5, "isDormant": True, "dtPrevYears": 1.0}],
            world_days=8000.0,
            decay_rates=None,
        )


# ---------------------------------------------------------------------------
# Fission Daughter Zero-Init, Parent Continuity & Termination Drop
# ---------------------------------------------------------------------------


def test_fission_daughter_zero_init_parent_continuity_and_termination_drop() -> None:
    spec = ElderMemorySpec()
    table = RecurrentStateTable(spec)
    rates = DormantDecayRates.log_spaced(spec)

    # Founder camp 1 + camp 2 (which will later go extinct) + camp 3 (dormant -> extinct)
    table.reset_camp(90102, "main", 1, parent_camp_id=-1, last_days=0.0)
    table.reset_camp(90102, "main", 2, parent_camp_id=-1, last_days=0.0)
    table.reset_camp(90102, "main", 3, parent_camp_id=-1, last_days=0.0)

    t1 = _rand_tensors(spec, seed=31)
    table.commit_step(
        90102,
        "main",
        1,
        actor_h=t1["actor_h"],
        task_critic_h=t1["task_critic_h"],
        cost_feas_h=t1["cost_feas_h"],
        cost_guard_h=t1["cost_guard_h"],
        executed_action=t1["executed_action"],
        feedback=t1["feedback"],
        world_days=7300.0,
    )
    table.apply_dormant_step(
        90102, "main", 3, dt_prev_years=5.0, world_days=7300.0, decay_rates=rates
    )
    parent_before = table.get(90102, "main", 1).clone_detached()

    # Step produces: parent 1 surviving, daughter 4 founded from 1, camp 2 & dormant camp 3 extinct
    table.on_step_villages(
        90102,
        "main",
        [
            {
                "campId": 1,
                "parentCampId": -1,
                "isDormant": False,
                "episodeStart": False,
                "dtPrevYears": 20.0,
                "isZeroTimeRetry": False,
                "terminated": False,
                "founded": False,
            },
            {
                "campId": 4,
                "parentCampId": 1,
                "isDormant": False,
                "episodeStart": True,
                "dtPrevYears": 0.0,
                "isZeroTimeRetry": False,
                "terminated": False,
                "founded": True,
            },
            {
                "campId": 2,
                "parentCampId": -1,
                "terminated": True,
                "isZeroTimeRetry": False,
            },
            {
                "campId": 3,
                "parentCampId": -1,
                "isDormant": True,
                "terminated": True,
                "isZeroTimeRetry": False,
            },
        ],
        world_days=14600.0,
        decay_rates=rates,
    )

    # Parent 1 is bitwise untouched
    _assert_states_bitwise_equal(table.get(90102, "main", 1), parent_before)

    # Daughter 4 is zero-initialized with parent_camp_id == 1
    daughter = table.get(90102, "main", 4)
    assert daughter.camp_id == 4
    assert daughter.parent_camp_id == 1
    assert daughter.last_days == pytest.approx(14600.0)
    assert daughter.dormant_elapsed_years == 0.0
    assert daughter.is_dormant is False
    assert torch.count_nonzero(daughter.actor_h).item() == 0
    assert torch.count_nonzero(daughter.task_critic_h).item() == 0
    assert torch.count_nonzero(daughter.cost_feas_h).item() == 0
    assert torch.count_nonzero(daughter.cost_guard_h).item() == 0
    assert torch.count_nonzero(daughter.prev_executed_action).item() == 0
    assert torch.count_nonzero(daughter.prev_feedback).item() == 0

    # Terminated camps 2 and 3 were dropped
    assert not table.has(90102, "main", 2)
    assert not table.has(90102, "main", 3)
    assert table.camp_ids(90102, "main") == (frozenset({1, 4}), frozenset())
    with pytest.raises(KeyError):
        table.get(90102, "main", 2)

    # drop_camp missing_ok semantics
    assert table.drop_camp(90102, "main", 2, missing_ok=True) is None
    with pytest.raises(KeyError):
        table.drop_camp(90102, "main", 2, missing_ok=False)


# ---------------------------------------------------------------------------
# Snapshot / Restore, Double-Restore Isolation & Camp-Set Validation
# ---------------------------------------------------------------------------


def test_snapshot_restore_double_restore_isolation_and_camp_mismatch() -> None:
    spec = ElderMemorySpec()
    table = RecurrentStateTable(spec)
    rates = DormantDecayRates.log_spaced(spec)

    # Branch "main" in world 90105 + unrelated branch "other" & world 90106
    table.reset_camp(90105, "main", 1, last_days=100.0)
    table.reset_camp(90105, "main", 2, last_days=100.0)
    table.reset_camp(90105, "other", 1, last_days=100.0)
    table.reset_camp(90106, "main", 1, last_days=100.0)

    t1 = _rand_tensors(spec, seed=41)
    t2 = _rand_tensors(spec, seed=42)
    t_other = _rand_tensors(spec, seed=43)
    table.commit_step(
        90105,
        "main",
        1,
        actor_h=t1["actor_h"],
        task_critic_h=t1["task_critic_h"],
        cost_feas_h=t1["cost_feas_h"],
        cost_guard_h=t1["cost_guard_h"],
        executed_action=t1["executed_action"],
        feedback=t1["feedback"],
        world_days=500.0,
    )
    table.commit_step(
        90105,
        "main",
        2,
        actor_h=t2["actor_h"],
        task_critic_h=t2["task_critic_h"],
        cost_feas_h=t2["cost_feas_h"],
        cost_guard_h=t2["cost_guard_h"],
        executed_action=t2["executed_action"],
        feedback=t2["feedback"],
        world_days=500.0,
    )
    table.apply_dormant_step(
        90105, "main", 2, dt_prev_years=3.0, world_days=1595.0, decay_rates=rates
    )
    table.commit_step(
        90105,
        "other",
        1,
        actor_h=t_other["actor_h"],
        task_critic_h=t_other["task_critic_h"],
        cost_feas_h=t_other["cost_feas_h"],
        cost_guard_h=t_other["cost_guard_h"],
        executed_action=t_other["executed_action"],
        feedback=t_other["feedback"],
        world_days=500.0,
    )

    camp1_at_snap = table.get(90105, "main", 1).clone_detached()
    camp2_at_snap = table.get(90105, "main", 2).clone_detached()
    other_before = table.get(90105, "other", 1).clone_detached()
    world2_before = table.get(90106, "main", 1).clone_detached()

    # Mismatched expected camp sets raise ValueError
    with pytest.raises(ValueError, match="Active camp set mismatch"):
        table.snapshot(90105, "main", expected_active_camps={1, 99})
    with pytest.raises(ValueError, match="Dormant camp set mismatch"):
        table.snapshot(90105, "main", expected_dormant_camps=set())
    with pytest.raises(ValueError, match="overlap"):
        table.snapshot(90105, "main", expected_active_camps={1}, expected_dormant_camps={1})

    snap = table.snapshot(
        90105,
        "main",
        expected_active_camps={1},
        expected_dormant_camps={2},
    )
    assert snap.active_camp_ids == frozenset({1})
    assert snap.dormant_camp_ids == frozenset({2})
    assert snap.all_camp_ids == frozenset({1, 2})
    assert snap.nbytes() == 2 * spec.expected_nbytes() == 2 * 36_257

    # Snapshot mapping is read-only
    with pytest.raises(TypeError):
        snap.entries[99] = camp1_at_snap  # type: ignore[index]

    # Diverge branch "main": drop camp 2, spawn camp 3, overwrite camp 1
    t_div = _rand_tensors(spec, seed=44)
    table.commit_step(
        90105,
        "main",
        1,
        actor_h=t_div["actor_h"],
        task_critic_h=t_div["task_critic_h"],
        cost_feas_h=t_div["cost_feas_h"],
        cost_guard_h=t_div["cost_guard_h"],
        executed_action=t_div["executed_action"],
        feedback=t_div["feedback"],
        world_days=9000.0,
    )
    table.drop_camp(90105, "main", 2)
    table.reset_camp(90105, "main", 3, parent_camp_id=1, last_days=9000.0)

    # Restore #1
    table.restore(snap, expected_active_camps={1}, expected_dormant_camps={2})
    assert table.camp_ids(90105, "main") == (frozenset({1}), frozenset({2}))
    assert not table.has(90105, "main", 3)
    restored_1_camp1 = table.get(90105, "main", 1)
    restored_1_camp2 = table.get(90105, "main", 2)
    _assert_states_bitwise_equal(restored_1_camp1, camp1_at_snap)
    _assert_states_bitwise_equal(restored_1_camp2, camp2_at_snap)

    # Mutate restored tensors in-place and diverge again, then Restore #2 from SAME snapshot
    restored_1_camp1.actor_h.fill_(-777.0)
    restored_1_camp2.cost_guard_h.fill_(555.0)
    table.drop_camp(90105, "main", 1)

    table.restore(snap)
    restored_2_camp1 = table.get(90105, "main", 1)
    restored_2_camp2 = table.get(90105, "main", 2)
    _assert_states_bitwise_equal(restored_2_camp1, camp1_at_snap)
    _assert_states_bitwise_equal(restored_2_camp2, camp2_at_snap)
    assert restored_2_camp1.actor_h.data_ptr() != snap.entries[1].actor_h.data_ptr()
    assert restored_2_camp1.actor_h.data_ptr() != restored_1_camp1.actor_h.data_ptr()

    # Restore into a separate WP-B branch ("branch-b") cleanly
    table.restore(snap, branch_id="branch-b")
    assert table.camp_ids(90105, "branch-b") == (frozenset({1}), frozenset({2}))
    _assert_states_bitwise_equal(table.get(90105, "branch-b", 1), camp1_at_snap)

    # Unrelated branches and worlds were never touched
    _assert_states_bitwise_equal(table.get(90105, "other", 1), other_before)
    _assert_states_bitwise_equal(table.get(90106, "main", 1), world2_before)

    # Restore camp-set mismatch and spec mismatch fail cleanly
    with pytest.raises(ValueError, match="Restore active camp set mismatch"):
        table.restore(snap, expected_active_camps={1, 2})
    other_spec_table = RecurrentStateTable(ElderMemorySpec(split_task_gru=True))
    with pytest.raises(ValueError, match="Snapshot spec"):
        other_spec_table.restore(snap)


# ---------------------------------------------------------------------------
# Caller Isolation & state_dict Bitwise Round-Trip
# ---------------------------------------------------------------------------


def test_commit_step_caller_buffer_isolation() -> None:
    spec = ElderMemorySpec()
    table = RecurrentStateTable(spec)
    tensors = _rand_tensors(spec, seed=55, requires_grad=True)
    actor_orig = tensors["actor_h"].detach().clone()
    action_orig = tensors["executed_action"].detach().clone()
    ep_orig = tensors["episodic_buf"].detach().clone()
    tc_ep_orig = tensors["task_critic_episodic_buf"].detach().clone()

    stored = table.commit_step(
        90110,
        "main",
        0,
        actor_h=tensors["actor_h"],
        task_critic_h=tensors["task_critic_h"],
        cost_feas_h=tensors["cost_feas_h"],
        cost_guard_h=tensors["cost_guard_h"],
        executed_action=tensors["executed_action"],
        feedback=tensors["feedback"],
        world_days=10.0,
        episodic_buf=tensors["episodic_buf"],
        episodic_valid=tensors["episodic_valid"],
        task_critic_episodic_buf=tensors["task_critic_episodic_buf"],
        task_critic_episodic_valid=tensors["task_critic_episodic_valid"],
    )
    assert stored.actor_h.requires_grad is False
    assert stored.prev_executed_action.requires_grad is False
    assert stored.episodic_buf is not None and stored.episodic_buf.requires_grad is False
    assert (
        stored.task_critic_episodic_buf is not None
        and stored.task_critic_episodic_buf.requires_grad is False
    )

    with torch.no_grad():
        tensors["actor_h"].fill_(42.0)
        tensors["executed_action"].fill_(-42.0)
        tensors["episodic_buf"].fill_(99.0)
        tensors["task_critic_episodic_buf"].fill_(-99.0)

    fetched = table.get(90110, "main", 0)
    assert torch.equal(fetched.actor_h, actor_orig)
    assert torch.equal(fetched.prev_executed_action, action_orig)
    assert fetched.episodic_buf is not None and torch.equal(fetched.episodic_buf, ep_orig)
    assert fetched.task_critic_episodic_buf is not None and torch.equal(
        fetched.task_critic_episodic_buf, tc_ep_orig
    )


@pytest.mark.parametrize(
    "spec",
    [
        ElderMemorySpec(),
        ElderMemorySpec(split_task_gru=True),
        ElderMemorySpec(episodic_window=0),
        ElderMemorySpec(split_task_gru=True, episodic_window=8, episodic_dim=32),
    ],
)
def test_state_dict_bitwise_roundtrip_and_torch_save_weights_only(
    spec: ElderMemorySpec,
) -> None:
    table = RecurrentStateTable(spec)
    rates = DormantDecayRates.log_spaced(spec)

    # Populate multiple worlds, branches, active + dormant + daughter camps
    for seed_idx, (world_seed, branch_id, camp_id, parent_id, make_dormant) in enumerate(
        [
            (90100, "main", 0, -1, False),
            (90100, "main", 1, 0, True),
            (90100, "wpb-a", 0, -1, False),
            (90101, "main", 7, 2, True),
        ]
    ):
        table.reset_camp(world_seed, branch_id, camp_id, parent_camp_id=parent_id, last_days=10.0)
        t = _rand_tensors(spec, seed=100 + seed_idx)
        table.commit_step(
            world_seed,
            branch_id,
            camp_id,
            actor_h=t["actor_h"],
            task_critic_h=t["task_critic_h"],
            cost_feas_h=t["cost_feas_h"],
            cost_guard_h=t["cost_guard_h"],
            executed_action=t["executed_action"],
            feedback=t["feedback"],
            world_days=365.0 * (seed_idx + 1),
            task_critic_pop_h=t["task_critic_pop_h"],
            episodic_buf=t["episodic_buf"],
            episodic_valid=t["episodic_valid"],
            task_critic_episodic_buf=t["task_critic_episodic_buf"],
            task_critic_episodic_valid=t["task_critic_episodic_valid"],
        )
        if make_dormant:
            pre_dorm = table.get(world_seed, branch_id, camp_id).clone_detached()
            post_dorm = table.apply_dormant_step(
                world_seed,
                branch_id,
                camp_id,
                dt_prev_years=2.5 + seed_idx,
                world_days=365.0 * (seed_idx + 10),
                decay_rates=rates,
            )
            # Dormant decay must preserve all episodic buffers and masks bitwise.
            if spec.episodic_window > 0:
                assert pre_dorm.episodic_buf is not None and post_dorm.episodic_buf is not None
                assert pre_dorm.episodic_valid is not None and post_dorm.episodic_valid is not None
                assert (
                    pre_dorm.task_critic_episodic_buf is not None
                    and post_dorm.task_critic_episodic_buf is not None
                )
                assert (
                    pre_dorm.task_critic_episodic_valid is not None
                    and post_dorm.task_critic_episodic_valid is not None
                )
                assert torch.equal(post_dorm.episodic_buf, pre_dorm.episodic_buf)
                assert torch.equal(post_dorm.episodic_valid, pre_dorm.episodic_valid)
                assert torch.equal(
                    post_dorm.task_critic_episodic_buf, pre_dorm.task_critic_episodic_buf
                )
                assert torch.equal(
                    post_dorm.task_critic_episodic_valid, pre_dorm.task_critic_episodic_valid
                )

    payload = table.state_dict()
    assert payload["schema"] == MEMORY_STATE_SCHEMA
    assert payload["spec"] == spec.to_dict()

    # Direct in-memory round-trip
    restored = RecurrentStateTable(spec)
    restored.load_state_dict(payload)
    assert restored.keys() == table.keys()
    assert restored.nbytes() == table.nbytes()
    for key in table:
        _assert_states_bitwise_equal(table.get(*key), restored.get(*key))

    # Full torch.save / torch.load(weights_only=True) bitwise round-trip
    buf = io.BytesIO()
    torch.save(payload, buf)
    buf.seek(0)
    reloaded_payload = torch.load(buf, map_location="cpu", weights_only=True)
    reloaded = RecurrentStateTable(spec)
    reloaded.load_state_dict(reloaded_payload)
    assert reloaded.keys() == table.keys()
    for key in table:
        _assert_states_bitwise_equal(table.get(*key), reloaded.get(*key))


def test_load_state_dict_validation_and_atomicity() -> None:
    spec = ElderMemorySpec()
    table = RecurrentStateTable(spec)
    table.reset_camp(90100, "main", 0, last_days=50.0)
    t = _rand_tensors(spec, seed=77)
    table.commit_step(
        90100,
        "main",
        0,
        actor_h=t["actor_h"],
        task_critic_h=t["task_critic_h"],
        cost_feas_h=t["cost_feas_h"],
        cost_guard_h=t["cost_guard_h"],
        executed_action=t["executed_action"],
        feedback=t["feedback"],
        world_days=50.0,
        episodic_buf=t["episodic_buf"],
        episodic_valid=t["episodic_valid"],
        task_critic_episodic_buf=t["task_critic_episodic_buf"],
        task_critic_episodic_valid=t["task_critic_episodic_valid"],
    )
    existing_before = table.get(90100, "main", 0).clone_detached()
    valid_payload = table.state_dict()

    # Wrong schema
    bad_schema = dict(valid_payload)
    bad_schema["schema"] = "wrong-schema-v0"
    with pytest.raises(ValueError, match="Unsupported memory state schema"):
        table.load_state_dict(bad_schema)

    # Spec mismatch
    bad_spec = dict(valid_payload)
    bad_spec["spec"] = ElderMemorySpec(split_task_gru=True).to_dict()
    with pytest.raises(ValueError, match="does not match table spec"):
        table.load_state_dict(bad_spec)

    # Missing spec keys
    incomplete_spec = dict(valid_payload)
    incomplete_spec["spec"] = {"actor_h_dim": 256}
    with pytest.raises(ValueError, match="missing keys"):
        table.load_state_dict(incomplete_spec)

    # Duplicate key in entries
    dup_entries = dict(valid_payload)
    dup_entries["entries"] = [valid_payload["entries"][0], valid_payload["entries"][0]]
    with pytest.raises(ValueError, match="Duplicate key"):
        table.load_state_dict(dup_entries)

    # Entry camp_id disagrees with state.camp_id
    mismatch_entry = dict(valid_payload)
    bad_item = dict(valid_payload["entries"][0])
    bad_item["camp_id"] = 99
    mismatch_entry["entries"] = [bad_item]
    with pytest.raises(ValueError, match=r"disagrees with state\.camp_id"):
        table.load_state_dict(mismatch_entry)

    # Original table remained completely untouched through all failed loads
    assert table.keys() == frozenset({(90100, "main", 0)})
    _assert_states_bitwise_equal(table.get(90100, "main", 0), existing_before)


def test_memory_state_direct_state_dict_and_error_paths() -> None:
    spec = ElderMemorySpec(split_task_gru=True, episodic_window=2, episodic_dim=8)
    tensors = _rand_tensors(spec, seed=88)
    state = ElderMemoryState(
        actor_h=tensors["actor_h"],
        task_critic_h=tensors["task_critic_h"],
        cost_feas_h=tensors["cost_feas_h"],
        cost_guard_h=tensors["cost_guard_h"],
        prev_executed_action=tensors["executed_action"],
        prev_feedback=tensors["feedback"],
        last_days=1234.5,
        dormant_elapsed_years=4.25,
        camp_id=6,
        parent_camp_id=2,
        is_dormant=True,
        task_critic_pop_h=tensors["task_critic_pop_h"],
        episodic_buf=tensors["episodic_buf"],
        episodic_valid=tensors["episodic_valid"],
        task_critic_episodic_buf=tensors["task_critic_episodic_buf"],
        task_critic_episodic_valid=tensors["task_critic_episodic_valid"],
    )
    payload = state.to_state_dict()
    restored = ElderMemoryState.from_state_dict(payload, spec)
    _assert_states_bitwise_equal(state, restored)

    # Missing required key
    missing_payload = dict(payload)
    del missing_payload["actor_h"]
    with pytest.raises(ValueError, match="missing keys"):
        ElderMemoryState.from_state_dict(missing_payload, spec)

    # Wrong dtype rejected rather than silently cast
    bad_dtype_payload = dict(payload)
    bad_dtype_payload["actor_h"] = state.actor_h.double()
    with pytest.raises(ValueError, match="dtype float32"):
        ElderMemoryState.from_state_dict(bad_dtype_payload, spec)


def test_advance_episodic_ring_buffer_semantics() -> None:
    # 1. Unbatched [W=3, D=4] sequential pushes + episode_start + dormant + retry
    buf = torch.zeros((3, 4), dtype=torch.float32)
    valid = torch.zeros((3,), dtype=torch.bool)
    h1 = torch.tensor([1.0, 2.0, 3.0, 4.0])
    h2 = torch.tensor([5.0, 6.0, 7.0, 8.0])
    h3 = torch.tensor([9.0, 10.0, 11.0, 12.0])
    h4 = torch.tensor([13.0, 14.0, 15.0, 16.0])

    buf, valid = advance_episodic_ring_buffer(buf, valid, h1, episode_start=True)
    assert valid.tolist() == [False, False, True]
    assert torch.equal(buf[2], h1)
    assert torch.count_nonzero(buf[:2]).item() == 0

    # Dormant leaves (buf, valid) bitwise unchanged
    buf_d, valid_d = advance_episodic_ring_buffer(buf, valid, h2, is_dormant=True)
    assert torch.equal(buf_d, buf) and torch.equal(valid_d, valid)

    # Zero-time retry leaves (buf, valid) bitwise unchanged
    buf_r, valid_r = advance_episodic_ring_buffer(buf, valid, h2, is_zero_time_retry=True)
    assert torch.equal(buf_r, buf) and torch.equal(valid_r, valid)

    # Active pushes shift left and fill window cleanly (including 2D [1, D] h_next)
    buf, valid = advance_episodic_ring_buffer(buf, valid, h2.unsqueeze(0))
    assert valid.tolist() == [False, True, True]
    assert torch.equal(buf[1], h1) and torch.equal(buf[2], h2)

    buf, valid = advance_episodic_ring_buffer(buf, valid, h3)
    assert valid.tolist() == [True, True, True]
    assert torch.equal(buf[0], h1) and torch.equal(buf[1], h2) and torch.equal(buf[2], h3)

    # 4th push evicts oldest h1
    buf, valid = advance_episodic_ring_buffer(buf, valid, h4)
    assert valid.tolist() == [True, True, True]
    assert torch.equal(buf[0], h2) and torch.equal(buf[1], h3) and torch.equal(buf[2], h4)

    # episode_start=True clears BEFORE shifting
    buf_rst, valid_rst = advance_episodic_ring_buffer(buf, valid, h1, episode_start=True)
    assert valid_rst.tolist() == [False, False, True]
    assert torch.count_nonzero(buf_rst[:2]).item() == 0
    assert torch.equal(buf_rst[2], h1)

    # 2. Mixed batched [B=4, W=3, D=2]: active, episode_start, dormant, retry
    b_buf = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2)
    b_val = torch.tensor(
        [[False, True, True], [True, True, True], [False, True, True], [True, False, True]]
    )
    b_h = torch.tensor([[100.0, 101.0], [200.0, 201.0], [300.0, 301.0], [400.0, 401.0]])
    next_b, next_v = advance_episodic_ring_buffer(
        b_buf,
        b_val,
        b_h,
        episode_start=torch.tensor([False, True, False, False]),
        is_dormant=torch.tensor([False, False, True, False]),
        is_zero_time_retry=torch.tensor([False, False, False, True]),
    )
    # Row 0: active shift
    assert next_v[0].tolist() == [True, True, True]
    assert torch.equal(next_b[0, :2], b_buf[0, 1:]) and torch.equal(next_b[0, 2], b_h[0])
    # Row 1: episode_start cleared then shifted
    assert next_v[1].tolist() == [False, False, True]
    assert torch.count_nonzero(next_b[1, :2]).item() == 0 and torch.equal(next_b[1, 2], b_h[1])
    # Row 2: dormant unchanged
    assert torch.equal(next_b[2], b_buf[2]) and torch.equal(next_v[2], b_val[2])
    # Row 3: retry unchanged
    assert torch.equal(next_b[3], b_buf[3]) and torch.equal(next_v[3], b_val[3])

    # Mutual exclusion: dormant & retry rejected
    with pytest.raises(ValueError, match="both dormant and a zero-time retry"):
        advance_episodic_ring_buffer(buf, valid, h1, is_dormant=True, is_zero_time_retry=True)


def test_semigroup_decay_smooth_calendar_subannual_and_2d_rates() -> None:
    gen = torch.Generator().manual_seed(99)
    rates_1d = log_spaced_decay_rates(64, min_half_life_years=0.25, max_half_life_years=200.0)
    rates_2d = rates_1d.unsqueeze(0)
    h0 = torch.randn((1, 64), generator=gen, dtype=torch.float32)

    # 2D (1, D) decay_rates matches 1D (D,) bitwise
    assert torch.equal(
        apply_semigroup_decay(h0, rates_1d, 1.0),
        apply_semigroup_decay(h0, rates_2d, 1.0),
    )

    # SmoothCalendar mixed sub-annual partitions summing to 1.0 year:
    # 100d + 100d + 100d + 50d + 10d + 5 * 1d = 365d == 1.0y
    h_lumped = apply_semigroup_decay(h0, rates_1d, 1.0)
    h_sub = h0
    for days in (100, 100, 100, 50, 10, 1, 1, 1, 1, 1):
        h_sub = apply_semigroup_decay(h_sub, rates_1d, days / 365.0)
    assert torch.allclose(h_lumped, h_sub, rtol=1e-5, atol=1e-6)


def test_on_step_villages_edge_cases_and_validation() -> None:
    spec = ElderMemorySpec()
    table = RecurrentStateTable(spec)
    rates = DormantDecayRates.log_spaced(spec)

    # Single-pass generator + episodeStart founder reset
    gen_rows = (
        row
        for row in [
            {"campId": 0, "parentCampId": -1, "episodeStart": True, "isZeroTimeRetry": False},
            {"campId": 1, "parentCampId": 0, "founded": True, "isZeroTimeRetry": False},
        ]
    )
    table.on_step_villages(90200, "main", gen_rows, world_days=0.0)
    assert table.camp_ids(90200, "main") == (frozenset({0, 1}), frozenset())
    assert table.get(90200, "main", 0).parent_camp_id == -1
    assert table.get(90200, "main", 1).parent_camp_id == 0

    # Duplicate campId rejected atomically
    with pytest.raises(ValueError, match="Duplicate campId"):
        table.on_step_villages(
            90200,
            "main",
            [
                {"campId": 0, "terminated": True},
                {"campId": 0, "terminated": False},
            ],
            world_days=10.0,
        )
    assert table.has(90200, "main", 0)

    # Dormant camp missing dtPrevYears rejected
    with pytest.raises(ValueError, match="missing 'dtPrevYears'"):
        table.on_step_villages(
            90200,
            "main",
            [{"campId": 0, "isDormant": True}],
            world_days=10.0,
            decay_rates=rates,
        )

    # Unknown dormant camp raises KeyError atomically
    with pytest.raises(KeyError, match="Dormant campId=99"):
        table.on_step_villages(
            90200,
            "main",
            [
                {"campId": 0, "terminated": True},
                {"campId": 99, "isDormant": True, "dtPrevYears": 1.0},
            ],
            world_days=10.0,
            decay_rates=rates,
        )
    assert table.has(90200, "main", 0)

