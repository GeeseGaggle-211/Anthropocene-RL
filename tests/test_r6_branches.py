"""Tests for Round 6 recurrent fork-paired WP-B branching and memory isolation."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from anthropocene_rl.r6.r6_branches import (
    BranchSimStep,
    PairedBranchRecord,
    RecurrentBranchFork,
    RecurrentBranchRunner,
    assert_a_first_matches_rollout,
    run_paired_recurrent_branches,
)
from anthropocene_rl.r6.r6_memory import (
    DormantDecayRates,
    ElderMemorySpec,
    ElderMemoryState,
    RecurrentStateTable,
    advance_episodic_ring_buffer,
)


@dataclass(frozen=True)
class _SimSnapshot:
    world_days: float
    step_count: int
    camp_scores: Mapping[int, float]
    active_camps: frozenset[int]
    dormant_camps: frozenset[int]


class _MockRecurrentSimBackend:
    """Deterministic multi-camp simulator supporting fork/restore, dormancy, and fission."""

    def __init__(self, *, spawn_daughter_on_step: int | None = None) -> None:
        self._forks: dict[int, _SimSnapshot] = {}
        self._next_fork_id = 1
        self._state: _SimSnapshot | None = None
        self._spawn_daughter_on_step = spawn_daughter_on_step
        self.restore_calls: list[tuple[int, int]] = []
        self.step_calls: list[tuple[int, int, dict[int, Any]]] = []

    def register_fork(self, snapshot: _SimSnapshot) -> int:
        handle = self._next_fork_id
        self._next_fork_id += 1
        self._forks[handle] = snapshot
        return handle

    def restore(self, sim_fork_handle: Any, *, stream_idx: int) -> BranchSimStep:
        handle = int(sim_fork_handle)
        snap = self._forks[handle]
        self._state = snap
        self.restore_calls.append((handle, stream_idx))
        return BranchSimStep(
            world_days=snap.world_days,
            villages=(),
            observations={
                cid: {"score": snap.camp_scores[cid], "stream": stream_idx}
                for cid in sorted(snap.active_camps)
            },
            rewards={},
            active_camp_ids=snap.active_camps,
            dormant_camp_ids=snap.dormant_camps,
            dt_prev_years=0.0,
            step_digest=f"restore-{handle}-s{stream_idx}",
        )

    def step(
        self,
        actions: Mapping[int, Any],
        *,
        decision_idx: int,
        stream_idx: int,
    ) -> BranchSimStep:
        assert self._state is not None
        prev = self._state
        dt_years = 1.0
        next_days = prev.world_days + 365.0
        self.step_calls.append((decision_idx, stream_idx, dict(actions)))

        # Stream-dependent common random shift (identical across a and b branches on same stream)
        stream_noise = 0.1 * float(stream_idx)
        next_scores: dict[int, float] = dict(prev.camp_scores)
        rewards: dict[int, float] = {}
        villages: list[dict[str, Any]] = []
        active = set(prev.active_camps)
        dormant = set(prev.dormant_camps)

        for cid in sorted(prev.active_camps):
            act_val = float(actions[cid])
            next_scores[cid] = prev.camp_scores[cid] + act_val + stream_noise
            # Reward depends on accumulated camp score (sensitive to both step-0 action and memory)
            rewards[cid] = next_scores[cid] * (1.0 + 0.05 * decision_idx)
            villages.append(
                {
                    "campId": cid,
                    "parentCampId": -1,
                    "isDormant": False,
                    "episodeStart": False,
                    "dtPrevYears": dt_years,
                    "isZeroTimeRetry": False,
                    "terminated": False,
                    "founded": False,
                }
            )

        for cid in sorted(prev.dormant_camps):
            rewards[cid] = 0.0
            villages.append(
                {
                    "campId": cid,
                    "parentCampId": -1,
                    "isDormant": True,
                    "episodeStart": False,
                    "dtPrevYears": dt_years,
                    "isZeroTimeRetry": False,
                    "terminated": False,
                    "founded": False,
                }
            )

        if (
            self._spawn_daughter_on_step is not None
            and decision_idx == self._spawn_daughter_on_step
        ):
            daughter_id = 99
            if daughter_id not in active and daughter_id not in dormant:
                active.add(daughter_id)
                next_scores[daughter_id] = 1.0
                rewards[daughter_id] = 0.5
                villages.append(
                    {
                        "campId": daughter_id,
                        "parentCampId": min(prev.active_camps),
                        "isDormant": False,
                        "episodeStart": True,
                        "dtPrevYears": 0.0,
                        "isZeroTimeRetry": False,
                        "terminated": False,
                        "founded": True,
                    }
                )

        self._state = _SimSnapshot(
            world_days=next_days,
            step_count=prev.step_count + 1,
            camp_scores=next_scores,
            active_camps=frozenset(active),
            dormant_camps=frozenset(dormant),
        )
        return BranchSimStep(
            world_days=next_days,
            villages=villages,
            observations={
                cid: {"score": next_scores[cid], "stream": stream_idx} for cid in sorted(active)
            },
            rewards=rewards,
            active_camp_ids=frozenset(active),
            dormant_camp_ids=frozenset(dormant),
            dt_prev_years=dt_years,
            step_digest=f"step-{decision_idx}-s{stream_idx}",
        )


def _advance_state(
    state: ElderMemoryState,
    *,
    action_scalar: float,
    obs_score: float,
    world_days: float,
    mutate_input_in_place: bool = False,
) -> ElderMemoryState:
    """Deterministic recurrent transition depending on both obs and prior hidden state."""
    if mutate_input_in_place:
        # Adversarial attempt to mutate the state passed into continuation_fn;
        # runner's clone_detached() must protect pre_mem and sibling branches.
        state.actor_h.add_(999.0)
        state.actor_h.sub_(999.0)

    next_actor = state.actor_h * 0.9 + torch.full_like(
        state.actor_h, 0.1 * action_scalar + 0.01 * obs_score
    )
    next_task = state.task_critic_h * 0.85 + torch.full_like(
        state.task_critic_h, 0.05 * action_scalar
    )
    next_feas = state.cost_feas_h * 0.95 + torch.full_like(state.cost_feas_h, 0.02 * action_scalar)
    next_guard = state.cost_guard_h * 0.95 + torch.full_like(
        state.cost_guard_h, -0.01 * action_scalar
    )
    next_pop = (
        None
        if state.task_critic_pop_h is None
        else (
            state.task_critic_pop_h * 0.8
            + torch.full_like(state.task_critic_pop_h, 0.03 * action_scalar)
        )
    )
    next_exec = torch.full_like(state.prev_executed_action, action_scalar)
    next_fb = torch.full_like(state.prev_feedback, obs_score)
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
            state.episodic_buf, state.episodic_valid, next_actor
        )
        tc_ep_buf_n, tc_ep_val_n = advance_episodic_ring_buffer(
            state.task_critic_episodic_buf, state.task_critic_episodic_valid, next_task
        )
    return ElderMemoryState(
        actor_h=next_actor,
        task_critic_h=next_task,
        cost_feas_h=next_feas,
        cost_guard_h=next_guard,
        prev_executed_action=next_exec,
        prev_feedback=next_fb,
        last_days=world_days,
        dormant_elapsed_years=0.0,
        camp_id=state.camp_id,
        parent_camp_id=state.parent_camp_id,
        is_dormant=False,
        task_critic_pop_h=next_pop,
        episodic_buf=ep_buf_n,
        episodic_valid=ep_val_n,
        task_critic_episodic_buf=tc_ep_buf_n,
        task_critic_episodic_valid=tc_ep_val_n,
    )


def _snapshot_bytes_digest(snap: Any) -> str:
    h = hashlib.sha256()
    for cid in sorted(snap.entries):
        st = snap.entries[cid]
        for tensor in (
            st.actor_h,
            st.task_critic_h,
            st.cost_feas_h,
            st.cost_guard_h,
            st.prev_executed_action,
            st.prev_feedback,
            st.episodic_buf,
            st.episodic_valid,
            st.task_critic_episodic_buf,
            st.task_critic_episodic_valid,
        ):
            if tensor is not None:
                h.update(tensor.detach().cpu().numpy().tobytes())
        h.update(f"{cid}:{st.is_dormant}:{st.dormant_elapsed_years:.6f}".encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. assert_a_first_matches_rollout CPU vs CUDA tolerances
# ---------------------------------------------------------------------------


def test_assert_a_first_matches_rollout_cpu_and_cuda_tolerances() -> None:
    spec = ElderMemorySpec(
        actor_h_dim=8,
        task_critic_h_dim=8,
        cost_critic_h_dim=4,
        prev_action_dim=4,
        prev_feedback_dim=4,
        split_task_gru=True,
        episodic_dim=8,
    )
    base = ElderMemoryState.zeros(spec, camp_id=2, parent_camp_id=0, last_days=365.0)
    exact_copy = base.clone_detached()

    diffs_cpu = assert_a_first_matches_rollout(exact_copy, base, device_type="cpu")
    assert set(diffs_cpu.keys()) == {
        "actor_h",
        "task_critic_h",
        "cost_feas_h",
        "cost_guard_h",
        "task_critic_pop_h",
        "episodic_buf",
        "episodic_valid",
        "task_critic_episodic_buf",
        "task_critic_episodic_valid",
    }
    assert all(v == 0.0 for v in diffs_cpu.values())

    # 5e-7 drift fails CPU (atol=0.0) but passes CUDA (atol=1e-6)
    tiny_drift = ElderMemoryState(
        actor_h=base.actor_h + 5e-7,
        task_critic_h=base.task_critic_h.clone(),
        cost_feas_h=base.cost_feas_h.clone(),
        cost_guard_h=base.cost_guard_h.clone(),
        prev_executed_action=base.prev_executed_action.clone(),
        prev_feedback=base.prev_feedback.clone(),
        last_days=base.last_days,
        dormant_elapsed_years=base.dormant_elapsed_years,
        camp_id=base.camp_id,
        parent_camp_id=base.parent_camp_id,
        is_dormant=base.is_dormant,
        task_critic_pop_h=base.task_critic_pop_h.clone()
        if base.task_critic_pop_h is not None
        else None,
        episodic_buf=None if base.episodic_buf is None else base.episodic_buf.clone(),
        episodic_valid=None if base.episodic_valid is None else base.episodic_valid.clone(),
        task_critic_episodic_buf=(
            None
            if base.task_critic_episodic_buf is None
            else base.task_critic_episodic_buf.clone()
        ),
        task_critic_episodic_valid=(
            None
            if base.task_critic_episodic_valid is None
            else base.task_critic_episodic_valid.clone()
        ),
    )
    with pytest.raises(AssertionError, match="actor_h"):
        assert_a_first_matches_rollout(tiny_drift, base, device_type="cpu")

    diffs_cuda = assert_a_first_matches_rollout(tiny_drift, base, device_type="cuda")
    assert diffs_cuda["actor_h"] <= 1e-6

    # 2e-6 drift on task_critic_pop_h fails BOTH CPU and CUDA
    big_drift = ElderMemoryState(
        actor_h=base.actor_h.clone(),
        task_critic_h=base.task_critic_h.clone(),
        cost_feas_h=base.cost_feas_h.clone(),
        cost_guard_h=base.cost_guard_h.clone(),
        prev_executed_action=base.prev_executed_action.clone(),
        prev_feedback=base.prev_feedback.clone(),
        last_days=base.last_days,
        dormant_elapsed_years=base.dormant_elapsed_years,
        camp_id=base.camp_id,
        parent_camp_id=base.parent_camp_id,
        is_dormant=base.is_dormant,
        task_critic_pop_h=base.task_critic_pop_h + 2e-6
        if base.task_critic_pop_h is not None
        else None,
        episodic_buf=None if base.episodic_buf is None else base.episodic_buf.clone(),
        episodic_valid=None if base.episodic_valid is None else base.episodic_valid.clone(),
        task_critic_episodic_buf=(
            None
            if base.task_critic_episodic_buf is None
            else base.task_critic_episodic_buf.clone()
        ),
        task_critic_episodic_valid=(
            None
            if base.task_critic_episodic_valid is None
            else base.task_critic_episodic_valid.clone()
        ),
    )
    with pytest.raises(AssertionError, match="task_critic_pop_h"):
        assert_a_first_matches_rollout(big_drift, base, device_type="cuda")

    # Flipped episodic_valid fails BOTH CPU and CUDA immediately
    assert base.episodic_valid is not None
    flipped_val = base.episodic_valid.clone()
    flipped_val[-1] = True
    bad_ep_val = ElderMemoryState(
        actor_h=base.actor_h.clone(),
        task_critic_h=base.task_critic_h.clone(),
        cost_feas_h=base.cost_feas_h.clone(),
        cost_guard_h=base.cost_guard_h.clone(),
        prev_executed_action=base.prev_executed_action.clone(),
        prev_feedback=base.prev_feedback.clone(),
        last_days=base.last_days,
        dormant_elapsed_years=base.dormant_elapsed_years,
        camp_id=base.camp_id,
        parent_camp_id=base.parent_camp_id,
        is_dormant=base.is_dormant,
        task_critic_pop_h=base.task_critic_pop_h.clone()
        if base.task_critic_pop_h is not None
        else None,
        episodic_buf=None if base.episodic_buf is None else base.episodic_buf.clone(),
        episodic_valid=flipped_val,
        task_critic_episodic_buf=(
            None
            if base.task_critic_episodic_buf is None
            else base.task_critic_episodic_buf.clone()
        ),
        task_critic_episodic_valid=(
            None
            if base.task_critic_episodic_valid is None
            else base.task_critic_episodic_valid.clone()
        ),
    )
    with pytest.raises(AssertionError, match="episodic_valid"):
        assert_a_first_matches_rollout(bad_ep_val, base, device_type="cuda")

    # Camp metadata mismatch refused
    wrong_camp = ElderMemoryState.zeros(spec, camp_id=9, parent_camp_id=0, last_days=365.0)
    with pytest.raises(AssertionError, match="camp_id mismatch"):
        assert_a_first_matches_rollout(wrong_camp, base, device_type="cpu")


# ---------------------------------------------------------------------------
# 2. WP-B shared_a Paired Branching, Memory Isolation, Dormancy & Fission
# ---------------------------------------------------------------------------


def test_wpb_shared_a_paired_branches_isolation_and_rollout_parity() -> None:
    spec = ElderMemorySpec(
        actor_h_dim=8,
        task_critic_h_dim=8,
        cost_critic_h_dim=4,
        prev_action_dim=4,
        prev_feedback_dim=4,
        episodic_dim=8,
    )
    decay_rates = DormantDecayRates.log_spaced(spec)
    world_seed = 90100
    table = RecurrentStateTable(spec)

    # 3 active focal camps (0, 1, 2) + 1 dormant camp (5)
    for cid, seed_val in ((0, 0.2), (1, -0.3), (2, 0.5), (5, 0.8)):
        table.reset_camp(world_seed, "main", cid, last_days=365.0)
        st = table.get(world_seed, "main", cid)
        table.commit_step(
            world_seed,
            "main",
            cid,
            actor_h=torch.full_like(st.actor_h, seed_val),
            task_critic_h=torch.full_like(st.task_critic_h, seed_val * 0.5),
            cost_feas_h=torch.full_like(st.cost_feas_h, 0.1),
            cost_guard_h=torch.full_like(st.cost_guard_h, 0.05),
            executed_action=torch.full_like(st.prev_executed_action, 0.25),
            feedback=torch.full_like(st.prev_feedback, 0.1),
            world_days=365.0,
        )
    table.apply_dormant_step(
        world_seed,
        "main",
        5,
        dt_prev_years=1.0,
        world_days=365.0,
        decay_rates=decay_rates,
    )

    pre_mem = table.snapshot(
        world_seed,
        "main",
        expected_active_camps={0, 1, 2},
        expected_dormant_camps={5},
    )
    pre_mem_digest_before = _snapshot_bytes_digest(pre_mem)

    backend = _MockRecurrentSimBackend(spawn_daughter_on_step=1)
    sim_handle = backend.register_fork(
        _SimSnapshot(
            world_days=365.0,
            step_count=1,
            camp_scores={0: 1.0, 1: 2.0, 2: 3.0, 5: 0.0},
            active_camps=frozenset({0, 1, 2}),
            dormant_camps=frozenset({5}),
        )
    )
    fork = RecurrentBranchFork(
        fork_id="w90100-d5",
        sim_fork_handle=sim_handle,
        mem_snapshot=pre_mem,
        fork_digest="sha256:root-fork-01",
    )

    # Pure recurrent continuation policy whose action depends on hidden state mean!
    def continuation_fn(
        decision: int,
        camp_id: int,
        obs: Any,
        state: ElderMemoryState,
    ) -> tuple[float, ElderMemoryState]:
        h_signal = float(state.actor_h.mean().item())
        action = 0.5 + 2.0 * h_signal
        next_st = _advance_state(
            state,
            action_scalar=action,
            obs_score=float(obs["score"]),
            world_days=state.last_days + 365.0,
            mutate_input_in_place=True,
        )
        return action, next_st

    def make_fixed_first(action_val: float) -> Any:
        def _fn(
            decision: int,
            camp_id: int,
            obs: Any,
            state: ElderMemoryState,
        ) -> tuple[float, ElderMemoryState]:
            assert decision == 0
            next_st = _advance_state(
                state,
                action_scalar=action_val,
                obs_score=float(obs["score"]),
                world_days=state.last_days + 365.0,
            )
            return action_val, next_st

        return _fn

    a_first_fns = {0: make_fixed_first(1.0), 1: make_fixed_first(1.5), 2: make_fixed_first(0.5)}
    # Camp 0: identical counterfactual b == a -> must yield bit-identical returns & final states!
    # Camp 1 & 2: distinct counterfactual b != a -> must diverge causally!
    b_first_fns = {0: make_fixed_first(1.0), 1: make_fixed_first(4.0), 2: make_fixed_first(-2.0)}

    # Compute ground-truth rollout post-step-0 states for aFirstMatchesRollout verification
    rollout_post_first = {
        cid: _advance_state(
            pre_mem.entries[cid].clone_detached(),
            action_scalar=a_val,
            obs_score=float(cid + 1),
            world_days=730.0,
        )
        for cid, a_val in ((0, 1.0), (1, 1.5), (2, 0.5))
    }

    runner = RecurrentBranchRunner(
        backend,
        spec,
        decay_rates=decay_rates,
        horizon_years=400.0,
        device_type="cpu",
    )
    records = run_paired_recurrent_branches(
        runner,
        fork,
        focal_camp_ids=[0, 1, 2],
        continuation_fn=continuation_fn,
        a_first_fns=a_first_fns,
        b_first_fns=b_first_fns,
        rollout_post_first_states=rollout_post_first,
        k=3,
        streams=(0, 1),
        root_decision_idx=5,
        branch_prob={0: 0.5, 1: 0.25, 2: 0.25},
        inv_var_weight=2.5,
    )

    # 1. Shared-a optimization: ONLY 2 shared `a` branches (1 per stream) + 6 `b` branches!
    assert runner.a_branches_executed == 2
    assert runner.b_branches_executed == 6
    assert len(backend.restore_calls) == 2 + 6
    assert len(records) == 6

    # 2. pre_mem snapshot is strictly untouched (bit-identical digest)
    assert _snapshot_bytes_digest(pre_mem) == pre_mem_digest_before

    # 3. Verify every PairedBranchRecord field & causal divergence / CRN parity
    for rec in records:
        assert isinstance(rec, PairedBranchRecord)
        assert rec.root_mem_snapshot is pre_mem
        assert rec.decision_idx == 5
        assert rec.fork_digest == "sha256:root-fork-01"
        assert rec.a_first_matches_rollout is True
        assert rec.a_first_max_abs_diff == 0.0
        assert rec.inv_var_weight == 2.5
        assert rec.a_final_state is not None and rec.b_final_state is not None

        if rec.focal_camp_id == 0:
            # Identical action under CRN -> bit-identical returns and final hidden/episodic states!
            assert rec.branch_prob == 0.5
            assert rec.a_return == rec.b_return
            assert torch.equal(rec.a_final_state.actor_h, rec.b_final_state.actor_h)
            assert (
                rec.a_final_state.episodic_buf is not None
                and rec.b_final_state.episodic_buf is not None
            )
            assert torch.equal(rec.a_final_state.episodic_buf, rec.b_final_state.episodic_buf)
        elif rec.focal_camp_id == 1:
            # Larger b action (+4.0 vs +1.5) -> higher return, hidden state, and episodic buf
            assert rec.branch_prob == 0.25
            assert rec.b_return > rec.a_return
            assert not torch.equal(rec.a_final_state.actor_h, rec.b_final_state.actor_h)
            assert (
                rec.a_final_state.episodic_buf is not None
                and rec.b_final_state.episodic_buf is not None
            )
            assert not torch.equal(rec.a_final_state.episodic_buf, rec.b_final_state.episodic_buf)
        elif rec.focal_camp_id == 2:
            # Smaller b action (-2.0 vs +0.5) -> strictly smaller return & lower hidden state
            assert rec.branch_prob == 0.25
            assert rec.b_return < rec.a_return
            assert math.isclose(rec.return_difference, rec.a_return - rec.b_return)

    # 4. Perturbed rollout post-step-0 state fails closed on CPU (atol=0.0)
    bad_rollout = dict(rollout_post_first)
    st0 = rollout_post_first[0]
    bad_rollout[0] = ElderMemoryState(
        actor_h=st0.actor_h + 1e-4,
        task_critic_h=st0.task_critic_h.clone(),
        cost_feas_h=st0.cost_feas_h.clone(),
        cost_guard_h=st0.cost_guard_h.clone(),
        prev_executed_action=st0.prev_executed_action.clone(),
        prev_feedback=st0.prev_feedback.clone(),
        last_days=st0.last_days,
        dormant_elapsed_years=st0.dormant_elapsed_years,
        camp_id=st0.camp_id,
        parent_camp_id=st0.parent_camp_id,
        is_dormant=st0.is_dormant,
        episodic_buf=None if st0.episodic_buf is None else st0.episodic_buf.clone(),
        episodic_valid=None if st0.episodic_valid is None else st0.episodic_valid.clone(),
        task_critic_episodic_buf=(
            None if st0.task_critic_episodic_buf is None else st0.task_critic_episodic_buf.clone()
        ),
        task_critic_episodic_valid=(
            None
            if st0.task_critic_episodic_valid is None
            else st0.task_critic_episodic_valid.clone()
        ),
    )
    with pytest.raises(AssertionError, match="aFirstMatchesRollout failed"):
        runner.run_paired_recurrent_branches(
            fork,
            focal_camp_ids=[0],
            continuation_fn=continuation_fn,
            a_first_fns=a_first_fns,
            b_first_fns=b_first_fns,
            rollout_post_first_states=bad_rollout,
            k=2,
            streams=(0,),
        )


def test_branch_fork_validation_errors() -> None:
    spec = ElderMemorySpec(
        actor_h_dim=4,
        task_critic_h_dim=4,
        cost_critic_h_dim=4,
        prev_action_dim=4,
        prev_feedback_dim=4,
    )
    table = RecurrentStateTable(spec)
    table.reset_camp(90100, "main", 0, last_days=0.0)
    snap = table.snapshot(90100, "main")
    fork = RecurrentBranchFork("f0", 1, snap, "sha256:abc")

    with pytest.raises(ValueError, match="active camp mismatch"):
        fork.verify_camp_sets(active_camp_ids=[0, 1])
    with pytest.raises(ValueError, match="dormant camp mismatch"):
        fork.verify_camp_sets(active_camp_ids=[0], dormant_camp_ids=[7])
    with pytest.raises(ValueError, match="branch_prob"):
        PairedBranchRecord(
            root_mem_snapshot=snap,
            a_return=1.0,
            b_return=2.0,
            branch_prob=0.0,
            inv_var_weight=1.0,
            focal_camp_id=0,
            decision_idx=0,
            stream_idx=0,
            a_first_matches_rollout=True,
        )
