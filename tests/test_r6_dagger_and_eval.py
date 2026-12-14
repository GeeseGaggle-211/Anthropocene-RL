"""Unit tests for Round-6 recurrent DAgger (r6_dagger) and stateful eval (r6_eval)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from anthropocene_rl.r6.r6_blocks import SemigroupLayerNormGRU
from anthropocene_rl.r6.r6_dagger import (
    R6DAggerConfig,
    collect_r6_dagger_episode,
    write_dagger_trajectory_shard,
)
from anthropocene_rl.r6.r6_eval import (
    EVAL_REPORT_SCHEMA,
    R6EvalConfig,
    R6StatefulEvalController,
    parse_eval_mode,
)
from anthropocene_rl.r6.r6_memory import (
    DormantDecayRates,
    ElderMemorySpec,
    ElderMemoryState,
    RecurrentStateTable,
)
from anthropocene_rl.r6.r6_returns import continuous_discount, discounted_interval_reward
from anthropocene_rl.r6.r6_stability import compute_gru_gate_saturation
from anthropocene_rl.r6.r6_trajectory_data import (
    TrajectoryShardDataset,
    verify_trajectory_shard,
)


class _RecurrentTestActor(nn.Module):
    """Lightweight deterministic actor using real SemigroupLayerNormGRU for exact h_t checks."""

    def __init__(self, spec: ElderMemorySpec, obs_dim: int = 12) -> None:
        super().__init__()
        self.spec = spec
        in_dim = obs_dim + spec.prev_action_dim + spec.prev_feedback_dim + 3
        self.proj = nn.Linear(in_dim, spec.actor_h_dim, bias=True)
        self.gru = SemigroupLayerNormGRU(spec.actor_h_dim)
        self.act_head = nn.Linear(spec.actor_h_dim, spec.prev_action_dim, bias=True)

    def step_memory_state(
        self,
        obs: Any,
        state: ElderMemoryState,
        *,
        dt_prev: float,
        dt_next: float,
        season_phase: float,
        observer_only: bool,
        deterministic: bool,
    ) -> tuple[Any, torch.Tensor, dict[str, float]]:
        del deterministic
        obs_vec = torch.as_tensor(obs["core"], dtype=torch.float32).reshape(1, -1)
        time_vec = torch.tensor(
            [[dt_prev / 20.0, dt_next / 20.0, season_phase]], dtype=torch.float32
        )
        fused_in = torch.cat(
            [
                obs_vec,
                state.prev_executed_action.unsqueeze(0),
                state.prev_feedback.unsqueeze(0),
                time_vec,
            ],
            dim=-1,
        )
        u_t = torch.tanh(self.proj(fused_in))
        s_t, h_next, gates = self.gru.forward_step(
            u_t,
            state.actor_h,
            dt_prev,
            return_gates=True,
        )
        telem = {
            "gru_gate_saturation": compute_gru_gate_saturation(gates["r"], gates["z"]),
            "min_attn_entropy": 0.75,
        }
        if observer_only:
            return None, h_next, telem
        proposal = torch.tanh(self.act_head(s_t)).squeeze(0).numpy().astype(np.float32)
        return {"actionVec": proposal}, h_next, telem


class _MockSimEnv:
    """Deterministic multi-camp simulator supporting teacher prefix, dormancy, fission, and swap."""

    def __init__(
        self,
        spec: ElderMemorySpec,
        *,
        obs_dim: int = 12,
        teacher_fill: float = 0.25,
        inject_lifecycle_events: bool = False,
        dt_schedule: tuple[float, ...] = (20.0, 10.0, 5.0, 2.0, 1.0, 0.5, 0.25),
    ) -> None:
        self.spec = spec
        self.obs_dim = obs_dim
        self.teacher_fill = teacher_fill
        self.inject_lifecycle_events = inject_lifecycle_events
        self.dt_schedule = dt_schedule
        self.turn = 0
        self.world_days = 0.0
        self.cum_years = 0.0
        self.seed = 0
        self.fork_calls = 0
        self.teacher_step_calls = 0
        self.labor_step_calls = 0
        self.active_camps: set[int] = {0}
        self.dormant_camps: set[int] = set()

    def _obs_for(self, camp_id: int, turn: int) -> dict[str, np.ndarray]:
        base = float((self.seed % 97) + 10 * camp_id + turn) * 0.03
        vec = np.array(
            [np.sin(base + i * 0.37) for i in range(self.obs_dim)], dtype=np.float32
        )
        return {"core": vec}

    def _dt_for(self, turn: int) -> float:
        return self.dt_schedule[min(turn, len(self.dt_schedule) - 1)]

    def _h12_action(self, camp_id: int, turn: int) -> np.ndarray:
        return np.full(
            (self.spec.prev_action_dim,),
            fill_value=0.1 * ((camp_id + turn) % 5 + 1),
            dtype=np.float32,
        )

    def _teacher_label(self, camp_id: int, turn: int) -> np.ndarray:
        return np.full(
            (self.spec.prev_action_dim,),
            fill_value=self.teacher_fill + 0.01 * camp_id + 0.001 * turn,
            dtype=np.float32,
        )

    def reset(self, *, world_seed: int) -> dict[str, Any]:
        self.seed = world_seed
        self.turn = 0
        self.world_days = 0.0
        self.cum_years = 0.0
        self.active_camps = {0}
        self.dormant_camps = set()
        return {
            "turn": 0,
            "worldDays": 0.0,
            "season": 0,
            "seasonPhase": 0.0,
            "cumulativeEpisodeYears": 0.0,
            "horizonTruncated": False,
            "villages": [
                {
                    "campId": 0,
                    "parentCampId": -1,
                    "isDormant": False,
                    "episodeStart": True,
                    "terminated": False,
                    "founded": False,
                    "dtPrevYears": 0.0,
                    "dtNextYears": self._dt_for(0),
                    "isZeroTimeRetry": False,
                    "observation": self._obs_for(0, 0),
                    "qol": 0.8,
                    "population": 100.0,
                }
            ],
        }

    def fork(self) -> tuple[str, str, frozenset[int], frozenset[int]]:
        self.fork_calls += 1
        return (
            f"fork-{self.fork_calls}",
            f"digest-{self.turn}",
            frozenset(self.active_camps),
            frozenset(self.dormant_camps),
        )

    def step_teacher(self) -> dict[str, Any]:
        self.teacher_step_calls += 1
        return self._advance(directives=None, teacher_controlled=True)

    def step_labor(self, directives: Mapping[int, Any]) -> dict[str, Any]:
        self.labor_step_calls += 1
        return self._advance(directives=directives, teacher_controlled=False)

    def _advance(
        self,
        *,
        directives: Mapping[int, Any] | None,
        teacher_controlled: bool,
    ) -> dict[str, Any]:
        dt_prev = self._dt_for(self.turn)
        self.turn += 1
        self.world_days += dt_prev * 365.0
        self.cum_years += dt_prev
        dt_next = self._dt_for(self.turn)
        season_phase = (self.world_days % 365.0) / 365.0
        season = int(season_phase * 4.0) % 4

        villages: list[dict[str, Any]] = []

        # Camp 0 transitions: optional dormancy on turns 4..5, reactivating on turn 6
        camp0_dormant = self.inject_lifecycle_events and self.turn in (4, 5)
        if camp0_dormant:
            self.active_camps.discard(0)
            self.dormant_camps.add(0)
        else:
            self.dormant_camps.discard(0)
            self.active_camps.add(0)

        if teacher_controlled or directives is None or 0 not in directives:
            exec0 = self._h12_action(0, self.turn - 1)
        else:
            d0 = directives[0]
            exec0 = np.asarray(d0["actionVec"], dtype=np.float32)

        fb0 = np.full((self.spec.prev_feedback_dim,), 0.05 * self.turn, dtype=np.float32)
        villages.append(
            {
                "campId": 0,
                "parentCampId": -1,
                "isDormant": camp0_dormant,
                "episodeStart": False,
                "terminated": False,
                "founded": False,
                "dtPrevYears": dt_prev,
                "dtNextYears": dt_next,
                "isZeroTimeRetry": False,
                "executedAction": exec0,
                "teacherAction": self._teacher_label(0, self.turn - 1),
                "realizedFeedback": fb0,
                "observation": None if camp0_dormant else self._obs_for(0, self.turn),
                "qol": 0.85,
                "population": 120.0,
            }
        )

        # Optional fission daughter camp 1 founded at turn 3, terminated at turn 7
        if self.inject_lifecycle_events:
            if self.turn == 3:
                self.active_camps.add(1)
                villages.append(
                    {
                        "campId": 1,
                        "parentCampId": 0,
                        "isDormant": False,
                        "episodeStart": True,
                        "terminated": False,
                        "founded": True,
                        "dtPrevYears": 0.0,
                        "dtNextYears": dt_next,
                        "isZeroTimeRetry": False,
                        "observation": self._obs_for(1, self.turn),
                        "qol": 0.75,
                        "population": 40.0,
                    }
                )
            elif 4 <= self.turn <= 6:
                if teacher_controlled or directives is None or 1 not in directives:
                    exec1 = self._h12_action(1, self.turn - 1)
                else:
                    exec1 = np.asarray(directives[1]["actionVec"], dtype=np.float32)
                villages.append(
                    {
                        "campId": 1,
                        "parentCampId": 0,
                        "isDormant": False,
                        "episodeStart": False,
                        "terminated": False,
                        "founded": False,
                        "dtPrevYears": dt_prev,
                        "dtNextYears": dt_next,
                        "isZeroTimeRetry": False,
                        "executedAction": exec1,
                        "teacherAction": self._teacher_label(1, self.turn - 1),
                        "realizedFeedback": fb0,
                        "observation": self._obs_for(1, self.turn),
                        "qol": 0.75,
                        "population": 45.0,
                    }
                )
            elif self.turn == 7:
                self.active_camps.discard(1)
                villages.append(
                    {
                        "campId": 1,
                        "parentCampId": 0,
                        "isDormant": False,
                        "episodeStart": False,
                        "terminated": True,
                        "founded": False,
                        "dtPrevYears": dt_prev,
                        "dtNextYears": dt_next,
                        "isZeroTimeRetry": False,
                        "executedAction": self._h12_action(1, self.turn - 1),
                        "teacherAction": self._teacher_label(1, self.turn - 1),
                        "realizedFeedback": fb0,
                        "observation": None,
                        "qol": 0.0,
                        "population": 0.0,
                    }
                )

        return {
            "turn": self.turn,
            "worldDays": self.world_days,
            "season": season,
            "seasonPhase": season_phase,
            "cumulativeEpisodeYears": self.cum_years,
            "horizonTruncated": False,
            "villages": villages,
        }


def _manual_observer_unroll(
    actor: _RecurrentTestActor,
    spec: ElderMemorySpec,
    env: _MockSimEnv,
    world_seed: int,
    turns: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Reference standalone observer unroll of actor along H12 executed actions."""
    from anthropocene_rl.r6.r6_memory import advance_episodic_ring_buffer

    resp = env.reset(world_seed=world_seed)
    state = ElderMemoryState.zeros(spec, camp_id=0, parent_camp_id=-1, last_days=0.0)
    for _ in range(turns):
        v = resp["villages"][0]
        _, h_next, _ = actor.step_memory_state(
            v["observation"],
            state,
            dt_prev=float(v["dtPrevYears"]),
            dt_next=float(v["dtNextYears"]),
            season_phase=float(resp["seasonPhase"]),
            observer_only=True,
            deterministic=True,
        )
        next_resp = env.step_teacher()
        nv = next_resp["villages"][0]
        ep_buf_n = state.episodic_buf
        ep_val_n = state.episodic_valid
        if (
            ep_buf_n is not None
            and ep_val_n is not None
            and ep_buf_n.shape[-1] == h_next.shape[-1]
        ):
            ep_buf_n, ep_val_n = advance_episodic_ring_buffer(
                ep_buf_n,
                ep_val_n,
                h_next.detach(),
                episode_start=False,
                is_dormant=False,
                is_zero_time_retry=False,
            )
        state = ElderMemoryState(
            actor_h=h_next.detach().clone(),
            task_critic_h=state.task_critic_h,
            cost_feas_h=state.cost_feas_h,
            cost_guard_h=state.cost_guard_h,
            prev_executed_action=torch.from_numpy(nv["executedAction"]).clone(),
            prev_feedback=torch.from_numpy(nv["realizedFeedback"]).clone(),
            last_days=float(next_resp["worldDays"]),
            dormant_elapsed_years=0.0,
            camp_id=0,
            parent_camp_id=-1,
            is_dormant=False,
            episodic_buf=None if ep_buf_n is None else ep_buf_n.detach().clone(),
            episodic_valid=None if ep_val_n is None else ep_val_n.detach().clone(),
            task_critic_episodic_buf=state.task_critic_episodic_buf,
            task_critic_episodic_valid=state.task_critic_episodic_valid,
        )
        resp = next_resp
    return (
        state.actor_h.detach().clone(),
        None if state.episodic_buf is None else state.episodic_buf.detach().clone(),
        None if state.episodic_valid is None else state.episodic_valid.detach().clone(),
    )


# ---------------------------------------------------------------------------
# DAgger tests
# ---------------------------------------------------------------------------


def test_dagger_teacher_prefix_observer_warmup_matches_full_unroll() -> None:
    torch.manual_seed(7)
    spec = ElderMemorySpec(
        actor_h_dim=16, task_critic_h_dim=16, cost_critic_h_dim=8, episodic_dim=16
    )
    actor = _RecurrentTestActor(spec)
    rates = DormantDecayRates.log_spaced(spec)

    # Standalone reference observer unroll over 4 teacher turns
    ref_h, ref_ep_buf, ref_ep_val = _manual_observer_unroll(
        actor, spec, _MockSimEnv(spec), world_seed=90100, turns=4
    )

    env = _MockSimEnv(spec)
    table = RecurrentStateTable(spec)
    cfg = R6DAggerConfig(prefix_mode="teacher", prefix_turns=4, rollout_turns=5)
    result = collect_r6_dagger_episode(env, actor, table, 90100, config=cfg, decay_rates=rates)

    assert result.start_turn == 4
    assert result.start_fork_id == "fork-1"
    assert env.fork_calls == 1
    assert env.teacher_step_calls == 4
    assert env.labor_step_calls == 5

    # Warmed h and Option C1 episodic buffer at start_turn match reference observer unroll bitwise!
    snap0 = result.start_fork_snapshot.entries[0]
    assert torch.equal(snap0.actor_h, ref_h)
    assert snap0.episodic_buf is not None and ref_ep_buf is not None
    assert snap0.episodic_valid is not None and ref_ep_val is not None
    assert torch.equal(snap0.episodic_buf, ref_ep_buf)
    assert torch.equal(snap0.episodic_valid, ref_ep_val)
    assert int(snap0.episodic_valid.sum().item()) == 4

    # Prefix rows have loss_valid_actor == False; actor turns have loss_valid_actor == True
    assert result.num_prefix_turns == 4
    assert result.num_actor_turns == 5
    is_prefix = result.payload_arrays["is_prefix"]
    loss_valid = result.step_arrays["loss_valid_actor"]
    assert list(is_prefix) == [True] * 4 + [False] * 5
    assert list(loss_valid) == [False] * 4 + [True] * 5


def test_dagger_strict_executed_vs_teacher_isolation() -> None:
    torch.manual_seed(19)
    spec = ElderMemorySpec(
        actor_h_dim=16, task_critic_h_dim=16, cost_critic_h_dim=8, episodic_dim=16
    )
    actor = _RecurrentTestActor(spec)
    rates = DormantDecayRates.log_spaced(spec)
    cfg = R6DAggerConfig(prefix_mode="teacher", prefix_turns=3, rollout_turns=6)

    env_pos = _MockSimEnv(spec, teacher_fill=+999.0)
    env_neg = _MockSimEnv(spec, teacher_fill=-999.0)
    res_pos = collect_r6_dagger_episode(
        env_pos, actor, RecurrentStateTable(spec), 90101, config=cfg, decay_rates=rates
    )
    res_neg = collect_r6_dagger_episode(
        env_neg, actor, RecurrentStateTable(spec), 90101, config=cfg, decay_rates=rates
    )

    # Perturbing teacher_action (+999 vs -999) changes h_t by exact 0.0!
    assert torch.equal(
        res_pos.start_fork_snapshot.entries[0].actor_h,
        res_neg.start_fork_snapshot.entries[0].actor_h,
    )
    assert torch.equal(
        res_pos.camp_final_states[0].actor_h,
        res_neg.camp_final_states[0].actor_h,
    )
    # Executed actions identical, while teacher_action payload faithfully differs
    assert np.array_equal(
        res_pos.payload_arrays["executed_action"],
        res_neg.payload_arrays["executed_action"],
    )
    assert not np.array_equal(
        res_pos.payload_arrays["teacher_action"],
        res_neg.payload_arrays["teacher_action"],
    )
    assert float(res_pos.payload_arrays["teacher_action"][-1, 0]) > 900.0
    assert float(res_neg.payload_arrays["teacher_action"][-1, 0]) < -900.0


def test_dagger_dormancy_fission_termination_and_valid_shard_write(tmp_path: Path) -> None:
    torch.manual_seed(23)
    spec = ElderMemorySpec(
        actor_h_dim=16, task_critic_h_dim=16, cost_critic_h_dim=8, episodic_dim=16
    )
    actor = _RecurrentTestActor(spec)
    rates = DormantDecayRates.log_spaced(spec)
    cfg = R6DAggerConfig(prefix_mode="reset", prefix_turns=0, rollout_turns=8)

    env = _MockSimEnv(spec, inject_lifecycle_events=True)
    table = RecurrentStateTable(spec)
    res = collect_r6_dagger_episode(env, actor, table, 90102, config=cfg, decay_rates=rates)

    # Two separate contiguous episodes: founder camp 0 and fission daughter camp 1
    assert len(res.episodes) == 2
    assert int(res.episodes[0]["camp_id"]) == 0
    assert int(res.episodes[0]["parent_camp_id"]) == -1
    assert int(res.episodes[0]["ep_len"]) == 8  # includes dormant turns 4..5 without drops!
    assert int(res.episodes[1]["camp_id"]) == 1
    assert int(res.episodes[1]["parent_camp_id"]) == 0
    assert int(res.episodes[1]["ep_len"]) == 4  # turns 3, 4, 5, 6 (terminated on turn 7)

    # Dormant rows preserved contiguously with loss_valid_actor=False
    camp0_dormant = res.step_arrays["is_dormant"][:8]
    camp0_loss_valid = res.step_arrays["loss_valid_actor"][:8]
    assert int(camp0_dormant.sum()) == 2
    assert not bool(camp0_loss_valid[camp0_dormant].any())

    # Terminated daughter camp 1 was dropped from mem_table; camp 0 survived
    assert not table.has(90102, cfg.branch_id, 1)
    assert table.has(90102, cfg.branch_id, 0)

    # Write and verify canonical model9-r6-trajectory-shard-v1 shard
    shard_dir = tmp_path / "dagger_shard_90102"
    record = write_dagger_trajectory_shard(shard_dir, res)
    assert record["num_episodes"] == 2
    assert record["num_steps"] == 12
    verified = verify_trajectory_shard(shard_dir)
    assert verified["num_steps"] == 12

    ds = TrajectoryShardDataset.open([shard_dir], for_training=True)
    assert ds.num_episodes == 2
    assert ds.num_steps == 12


# ---------------------------------------------------------------------------
# Stateful Eval Controller & Sealed-Seed Guard tests
# ---------------------------------------------------------------------------


def test_eval_takeover_observer_handover_sync_and_continuous_welfare() -> None:
    torch.manual_seed(31)
    spec = ElderMemorySpec(
        actor_h_dim=16, task_critic_h_dim=16, cost_critic_h_dim=8, episodic_dim=16
    )
    actor = _RecurrentTestActor(spec)
    rates = DormantDecayRates.log_spaced(spec)

    # Reference standalone observer unroll over turns 0..3 (K=4)
    ref_h_at_4, _, _ = _manual_observer_unroll(
        actor, spec, _MockSimEnv(spec), world_seed=2001, turns=4
    )

    controller = R6StatefulEvalController(actor, spec=spec, decay_rates=rates)
    cfg = R6EvalConfig(mode="takeover:4", max_turns=7, horizon_years=400.0)
    env = _MockSimEnv(spec)

    # Compute exact analytical continuous-time discounted QoL-years & Pop-years over 7 turns
    exp_qol = 0.0
    exp_pop = 0.0
    disc = 1.0
    for t in range(7):
        dt = env.dt_schedule[min(t, len(env.dt_schedule) - 1)]
        exp_qol += disc * float(discounted_interval_reward(0.85, dt, horizon_years=400.0))
        exp_pop += disc * float(discounted_interval_reward(120.0, dt, horizon_years=400.0))
        disc *= float(continuous_discount(dt, horizon_years=400.0))

    res = controller.evaluate_world(
        env,
        2001,
        config=cfg,
        h12_baseline=(exp_qol, exp_pop),
    )
    assert res.observer_turns == 4
    assert res.actor_turns == 3
    assert res.turns_executed == 7
    assert env.teacher_step_calls == 4
    assert env.labor_step_calls == 3

    # Handover h_t at turn 4 is bitwise identical to pure observer unroll!
    assert 0 in res.handover_hidden_states
    assert torch.equal(res.handover_hidden_states[0], ref_h_at_4)

    # Exact float64 continuous-time discounted metrics & welfare ratio
    assert res.qol_years == pytest.approx(exp_qol, rel=1e-12, abs=1e-12)
    assert res.population_years == pytest.approx(exp_pop, rel=1e-12, abs=1e-12)
    assert res.welfare_ratio_vs_h12 == pytest.approx(1.0, rel=1e-12)
    assert res.extinct is False
    assert res.extinction_rate == 0.0
    assert res.stability_verdict.status == "ok"
    assert res.to_dict()["schema"] == EVAL_REPORT_SCHEMA


def test_eval_swap_mode_commits_actually_executed_action_and_panel() -> None:
    torch.manual_seed(41)
    spec = ElderMemorySpec(
        actor_h_dim=16, task_critic_h_dim=16, cost_critic_h_dim=8, episodic_dim=16
    )
    actor = _RecurrentTestActor(spec)
    controller = R6StatefulEvalController(actor, spec=spec)

    # Swap merger overrides channel 0..3 with H12 sentinel value 0.777
    def _swap_merge(
        camp_id: int,
        directive: Any,
        groups: tuple[str, ...],
    ) -> dict[str, Any]:
        del camp_id
        assert groups == ("trade", "civic")
        vec = np.asarray(directive["actionVec"], dtype=np.float32).copy()
        vec[:4] = 0.777
        return {"actionVec": vec}

    cfg = R6EvalConfig(mode="swap:trade,civic", max_turns=4)
    panel = controller.evaluate_panel(
        _MockSimEnv(spec),
        [2000, 2001],
        config=cfg,
        swap_merger=_swap_merge,
    )
    assert len(panel.per_world) == 2
    assert panel.mode == "swap:trade,civic"
    # Verify mem_table cached the ACTUALLY EXECUTED post-swap action (vec[:4] == 0.777)!
    st = controller.mem_table.get(2001, cfg.branch_id, 0)
    assert torch.allclose(st.prev_executed_action[:4], torch.full((4,), 0.777))

    assert parse_eval_mode("full").kind == "full"
    assert parse_eval_mode("takeover:8").takeover_turn == 8
    assert parse_eval_mode("swap").kind == "swap"
    with pytest.raises(ValueError):
        parse_eval_mode("invalid_mode")


def test_sealed_confirmation_seeds_and_reserved_worlds_refused() -> None:
    spec = ElderMemorySpec(
        actor_h_dim=16, task_critic_h_dim=16, cost_critic_h_dim=8, episodic_dim=16
    )
    actor = _RecurrentTestActor(spec)
    rates = DormantDecayRates.log_spaced(spec)
    env = _MockSimEnv(spec)

    # DAgger refuses sealed confirmation seeds 3000-3059 AND reserved worlds 90154-90159
    for bad_seed in (3000, 3030, 3059):
        with pytest.raises(ValueError, match="sealed confirmation seed"):
            collect_r6_dagger_episode(
                env, actor, RecurrentStateTable(spec), bad_seed, decay_rates=rates
            )
    for reserved_seed in (90154, 90159):
        with pytest.raises(ValueError, match="reserved held-out worlds"):
            collect_r6_dagger_episode(
                env, actor, RecurrentStateTable(spec), reserved_seed, decay_rates=rates
            )

    # Eval refuses sealed confirmation seeds by default (single world & panel)
    controller = R6StatefulEvalController(actor, spec=spec, decay_rates=rates)
    for sealed_seed in (3000, 3042, 3059):
        with pytest.raises(ValueError, match="sealed confirmation seed"):
            controller.evaluate_world(env, sealed_seed, config=R6EvalConfig(max_turns=2))
    with pytest.raises(ValueError, match="sealed confirmation seed"):
        controller.evaluate_panel(env, [2000, 3005], config=R6EvalConfig(max_turns=2))

    # Explicit authorized override allows sealed confirmation evaluation
    auth_cfg = R6EvalConfig(mode="full", max_turns=2, allow_sealed_confirmation=True)
    auth_res = controller.evaluate_world(env, 3000, config=auth_cfg)
    assert auth_res.world_seed == 3000
    assert auth_res.turns_executed == 2
