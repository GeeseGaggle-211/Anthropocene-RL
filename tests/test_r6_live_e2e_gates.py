"""Live End-to-End b39ce24 + #59 C# <-> Python Integration Gates (Gates 1-5).

Exercises the compiled Contract-14 / Schema-33 C# simulator bridge
(``integration/bin/Release/net8.0/Anthropocene.Model9Bridge.dll``) directly
against ``anthropocene_rl.r6`` across fitting worlds ``90100, 90101, 90102``
(strictly honoring ``AGENTS.md``: <=3 local worlds/seeds, sealed confirmation
seeds ``3000-3059`` and reserved worlds ``90154-90159`` untouched):

1. Live ``binary-v1`` vs ``json`` throughput, wire payload bytes & bitwise parity (>=15 turns).
2. Live C# <-> Python ``ScoutDispatchPopulation`` largest-remainder apportionment parity.
3. Live WP-B paired branching (``RecurrentBranchRunner``) + ``aFirstMatchesRollout``
   (``atol=0.0`` CPU) + zero ``RecurrentStateTable`` drift + ``SmoothCalendar`` telemetry.
4. Live end-to-end ``P0 -> P1 -> P2 -> P3 -> P4`` local diagnostic smoke on real
   ``b39ce24 + #59`` trajectories from ``90100, 90101``.
5. Real ``b39ce24 + #59`` trajectory 3-seed ``Option A1 (GRU-dt)`` vs ``Stateless`` vs
   ``Option C1 (GRU-dt + W=16 GTrXL)`` warrant diagnostic (``90100, 90101`` -> ``90102``).
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from anthropocene_rl.r6.r6_action_codec import apportion_largest_remainder_torch
from anthropocene_rl.r6.r6_branches import (
    PairedBranchRecord,
    RecurrentBranchRunner,
    run_paired_recurrent_branches,
)
from anthropocene_rl.r6.r6_bridge import R6ResetOptions
from anthropocene_rl.r6.r6_contracts import (
    BINARY_SLAB_MAGIC,
    CORE_FEATURE_INDEX,
    CORE_WIDTH,
    R6_REASON_REGISTRY_DIGEST,
    R6_REGISTRY_DIGEST,
    SPECIALTY_ROWS,
)
from anthropocene_rl.r6.r6_live_e2e import (
    DEFAULT_BRIDGE_DLL,
    LiveCampEpisode,
    LiveWorldCollection,
    MeteredR6SimBridge,
    RealTrajectoryBatch,
    RealTrajectoryProbeModel,
    build_real_trajectory_batches,
    build_thriving_directive,
    collect_live_world_trajectories,
    fit_live_normalizer_on_episodes,
    make_live_bridge_config,
    make_live_neural_continuation_fn,
    obs_np_to_tensors,
    run_live_p0_to_p4_smoke,
    run_real_trajectory_gtrxl_diagnostic,
)
from anthropocene_rl.r6.r6_memory import (
    DormantDecayRates,
    ElderMemorySpec,
    ElderMemoryState,
    RecurrentStateTable,
)
from anthropocene_rl.r6.r6_model import (
    ElderActorV2,
    ElderCostCriticsV2,
    ElderTaskCriticV2,
    R6ModelConfig,
)
from anthropocene_rl.r6.r6_privileged import (
    PRIVILEGED_LAYOUT_V2,
    assert_actor_batch_isolated,
)

pytestmark = pytest.mark.skipif(
    not DEFAULT_BRIDGE_DLL.is_file(),
    reason=f"Compiled C# Model9Bridge binary not found at {DEFAULT_BRIDGE_DLL}",
)

# Shared module-level configuration (<=3 fitting worlds per AGENTS.md: 90100, 90101, 90102).
WORLD_TRAIN_A = 90100
WORLD_TRAIN_B = 90101
WORLD_EVAL_HELD_OUT = 90102
LIVE_PARITY_TURNS = 16
LIVE_TRAJ_TURNS = 25
DIAG_POLICY_VARIANTS = (0, 1)


def _compact_model_config() -> R6ModelConfig:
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
        hl_gauss_bins=101,
    )


@dataclass(frozen=True)
class LiveWPBResult:
    """Artifacts from live C# fork/restore WP-B branching reused in Gate 3 and Gate 4."""

    records: tuple[PairedBranchRecord, ...]
    root_critic_obs: dict[str, torch.Tensor]
    root_population: int
    a_branches_executed: int
    b_branches_executed: int
    snapshot_drift_max_abs: float
    restore_drift_max_abs: float
    fork_digest: str
    distinct_counterfactual_observed: bool


@dataclass(frozen=True)
class World90100Bundle:
    """Single-reset world 90100 binary collection + tiebreak validate checks + WP-B result."""

    collection: LiveWorldCollection
    tiebreak_checks: int
    wpb_result: LiveWPBResult


@dataclass(frozen=True)
class AuxWorldsBundle:
    """Parallel-collected 90101, 90102 binary trajectories and CivicGovernance profile check."""

    world_90101: LiveWorldCollection
    world_90102: LiveWorldCollection
    civic_profile_ok: bool


def _verify_civic_governance_profile() -> bool:
    """Verify CivicGovernanceOpeningConfig live Contract-14 handshake & SmoothCalendar step."""
    civic_cfg = make_live_bridge_config(
        transport="binary-v1",
        opening_profile="CivicGovernanceOpeningConfig",
        episode_horizon_years=1000.0,
        include_privileged=True,
    )
    with MeteredR6SimBridge(civic_cfg) as civic_bridge:
        hs = civic_bridge.schema()
        assert hs.transport == "binary-v1"
        assert hs.binary_slab_magic == BINARY_SLAB_MAGIC
        assert hs.registry_digest == R6_REGISTRY_DIGEST
        assert hs.reason_registry_digest == R6_REASON_REGISTRY_DIGEST
        assert hs.core_width == CORE_WIDTH
        assert hs.feature_flags["smoothCalendar"] is True
        assert hs.feature_flags["civic"] is True
        c_resp = civic_bridge.reset(
            R6ResetOptions(
                world_seed=WORLD_TRAIN_A,
                extra_options={"players": 4, "openingTurns": 8},
            )
        )
        assert c_resp.smooth_calendar_active is True
        assert len(c_resp.active_camp_ids) > 0
        c_dirs = {
            cid: build_thriving_directive(v.observation, policy_variant=0, step_idx=0)[0]
            for cid, v in c_resp.active_villages.items()
            if v.observation is not None
        }
        c_next = civic_bridge.step_labor(c_dirs)
        assert c_next.turn == c_resp.turn + 1
        assert c_next.cumulative_episode_years > c_resp.cumulative_episode_years
    return True


@pytest.fixture(scope="module")
def world_90100_bundle() -> World90100Bundle:
    """Uncontended single-reset 90100 binary collection + tiebreak checks + live WP-B."""
    tie_checks_holder: list[int] = [0]
    wpb_holder: list[LiveWPBResult] = []

    def _post_collect(
        bridge: MeteredR6SimBridge,
        root_fork_id: str,
        episodes: tuple[LiveCampEpisode, ...],
    ) -> None:
        # 1. Restore root fork for exact uniform-share validate_labor tiebreak parity checks.
        _, _, _, resp = bridge._restore_raw(root_fork_id)
        assert resp is not None
        tie_checks = 0
        for allow_flag in (True, False):
            dirs: dict[int, dict[str, Any]] = {}
            expected: dict[int, tuple[int, int, NDArray[np.float64], NDArray[np.bool_]]] = {}
            for cid, view in resp.active_villages.items():
                assert view.observation is not None
                spec_pres = view.observation["specialties_present"].astype(np.bool_)
                legal_idx = np.flatnonzero(spec_pres)
                uniform_spec = np.zeros(SPECIALTY_ROWS, dtype=np.float64)
                uniform_spec[legal_idx] = 1.0 / float(len(legal_idx))
                d, _, _ = build_thriving_directive(
                    view.observation, policy_variant=0, allow_scouting=allow_flag
                )
                d["laborSpecialtyAllocation"] = uniform_spec.tolist()
                dirs[cid] = d
                core = view.observation["village_core"]
                pop_i = max(0, round(float(core[CORE_FEATURE_INDEX["population"]])))
                scout_i = max(
                    0, round(float(core[CORE_FEATURE_INDEX["scout_dispatch_population"]]))
                )
                expected[cid] = (pop_i, scout_i, uniform_spec, spec_pres)

            val_resp = bridge.validate_labor(dirs)
            for cid, (pop_i, scout_i, u_spec, s_pres) in expected.items():
                v_obs = val_resp.active_villages[cid].observation
                assert v_obs is not None
                cs_val_counts = np.round(v_obs["specialties"][:, 28]).astype(np.int64)
                py_val_counts = apportion_largest_remainder_torch(
                    torch.tensor(u_spec, dtype=torch.float64),
                    pop_i,
                    allow_scouting=allow_flag,
                    scout_dispatch_population=scout_i,
                    legal_mask=torch.tensor(s_pres, dtype=torch.bool),
                ).numpy()
                assert np.array_equal(cs_val_counts, py_val_counts), (
                    f"validate_labor tie-break mismatch camp={cid} allow={allow_flag}: "
                    f"cs={cs_val_counts.tolist()} vs py={py_val_counts.tolist()}"
                )
                tie_checks += 1
        tie_checks_holder[0] = tie_checks

        # 2. Restore root fork again and run live WP-B paired branching with RecurrentBranchRunner.
        _, _, _, step_resp = bridge._restore_raw(root_fork_id)
        assert step_resp is not None

        torch.manual_seed(7)
        cfg = _compact_model_config()
        actor = ElderActorV2(cfg).eval()
        task_critic = ElderTaskCriticV2(cfg).eval()
        cost_critics = ElderCostCriticsV2(cfg).eval()

        normalizer, _ = fit_live_normalizer_on_episodes(episodes, fit_worlds=(WORLD_TRAIN_A,))
        spec = ElderMemorySpec(
            actor_h_dim=cfg.gru_dim,
            task_critic_h_dim=cfg.gru_dim,
            cost_critic_h_dim=cfg.cost_gru_dim,
            episodic_window=cfg.episodic_window,
            episodic_dim=cfg.gru_dim,
        )
        decay_rates = DormantDecayRates.log_spaced(spec)
        table = RecurrentStateTable(spec)
        for v in step_resp.villages:
            if not v.terminated:
                table.reset_camp(
                    WORLD_TRAIN_A,
                    "main",
                    v.camp_id,
                    parent_camp_id=v.parent_camp_id,
                    last_days=step_resp.world_days,
                )
        table.on_step_villages(
            WORLD_TRAIN_A,
            "main",
            [v.raw for v in step_resp.villages],
            world_days=step_resp.world_days,
            decay_rates=decay_rates,
        )

        policy_a = make_live_neural_continuation_fn(
            actor, task_critic, cost_critics, normalizer=normalizer, policy_variant_override=0
        )
        policy_b = make_live_neural_continuation_fn(
            actor, task_critic, cost_critics, normalizer=normalizer, policy_variant_override=1
        )

        # Advance 2 warmup turns so hidden states h_t and episodic buffers are strictly non-zero!
        for warmup_i in range(2):
            actions: dict[int, dict[str, Any]] = {}
            commits: list[tuple[int, ElderMemoryState]] = []
            for cid in sorted(step_resp.active_camp_ids):
                view = step_resp.active_villages[cid]
                assert view.observation is not None
                cur_st = table.get(WORLD_TRAIN_A, "main", cid)
                act_d, nxt_st = policy_a(warmup_i, cid, view.observation, cur_st.clone_detached())
                actions[cid] = act_d
                commits.append((cid, nxt_st))
            step_resp = bridge.step_labor(actions, decision_idx=warmup_i)
            for cid, nxt_st in commits:
                table.commit_step(
                    WORLD_TRAIN_A,
                    "main",
                    cid,
                    actor_h=nxt_st.actor_h,
                    task_critic_h=nxt_st.task_critic_h,
                    cost_feas_h=nxt_st.cost_feas_h,
                    cost_guard_h=nxt_st.cost_guard_h,
                    executed_action=nxt_st.prev_executed_action,
                    feedback=nxt_st.prev_feedback,
                    world_days=step_resp.world_days,
                    is_zero_time_retry=False,
                    episodic_buf=nxt_st.episodic_buf,
                    episodic_valid=nxt_st.episodic_valid,
                    task_critic_episodic_buf=nxt_st.task_critic_episodic_buf,
                    task_critic_episodic_valid=nxt_st.task_critic_episodic_valid,
                    parent_camp_id=nxt_st.parent_camp_id,
                )
            table.on_step_villages(
                WORLD_TRAIN_A,
                "main",
                [v.raw for v in step_resp.villages],
                world_days=step_resp.world_days,
                decay_rates=decay_rates,
            )

        focal_camps = sorted(step_resp.active_camp_ids)[:2]
        assert len(focal_camps) >= 1
        focal0_st = table.get(WORLD_TRAIN_A, "main", focal_camps[0])
        h0_max = float(focal0_st.actor_h.abs().max().item())
        assert h0_max > 0.0
        assert (
            focal0_st.episodic_valid is not None and int(focal0_st.episodic_valid.sum().item()) == 2
        )
        assert (
            focal0_st.task_critic_episodic_valid is not None
            and int(focal0_st.task_critic_episodic_valid.sum().item()) == 2
        )

        root_cid = focal_camps[0]
        root_view = step_resp.active_villages[root_cid]
        assert root_view.observation is not None
        root_critic_obs = obs_np_to_tensors(
            root_view.observation,
            privileged=step_resp.privileged.get(root_cid),
            normalizer=normalizer,
            unsqueeze_batch=True,
        )
        root_pop = int(root_view.raw.get("population", 24))

        fork = bridge.fork_with_memory(table, WORLD_TRAIN_A, "main")
        snap_before = {
            cid: (
                st.actor_h.detach().clone(),
                st.task_critic_h.detach().clone(),
                st.cost_feas_h.detach().clone(),
                st.cost_guard_h.detach().clone(),
                None if st.episodic_buf is None else st.episodic_buf.detach().clone(),
                None if st.episodic_valid is None else st.episodic_valid.detach().clone(),
                None
                if st.task_critic_episodic_buf is None
                else st.task_critic_episodic_buf.detach().clone(),
                None
                if st.task_critic_episodic_valid is None
                else st.task_critic_episodic_valid.detach().clone(),
            )
            for cid, st in fork.mem_snapshot.entries.items()
        }

        rollout_actions: dict[int, dict[str, Any]] = {}
        rollout_commits: list[tuple[int, ElderMemoryState]] = []
        for cid in sorted(step_resp.active_camp_ids):
            view = step_resp.active_villages[cid]
            assert view.observation is not None
            cur_st = table.get(WORLD_TRAIN_A, "main", cid)
            act_d, nxt_st = policy_a(0, cid, view.observation, cur_st.clone_detached())
            rollout_actions[cid] = act_d
            rollout_commits.append((cid, nxt_st))
        main_post_step = bridge.step_labor(rollout_actions, decision_idx=0, stream_idx=0)
        for cid, nxt_st in rollout_commits:
            table.commit_step(
                WORLD_TRAIN_A,
                "main",
                cid,
                actor_h=nxt_st.actor_h,
                task_critic_h=nxt_st.task_critic_h,
                cost_feas_h=nxt_st.cost_feas_h,
                cost_guard_h=nxt_st.cost_guard_h,
                executed_action=nxt_st.prev_executed_action,
                feedback=nxt_st.prev_feedback,
                world_days=main_post_step.world_days,
                is_zero_time_retry=False,
                episodic_buf=nxt_st.episodic_buf,
                episodic_valid=nxt_st.episodic_valid,
                task_critic_episodic_buf=nxt_st.task_critic_episodic_buf,
                task_critic_episodic_valid=nxt_st.task_critic_episodic_valid,
                parent_camp_id=nxt_st.parent_camp_id,
            )
        table.on_step_villages(
            WORLD_TRAIN_A,
            "main",
            [v.raw for v in main_post_step.villages],
            world_days=main_post_step.world_days,
            decay_rates=decay_rates,
        )
        rollout_post_first_states = {
            cid: table.get(WORLD_TRAIN_A, "main", cid).clone_detached()
            for cid in focal_camps
            if cid in main_post_step.active_camp_ids
        }

        runner = RecurrentBranchRunner(
            bridge,
            spec,
            decay_rates=decay_rates,
            device_type="cpu",
        )
        records = run_paired_recurrent_branches(
            runner,
            fork,
            focal_camp_ids=focal_camps,
            continuation_fn=policy_a,
            a_first_fns={cid: policy_a for cid in sorted(step_resp.active_camp_ids)},
            b_first_fns={cid: policy_b for cid in focal_camps},
            rollout_post_first_states=rollout_post_first_states,
            k=3,
            streams=(0,),
            root_decision_idx=2,
        )

        snap_drift = 0.0
        for cid, (ah, th, fh, gh, eb, ev, tceb, tcev) in snap_before.items():
            cur = fork.mem_snapshot.entries[cid]
            for old_t, new_t in (
                (ah, cur.actor_h),
                (th, cur.task_critic_h),
                (fh, cur.cost_feas_h),
                (gh, cur.cost_guard_h),
                (eb, cur.episodic_buf),
                (ev, cur.episodic_valid),
                (tceb, cur.task_critic_episodic_buf),
                (tcev, cur.task_critic_episodic_valid),
            ):
                if old_t is not None and new_t is not None:
                    snap_drift = max(
                        snap_drift,
                        float((old_t.double() - new_t.double()).abs().max().item()),
                    )

        bridge.restore_with_memory(table, fork, branch_id="main")
        restore_drift = 0.0
        for cid, (ah, th, fh, gh, eb, ev, tceb, tcev) in snap_before.items():
            restored_st = table.get(WORLD_TRAIN_A, "main", cid)
            for old_t, new_t in (
                (ah, restored_st.actor_h),
                (th, restored_st.task_critic_h),
                (fh, restored_st.cost_feas_h),
                (gh, restored_st.cost_guard_h),
                (eb, restored_st.episodic_buf),
                (ev, restored_st.episodic_valid),
                (tceb, restored_st.task_critic_episodic_buf),
                (tcev, restored_st.task_critic_episodic_valid),
            ):
                if old_t is not None and new_t is not None:
                    restore_drift = max(
                        restore_drift,
                        float((old_t.double() - new_t.double()).abs().max().item()),
                    )

        distinct_cf = any(
            (abs(r.a_return - r.b_return) > 0.0)
            or (
                r.a_final_state is not None
                and r.b_final_state is not None
                and not torch.equal(r.a_final_state.actor_h, r.b_final_state.actor_h)
            )
            for r in records
        )
        wpb_holder.append(
            LiveWPBResult(
                records=tuple(records),
                root_critic_obs=root_critic_obs,
                root_population=root_pop,
                a_branches_executed=runner.a_branches_executed,
                b_branches_executed=runner.b_branches_executed,
                snapshot_drift_max_abs=snap_drift,
                restore_drift_max_abs=restore_drift,
                fork_digest=fork.fork_digest,
                distinct_counterfactual_observed=distinct_cf,
            )
        )

    collection = collect_live_world_trajectories(
        WORLD_TRAIN_A,
        transport="binary-v1",
        opening_profile="AnnualLandFoodOpeningConfig",
        players=4,
        opening_turns=12,
        num_turns=LIVE_TRAJ_TURNS,
        policy_variants=DIAG_POLICY_VARIANTS,
        episode_horizon_years=1000.0,
        keep_first_rollout_responses=True,
        post_collect_fn=_post_collect,
    )
    assert len(wpb_holder) == 1
    return World90100Bundle(
        collection=collection,
        tiebreak_checks=tie_checks_holder[0],
        wpb_result=wpb_holder[0],
    )


@pytest.fixture(scope="module")
def aux_worlds_bundle() -> AuxWorldsBundle:
    """Collect 90101, 90102 binary trajectories and verify CivicGovernance in parallel."""

    def _collect_aux(world_seed: int) -> LiveWorldCollection:
        return collect_live_world_trajectories(
            world_seed,
            transport="binary-v1",
            opening_profile="AnnualLandFoodOpeningConfig",
            players=4,
            opening_turns=12,
            num_turns=LIVE_TRAJ_TURNS,
            policy_variants=DIAG_POLICY_VARIANTS,
            episode_horizon_years=1000.0,
            keep_first_rollout_responses=False,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_90101 = pool.submit(_collect_aux, WORLD_TRAIN_B)
        fut_90102 = pool.submit(_collect_aux, WORLD_EVAL_HELD_OUT)
        fut_civic = pool.submit(_verify_civic_governance_profile)
        return AuxWorldsBundle(
            world_90101=fut_90101.result(),
            world_90102=fut_90102.result(),
            civic_profile_ok=fut_civic.result(),
        )


@pytest.fixture(scope="module")
def world_90100_binary(world_90100_bundle: World90100Bundle) -> LiveWorldCollection:
    return world_90100_bundle.collection


@pytest.fixture(scope="module")
def world_90101_binary(aux_worlds_bundle: AuxWorldsBundle) -> LiveWorldCollection:
    return aux_worlds_bundle.world_90101


@pytest.fixture(scope="module")
def world_90102_binary(aux_worlds_bundle: AuxWorldsBundle) -> LiveWorldCollection:
    return aux_worlds_bundle.world_90102


@pytest.fixture(scope="module")
def live_wpb_result(world_90100_bundle: World90100Bundle) -> LiveWPBResult:
    return world_90100_bundle.wpb_result


# ---------------------------------------------------------------------------
# Gate 1: Live binary-v1 vs json Throughput & Bitwise Parity (>= 15 turns)
# ---------------------------------------------------------------------------


def test_gate1_live_binary_v1_vs_json_throughput_and_bitwise_parity(
    world_90100_binary: LiveWorldCollection,
    aux_worlds_bundle: AuxWorldsBundle,
) -> None:
    """Verify exact 0.0 float32 parity + wire payload breakdown & decode/step speedup (>=15t)."""
    assert LIVE_PARITY_TURNS >= 15
    json_col = collect_live_world_trajectories(
        WORLD_TRAIN_A,
        transport="json",
        opening_profile="AnnualLandFoodOpeningConfig",
        players=4,
        opening_turns=12,
        num_turns=LIVE_PARITY_TURNS,
        policy_variants=(0,),
        episode_horizon_years=1000.0,
        keep_first_rollout_responses=True,
    )

    bin_resps = world_90100_binary.responses_first_rollout[: LIVE_PARITY_TURNS + 1]
    json_resps = json_col.responses_first_rollout[: LIVE_PARITY_TURNS + 1]
    assert len(bin_resps) == LIVE_PARITY_TURNS + 1
    assert len(json_resps) == LIVE_PARITY_TURNS + 1

    max_obs_diff = 0.0
    max_priv_diff = 0.0
    tensors_compared = 0

    for step_idx, (b_step, j_step) in enumerate(zip(bin_resps, json_resps, strict=True)):
        assert b_step.fingerprint == j_step.fingerprint, f"fingerprint mismatch at step {step_idx}"
        assert b_step.turn == j_step.turn
        assert b_step.world_days == j_step.world_days
        assert b_step.season == j_step.season
        assert b_step.season_phase == j_step.season_phase
        assert b_step.cumulative_episode_years == j_step.cumulative_episode_years
        assert b_step.active_camp_ids == j_step.active_camp_ids
        assert b_step.dormant_camp_ids == j_step.dormant_camp_ids

        for cid in sorted(b_step.active_camp_ids):
            b_obs = b_step.active_villages[cid].observation
            j_obs = j_step.active_villages[cid].observation
            assert b_obs is not None and j_obs is not None
            assert_actor_batch_isolated(b_obs)
            assert_actor_batch_isolated(j_obs)
            assert set(b_obs.keys()) == set(j_obs.keys())
            for k in b_obs:
                assert b_obs[k].dtype == j_obs[k].dtype
                assert b_obs[k].shape == j_obs[k].shape
                assert np.array_equal(b_obs[k], j_obs[k]), f"obs[{k}] diff at step {step_idx}"
                if np.issubdtype(b_obs[k].dtype, np.floating):
                    diff = float(np.max(np.abs(b_obs[k] - j_obs[k])))
                    max_obs_diff = max(max_obs_diff, diff)
                tensors_compared += 1

            b_priv = b_step.privileged[cid]
            j_priv = j_step.privileged[cid]
            assert set(b_priv.keys()) == set(j_priv.keys())
            for fam in PRIVILEGED_LAYOUT_V2.families:
                pk = f"privileged__{fam.name}"
                assert b_priv[pk].shape == (fam.rows, fam.width)
                assert np.array_equal(b_priv[pk], j_priv[pk]), f"priv[{pk}] diff at step {step_idx}"
                diff = float(np.max(np.abs(b_priv[pk] - j_priv[pk])))
                max_priv_diff = max(max_priv_diff, diff)
                tensors_compared += 1

    assert max_obs_diff == 0.0
    assert max_priv_diff == 0.0

    # Wire payload bytes (total, JSON header, binary slab) & latency over matched first turns.
    bin_bytes = world_90100_binary.step_bytes[:LIVE_PARITY_TURNS]
    json_bytes = json_col.step_bytes[:LIVE_PARITY_TURNS]
    bin_hdr_bytes = world_90100_binary.step_header_bytes[:LIVE_PARITY_TURNS]
    json_hdr_bytes = json_col.step_header_bytes[:LIVE_PARITY_TURNS]
    bin_slab_bytes = world_90100_binary.step_slab_bytes[:LIVE_PARITY_TURNS]
    bin_ms = world_90100_binary.step_latencies_ms[:LIVE_PARITY_TURNS]
    json_ms = json_col.step_latencies_ms[:LIVE_PARITY_TURNS]
    bin_dec_ms = world_90100_binary.step_decode_ms[:LIVE_PARITY_TURNS]
    json_dec_ms = json_col.step_decode_ms[:LIVE_PARITY_TURNS]

    mean_bin_kb = float(np.mean(bin_bytes)) / 1024.0
    mean_bin_hdr_kb = float(np.mean(bin_hdr_bytes)) / 1024.0
    mean_bin_slab_kb = float(np.mean(bin_slab_bytes)) / 1024.0
    mean_json_kb = float(np.mean(json_bytes)) / 1024.0
    mean_json_hdr_kb = float(np.mean(json_hdr_bytes)) / 1024.0
    hdr_compression = mean_json_hdr_kb / max(mean_bin_hdr_kb, 1e-9)
    wire_ratio = mean_json_kb / max(mean_bin_kb, 1e-9)
    mean_bin_ms = float(np.mean(bin_ms))
    mean_json_ms = float(np.mean(json_ms))
    wall_speedup = mean_json_ms / max(mean_bin_ms, 1e-9)
    mean_bin_dec_ms = float(np.mean(bin_dec_ms))
    mean_json_dec_ms = float(np.mean(json_dec_ms))
    decode_speedup = mean_json_dec_ms / max(mean_bin_dec_ms, 1e-9)

    # Dense float32 slabs send 4 B per zero (activities [448,84] is >90% sparse zeros vs 2 B "0,"
    # in ASCII JSON), so binary-v1 wins decisively on JSON envelope size (~10x-18x smaller) and
    # zero-copy IPC + Python decode latency rather than dense raw slab bytes.
    assert mean_bin_slab_kb > 0.0
    assert mean_bin_hdr_kb < mean_json_hdr_kb / 4.0, (
        f"binary-v1 JSON header ({mean_bin_hdr_kb:.1f} KB/step) must be >=4x smaller than "
        f"json ({mean_json_hdr_kb:.1f} KB/step)"
    )
    assert mean_bin_dec_ms < mean_json_dec_ms, (
        f"binary-v1 IPC+decode ({mean_bin_dec_ms:.2f} ms/step) must be faster than "
        f"json ({mean_json_dec_ms:.2f} ms/step)"
    )
    assert aux_worlds_bundle.civic_profile_ok is True

    print(
        f"\n[GATE 1 METRICS] turns={LIVE_PARITY_TURNS} tensors_compared={tensors_compared} "
        f"max_obs_diff={max_obs_diff:.1f} max_priv_diff={max_priv_diff:.1f} "
        f"binary_v1={mean_bin_kb:.1f} KB/step (hdr={mean_bin_hdr_kb:.1f} KB + "
        f"slab={mean_bin_slab_kb:.1f} KB; wall={mean_bin_ms:.1f} ms/step, "
        f"decode={mean_bin_dec_ms:.2f} ms/step) vs "
        f"json={mean_json_kb:.1f} KB/step (hdr={mean_json_hdr_kb:.1f} KB; "
        f"wall={mean_json_ms:.1f} ms/step, decode={mean_json_dec_ms:.2f} ms/step) "
        f"hdr_compression={hdr_compression:.2f}x total_wire_ratio={wire_ratio:.2f}x "
        f"decode_speedup={decode_speedup:.2f}x wall_speedup={wall_speedup:.2f}x "
        f"civic_profile_ok={aux_worlds_bundle.civic_profile_ok}"
    )


# ---------------------------------------------------------------------------
# Gate 2: Live C# <-> Python ScoutDispatchPopulation Apportionment Parity
# ---------------------------------------------------------------------------


def test_gate2_live_scout_dispatch_apportionment_parity(
    world_90100_bundle: World90100Bundle,
    world_90101_binary: LiveWorldCollection,
    world_90102_binary: LiveWorldCollection,
) -> None:
    """Assert apportion_largest_remainder_torch matches C# executedAction headcounts bitwise."""
    all_checks = (
        *world_90100_bundle.collection.apportionment_checks,
        *world_90101_binary.apportionment_checks,
        *world_90102_binary.apportionment_checks,
    )
    assert len(all_checks) >= 100
    mismatches = [c for c in all_checks if not c.matched]
    fallbacks = [c for c in all_checks if c.fallback_flag > 0.5]
    scout_nonzero = sum(1 for c in all_checks if c.scout_dispatch_population > 0)
    allow_true = sum(1 for c in all_checks if c.allow_scouting)
    allow_false = sum(1 for c in all_checks if not c.allow_scouting)

    assert len(mismatches) == 0, f"Apportionment mismatches: {mismatches[:3]}"
    assert len(fallbacks) == 0, f"Unexpected C# ActorLabor fallbacks: {fallbacks[:3]}"
    assert allow_true > 0 and allow_false > 0
    assert world_90100_bundle.tiebreak_checks >= 8

    print(
        f"\n[GATE 2 METRICS] step_labor_checks={len(all_checks)} mismatches=0 "
        f"fallbacks=0 allow_scouting_true={allow_true} allow_scouting_false={allow_false} "
        f"scout_dispatch_nonzero={scout_nonzero} "
        f"uniform_tiebreak_validate_checks={world_90100_bundle.tiebreak_checks}"
    )


# ---------------------------------------------------------------------------
# Gate 3: Live WP-B Paired Branching + aFirstMatchesRollout + SmoothCalendar
# ---------------------------------------------------------------------------


def test_gate3_live_wpb_paired_branching_and_smooth_calendar_telemetry(
    world_90100_binary: LiveWorldCollection,
    live_wpb_result: LiveWPBResult,
) -> None:
    """Verify live WP-B aFirstMatchesRollout (atol=0.0 CPU), zero drift & SmoothCalendar."""
    assert live_wpb_result.a_branches_executed == 1  # shared_a optimization
    assert live_wpb_result.b_branches_executed == len(live_wpb_result.records)
    assert len(live_wpb_result.records) >= 1
    assert len(live_wpb_result.fork_digest) == 64

    max_a_first_diff = 0.0
    for rec in live_wpb_result.records:
        assert rec.a_first_matches_rollout is True
        assert rec.a_first_max_abs_diff == 0.0
        assert rec.fork_digest == live_wpb_result.fork_digest
        assert math.isfinite(rec.a_return) and math.isfinite(rec.b_return)
        max_a_first_diff = max(max_a_first_diff, rec.a_first_max_abs_diff)

    assert live_wpb_result.snapshot_drift_max_abs == 0.0
    assert live_wpb_result.restore_drift_max_abs == 0.0
    assert live_wpb_result.distinct_counterfactual_observed is True

    # SmoothCalendar telemetry monotonicity over the full 30-turn live rollout.
    telemetry = world_90100_binary.step_telemetry
    assert len(telemetry) == LIVE_TRAJ_TURNS + 1
    assert all(t.smooth_calendar_active for t in telemetry)
    assert telemetry[0].cumulative_episode_years == 0.0
    assert telemetry[0].dt_prev_years == 0.0

    seasons_seen: set[int] = {telemetry[0].season}
    phases_seen: set[int] = {round(telemetry[0].season_phase * 1000)}
    for idx in range(1, len(telemetry)):
        prev_t = telemetry[idx - 1]
        cur_t = telemetry[idx]
        assert cur_t.turn == prev_t.turn + 1
        assert cur_t.world_days > prev_t.world_days
        assert cur_t.dt_prev_years > 0.0
        assert cur_t.cumulative_episode_years > prev_t.cumulative_episode_years
        delta_cum = cur_t.cumulative_episode_years - prev_t.cumulative_episode_years
        assert abs(delta_cum - cur_t.dt_prev_years) < 1e-5
        assert 0.0 <= cur_t.season_phase < 1.0
        assert cur_t.season in (0, 1, 2, 3)
        seasons_seen.add(cur_t.season)
        phases_seen.add(round(cur_t.season_phase * 1000))

    # SmoothCalendar Curve 2 shrinks dt_next continuously across the episode.
    assert telemetry[-1].dt_next_years < telemetry[0].dt_next_years
    assert len(seasons_seen) >= 3
    assert len(phases_seen) >= 10

    print(
        f"\n[GATE 3 METRICS] wpb_records={len(live_wpb_result.records)} "
        f"a_branches={live_wpb_result.a_branches_executed} "
        f"b_branches={live_wpb_result.b_branches_executed} "
        f"aFirstMatchesRollout=True max_abs_diff={max_a_first_diff:.1f} "
        f"snapshot_drift={live_wpb_result.snapshot_drift_max_abs:.1f} "
        f"restore_drift={live_wpb_result.restore_drift_max_abs:.1f} "
        f"distinct_cf={live_wpb_result.distinct_counterfactual_observed} "
        f"smooth_dt_start={telemetry[0].dt_next_years:.3f}y "
        f"smooth_dt_end={telemetry[-1].dt_next_years:.3f}y "
        f"cum_years={telemetry[-1].cumulative_episode_years:.2f}y "
        f"seasons_visited={sorted(seasons_seen)}"
    )


# ---------------------------------------------------------------------------
# Gate 4: Live End-to-End P0 -> P1 -> P2 -> P3 -> P4 Smoke (90100, 90101)
# ---------------------------------------------------------------------------


def test_gate4_live_p0_to_p4_smoke_on_real_trajectories(
    tmp_path: Path,
    world_90100_binary: LiveWorldCollection,
    world_90101_binary: LiveWorldCollection,
    live_wpb_result: LiveWPBResult,
) -> None:
    """Run P0 -> P1 -> P2 -> P3 -> P4 end-to-end on real b39ce24+#59 shards (90100, 90101)."""
    train_episodes = (*world_90100_binary.episodes, *world_90101_binary.episodes)
    shard_dir = tmp_path / "live_r6_shard_90100_90101"

    rep = run_live_p0_to_p4_smoke(
        shard_dir,
        train_episodes,
        fit_worlds=(WORLD_TRAIN_A, WORLD_TRAIN_B),
        wpb_records=live_wpb_result.records,
        wpb_root_critic_obs=live_wpb_result.root_critic_obs,
        wpb_root_population=live_wpb_result.root_population,
        seed=0,
    )

    # Shard & CSR verification
    assert rep.shard_num_episodes >= 8
    assert rep.shard_num_steps >= 200
    assert rep.csr_compression_ratio > 2.0

    # P0: 0.0% rail clipping + dynamic HL-Gauss supports
    assert rep.p0_max_rail_clip == 0.0
    assert rep.p0_qol_high > 0.0 and rep.p0_pop_high >= 3.5

    # P1: BC (action_history_dropout=0.25) + copycat stress test PASS
    assert math.isfinite(rep.p1_bc_loss)
    assert rep.p1_min_log_std >= -2.0
    assert rep.p1_srank_z > 0.0 and rep.p1_srank_h > 0.0
    assert rep.p1_copycat_passed is True

    # P2: Privileged v2 V-fit (<0.1% HL-Gauss boundary mass + aux_dynamics) + Stage-1 A-fit
    assert math.isfinite(rep.p2_v_loss_qol) and math.isfinite(rep.p2_v_loss_pop)
    assert math.isfinite(rep.p2_v_loss_aux_dyn)
    assert rep.p2_hl_gauss_boundary_mass < 0.001, (
        f"HL-Gauss boundary mass {rep.p2_hl_gauss_boundary_mass:.6f} >= 0.001 (0.1%)"
    )
    assert rep.p2_hl_gauss_gate_passed is True
    assert math.isfinite(rep.p2_aux_dynamics_r2)
    assert math.isfinite(rep.p2_a_stage1_loss)

    # P3: Frozen-actor critic warmup + exact bitwise actor immutability
    assert rep.p3_passed is True
    assert rep.p3_actor_unchanged_bitwise is True
    assert rep.p3_steps_run >= 1

    # P4: Recurrent PPO (wp_c, 3-group AdamW, fixed_audit_chunks k3-KL, WP-C v_guard, 6 tripwires)
    assert rep.p4_qprop_mode == "wp_c"
    assert rep.p4_rolled_back is False
    assert 0.0 <= rep.p4_audit_kl <= 0.02
    assert math.isfinite(rep.p4_policy_loss) and math.isfinite(rep.p4_bc_kl_loss)
    assert rep.p4_wpc_v_guard_passed is True
    assert math.isfinite(rep.p4_wpc_total_loss)
    assert rep.p4_stability_status in ("ok", "warn")

    print(
        f"\n[GATE 4 METRICS] shard=({rep.shard_num_episodes} eps, {rep.shard_num_steps} steps, "
        f"csr={rep.csr_compression_ratio:.2f}x) "
        f"P0=(rail_clip={rep.p0_max_rail_clip:.4%}, dead_core={rep.p0_dead_core_cols}, "
        f"qol_hi={rep.p0_qol_high:.3f}, pop_hi={rep.p0_pop_high:.3f}) "
        f"P1=(bc_loss={rep.p1_bc_loss:.3f}, min_log_std={rep.p1_min_log_std:.3f}, "
        f"srank_z={rep.p1_srank_z:.2f}, srank_h={rep.p1_srank_h:.2f}, "
        f"copycat_pass={rep.p1_copycat_passed}, shift={rep.p1_copycat_logp_shift:.4f}) "
        f"P2=(v_qol={rep.p2_v_loss_qol:.3f}, v_pop={rep.p2_v_loss_pop:.3f}, "
        f"aux_dyn={rep.p2_v_loss_aux_dyn:.4f}, bm={rep.p2_hl_gauss_boundary_mass:.6f}, "
        f"aux_r2={rep.p2_aux_dynamics_r2:.4f}, a1_loss={rep.p2_a_stage1_loss:.4f}) "
        f"P3=(passed={rep.p3_passed}, steps={rep.p3_steps_run}, "
        f"actor_bitwise_unchanged={rep.p3_actor_unchanged_bitwise}) "
        f"P4=(mode={rep.p4_qprop_mode}, rolled_back={rep.p4_rolled_back}, "
        f"audit_kl={rep.p4_audit_kl:.6f}, wpc_v_guard={rep.p4_wpc_v_guard_passed}, "
        f"stability={rep.p4_stability_status}, metrics={dict(rep.p4_stability_metrics)})"
    )


# ---------------------------------------------------------------------------
# Gate 5: CRITICAL /goal GATE — Real-Trajectory GTrXL-Warrant 3-Seed Diagnostic
# ---------------------------------------------------------------------------


def test_gate5_real_trajectory_gtrxl_warrant_3seed_diagnostic(
    world_90100_binary: LiveWorldCollection,
    world_90101_binary: LiveWorldCollection,
    world_90102_binary: LiveWorldCollection,
) -> None:
    """3-seed real-trajectory Stateless vs A1 (D=64/128) vs C1 (D=64 + W=16 GTrXL) diagnostic."""
    train_eps = (*world_90100_binary.episodes, *world_90101_binary.episodes)
    eval_eps = world_90102_binary.episodes

    # 1. Verify strict causality of all 3 probe arms on the real episode batch (zero future leak).
    tr_batch, ev_batch = build_real_trajectory_batches(
        train_eps, eval_eps, lag_turns=10, min_episode_len=25
    )
    cutoff = 12
    pert_obs = ev_batch.obs.clone()
    pert_obs[:, cutoff + 1 :, :] = pert_obs[:, cutoff + 1 :, :] + 3.0
    ev_pert = RealTrajectoryBatch(
        obs=pert_obs,
        dt_prev_years=ev_batch.dt_prev_years,
        season_phase=ev_batch.season_phase,
        episode_start=ev_batch.episode_start,
        is_dormant=ev_batch.is_dormant,
        value_target=ev_batch.value_target,
        delta_target=ev_batch.delta_target,
        long_lag_event_target=ev_batch.long_lag_event_target,
        value_eval_mask=ev_batch.value_eval_mask,
        long_lag_eval_mask=ev_batch.long_lag_eval_mask,
        lag_turns=ev_batch.lag_turns,
        value_scale=ev_batch.value_scale,
    )
    for arm in ("stateless", "option_a1", "option_c1"):
        torch.manual_seed(0)
        probe = RealTrajectoryProbeModel(
            obs_dim=tr_batch.obs_dim, dim=32, arm=arm, episodic_window=16
        ).eval()
        with torch.no_grad():
            v1, d1, e1 = probe(ev_batch)
            v2, d2, e2 = probe(ev_pert)
        assert torch.allclose(v1[:, : cutoff + 1], v2[:, : cutoff + 1], atol=1e-6)
        assert torch.allclose(d1[:, : cutoff + 1], d2[:, : cutoff + 1], atol=1e-6)
        assert torch.allclose(e1[:, : cutoff + 1], e2[:, : cutoff + 1], atol=1e-6)

    # 2. Run matched 3-seed diagnostic (seeds 0, 1, 2; train 90100,90101 -> held-out 90102).
    report = run_real_trajectory_gtrxl_diagnostic(
        train_eps,
        eval_eps,
        seeds=(0, 1, 2),
        lag_turns=10,
        min_episode_len=25,
        epochs=60,
        lr=3e-3,
        weight_decay=1e-3,
        gru_small_dim=64,
        gru_large_dim=128,
        c1_dim=64,
        episodic_window=16,
    )

    assert report.seeds == (0, 1, 2)
    assert report.train_worlds == (WORLD_TRAIN_A, WORLD_TRAIN_B)
    assert report.eval_worlds == (WORLD_EVAL_HELD_OUT,)
    assert report.lag_turns == 10 and report.lag_turns > 8
    assert report.seq_len >= 25
    assert report.train_episodes >= 12 and report.eval_episodes >= 6

    for metric in (
        report.stateless_mae,
        report.gru_small_mae,
        report.gru_large_mae,
        report.c1_mae,
        report.stateless_delta_mae,
        report.gru_small_delta_mae,
        report.gru_large_delta_mae,
        report.c1_delta_mae,
        report.stateless_value_corr,
        report.gru_small_value_corr,
        report.gru_large_value_corr,
        report.c1_value_corr,
        report.long_lag_recall_stateless,
        report.long_lag_recall_gru_small,
        report.long_lag_recall_gru_large,
        report.long_lag_recall_c1,
    ):
        assert math.isfinite(metric)

    assert 0.0 <= report.long_lag_recall_stateless <= 1.0
    assert 0.0 <= report.long_lag_recall_gru_small <= 1.0
    assert 0.0 <= report.long_lag_recall_gru_large <= 1.0
    assert 0.0 <= report.long_lag_recall_c1 <= 1.0
    assert report.memory_utility_result.n_seeds == 3
    assert report.gtrxl_warrant_result.n_seeds == 3
    assert report.gtrxl_warrant_result.lag_turns == 10

    # Emit complete quantitative report for evidence-based coordinator decision.
    mu = report.memory_utility_result
    gw = report.gtrxl_warrant_result
    print(f"\n[GATE 5 SUMMARY] {report.verdict_summary}")
    print(
        f"[GATE 5 DETAIL] train_eps={report.train_episodes} eval_eps={report.eval_episodes} "
        f"seq_len={report.seq_len} lag_turns={report.lag_turns}\n"
        f"  Value MAE:     stateless={report.stateless_mae:.4f} | "
        f"gru64={report.gru_small_mae:.4f} | gru128={report.gru_large_mae:.4f} | "
        f"c1_w16={report.c1_mae:.4f}\n"
        f"  Value Corr r:  stateless={report.stateless_value_corr:.4f} | "
        f"gru64={report.gru_small_value_corr:.4f} | gru128={report.gru_large_value_corr:.4f} | "
        f"c1_w16={report.c1_value_corr:.4f}\n"
        f"  Delta-10t MAE: stateless={report.stateless_delta_mae:.4f} | "
        f"gru64={report.gru_small_delta_mae:.4f} | gru128={report.gru_large_delta_mae:.4f} | "
        f"c1_w16={report.c1_delta_mae:.4f}\n"
        f"  Lag-10t Acc:   stateless={report.long_lag_recall_stateless:.4f} | "
        f"gru64={report.long_lag_recall_gru_small:.4f} | "
        f"gru128={report.long_lag_recall_gru_large:.4f} | "
        f"c1_w16={report.long_lag_recall_c1:.4f}\n"
        f"  MemoryUtility: passed={mu.passed} cal_gain={mu.mean_calibration_gain:+.4f} "
        f"(t={mu.calibration_t_stat:.2f}) wel_gain={mu.mean_welfare_gain:+.4f} "
        f"(t={mu.welfare_t_stat:.2f}) reasons={mu.reasons}\n"
        f"  GTrXLWarrant:  warranted={gw.warranted} gap_d64={gw.mean_gap_d256:+.4f} "
        f"gap_d128={gw.mean_gap_d512:+.4f} closure={gw.scaling_closure_fraction:.3f} "
        f"t_d128={gw.t_stat_d512:.2f} reasons={gw.reasons}\n"
        f"  PerSeed:       {report.per_seed_metrics}"
    )
