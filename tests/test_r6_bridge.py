"""Tests for Round 6 Contract-14 / Schema-33 subprocess bridge (JSON & binary-v1)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from anthropocene_rl.r6.r6_branches import (
    BranchSimBackend,
    RecurrentBranchRunner,
    run_paired_recurrent_branches,
)
from anthropocene_rl.r6.r6_bridge import (
    BridgeProtocolError,
    R6BridgeConfig,
    R6ResetOptions,
    R6SimBridge,
    parse_r6_step_response,
)
from anthropocene_rl.r6.r6_contracts import (
    AGENT_OBSERVATION_SCHEMA_VERSION,
    BINARY_SLAB_MAGIC,
    BINARY_TRANSPORT_NAME,
    JSON_TRANSPORT_NAME,
    NATIVE_CONTRACT_VERSION,
)
from anthropocene_rl.r6.r6_memory import (
    DormantDecayRates,
    ElderMemorySpec,
    ElderMemoryState,
    RecurrentStateTable,
)

# Real subprocess mock bridge speaking canonical Contract-14 JSON-lines & binary-v1 (0x414E5436).
_MOCK_BRIDGE_SOURCE = r'''
import copy
import hashlib
import json
import sys
import numpy as np

from anthropocene_rl.r6.r6_binary_wire import encode_bridge_frame
from anthropocene_rl.r6.r6_contracts import (
    BINARY_TRANSPORT_NAME,
    build_reference_r6_schema_payload,
)

MODE = sys.argv[1] if len(sys.argv) > 1 else "normal"

state = None
forks = {}
next_fork = 1


def write_frame(header, tensors=None):
    frame = encode_bridge_frame(header, tensors)
    sys.stdout.buffer.write(frame)
    sys.stdout.buffer.flush()


def build_camp_arrays(seed, turn, camp_id, score):
    rng = np.random.default_rng(seed * 1000 + turn * 31 + camp_id)
    obs_core = (rng.standard_normal(138).astype(np.float32) * 0.25 + np.float32(score))
    local_sites = rng.standard_normal((7, 16)).astype(np.float32)
    local_sites_present = np.array([1, 1, 1, 0, 0, 0, 0], dtype=np.uint8)
    priv_core = np.linspace(0.0, 1.0, 18, dtype=np.float32) + np.float32(camp_id)
    priv_unlocks = np.ones((2, 54), dtype=np.float32)
    return (
        {
            "obs_core": obs_core,
            "local_sites": local_sites,
            "local_sites_present": local_sites_present,
        },
        {
            "privileged__core": priv_core,
            "privileged__unlocks": priv_unlocks,
        },
    )


def make_step_response(st, *, is_retry=False, include_fork_meta=None):
    transport = st["transport"]
    villages = []
    slab_tensors = []

    for cid in sorted(st["camps"]):
        c = st["camps"][cid]
        v = {
            "campId": cid,
            "parentCampId": c["parent"],
            "isDormant": c["dormant"],
            "episodeStart": (st["turn"] == 0 and not is_retry),
            "terminated": c["terminated"],
            "founded": False,
            "dtPrevYears": 0.0 if (st["turn"] == 0 or is_retry) else st["last_dt"],
            "dtNextYears": 1.0,
            "isZeroTimeRetry": is_retry,
            "executedAction": None if (c["dormant"] or is_retry) else dict(c["last_action"]),
            "reward": 0.0 if (c["dormant"] or is_retry) else float(c["score"]),
        }
        if not c["terminated"] and not c["dormant"]:
            obs_arrs, priv_arrs = build_camp_arrays(st["seed"], st["turn"], cid, c["score"])
            if MODE == "leak-privileged":
                obs_arrs["privileged__leak"] = np.zeros(4, dtype=np.float32)
            if transport == BINARY_TRANSPORT_NAME:
                v["observation"] = None
                for k, arr in obs_arrs.items():
                    slab_tensors.append((f"camp_{cid}/obs/{k}", arr))
                if st["include_privileged"]:
                    v["privileged"] = None
                    for k, arr in priv_arrs.items():
                        slab_tensors.append((f"camp_{cid}/priv/{k}", arr))
            else:
                v["observation"] = {k: arr.tolist() for k, arr in obs_arrs.items()}
                if st["include_privileged"]:
                    v["privileged"] = {k: arr.tolist() for k, arr in priv_arrs.items()}
        else:
            v["observation"] = None
        villages.append(v)

    world_state = {k: v for k, v in st.items() if k != "transport"}
    digest_src = json.dumps(world_state, sort_keys=True).encode("utf-8")
    fp = hashlib.sha256(digest_src).hexdigest()[:16]
    header = {
        "turn": st["turn"],
        "worldDays": float(st["world_days"]),
        "nextIntervalYears": 1.0,
        "season": int(st["turn"] % 4),
        "seasonPhase": float((st["turn"] % 4) * 0.25),
        "smoothCalendarActive": True,
        "cumulativeEpisodeYears": float(st["cum_years"]),
        "horizonTruncated": False,
        "fingerprint": fp,
        "villages": villages,
    }
    if include_fork_meta is not None:
        header.update(include_fork_meta)
    return header, (slab_tensors if transport == BINARY_TRANSPORT_NAME else None)


for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    op = req["op"]

    if op == "close":
        break
    elif op == "schema":
        transport = req.get("transport", BINARY_TRANSPORT_NAME)
        payload = build_reference_r6_schema_payload(transport=transport)
        if MODE == "stale-contract":
            payload["nativeContract"] = 13
        elif MODE == "bad-digest":
            payload["registryDigest"] = "0" * 64
        write_frame(payload)
    elif op == "reset":
        state = {
            "seed": int(req["seed"]),
            "transport": req.get("transport", BINARY_TRANSPORT_NAME),
            "include_privileged": bool(req.get("includePrivileged", True)),
            "turn": 0,
            "world_days": 0.0,
            "cum_years": 0.0,
            "last_dt": 0.0,
            "camps": {
                0: {
                    "parent": -1,
                    "dormant": False,
                    "terminated": False,
                    "score": 1.0,
                    "last_action": {"mode": 0},
                },
                1: {
                    "parent": 0,
                    "dormant": False,
                    "terminated": False,
                    "score": 2.0,
                    "last_action": {"mode": 0},
                },
                2: {
                    "parent": -1,
                    "dormant": True,
                    "terminated": False,
                    "score": 0.0,
                    "last_action": {},
                },
            },
        }
        hdr, tensors = make_step_response(state)
        write_frame(hdr, tensors)
    elif op == "step_labor":
        directives = req.get("directives", {})
        stream_idx = int(req.get("streamIdx", 0))
        state["turn"] += 1
        state["last_dt"] = 1.0
        state["world_days"] += 365.0
        state["cum_years"] += 1.0
        for cid_str, d in directives.items():
            cid = int(cid_str)
            if cid in state["camps"] and not state["camps"][cid]["terminated"]:
                delta = float(d.get("effort", 0.5)) + 0.1 * stream_idx
                state["camps"][cid]["score"] += delta
                state["camps"][cid]["last_action"] = dict(d)
                if d.get("extinguish"):
                    state["camps"][cid]["terminated"] = True
        hdr, tensors = make_step_response(state, is_retry=False)
        write_frame(hdr, tensors)
    elif op == "validate_labor":
        hdr, tensors = make_step_response(state, is_retry=(MODE != "bad-retry"))
        write_frame(hdr, tensors)
    elif op == "fork":
        fid = f"fork-{next_fork}"
        next_fork += 1
        snap = copy.deepcopy(state)
        digest = hashlib.sha256(json.dumps(snap, sort_keys=True).encode()).hexdigest()[:16]
        forks[fid] = (snap, digest)
        active = sorted(
            cid for cid, c in snap["camps"].items() if not c["terminated"] and not c["dormant"]
        )
        dormant = sorted(
            cid for cid, c in snap["camps"].items() if not c["terminated"] and c["dormant"]
        )
        write_frame({
            "forkId": fid,
            "forkDigest": digest,
            "activeCampIds": active,
            "dormantCampIds": dormant,
        })
    elif op == "restore":
        fid = req["forkId"]
        snap, digest = forks[fid]
        state = copy.deepcopy(snap)
        active = sorted(
            cid for cid, c in state["camps"].items() if not c["terminated"] and not c["dormant"]
        )
        dormant = sorted(
            cid for cid, c in state["camps"].items() if not c["terminated"] and c["dormant"]
        )
        if MODE == "bad-restore-digest":
            digest = "corrupted-digest"
        hdr, tensors = make_step_response(
            state,
            is_retry=False,
            include_fork_meta={
                "forkDigest": digest,
                "activeCampIds": active,
                "dormantCampIds": dormant,
            },
        )
        write_frame(hdr, tensors)
    else:
        write_frame({"error": f"unknown op {op}"})
'''


def _write_mock_script(tmp_path: Path) -> Path:
    script = tmp_path / "mock_r6_bridge.py"
    script.write_text(_MOCK_BRIDGE_SOURCE, encoding="utf-8")
    return script


def _bridge_cfg(
    script: Path,
    *,
    transport: str = BINARY_TRANSPORT_NAME,
    mode: str = "normal",
) -> R6BridgeConfig:
    assert transport in (BINARY_TRANSPORT_NAME, JSON_TRANSPORT_NAME)
    return R6BridgeConfig(
        command=[sys.executable, str(script), mode],
        transport=transport,  # type: ignore[arg-type]
        timeout_s=30.0,
    )


# ---------------------------------------------------------------------------
# 1. Fail-Closed Contract 14 / Schema 33 Handshake
# ---------------------------------------------------------------------------


def test_bridge_handshake_valid_and_fail_closed_rejection(tmp_path: Path) -> None:
    script = _write_mock_script(tmp_path)

    with R6SimBridge(_bridge_cfg(script, transport=BINARY_TRANSPORT_NAME)) as bridge:
        hs = bridge.schema()
        assert hs.native_contract == NATIVE_CONTRACT_VERSION
        assert hs.agent_observation_schema == AGENT_OBSERVATION_SCHEMA_VERSION
        assert hs.transport == BINARY_TRANSPORT_NAME
        assert hs.binary_slab_magic == BINARY_SLAB_MAGIC
        assert hs.feature_flags["sailing"] is True
        assert hs.feature_flags["foodPreservation"] is True

    # Stale Contract 13 rejected fail-closed
    with (
        R6SimBridge(_bridge_cfg(script, mode="stale-contract")) as bad_bridge,
        pytest.raises(ValueError, match="nativeContract"),
    ):
        bad_bridge.schema()

    # Mismatched registryDigest rejected fail-closed
    with (
        R6SimBridge(_bridge_cfg(script, mode="bad-digest")) as bad_digest_bridge,
        pytest.raises(ValueError, match="registryDigest"),
    ):
        bad_digest_bridge.schema()


# ---------------------------------------------------------------------------
# 2. Byte-Exact JSON vs binary-v1 Parity & Dormant Camp Acceptance
# ---------------------------------------------------------------------------


def test_bridge_json_vs_binary_v1_byte_exact_parity_and_dormant_handling(tmp_path: Path) -> None:
    script = _write_mock_script(tmp_path)
    reset_opts = R6ResetOptions(world_seed=90100)
    step_directives = {
        0: {"effort": 1.25, "allowScouting": True},
        1: {"effort": 0.75, "allowScouting": False},
    }

    with (
        R6SimBridge(_bridge_cfg(script, transport=JSON_TRANSPORT_NAME)) as json_bridge,
        R6SimBridge(_bridge_cfg(script, transport=BINARY_TRANSPORT_NAME)) as bin_bridge,
    ):
        json_bridge.schema()
        bin_bridge.schema()

        r_json = json_bridge.reset(reset_opts)
        r_bin = bin_bridge.reset(reset_opts)

        # Dormant camp 2 accepted cleanly without ValueError!
        assert r_json.active_camp_ids == frozenset({0, 1})
        assert r_json.dormant_camp_ids == frozenset({2})
        assert r_bin.active_camp_ids == frozenset({0, 1})
        assert r_bin.dormant_camp_ids == frozenset({2})
        assert r_bin.dormant_villages[2].is_dormant is True
        assert r_bin.dormant_villages[2].observation is None
        assert r_bin.dormant_villages[2].terminated is False
        assert len(r_bin.binary_tensors) > 0
        assert r_json.binary_tensors == {}

        # Step once on both transports and compare every single parsed tensor bit-for-bit
        s_json = json_bridge.step_labor(step_directives)
        s_bin = bin_bridge.step_labor(step_directives)

        for resp_j, resp_b in ((r_json, r_bin), (s_json, s_bin)):
            assert resp_j.turn == resp_b.turn
            assert resp_j.world_days == resp_b.world_days
            assert resp_j.fingerprint == resp_b.fingerprint
            assert resp_j.active_camp_ids == resp_b.active_camp_ids
            assert resp_j.dormant_camp_ids == resp_b.dormant_camp_ids
            for cid in resp_j.active_camp_ids:
                obs_j = resp_j.active_villages[cid].observation
                obs_b = resp_b.active_villages[cid].observation
                assert obs_j is not None and obs_b is not None
                assert set(obs_j.keys()) == set(obs_b.keys())
                for key in obs_j:
                    assert obs_j[key].dtype == obs_b[key].dtype
                    assert np.array_equal(obs_j[key], obs_b[key])

                priv_j = resp_j.privileged[cid]
                priv_b = resp_b.privileged[cid]
                assert set(priv_j.keys()) == set(priv_b.keys())
                for key in priv_j:
                    assert priv_j[key].dtype == priv_b[key].dtype
                    assert np.array_equal(priv_j[key], priv_b[key])

        # Terminated camp cleanly routed to terminated_villages
        ext_resp = bin_bridge.step_labor(
            {0: {"effort": 0.5}, 1: {"effort": 0.5, "extinguish": True}}
        )
        assert ext_resp.active_camp_ids == frozenset({0})
        assert ext_resp.dormant_camp_ids == frozenset({2})
        assert ext_resp.terminated_camp_ids == frozenset({1})

    # Privileged leak into actor observation rejected fail-closed by assert_actor_batch_isolated
    with (
        R6SimBridge(_bridge_cfg(script, mode="leak-privileged")) as leak_bridge,
        pytest.raises(ValueError, match="isolation violated"),
    ):
        leak_bridge.reset(reset_opts)


# ---------------------------------------------------------------------------
# 3. Zero-Time Retry, Fork/Restore Memory Sync & Direct BranchSimBackend Plug-In
# ---------------------------------------------------------------------------


def test_bridge_validate_labor_fork_memory_sync_and_branch_runner(tmp_path: Path) -> None:
    script = _write_mock_script(tmp_path)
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

    with R6SimBridge(_bridge_cfg(script, transport=BINARY_TRANSPORT_NAME)) as bridge:
        bridge.schema()
        init_resp = bridge.reset(R6ResetOptions(world_seed=world_seed))

        # Verify static + runtime BranchSimBackend protocol compliance
        backend: BranchSimBackend = bridge
        assert backend is bridge

        table = RecurrentStateTable(spec)
        table.on_step_villages(
            world_seed,
            "main",
            [v.raw for v in init_resp.villages],
            world_days=init_resp.world_days,
            decay_rates=decay_rates,
        )
        assert table.camp_ids(world_seed, "main") == (frozenset({0, 1}), frozenset({2}))

        # Zero-time retry (validate_labor) returns isZeroTimeRetry=True & dtPrevYears=0.0
        retry_resp = bridge.validate_labor({0: {"effort": 2.0}, 1: {"effort": 0.5}})
        assert all(v.is_zero_time_retry for v in retry_resp.villages)
        assert all(v.dt_prev_years == 0.0 for v in retry_resp.villages)
        # Confirm RecurrentStateTable refuses mutation on retry rows
        with pytest.raises(ValueError, match="isZeroTimeRetry=True"):
            table.on_step_villages(
                world_seed,
                "main",
                [v.raw for v in retry_resp.villages],
                world_days=retry_resp.world_days,
                decay_rates=decay_rates,
            )

        # Fork + memory sync succeeds when active/dormant camp sets match exactly
        fork = bridge.fork_with_memory(table, world_seed, "main")
        assert fork.mem_snapshot.active_camp_ids == frozenset({0, 1})
        assert fork.mem_snapshot.dormant_camp_ids == frozenset({2})

        # Camp-set mismatch between table and bridge is refused fail-closed on fork_with_memory
        bad_table = RecurrentStateTable(spec)
        bad_table.reset_camp(world_seed, "main", 0, last_days=0.0)
        with pytest.raises(ValueError, match="Active camp set mismatch"):
            bridge.fork_with_memory(bad_table, world_seed, "main")

        # Advance table & bridge, then restore_with_memory restores exact fork state
        step_resp = bridge.step_labor({0: {"effort": 3.0}, 1: {"effort": 0.1}})
        st0 = table.get(world_seed, "main", 0)
        table.commit_step(
            world_seed,
            "main",
            0,
            actor_h=st0.actor_h + 1.0,
            task_critic_h=st0.task_critic_h,
            cost_feas_h=st0.cost_feas_h,
            cost_guard_h=st0.cost_guard_h,
            executed_action=st0.prev_executed_action,
            feedback=st0.prev_feedback,
            world_days=step_resp.world_days,
        )
        assert float(table.get(world_seed, "main", 0).actor_h.mean().item()) == 1.0

        bridge.restore_with_memory(table, fork)
        assert float(table.get(world_seed, "main", 0).actor_h.mean().item()) == 0.0

        # Plug R6SimBridge directly into RecurrentBranchRunner (shared_a paired branching!)
        def make_policy(effort: float) -> Any:
            def _fn(
                decision: int,
                camp_id: int,
                obs: Any,
                state: ElderMemoryState,
            ) -> tuple[dict[str, Any], ElderMemoryState]:
                obs_mean = float(obs["obs_core"].mean())
                next_st = ElderMemoryState(
                    actor_h=state.actor_h * 0.9 + torch.full_like(state.actor_h, 0.1 * effort),
                    task_critic_h=state.task_critic_h.clone(),
                    cost_feas_h=state.cost_feas_h.clone(),
                    cost_guard_h=state.cost_guard_h.clone(),
                    prev_executed_action=torch.full_like(state.prev_executed_action, effort),
                    prev_feedback=torch.full_like(state.prev_feedback, obs_mean),
                    last_days=state.last_days + 365.0,
                    dormant_elapsed_years=0.0,
                    camp_id=state.camp_id,
                    parent_camp_id=state.parent_camp_id,
                    is_dormant=False,
                    episodic_buf=(
                        None if state.episodic_buf is None else state.episodic_buf.clone()
                    ),
                    episodic_valid=(
                        None if state.episodic_valid is None else state.episodic_valid.clone()
                    ),
                    task_critic_episodic_buf=(
                        None
                        if state.task_critic_episodic_buf is None
                        else state.task_critic_episodic_buf.clone()
                    ),
                    task_critic_episodic_valid=(
                        None
                        if state.task_critic_episodic_valid is None
                        else state.task_critic_episodic_valid.clone()
                    ),
                )
                return {"effort": effort}, next_st

            return _fn

        runner = RecurrentBranchRunner(
            bridge,
            spec,
            decay_rates=decay_rates,
            device_type="cpu",
        )
        records = run_paired_recurrent_branches(
            runner,
            fork,
            focal_camp_ids=[0, 1],
            continuation_fn=make_policy(0.5),
            a_first_fns={0: make_policy(1.0), 1: make_policy(1.0)},
            b_first_fns={0: make_policy(3.0), 1: make_policy(0.0)},
            k=2,
            streams=(0,),
            root_decision_idx=0,
        )
        assert runner.a_branches_executed == 1
        assert runner.b_branches_executed == 2
        assert len(records) == 2
        rec_by_camp = {r.focal_camp_id: r for r in records}
        assert rec_by_camp[0].b_return > rec_by_camp[0].a_return
        assert rec_by_camp[1].b_return < rec_by_camp[1].a_return

    # Bad retry flag on validate_labor refused
    with (
        R6SimBridge(_bridge_cfg(script, mode="bad-retry")) as bad_retry_bridge,
        pytest.raises(BridgeProtocolError, match="isZeroTimeRetry=True"),
    ):
        bad_retry_bridge.reset(R6ResetOptions(world_seed=world_seed))
        bad_retry_bridge.validate_labor({0: {"effort": 1.0}})

    # Bad restore digest refused by restore_with_memory
    with (
        R6SimBridge(_bridge_cfg(script, mode="bad-restore-digest")) as bad_dig_bridge,
        pytest.raises(BridgeProtocolError, match="restore digest mismatch"),
    ):
        init_r = bad_dig_bridge.reset(R6ResetOptions(world_seed=world_seed))
        t2 = RecurrentStateTable(spec)
        t2.on_step_villages(
            world_seed,
            "main",
            [v.raw for v in init_r.villages],
            world_days=init_r.world_days,
            decay_rates=decay_rates,
        )
        f2 = bad_dig_bridge.fork_with_memory(t2, world_seed, "main")
        bad_dig_bridge.restore_with_memory(t2, f2)


def test_parse_step_response_rejects_dormant_with_obs_and_active_without_obs() -> None:
    base_step = {
        "turn": 1,
        "worldDays": 365.0,
        "nextIntervalYears": 1.0,
        "season": 1,
        "seasonPhase": 0.25,
        "smoothCalendarActive": True,
        "cumulativeEpisodeYears": 1.0,
        "horizonTruncated": False,
        "fingerprint": "abc",
    }
    dormant_with_obs = {
        **base_step,
        "villages": [
            {
                "campId": 0,
                "parentCampId": -1,
                "isDormant": True,
                "episodeStart": False,
                "dtPrevYears": 1.0,
                "dtNextYears": 1.0,
                "isZeroTimeRetry": False,
                "executedAction": None,
                "observation": {"obs_core": [0.0]},
            }
        ],
    }
    with pytest.raises(BridgeProtocolError, match="observation=None"):
        parse_r6_step_response(dormant_with_obs)

    active_without_obs = {
        **base_step,
        "villages": [
            {
                "campId": 0,
                "parentCampId": -1,
                "isDormant": False,
                "episodeStart": False,
                "dtPrevYears": 1.0,
                "dtNextYears": 1.0,
                "isZeroTimeRetry": False,
                "executedAction": {},
                "observation": None,
            }
        ],
    }
    with pytest.raises(BridgeProtocolError, match="missing observation"):
        parse_r6_step_response(active_without_obs)
