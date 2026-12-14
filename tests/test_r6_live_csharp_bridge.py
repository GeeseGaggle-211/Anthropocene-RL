"""End-to-end live C# Model9Bridge <-> Python R6SimBridge integration tests (C4 gate)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from anthropocene_rl.r6.r6_action_codec import decode_executed_action_summary, encode_directive_v13
from anthropocene_rl.r6.r6_bridge import R6BridgeConfig, R6ResetOptions, R6SimBridge
from anthropocene_rl.r6.r6_contracts import (
    ACTIVITY_ROWS,
    BINARY_SLAB_MAGIC,
    CORE_WIDTH,
    R6_REASON_REGISTRY_DIGEST,
    R6_REGISTRY_DIGEST,
    ROLE_ROWS,
    SPECIALTY_ROWS,
)
from anthropocene_rl.r6.r6_memory import RecurrentStateTable
from anthropocene_rl.r6.r6_model import ElderActorV2, ElderTaskCriticV2, R6ModelConfig
from anthropocene_rl.r6.r6_privileged import (
    PRIVILEGED_LAYOUT_V2,
    assert_actor_batch_isolated,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_DLL = (
    REPO_ROOT
    / "integration"
    / "bin"
    / "Release"
    / "net8.0"
    / "Anthropocene.Model9Bridge.dll"
)

pytestmark = pytest.mark.skipif(
    not BRIDGE_DLL.is_file(),
    reason=f"Compiled C# Model9Bridge binary not found at {BRIDGE_DLL}",
)


def _idle_directive_v13() -> dict[str, Any]:
    spec = np.zeros(SPECIALTY_ROWS, dtype=np.float64)
    spec[0] = 1.0
    act = np.zeros((ROLE_ROWS, ACTIVITY_ROWS), dtype=np.float64)
    act[:, 0] = 1.0
    return encode_directive_v13(
        {
            "movement_mode": 0,  # stay (-1)
            "local_site_ptr": 0,
            "regional_ptr": 0,
            "fission_policy": 0,
            "immigration_policy": 0,
            "civic_focus": 0,
            "fish_home_percent": 0.70,
            "pasture_home_percent": 0.70,
            "subsistence_overuse_fish": False,
            "subsistence_overuse_pasture": False,
            "pasture_mode": 0,
            "pasture_destination_row": 0,
            "pasture_away_percent": 0.0,
            "pasture_accept_paid": False,
            "pasture_max_price": 0.0,
            "livestock_buy": False,
            "livestock_sell": False,
            "livestock_use_traction": False,
            "livestock_species_index": 3,
            "livestock_target_animals": 0.0,
            "livestock_max_sale_percent": 0.0,
            "livestock_min_price": 0.0,
            "livestock_max_price": 0.0,
            "livestock_savings_fraction": 0.0,
            "expedition_mode": 0,
            "expedition_site_row": 0,
            "expedition_max_crew_fraction": 0.0,
            "allow_scouting": False,
            "weir_target_row": 8,  # WEIR_TARGET_NONE -> -1
            "irrigation_target_row": 7,  # IRRIGATION_TARGET_NONE -> -1
            "protected_clothing_fraction": 0.0,
            "trade_gate": [2] * 7,
            "trade_value": [1.0] * 7,
            "trade_export_share": 0.0,
            "labor_specialty_allocation": spec,
            "labor_activity_allocation": act,
        }
    )


def _bridge_cfg(transport: str) -> R6BridgeConfig:
    return R6BridgeConfig(
        command=("dotnet", str(BRIDGE_DLL)),
        transport=transport,  # type: ignore[arg-type]
        opening_profile="AnnualLandFoodOpeningConfig",
        episode_horizon_years=500.0,
        include_privileged=True,
        cwd=REPO_ROOT,
        timeout_s=60.0,
    )


def test_live_csharp_bridge_schema_and_binary_vs_json_parity() -> None:
    """Verify exact Contract-14 handshake and bitwise binary-v1 == json tensor parity."""
    opts = R6ResetOptions(world_seed=17, extra_options={"players": 4, "openingTurns": 12})

    with R6SimBridge(_bridge_cfg("binary-v1")) as bin_bridge:
        hs_bin = bin_bridge.schema()
        assert hs_bin.transport == "binary-v1"
        assert hs_bin.binary_slab_magic == BINARY_SLAB_MAGIC
        assert hs_bin.registry_digest == R6_REGISTRY_DIGEST
        assert hs_bin.reason_registry_digest == R6_REASON_REGISTRY_DIGEST
        assert hs_bin.core_width == CORE_WIDTH
        assert hs_bin.privileged_schema == 2
        assert hs_bin.row_schema == 2
        bin_reset = bin_bridge.reset(opts)

        bin_steps = [bin_reset]
        for _ in range(2):
            directives = {cid: _idle_directive_v13() for cid in bin_steps[-1].active_camp_ids}
            bin_steps.append(bin_bridge.step_labor(directives))

    with R6SimBridge(_bridge_cfg("json")) as json_bridge:
        hs_json = json_bridge.schema()
        assert hs_json.transport == "json"
        assert hs_json.registry_digest == R6_REGISTRY_DIGEST
        json_reset = json_bridge.reset(opts)

        json_steps = [json_reset]
        for _ in range(2):
            directives = {cid: _idle_directive_v13() for cid in json_steps[-1].active_camp_ids}
            json_steps.append(json_bridge.step_labor(directives))

    assert len(bin_steps[0].active_villages) > 0
    for step_idx, (b_step, j_step) in enumerate(zip(bin_steps, json_steps, strict=True)):
        assert b_step.fingerprint == j_step.fingerprint, f"fingerprint mismatch at step {step_idx}"
        assert b_step.world_days == j_step.world_days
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
                assert np.array_equal(b_obs[k], j_obs[k]), f"obs[{k}] mismatch at step {step_idx}"
            b_priv = b_step.privileged[cid]
            j_priv = j_step.privileged[cid]
            assert set(b_priv.keys()) == set(j_priv.keys())
            for fam in PRIVILEGED_LAYOUT_V2.families:
                key = f"privileged__{fam.name}"
                assert b_priv[key].shape == (fam.rows, fam.width)
                assert np.array_equal(b_priv[key], j_priv[key]), f"priv[{key}] mismatch"


def test_live_csharp_bridge_policy_forward_retry_and_fork_restore() -> None:
    """Run real ElderActorV2 + ElderTaskCriticV2 forward, retry, step_labor, and fork/restore."""
    opts = R6ResetOptions(world_seed=17, extra_options={"players": 4, "openingTurns": 12})
    cfg = R6ModelConfig()
    actor = ElderActorV2(cfg).eval()
    critic = ElderTaskCriticV2(cfg).eval()

    with R6SimBridge(_bridge_cfg("binary-v1")) as bridge:
        bridge.schema()
        reset = bridge.reset(opts)
        assert len(reset.active_camp_ids) > 0
        assert reset.smooth_calendar_active is True

        # 1. Run real ElderActorV2 + ElderTaskCriticV2 forward passes on live C# binary-v1 tensors
        cid0 = min(reset.active_camp_ids)
        obs_np = reset.active_villages[cid0].observation
        priv_np = reset.privileged[cid0]
        assert obs_np is not None
        obs_t: dict[str, torch.Tensor] = {}
        for k, v in obs_np.items():
            t = torch.from_numpy(v).unsqueeze(0)
            obs_t[k] = t.to(torch.bool) if (k.endswith("_present") or k.endswith("_mask")) else t
        critic_obs_t = dict(obs_t)
        for k, v in priv_np.items():
            t = torch.from_numpy(v).unsqueeze(0)
            critic_obs_t[k] = t.to(torch.bool) if k.endswith("_present") else t
        with torch.no_grad():
            actor_out = actor.forward_step(
                obs_t,
                dt_prev=0.0,
                dt_next=reset.next_interval_years,
                season_phase=reset.season_phase,
            )
            critic_out = critic.forward_step(
                critic_obs_t,
                dt_prev=0.0,
                dt_next=reset.next_interval_years,
                season_phase=reset.season_phase,
            )
        assert torch.isfinite(actor_out[0]).all()
        assert torch.isfinite(actor_out[1]).all()
        assert torch.isfinite(critic_out.qol_logits).all()
        assert torch.isfinite(critic_out.pop_logits).all()
        assert torch.isfinite(critic_out.h_next).all()

        # 2. Zero-time retry validation on intentionally malformed specialty sum
        bad_dir = _idle_directive_v13()
        bad_dir["laborSpecialtyAllocation"] = [0.25] + [0.0] * (SPECIALTY_ROWS - 1)
        retry_resp = bridge.validate_labor({cid0: bad_dir})
        assert retry_resp.fingerprint == reset.fingerprint
        assert retry_resp.world_days == reset.world_days
        assert retry_resp.active_villages[cid0].is_zero_time_retry is True
        assert retry_resp.active_villages[cid0].dt_prev_years == 0.0
        retry_spec = retry_resp.active_villages[cid0].observation["specialties"]
        assert float(retry_spec[0, 26]) == 1.0  # is_retry
        assert float(retry_spec[0, 32]) == 1.0  # specialty-sum flag

        # 3. Fork + RecurrentStateTable pairing + restore parity
        table = RecurrentStateTable()
        for cid in reset.active_camp_ids:
            table.reset_camp(world_seed=17, branch_id="main", camp_id=cid)
        fork = bridge.fork_with_memory(table, world_seed=17, branch_id="main")
        assert len(fork.fork_digest) == 64

        directives_a = {cid: _idle_directive_v13() for cid in reset.active_camp_ids}
        step_a = bridge.step_labor(directives_a)
        assert step_a.turn == reset.turn + 1
        assert step_a.world_days > reset.world_days
        exec_act = step_a.active_villages[cid0].executed_action
        assert exec_act is not None
        summary = decode_executed_action_summary(exec_act)
        assert summary.shape == (64,) or len(summary) > 0

        # Restore back to fork (verifies exact fork_digest & camp-set parity) and replay!
        bridge.restore_with_memory(table, fork, branch_id="branch-1")
        step_b = bridge.step_labor(directives_a)
        assert step_b.fingerprint == step_a.fingerprint
        assert step_b.world_days == step_a.world_days
