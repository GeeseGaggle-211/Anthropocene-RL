"""M5 stateful ONNX export, checker validation, and 50-turn variable-dt parity tests."""

from __future__ import annotations

from pathlib import Path

import onnx
import pytest
import torch

from anthropocene_rl.export.onnx import (
    ONNX_ACTOR_INPUT_NAMES,
    ONNX_ACTOR_OUTPUT_NAMES,
    R6OnnxActorStepWrapper,
    export_actor,
    export_onnx,
    export_r6_actor_onnx,
    make_dummy_onnx_actor_inputs,
    verify_onnx_rollout_parity,
)
from anthropocene_rl.r6.r6_contracts import ACTOR_WIRE_SETS
from anthropocene_rl.r6.r6_memory import apply_semigroup_decay
from anthropocene_rl.r6.r6_model import ElderActorV2, R6ModelConfig


def test_export_r6_actor_onnx_and_50_turn_variable_dt_parity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    actor = ElderActorV2(R6ModelConfig()).eval()
    onnx_path = tmp_path / "elder_actor_v2.onnx"

    manifest = export_r6_actor_onnx(actor, onnx_path, opset_version=17)
    assert onnx_path.is_file()
    assert manifest["opset_version"] == 17
    assert manifest["input_names"] == list(ONNX_ACTOR_INPUT_NAMES)
    assert manifest["output_names"] == list(ONNX_ACTOR_OUTPUT_NAMES)
    assert len(manifest["sha256"]) == 64
    assert manifest["file_bytes"] == onnx_path.stat().st_size
    assert manifest["model_config"] == actor.config.to_dict()

    # Independent onnx.checker verification.
    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)

    # Full 50-turn variable-dt SmoothCalendar parity gate (20y -> 5y -> 1y -> 0.25y,
    # dormant turns, episode reset, and an all-masked entity turn).
    report = verify_onnx_rollout_parity(
        actor,
        onnx_path,
        num_turns=50,
        seed=13,
        batch_size=1,
        max_abs_tol=1e-4,
        include_all_masked_turn=True,
    )
    assert report["passed"] is True
    assert report["num_turns"] == 50
    assert report["dormant_turns"] >= 2
    assert report["reset_turns"] >= 2
    assert report["all_masked_turn"] == 49
    assert report["max_abs_diff"] < 1e-4
    assert report["h_next_max_abs_diff"] < 1e-4

    # Dynamic batch size (B=2) multi-turn parity check against the same exported graph.
    report_b2 = verify_onnx_rollout_parity(
        actor,
        onnx_path,
        num_turns=10,
        seed=29,
        batch_size=2,
        max_abs_tol=1e-4,
        include_all_masked_turn=True,
    )
    assert report_b2["passed"] is True
    assert report_b2["max_abs_diff"] < 1e-4


def test_wrapper_matches_actor_forward_step_and_dormant_semigroup_decay() -> None:
    torch.manual_seed(11)
    actor = ElderActorV2(R6ModelConfig()).eval()
    wrapper = R6OnnxActorStepWrapper(actor).eval()

    flat_active = make_dummy_onnx_actor_inputs(
        batch_size=2,
        gru_dim=actor.config.gru_dim,
        seed=3,
        dt_prev=5.0,
        dt_next=1.0,
        season_phase=0.25,
        is_dormant=False,
        episode_start=False,
    )
    inputs_map = dict(zip(ONNX_ACTOR_INPUT_NAMES, flat_active, strict=True))
    obs: dict[str, torch.Tensor] = {"village_core": inputs_map["core"]}
    for spec in ACTOR_WIRE_SETS:
        obs[spec.name] = inputs_map[spec.name]
        obs[f"{spec.name}_present"] = inputs_map[f"{spec.name}_present"]

    with torch.no_grad():
        wrap_outs = wrapper(*flat_active)
        _, h_ref, _, _, _, _ = actor.forward_step(
            obs,
            h_prev=inputs_map["h_prev"],
            prev_executed_action=inputs_map["prev_executed_action"],
            prev_feedback=inputs_map["prev_feedback"],
            dt_prev=inputs_map["dt_prev"],
            dt_next=inputs_map["dt_next"],
            season_phase=inputs_map["season_phase"],
            personality=inputs_map["personality"],
            episode_start=inputs_map["episode_start"],
            is_dormant=inputs_map["is_dormant"],
        )
    h_wrap = wrap_outs[ONNX_ACTOR_OUTPUT_NAMES.index("h_next")]
    assert torch.allclose(h_wrap, h_ref, atol=1e-6)

    # Dormant step applies exact semigroup exponential decay h_next = exp(-lambda * dt) * h_prev.
    flat_dormant = make_dummy_onnx_actor_inputs(
        batch_size=2,
        gru_dim=actor.config.gru_dim,
        seed=4,
        dt_prev=10.0,
        dt_next=5.0,
        is_dormant=True,
        episode_start=False,
    )
    dormant_map = dict(zip(ONNX_ACTOR_INPUT_NAMES, flat_dormant, strict=True))
    assert actor.gru is not None
    expected_dormant = apply_semigroup_decay(
        dormant_map["h_prev"], actor.gru.decay_rates().detach(), 10.0
    )
    with torch.no_grad():
        dormant_outs = wrapper(*flat_dormant)
    h_dormant = dormant_outs[ONNX_ACTOR_OUTPUT_NAMES.index("h_next")]
    assert torch.allclose(h_dormant, expected_dormant, atol=1e-6)


def test_export_facade_and_stateless_zero_mask_safety(tmp_path: Path) -> None:
    torch.manual_seed(19)
    cfg = R6ModelConfig(use_gru=False, autoregressive=False)
    actor = ElderActorV2(cfg).eval()
    onnx_path = tmp_path / "stateless_actor.onnx"

    manifest = export_onnx(actor, onnx_path)
    assert manifest["model_config"]["use_gru"] is False
    assert manifest["model_config"]["autoregressive"] is False

    # Backward-compatible export_actor delegates cleanly too.
    onnx_path_2 = tmp_path / "stateless_actor_2.onnx"
    manifest_2 = export_actor(actor, onnx_path_2)
    assert manifest_2["sha256"] == manifest["sha256"]

    # Verify parity even when every entity set is all-masked on turn 1.
    report = verify_onnx_rollout_parity(
        actor,
        onnx_path,
        num_turns=4,
        seed=5,
        max_abs_tol=1e-4,
        include_all_masked_turn=True,
    )
    assert report["passed"] is True
    assert report["h_next_max_abs_diff"] == 0.0

    # Fail-closed checks.
    with pytest.raises(TypeError, match="ElderActorV2"):
        export_onnx(torch.nn.Linear(4, 4), tmp_path / "bad.onnx")
    with pytest.raises(ValueError, match="requires both"):
        export_actor()
    with pytest.raises(ValueError, match="contract_mode='r6'"):
        R6OnnxActorStepWrapper(ElderActorV2(R6ModelConfig(contract_mode="r5_compat")))
    with pytest.raises(ValueError, match="episodic_window=0"):
        R6OnnxActorStepWrapper(ElderActorV2(R6ModelConfig(episodic_window=16)))
