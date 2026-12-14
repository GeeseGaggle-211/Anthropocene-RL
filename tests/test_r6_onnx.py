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
    onnx_actor_input_names,
    onnx_actor_output_names,
    verify_onnx_rollout_parity,
)
from anthropocene_rl.r6.r6_contracts import ACTOR_WIRE_SETS
from anthropocene_rl.r6.r6_memory import apply_semigroup_decay
from anthropocene_rl.r6.r6_model import ElderActorV2, R6ModelConfig


def test_export_r6_actor_onnx_and_50_turn_variable_dt_parity(tmp_path: Path) -> None:
    # Default R6ModelConfig is Option C1 (episodic_window=16).
    assert onnx_actor_input_names(16) == ONNX_ACTOR_INPUT_NAMES
    assert onnx_actor_output_names(16) == ONNX_ACTOR_OUTPUT_NAMES
    assert ONNX_ACTOR_INPUT_NAMES[-2:] == ("episodic_buf", "episodic_valid")
    assert ONNX_ACTOR_OUTPUT_NAMES[-2:] == ("episodic_buf_next", "episodic_valid_next")

    torch.manual_seed(7)
    actor = ElderActorV2(R6ModelConfig()).eval()
    assert actor.config.episodic_window == 16
    onnx_path = tmp_path / "elder_actor_v2_c1.onnx"

    manifest = export_r6_actor_onnx(actor, onnx_path, opset_version=17)
    assert onnx_path.is_file()
    assert manifest["opset_version"] == 17
    assert manifest["episodic_window"] == 16
    assert manifest["input_names"] == list(ONNX_ACTOR_INPUT_NAMES)
    assert manifest["output_names"] == list(ONNX_ACTOR_OUTPUT_NAMES)
    assert "episodic_buf" in manifest["active_input_names"]
    assert "episodic_valid" in manifest["active_input_names"]
    assert len(manifest["sha256"]) == 64
    assert manifest["file_bytes"] == onnx_path.stat().st_size
    assert manifest["model_config"] == actor.config.to_dict()

    # Independent onnx.checker verification.
    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)

    # Full 50-turn variable-dt SmoothCalendar parity gate (20y -> 5y -> 1y -> 0.25y,
    # dormant turns, episode reset, all-masked entity turn, and initial all-False episodic_valid).
    report = verify_onnx_rollout_parity(
        actor,
        onnx_path,
        num_turns=50,
        seed=13,
        batch_size=1,
        max_abs_tol=1e-4,
        include_all_masked_turn=True,
    )
    print(
        f"[ONNX C1 W=16 B=1 50t] max_abs_diff={report['max_abs_diff']:.3e} "
        f"h_next={report['h_next_max_abs_diff']:.3e} "
        f"ep_buf={report['episodic_buf_next_max_abs_diff']:.3e} "
        f"ep_valid_exact={report['episodic_valid_next_exact_match']} "
        f"worst={report['worst_output']}@{report['worst_turn']}"
    )
    assert report["passed"] is True
    assert report["episodic_window"] == 16
    assert report["num_turns"] == 50
    assert report["dormant_turns"] >= 2
    assert report["reset_turns"] >= 2
    assert report["all_masked_turn"] == 49
    assert report["max_abs_diff"] < 1e-4
    assert report["h_next_max_abs_diff"] < 1e-4
    assert report["episodic_buf_next_max_abs_diff"] < 1e-4
    assert report["episodic_valid_next_exact_match"] is True

    # Dynamic batch size (B=3) multi-turn parity check against the SAME exported Option C1 graph.
    report_b3 = verify_onnx_rollout_parity(
        actor,
        onnx_path,
        num_turns=10,
        seed=29,
        batch_size=3,
        max_abs_tol=1e-4,
        include_all_masked_turn=True,
    )
    assert report_b3["passed"] is True
    assert report_b3["max_abs_diff"] < 1e-4
    assert report_b3["episodic_buf_next_max_abs_diff"] < 1e-4
    assert report_b3["episodic_valid_next_exact_match"] is True


def test_export_option_a1_backward_compatible_and_50_turn_parity(tmp_path: Path) -> None:
    torch.manual_seed(23)
    actor_a1 = ElderActorV2(R6ModelConfig(episodic_window=0)).eval()
    onnx_path = tmp_path / "elder_actor_v2_a1.onnx"

    a1_in = onnx_actor_input_names(0)
    a1_out = onnx_actor_output_names(0)
    assert "episodic_buf" not in a1_in and "episodic_valid" not in a1_in
    assert "episodic_buf_next" not in a1_out and "episodic_valid_next" not in a1_out

    manifest = export_r6_actor_onnx(actor_a1, onnx_path, opset_version=17)
    assert manifest["episodic_window"] == 0
    assert manifest["input_names"] == list(a1_in)
    assert manifest["output_names"] == list(a1_out)

    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)

    report = verify_onnx_rollout_parity(
        actor_a1,
        onnx_path,
        num_turns=50,
        seed=17,
        batch_size=1,
        max_abs_tol=1e-4,
        include_all_masked_turn=True,
    )
    print(
        f"[ONNX A1 W=0  B=1 50t] max_abs_diff={report['max_abs_diff']:.3e} "
        f"h_next={report['h_next_max_abs_diff']:.3e} "
        f"worst={report['worst_output']}@{report['worst_turn']}"
    )
    assert report["passed"] is True
    assert report["episodic_window"] == 0
    assert report["max_abs_diff"] < 1e-4
    assert report["h_next_max_abs_diff"] < 1e-4

    report_b3 = verify_onnx_rollout_parity(
        actor_a1,
        onnx_path,
        num_turns=10,
        seed=31,
        batch_size=3,
        max_abs_tol=1e-4,
        include_all_masked_turn=True,
    )
    assert report_b3["passed"] is True
    assert report_b3["max_abs_diff"] < 1e-4


def test_wrapper_matches_actor_forward_step_and_dormant_semigroup_decay() -> None:
    torch.manual_seed(11)
    actor = ElderActorV2(R6ModelConfig()).eval()
    wrapper = R6OnnxActorStepWrapper(actor).eval()

    flat_active = make_dummy_onnx_actor_inputs(
        batch_size=2,
        gru_dim=actor.config.gru_dim,
        episodic_window=actor.config.episodic_window,
        seed=3,
        dt_prev=5.0,
        dt_next=1.0,
        season_phase=0.25,
        is_dormant=False,
        episode_start=False,
    )
    inputs_map = dict(zip(wrapper.input_names, flat_active, strict=True))
    obs: dict[str, torch.Tensor] = {"village_core": inputs_map["core"]}
    for spec in ACTOR_WIRE_SETS:
        obs[spec.name] = inputs_map[spec.name]
        obs[f"{spec.name}_present"] = inputs_map[f"{spec.name}_present"]

    with torch.no_grad():
        wrap_outs = wrapper(*flat_active)
        _, h_ref, _, _, _, _, ep_buf_ref, ep_val_ref = actor.forward_step(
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
            episodic_memory=inputs_map["episodic_buf"],
            episodic_valid_mask=inputs_map["episodic_valid"],
            return_episodic_next=True,
        )
    h_wrap = wrap_outs[wrapper.output_names.index("h_next")]
    ep_buf_wrap = wrap_outs[wrapper.output_names.index("episodic_buf_next")]
    ep_val_wrap = wrap_outs[wrapper.output_names.index("episodic_valid_next")]
    assert ep_buf_ref is not None and ep_val_ref is not None
    assert torch.allclose(h_wrap, h_ref, atol=1e-6)
    assert torch.allclose(ep_buf_wrap, ep_buf_ref, atol=1e-6)
    assert torch.equal(ep_val_wrap, ep_val_ref)

    # Dormant step: exact semigroup decay on h_next AND episodic ring buffer stays frozen bitwise!
    flat_dormant = make_dummy_onnx_actor_inputs(
        batch_size=2,
        gru_dim=actor.config.gru_dim,
        episodic_window=actor.config.episodic_window,
        seed=4,
        dt_prev=10.0,
        dt_next=5.0,
        is_dormant=True,
        episode_start=False,
    )
    dormant_map = dict(zip(wrapper.input_names, flat_dormant, strict=True))
    assert actor.gru is not None
    expected_dormant = apply_semigroup_decay(
        dormant_map["h_prev"], actor.gru.decay_rates().detach(), 10.0
    )
    with torch.no_grad():
        dormant_outs = wrapper(*flat_dormant)
    h_dormant = dormant_outs[wrapper.output_names.index("h_next")]
    ep_buf_dorm = dormant_outs[wrapper.output_names.index("episodic_buf_next")]
    ep_val_dorm = dormant_outs[wrapper.output_names.index("episodic_valid_next")]
    assert torch.allclose(h_dormant, expected_dormant, atol=1e-6)
    assert torch.equal(ep_buf_dorm, dormant_map["episodic_buf"])
    assert torch.equal(ep_val_dorm, dormant_map["episodic_valid"])

    # episode_start=True resets episodic_buf/valid BEFORE attending and pushes only h_next at W-1.
    flat_reset = make_dummy_onnx_actor_inputs(
        batch_size=2,
        gru_dim=actor.config.gru_dim,
        episodic_window=actor.config.episodic_window,
        seed=5,
        dt_prev=0.0,
        dt_next=20.0,
        is_dormant=False,
        episode_start=True,
    )
    flat_reset_zeroed = list(flat_reset)
    ep_b_idx = wrapper.input_names.index("episodic_buf")
    ep_v_idx = wrapper.input_names.index("episodic_valid")
    flat_reset_zeroed[ep_b_idx] = torch.zeros_like(flat_reset[ep_b_idx])
    flat_reset_zeroed[ep_v_idx] = torch.zeros_like(flat_reset[ep_v_idx])
    with torch.no_grad():
        reset_outs = wrapper(*flat_reset)
        reset_zero_outs = wrapper(*flat_reset_zeroed)
    for r_t, z_t in zip(reset_outs, reset_zero_outs, strict=True):
        assert torch.equal(r_t, z_t)
    h_rst = reset_outs[wrapper.output_names.index("h_next")]
    ep_buf_rst = reset_outs[wrapper.output_names.index("episodic_buf_next")]
    ep_val_rst = reset_outs[wrapper.output_names.index("episodic_valid_next")]
    assert torch.count_nonzero(ep_buf_rst[:, :-1, :]).item() == 0
    assert torch.equal(ep_buf_rst[:, -1, :], h_rst)
    assert not bool(ep_val_rst[:, :-1].any().item())
    assert bool(ep_val_rst[:, -1].all().item())


def test_export_facade_and_stateless_zero_mask_safety(tmp_path: Path) -> None:
    torch.manual_seed(19)
    cfg = R6ModelConfig(use_gru=False, episodic_window=0, autoregressive=False)
    actor = ElderActorV2(cfg).eval()
    onnx_path = tmp_path / "stateless_actor.onnx"

    manifest = export_onnx(actor, onnx_path)
    assert manifest["model_config"]["use_gru"] is False
    assert manifest["model_config"]["episodic_window"] == 0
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
    with pytest.raises(ValueError, match="episodic_window"):
        onnx_actor_input_names(-1)
    with pytest.raises(ValueError, match="episodic_window"):
        onnx_actor_output_names(-1)
