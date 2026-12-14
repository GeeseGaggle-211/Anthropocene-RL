"""M5 stateful ONNX export and 50-turn variable-dt parity gate for ``ElderActorV2``.

Provides:
- :class:`R6OnnxActorStepWrapper`: pure fixed-shape functional wrapper around
  :class:`ElderActorV2` mapping padded Contract-14 / Schema-33 entity tensors +
  ``h_prev`` + ``is_dormant`` + ``episode_start`` directly to Action Schema 13
  distribution parameters and ``h_next`` using pure ONNX-safe tensor ops (zero
  ``torch.distributions``, zero Python data-dependent branches).
- :func:`export_r6_actor_onnx`: exports :class:`R6OnnxActorStepWrapper` with
  dynamic batch axis, validates via ``onnx.checker.check_model``, and emits a
  SHA-256 manifest.
- :func:`verify_onnx_rollout_parity`: executes a 50-turn variable-``dt``
  ``SmoothCalendar`` rollout (``20y -> 5y -> 1y -> 0.25y`` with dormant decay
  turns, episode reset, and all-masked entity sets) side-by-side in PyTorch
  ``float32`` and ``onnxruntime.InferenceSession`` (``CPUExecutionProvider``),
  asserting ``max_abs_diff < max_abs_tol`` (default ``1e-4``) across every
  action output AND ``h_next``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from .r6_action_codec import (
    BINARY_TOGGLE_HEADS,
    EXPEDITION_MODE_TARGET,
    IRRIGATION_TARGET_NONE,
    MOVEMENT_MODE_LOCAL_SITE,
    MOVEMENT_MODE_REGIONAL_INTENT,
    PASTURE_MODE_DESTINATION,
    PASTURE_MODE_HOME,
    WEIR_TARGET_NONE,
    beta_concentration_from_logits,
)
from .r6_contracts import (
    ACTIVITY_FEATURE_WIDTH,
    ACTIVITY_ROWS,
    ACTOR_WIRE_SETS,
    CORE_WIDTH,
    LIVESTOCK_SPECIES_ROWS,
    RESOURCE_ROWS,
    ROLE_ROWS,
    TRADE_GATE_IDS,
    TRADE_GROUP_ROWS,
)
from .r6_memory import DEFAULT_PREV_ACTION_DIM, DEFAULT_PREV_FEEDBACK_DIM
from .r6_model import PERSONALITY_DIM, ElderActorV2

DEFAULT_ONNX_OPSET: Final[int] = 17
DEFAULT_ONNX_PARITY_TOL: Final[float] = 1e-4
_ONNX_MASK_FILL: Final[float] = -1.0e9

_STAGE1_CAT_NAMES: Final[tuple[str, ...]] = (
    "movement_mode",
    "fission_policy",
    "immigration_policy",
    "civic_focus",
    "pasture_mode",
    "expedition_mode",
)

_STAGE2_POINTER_ORDER: Final[tuple[tuple[str, str, bool], ...]] = (
    ("local_site_ptr", "local_sites", False),
    ("regional_ptr", "regional_prospects", False),
    ("weir_target_row", "fishing_grounds", True),
    ("irrigation_target_row", "irrigation_candidates", True),
    ("pasture_destination_row", "pasture_candidates", False),
    ("expedition_site_row", "expedition_sites", False),
)


def onnx_actor_input_names() -> tuple[str, ...]:
    """Ordered canonical ONNX input tensor names for ``R6OnnxActorStepWrapper``."""
    names: list[str] = ["core"]
    for spec in ACTOR_WIRE_SETS:
        names.append(spec.name)
        names.append(f"{spec.name}_present")
    names.extend(
        (
            "prev_executed_action",
            "prev_feedback",
            "dt_prev",
            "dt_next",
            "season_phase",
            "personality",
            "h_prev",
            "is_dormant",
            "episode_start",
        )
    )
    return tuple(names)


ONNX_ACTOR_INPUT_NAMES: Final[tuple[str, ...]] = onnx_actor_input_names()

ONNX_ACTOR_OUTPUT_NAMES: Final[tuple[str, ...]] = (
    # Stage 1
    "movement_mode_logits",
    "fission_policy_logits",
    "immigration_policy_logits",
    "civic_focus_logits",
    "pasture_mode_logits",
    "expedition_mode_logits",
    "binary_toggle_logits",
    # Stage 2
    "local_site_ptr_logits",
    "regional_ptr_logits",
    "weir_target_row_logits",
    "irrigation_target_row_logits",
    "pasture_destination_row_logits",
    "expedition_site_row_logits",
    "livestock_species_logits",
    "trade_gate_logits",
    # Stage 3
    "specialty_mu",
    "specialty_log_std",
    # Stage 4
    "activity_mu",
    "activity_log_std",
    "trade_value_mean",
    "trade_value_log_std",
    "beta_alpha",
    "beta_beta",
    "log_gaussian_mean",
    "log_gaussian_log_std",
    # Recurrent state
    "h_next",
)


def _onnx_masked_argmax(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """ONNX-safe masked argmax returning index 0 cleanly when a row is all-False."""
    has_any = legal_mask.any(dim=-1, keepdim=True)
    safe_mask = legal_mask | (~has_any)
    masked = torch.where(safe_mask, logits, torch.full_like(logits, _ONNX_MASK_FILL))
    chosen = masked.argmax(dim=-1)
    return torch.where(has_any.squeeze(-1), chosen, torch.zeros_like(chosen))


def _onnx_masked_softmax(latent: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """ONNX-safe zero-reference masked softmax returning exact 0.0 when all-False."""
    has_any = legal_mask.any(dim=-1, keepdim=True)
    safe_mask = legal_mask | (~has_any)
    zero_first = torch.zeros_like(latent[:, :1])
    zero_ref = torch.cat((zero_first, latent[:, 1:]), dim=-1)
    masked = torch.where(safe_mask, zero_ref, torch.full_like(zero_ref, _ONNX_MASK_FILL))
    probs = torch.softmax(masked, dim=-1)
    return torch.where(legal_mask & has_any, probs, torch.zeros_like(probs))


class R6OnnxActorStepWrapper(nn.Module):
    """Fixed-shape, ONNX-safe single-step functional wrapper around :class:`ElderActorV2`.

    Accepts flat fixed-capacity padded entity tensors (``core[B, 138]``, Sets
    0..15 features & presence masks, ``prev_executed_action[B, 64]``,
    ``prev_feedback[B, 24]``, ``dt_prev[B]``, ``dt_next[B]``, ``season_phase[B]``,
    ``personality[B, 2]``, ``h_prev[B, gru_dim]``, ``is_dormant[B]``,
    ``episode_start[B]``) and returns a flat tuple matching
    :data:`ONNX_ACTOR_OUTPUT_NAMES`.
    """

    def __init__(self, actor: ElderActorV2) -> None:
        super().__init__()
        if actor.config.contract_mode != "r6":
            raise ValueError(
                f"R6OnnxActorStepWrapper requires contract_mode='r6', "
                f"got {actor.config.contract_mode!r}"
            )
        if actor.config.episodic_window != 0:
            raise ValueError(
                "R6OnnxActorStepWrapper exports Option A1 (episodic_window=0); "
                f"got episodic_window={actor.config.episodic_window}"
            )
        self.actor = actor

    def _build_stage2_context_onnx(
        self,
        s_t: torch.Tensor,
        c1: torch.Tensor,
        stage2_vals: Mapping[str, torch.Tensor],
        ptr_active_masks: Mapping[str, torch.Tensor],
        species_active: torch.Tensor,
        trade_group_present: torch.Tensor,
        ptr_entities: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Exact ONNX-safe mirror of ``ElderActionDecoderV2._build_c2``."""
        heads = self.actor.heads
        if not heads.autoregressive:
            return s_t

        d_model = heads.d_model
        selected_sum = torch.zeros_like(s_t[:, :d_model])
        for p_idx, (head_name, _, has_none) in enumerate(_STAGE2_POINTER_ORDER):
            ent = ptr_entities[head_name]  # [B, M, d_model]
            m_slots = ent.shape[1]
            chosen = stage2_vals[head_name].to(dtype=torch.int64)
            active = ptr_active_masks[head_name]
            if has_none:
                none_idx = (
                    WEIR_TARGET_NONE
                    if head_name == "weir_target_row"
                    else IRRIGATION_TARGET_NONE
                )
                active = active & (chosen != none_idx)
            safe_idx = chosen.clamp(0, m_slots - 1)
            one_hot_sel = F.one_hot(safe_idx, num_classes=m_slots).to(dtype=ent.dtype)
            # Matmul selection avoids Gather/Expand dynamic-shape quirks across ONNX opsets.
            gathered = torch.bmm(one_hot_sel.unsqueeze(1), ent).squeeze(1)
            gathered = torch.where(active.unsqueeze(-1), gathered, torch.zeros_like(gathered))
            selected_sum = selected_sum + heads.ptr_fuse_gates[p_idx].unsqueeze(0) * gathered

        species_idx = stage2_vals["livestock_species_index"].to(dtype=torch.int64)
        species_oh = F.one_hot(
            species_idx.clamp(0, LIVESTOCK_SPECIES_ROWS - 1),
            num_classes=LIVESTOCK_SPECIES_ROWS,
        ).to(dtype=torch.float32)
        species_oh = torch.where(
            species_active.unsqueeze(-1), species_oh, torch.zeros_like(species_oh)
        )

        gate_count = len(TRADE_GATE_IDS)
        gate_oh = F.one_hot(
            stage2_vals["trade_gate"].to(dtype=torch.int64).clamp(0, gate_count - 1),
            num_classes=gate_count,
        ).to(dtype=torch.float32)
        gate_oh = torch.where(
            trade_group_present.unsqueeze(-1), gate_oh, torch.zeros_like(gate_oh)
        ).reshape(-1, TRADE_GROUP_ROWS * gate_count)

        fused = heads.s2_fuse(torch.cat((selected_sum, species_oh, gate_oh), dim=-1))
        out: torch.Tensor = heads.c2_norm(c1 + fused)
        return out

    def forward(self, *flat_inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Pure functional single-step forward over flat padded ONNX inputs."""
        if len(flat_inputs) != len(ONNX_ACTOR_INPUT_NAMES):
            raise ValueError(
                f"expected {len(ONNX_ACTOR_INPUT_NAMES)} flat ONNX inputs, got {len(flat_inputs)}"
            )
        inputs = dict(zip(ONNX_ACTOR_INPUT_NAMES, flat_inputs, strict=True))

        # Join wire Set 4 commodities[B, 23, 10] onto Set 15c labor_resources[B, 28, 10] +
        # 6 zero history cols using pure pad+cat (ONNX dynamic-batch safe, exact parity with
        # ElderObservationEncoderV2._get_joined_resources).
        labor_res = inputs["labor_resources"].to(dtype=torch.float32)
        labor_res_present = inputs["labor_resources_present"].to(dtype=torch.bool)
        commodities = inputs["commodities"].to(dtype=torch.float32)
        pad_rows = RESOURCE_ROWS - commodities.shape[1]
        comm_padded = F.pad(commodities, (0, 0, 0, pad_rows))
        hist_zeros = torch.zeros_like(labor_res[:, :, :6])
        resources_commodities = torch.cat((labor_res, comm_padded, hist_zeros), dim=-1)

        obs: dict[str, torch.Tensor] = {
            "village_core": inputs["core"].to(dtype=torch.float32),
            "resources_commodities": resources_commodities,
            "resources_commodities_present": labor_res_present,
            "activities": inputs["activities"].to(dtype=torch.float32),
            "activities_present": inputs["activities_present"].to(dtype=torch.bool),
        }
        for spec in ACTOR_WIRE_SETS:
            if spec.name in ("commodities", "labor_resources", "activities"):
                continue
            obs[spec.name] = inputs[spec.name].to(dtype=torch.float32)
            obs[f"{spec.name}_present"] = inputs[f"{spec.name}_present"].to(dtype=torch.bool)

        s_t, h_next, mod_families, mod_activities, _, _ = self.actor.forward_step(
            obs,
            h_prev=inputs["h_prev"].to(dtype=torch.float32),
            prev_executed_action=inputs["prev_executed_action"].to(dtype=torch.float32),
            prev_feedback=inputs["prev_feedback"].to(dtype=torch.float32),
            dt_prev=inputs["dt_prev"].to(dtype=torch.float32),
            dt_next=inputs["dt_next"].to(dtype=torch.float32),
            season_phase=inputs["season_phase"].to(dtype=torch.float32),
            personality=inputs["personality"].to(dtype=torch.float32),
            episode_start=inputs["episode_start"].to(dtype=torch.bool),
            is_dormant=inputs["is_dormant"].to(dtype=torch.bool),
            is_zero_time_retry=False,
            action_history_dropout=0.0,
            return_telemetry=False,
        )

        heads = self.actor.heads

        # --- Stage 1 ---
        cat_logits, toggle_logits = heads._stage1_logits(s_t)
        toggle_stack = torch.stack(
            [toggle_logits[name] for name in BINARY_TOGGLE_HEADS], dim=-1
        )  # [B, 7]

        local_any = obs["local_sites_present"].any(dim=-1)
        regional_any = obs["regional_prospects_present"].any(dim=-1)
        always_true = torch.ones_like(local_any)
        move_legal = torch.stack((always_true, local_any, regional_any, always_true), dim=-1)

        s1_vals: dict[str, torch.Tensor] = {
            "movement_mode": _onnx_masked_argmax(cat_logits["movement_mode"], move_legal),
            "fission_policy": cat_logits["fission_policy"].argmax(dim=-1),
            "immigration_policy": cat_logits["immigration_policy"].argmax(dim=-1),
            "civic_focus": cat_logits["civic_focus"].argmax(dim=-1),
            "pasture_mode": cat_logits["pasture_mode"].argmax(dim=-1),
            "expedition_mode": cat_logits["expedition_mode"].argmax(dim=-1),
        }
        pasture_non_home = s1_vals["pasture_mode"] != PASTURE_MODE_HOME
        for name in BINARY_TOGGLE_HEADS:
            val_t = (toggle_logits[name] >= 0.0).to(dtype=torch.float32)
            if name == "pasture_accept_paid":
                val_t = torch.where(pasture_non_home, val_t, torch.zeros_like(val_t))
            s1_vals[name] = val_t

        c1 = heads._build_c1(s_t, s1_vals)

        # --- Stage 2 ---
        ptr_logits, species_logits, trade_gate_logits, ptr_entities = heads._stage2_logits(
            c1, mod_families
        )

        local_active = (s1_vals["movement_mode"] == MOVEMENT_MODE_LOCAL_SITE) & local_any
        regional_active = (s1_vals["movement_mode"] == MOVEMENT_MODE_REGIONAL_INTENT) & regional_any
        weir_base = obs["fishing_grounds_present"]
        weir_any = weir_base.any(dim=-1)
        weir_legal = torch.cat((weir_base, weir_any.unsqueeze(-1)), dim=-1)
        irrig_base = obs["irrigation_candidates_present"]
        irrig_any = irrig_base.any(dim=-1)
        irrig_legal = torch.cat((irrig_base, irrig_any.unsqueeze(-1)), dim=-1)
        pasture_dest_base = obs["pasture_candidates_present"]
        pasture_dest_active = (
            s1_vals["pasture_mode"] == PASTURE_MODE_DESTINATION
        ) & pasture_dest_base.any(dim=-1)
        exp_site_base = obs["expedition_sites_present"]
        exp_site_active = (
            s1_vals["expedition_mode"] == EXPEDITION_MODE_TARGET
        ) & exp_site_base.any(dim=-1)

        ptr_legal_masks: dict[str, torch.Tensor] = {
            "local_site_ptr": obs["local_sites_present"] & local_active.unsqueeze(-1),
            "regional_ptr": obs["regional_prospects_present"] & regional_active.unsqueeze(-1),
            "weir_target_row": weir_legal,
            "irrigation_target_row": irrig_legal,
            "pasture_destination_row": pasture_dest_base & pasture_dest_active.unsqueeze(-1),
            "expedition_site_row": exp_site_base & exp_site_active.unsqueeze(-1),
        }
        ptr_active_masks: dict[str, torch.Tensor] = {
            "local_site_ptr": local_active,
            "regional_ptr": regional_active,
            "weir_target_row": weir_any,
            "irrigation_target_row": irrig_any,
            "pasture_destination_row": pasture_dest_active,
            "expedition_site_row": exp_site_active,
        }

        s2_vals: dict[str, torch.Tensor] = {
            head_name: _onnx_masked_argmax(ptr_logits[head_name], ptr_legal_masks[head_name])
            for head_name, _, _ in _STAGE2_POINTER_ORDER
        }
        species_active = (
            (s1_vals["livestock_buy"] > 0.5)
            | (s1_vals["livestock_sell"] > 0.5)
            | (s1_vals["livestock_use_traction"] > 0.5)
        )
        s2_vals["livestock_species_index"] = species_logits.argmax(dim=-1)
        s2_vals["trade_gate"] = trade_gate_logits.argmax(dim=-1)

        c2 = self._build_stage2_context_onnx(
            s_t,
            c1,
            s2_vals,
            ptr_active_masks,
            species_active,
            obs["trade_groups_present"],
            ptr_entities,
        )

        # --- Stage 3 ---
        spec_mu, spec_log_std = heads._stage3_params(c2, mod_families)
        spec_centered = spec_mu - spec_mu[:, :1]
        spec_shares = _onnx_masked_softmax(spec_centered, obs["specialties_present"])
        c3 = heads._build_c3(s_t, c2, spec_shares)

        # --- Stage 4 ---
        (
            act_mu,
            act_log_std,
            tv_mean,
            tv_log_std,
            beta_a_logit,
            beta_b_logit,
            lg_mean,
            lg_log_std,
        ) = heads._stage4_params(c3, mod_families, mod_activities, spec_shares)
        beta_alpha, beta_beta = beta_concentration_from_logits(beta_a_logit, beta_b_logit)

        return (
            *(cat_logits[name] for name in _STAGE1_CAT_NAMES),
            toggle_stack,
            *(ptr_logits[head_name] for head_name, _, _ in _STAGE2_POINTER_ORDER),
            species_logits,
            trade_gate_logits,
            spec_mu,
            spec_log_std,
            act_mu,
            act_log_std,
            tv_mean,
            tv_log_std,
            beta_alpha,
            beta_beta,
            lg_mean,
            lg_log_std,
            h_next,
        )


def make_dummy_onnx_actor_inputs(
    *,
    batch_size: int = 1,
    gru_dim: int = 256,
    seed: int = 0,
    dt_prev: float = 20.0,
    dt_next: float = 20.0,
    season_phase: float = 0.0,
    is_dormant: bool = False,
    episode_start: bool = False,
    all_entities_masked: bool = False,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, ...]:
    """Build deterministic fixed-capacity flat inputs matching :data:`ONNX_ACTOR_INPUT_NAMES`."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _randn(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(device=dev)

    def _rand_mask(shape: tuple[int, ...]) -> torch.Tensor:
        if all_entities_masked:
            return torch.zeros(shape, dtype=torch.bool, device=dev)
        probs = torch.rand(shape, generator=gen, dtype=torch.float32)
        mask = (probs > 0.25).to(device=dev)
        # Ensure slot 0 is present when not explicitly testing all-masked rows.
        mask[..., 0] = True
        return mask

    flat: list[torch.Tensor] = [_randn((batch_size, CORE_WIDTH))]
    for spec in ACTOR_WIRE_SETS:
        if spec.name == "activities":
            flat.append(_randn((batch_size, ROLE_ROWS, ACTIVITY_ROWS, ACTIVITY_FEATURE_WIDTH)))
            flat.append(_rand_mask((batch_size, ROLE_ROWS, ACTIVITY_ROWS)))
        else:
            flat.append(_randn((batch_size, spec.max_rows, spec.width)))
            flat.append(_rand_mask((batch_size, spec.max_rows)))

    flat.extend(
        (
            _randn((batch_size, DEFAULT_PREV_ACTION_DIM)),
            _randn((batch_size, DEFAULT_PREV_FEEDBACK_DIM)),
            torch.full((batch_size,), float(dt_prev), dtype=torch.float32, device=dev),
            torch.full((batch_size,), float(dt_next), dtype=torch.float32, device=dev),
            torch.full((batch_size,), float(season_phase), dtype=torch.float32, device=dev),
            torch.full((batch_size, PERSONALITY_DIM), 0.5, dtype=torch.float32, device=dev),
            _randn((batch_size, gru_dim)) * 0.25,
            torch.full((batch_size,), bool(is_dormant), dtype=torch.bool, device=dev),
            torch.full((batch_size,), bool(episode_start), dtype=torch.bool, device=dev),
        )
    )
    return tuple(flat)


def export_r6_actor_onnx(
    actor: ElderActorV2,
    output_path: Path | str,
    *,
    opset_version: int = DEFAULT_ONNX_OPSET,
) -> dict[str, Any]:
    """Export ``ElderActorV2`` to a validated stateful ONNX model with dynamic batch axis.

    Uses ``torch.onnx.export(..., dynamo=False)`` in ``eval()`` mode on CPU
    ``float32`` tensors, validates the serialized protobuf with
    ``onnx.checker.check_model``, and returns a deterministic manifest dict.
    """
    import onnx

    if not isinstance(actor, ElderActorV2):
        raise TypeError(f"export_r6_actor_onnx expects ElderActorV2, got {type(actor).__name__}")
    if isinstance(opset_version, bool) or not isinstance(opset_version, int) or opset_version < 14:
        raise ValueError(f"opset_version must be an integer >= 14, got {opset_version!r}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    was_training = actor.training
    actor.eval()
    wrapper = R6OnnxActorStepWrapper(actor).eval()

    device = next(actor.parameters()).device
    dummy_inputs = make_dummy_onnx_actor_inputs(
        batch_size=1,
        gru_dim=actor.config.gru_dim,
        seed=0,
        device=device,
    )
    dynamic_axes: dict[str, dict[int, str]] = {
        name: {0: "batch"} for name in (*ONNX_ACTOR_INPUT_NAMES, *ONNX_ACTOR_OUTPUT_NAMES)
    }

    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                dummy_inputs,
                str(out_path),
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=list(ONNX_ACTOR_INPUT_NAMES),
                output_names=list(ONNX_ACTOR_OUTPUT_NAMES),
                dynamic_axes=dynamic_axes,
                dynamo=False,
            )
    finally:
        actor.train(was_training)

    model_proto = onnx.load(str(out_path))
    onnx.checker.check_model(model_proto)

    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    active_input_names = [inp.name for inp in model_proto.graph.input]
    return {
        "schema": "elder-r6-onnx-actor-v1",
        "path": str(out_path),
        "input_names": list(ONNX_ACTOR_INPUT_NAMES),
        "active_input_names": active_input_names,
        "output_names": list(ONNX_ACTOR_OUTPUT_NAMES),
        "opset_version": opset_version,
        "sha256": digest,
        "file_bytes": out_path.stat().st_size,
        "model_config": actor.config.to_dict(),
    }


def _smooth_calendar_rollout_schedule(
    num_turns: int,
) -> list[tuple[float, float, float, bool, bool]]:
    """Deterministic variable-dt SmoothCalendar schedule sweeping 20y -> 5y -> 1y -> 0.25y.

    Returns ``(dt_prev, dt_next, season_phase, is_dormant, episode_start)`` per turn,
    including dormant decay intervals and a mid-rollout episode reset.
    """
    if num_turns < 1:
        raise ValueError(f"num_turns must be >= 1, got {num_turns}")

    def _dt_for_step(step: int) -> float:
        frac = step / max(num_turns - 1, 1)
        if frac < 0.25:
            return 20.0
        if frac < 0.50:
            return 5.0
        if frac < 0.75:
            return 1.0
        return 0.25

    schedule: list[tuple[float, float, float, bool, bool]] = []
    cum_years = 0.0
    reset_turn = num_turns // 2 if num_turns >= 6 else -1
    dormant_turns = {
        idx
        for idx in (num_turns // 5, (num_turns // 5) + 1, (3 * num_turns) // 4)
        if 1 <= idx < num_turns and idx != reset_turn
    }
    for t in range(num_turns):
        ep_start = t == 0 or t == reset_turn
        if ep_start:
            cum_years = 0.0
        dt_prev = 0.0 if ep_start else _dt_for_step(t - 1)
        dt_next = _dt_for_step(t)
        cum_years += dt_prev
        season_phase = math.fmod(cum_years, 1.0)
        is_dormant = t in dormant_turns
        schedule.append((dt_prev, dt_next, season_phase, is_dormant, ep_start))
    return schedule


def _to_ort_feed(
    flat_inputs: Sequence[torch.Tensor],
    allowed_names: set[str] | None = None,
) -> dict[str, npt.NDArray[Any]]:
    feed: dict[str, npt.NDArray[Any]] = {}
    for name, tensor in zip(ONNX_ACTOR_INPUT_NAMES, flat_inputs, strict=True):
        if allowed_names is not None and name not in allowed_names:
            continue
        arr = tensor.detach().cpu().numpy()
        feed[name] = np.ascontiguousarray(arr)
    return feed


def verify_onnx_rollout_parity(
    actor: ElderActorV2,
    onnx_path: Path | str,
    *,
    num_turns: int = 50,
    seed: int = 0,
    batch_size: int = 1,
    max_abs_tol: float = DEFAULT_ONNX_PARITY_TOL,
    include_all_masked_turn: bool = True,
) -> dict[str, Any]:
    """Run a 50-turn variable-``dt`` SmoothCalendar rollout comparing PyTorch vs ONNX Runtime.

    Feeds each engine's own ``h_next`` into the next turn's ``h_prev`` across
    ``20y -> 5y -> 1y -> 0.25y`` intervals, dormant decay turns, an explicit
    episode reset, and an optional all-masked entity turn. Asserts
    ``max_abs_diff < max_abs_tol`` (default ``1e-4``) across every output tensor
    AND ``h_next``.
    """
    import onnxruntime as ort  # type: ignore[import-untyped]

    if num_turns < 1:
        raise ValueError(f"num_turns must be >= 1, got {num_turns}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not math.isfinite(max_abs_tol) or max_abs_tol <= 0.0:
        raise ValueError(f"max_abs_tol must be finite and positive, got {max_abs_tol!r}")

    was_training = actor.training
    actor.eval()
    wrapper = R6OnnxActorStepWrapper(actor).eval()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    session_input_names = {inp.name for inp in session.get_inputs()}

    device = next(actor.parameters()).device
    gru_dim = actor.config.gru_dim
    h_pt = torch.zeros((batch_size, gru_dim), dtype=torch.float32, device=device)
    h_ort = np.zeros((batch_size, gru_dim), dtype=np.float32)

    schedule = _smooth_calendar_rollout_schedule(num_turns)
    all_masked_turn = num_turns - 1 if include_all_masked_turn and num_turns >= 2 else -1

    h_prev_idx = ONNX_ACTOR_INPUT_NAMES.index("h_prev")
    h_next_idx = ONNX_ACTOR_OUTPUT_NAMES.index("h_next")

    per_output_max: dict[str, float] = {name: 0.0 for name in ONNX_ACTOR_OUTPUT_NAMES}
    global_max_diff = 0.0
    max_diff_output = ""
    max_diff_turn = -1
    dormant_count = 0
    reset_count = 0

    try:
        with torch.no_grad():
            for turn, (dt_prev, dt_next, season_phase, is_dormant, ep_start) in enumerate(schedule):
                if is_dormant:
                    dormant_count += 1
                if ep_start:
                    reset_count += 1
                base_inputs = list(
                    make_dummy_onnx_actor_inputs(
                        batch_size=batch_size,
                        gru_dim=gru_dim,
                        seed=seed * 1000 + turn,
                        dt_prev=dt_prev,
                        dt_next=dt_next,
                        season_phase=season_phase,
                        is_dormant=is_dormant,
                        episode_start=ep_start,
                        all_entities_masked=(turn == all_masked_turn),
                        device=device,
                    )
                )

                pt_inputs = list(base_inputs)
                pt_inputs[h_prev_idx] = h_pt
                pt_outs = wrapper(*pt_inputs)

                ort_feed = _to_ort_feed(base_inputs, allowed_names=session_input_names)
                if "h_prev" in session_input_names:
                    ort_feed["h_prev"] = np.ascontiguousarray(h_ort)
                ort_outs = session.run(list(ONNX_ACTOR_OUTPUT_NAMES), ort_feed)

                for out_name, pt_t, ort_arr in zip(
                    ONNX_ACTOR_OUTPUT_NAMES, pt_outs, ort_outs, strict=True
                ):
                    pt_np = pt_t.detach().cpu().numpy()
                    ort_np = np.asarray(ort_arr, dtype=np.float32)
                    if not np.isfinite(pt_np).all():
                        raise AssertionError(
                            f"PyTorch output {out_name!r} non-finite at turn {turn}"
                        )
                    if not np.isfinite(ort_np).all():
                        raise AssertionError(
                            f"ONNX output {out_name!r} non-finite at turn {turn}"
                        )
                    diff = float(np.max(np.abs(pt_np - ort_np)))
                    if diff > per_output_max[out_name]:
                        per_output_max[out_name] = diff
                    if diff > global_max_diff:
                        global_max_diff = diff
                        max_diff_output = out_name
                        max_diff_turn = turn

                h_pt = pt_outs[h_next_idx].detach()
                h_ort = np.asarray(ort_outs[h_next_idx], dtype=np.float32)
    finally:
        actor.train(was_training)

    passed = global_max_diff < max_abs_tol
    if not passed:
        raise AssertionError(
            f"ONNX 50-turn parity FAILED: max_abs_diff={global_max_diff:.3e} >= {max_abs_tol:.3e} "
            f"(worst output={max_diff_output!r} at turn {max_diff_turn})"
        )

    return {
        "passed": passed,
        "num_turns": num_turns,
        "batch_size": batch_size,
        "seed": seed,
        "max_abs_tol": max_abs_tol,
        "max_abs_diff": global_max_diff,
        "h_next_max_abs_diff": per_output_max["h_next"],
        "worst_output": max_diff_output,
        "worst_turn": max_diff_turn,
        "dormant_turns": dormant_count,
        "reset_turns": reset_count,
        "all_masked_turn": all_masked_turn,
        "per_output_max_abs_diff": per_output_max,
    }
