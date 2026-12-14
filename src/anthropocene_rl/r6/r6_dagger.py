"""Recurrent Round-6 DAgger episode collection and contiguous shard export.

Implements the Round-6 DAgger protocol (``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md``,
Sections 7.2, 7.3, 7.4 P1, and ``IF-6`` / ``IF-7``):

* **Observer-mode teacher prefix (``prefix_mode="teacher"``):** Steps the frozen actor in
  observer mode along turns ``0..prefix_turns-1`` feeding H12's physically
  ``executedAction`` into ``GRU-dt`` so ``h_actor`` is warmed at ``start_turn``
  (with ``loss_valid_actor = False`` on prefix rows).
* **Fork/Snapshot pairing:** Captures ``mem_table.snapshot(...)`` alongside
  ``bridge.fork()`` at ``start_turn`` (verified against active & dormant camp sets).
* **Executed-vs-Teacher strict separation:** During actor-controlled turns, ONLY the
  physically ``executed_action`` enters ``RecurrentStateTable`` and step ``t+1``
  ``GRU-dt`` — counterfactual ``teacher_action`` labels are stored strictly as BC/DAgger
  loss targets and NEVER touch hidden states.
* **Contiguous episode preservation:** Dormant camps apply semigroup decay and stay in
  sequence with ``is_dormant=True, loss_valid_actor=False`` (zero mid-episode drops);
  fission daughters initialize with ``h_0 = 0`` into their own un-spliced episode rows.
* **World-partition guards:** Hard refusal of sealed confirmation seeds ``3000-3059``
  (``AGENTS.md``) and reserved held-out worlds ``90154-90159``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from anthropocene_rl.autonomous_v7.labor_worlds import (
    FITTING_PARTITION,
    require_training_worlds,
)

from .r6_action_codec import decode_executed_action_summary
from .r6_memory import (
    DormantDecayRates,
    ElderMemoryState,
    RecurrentStateSnapshot,
    RecurrentStateTable,
    advance_episodic_ring_buffer,
)
from .r6_trajectory_data import (
    EPISODE_INDEX_DTYPE,
    SOURCE_DAGGER,
    VALID_SOURCE_TYPES,
    CsrActivityArrays,
    write_trajectory_shard,
)

SEALED_CONFIRMATION_START = 3000
SEALED_CONFIRMATION_END = 3059

DAggerPrefixMode = Literal["teacher", "reset"]

__all__ = [
    "SEALED_CONFIRMATION_END",
    "SEALED_CONFIRMATION_START",
    "DAggerPrefixMode",
    "R6DAggerConfig",
    "R6DAggerEpisodeResult",
    "collect_r6_dagger_episode",
    "guard_dagger_world_seed",
    "write_dagger_trajectory_shard",
]


def _require_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _branch_hash(branch_id: str) -> int:
    digest = hashlib.blake2b(branch_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def guard_dagger_world_seed(world_seed: int, *, context: str = "r6_dagger") -> int:
    """Refuse sealed confirmation seeds ``3000-3059`` and reserved worlds ``90154-90159``."""
    seed = _require_int(world_seed, "world_seed")
    if SEALED_CONFIRMATION_START <= seed <= SEALED_CONFIRMATION_END:
        raise ValueError(
            f"{context} refuses sealed confirmation seed {seed} "
            f"({SEALED_CONFIRMATION_START}-{SEALED_CONFIRMATION_END}; AGENTS.md)"
        )
    require_training_worlds([seed], context)
    return seed


@dataclass(frozen=True)
class R6DAggerConfig:
    """Configuration for Round-6 recurrent DAgger collection."""

    prefix_mode: DAggerPrefixMode = "teacher"
    prefix_turns: int = 8
    rollout_turns: int = 24
    source_type: int = SOURCE_DAGGER
    branch_id: str = "dagger"
    continuation_policy_id: int = 1
    background_policy_id: int = 0
    deterministic_actor: bool = False

    def __post_init__(self) -> None:
        if self.prefix_mode not in ("teacher", "reset"):
            raise ValueError(
                f"prefix_mode must be 'teacher' or 'reset', got {self.prefix_mode!r}"
            )
        _require_int(self.prefix_turns, "prefix_turns", min_value=0)
        _require_int(self.rollout_turns, "rollout_turns", min_value=1)
        src = _require_int(self.source_type, "source_type")
        if src not in VALID_SOURCE_TYPES:
            raise ValueError(f"Unsupported source_type {src!r}")
        if not isinstance(self.branch_id, str) or not self.branch_id:
            raise ValueError("branch_id must be a non-empty str")
        _require_int(self.continuation_policy_id, "continuation_policy_id")
        _require_int(self.background_policy_id, "background_policy_id")
        if not isinstance(self.deterministic_actor, bool):
            raise ValueError("deterministic_actor must be a bool")

    @property
    def effective_prefix_turns(self) -> int:
        """Return actual teacher-prefix length (``0`` under ``prefix_mode='reset'``)."""
        return 0 if self.prefix_mode == "reset" else self.prefix_turns


@dataclass(frozen=True)
class R6DAggerEpisodeResult:
    """Contiguous multi-camp DAgger trajectory bundle ready for shard serialization."""

    world_seed: int
    branch_id: str
    start_turn: int
    start_fork_id: str | None
    start_fork_snapshot: RecurrentStateSnapshot
    episodes: NDArray[Any]
    step_arrays: dict[str, NDArray[Any]]
    payload_arrays: dict[str, NDArray[Any]]
    num_prefix_turns: int
    num_actor_turns: int
    camp_final_states: Mapping[int, ElderMemoryState]


def _coerce_vector(
    value: Any,
    dim: int,
    *,
    is_action_summary: bool = False,
) -> torch.Tensor:
    if value is None:
        return torch.zeros((dim,), dtype=torch.float32)
    if isinstance(value, torch.Tensor):
        t = value.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    elif isinstance(value, np.ndarray):
        t = torch.from_numpy(np.asarray(value, dtype=np.float32)).reshape(-1)
    elif is_action_summary and isinstance(value, Mapping):
        t = decode_executed_action_summary(value).detach().to(device="cpu", dtype=torch.float32)
    else:
        t = torch.as_tensor(value, dtype=torch.float32).reshape(-1)

    if t.numel() == dim:
        return t.clone()
    out = torch.zeros((dim,), dtype=torch.float32)
    n = min(dim, int(t.numel()))
    out[:n] = t[:n]
    return out


def _extract_field(obj: Any, attr: str, camel: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        if camel in obj:
            return obj[camel]
        if attr in obj:
            return obj[attr]
        return default
    val = getattr(obj, attr, None)
    if val is not None:
        return val
    raw = getattr(obj, "raw", None)
    if isinstance(raw, Mapping):
        if camel in raw:
            return raw[camel]
        if attr in raw:
            return raw[attr]
    return default


def _extract_villages(response: Any) -> list[Any]:
    if isinstance(response, Mapping):
        raw = response.get("villages", ())
        return list(raw) if isinstance(raw, Sequence) else []
    raw_attr = getattr(response, "villages", ())
    return list(raw_attr)


def _village_to_wire_dict(village: Any) -> dict[str, Any]:
    if isinstance(village, Mapping):
        return dict(village)
    raw = getattr(village, "raw", None)
    if isinstance(raw, Mapping) and "campId" in raw:
        return dict(raw)
    return {
        "campId": int(village.camp_id),
        "parentCampId": int(getattr(village, "parent_camp_id", -1)),
        "isDormant": bool(getattr(village, "is_dormant", False)),
        "episodeStart": bool(getattr(village, "episode_start", False)),
        "dtPrevYears": float(getattr(village, "dt_prev_years", 0.0)),
        "dtNextYears": float(getattr(village, "dt_next_years", 20.0)),
        "isZeroTimeRetry": bool(getattr(village, "is_zero_time_retry", False)),
        "terminated": bool(getattr(village, "terminated", False)),
        "founded": bool(getattr(village, "founded", False)),
    }


def _extract_obs_tensors(obs: Any, device: torch.device) -> dict[str, torch.Tensor]:
    if not isinstance(obs, Mapping):
        return {}
    out: dict[str, torch.Tensor] = {}
    for key, val in obs.items():
        if isinstance(val, torch.Tensor):
            t = val.detach().to(device=device)
        else:
            arr = np.asarray(val)
            dtype = torch.bool if arr.dtype == np.bool_ else torch.float32
            t = torch.as_tensor(arr, dtype=dtype, device=device)
        if t.ndim == 1 or (t.ndim == 2 and key != "core"):
            t = t.unsqueeze(0)
        out[str(key)] = t
    return out


def _actor_forward_or_step(
    actor: Any,
    obs: Any,
    state: ElderMemoryState,
    *,
    dt_prev: float,
    dt_next: float,
    season_phase: float,
    observer_only: bool,
    deterministic: bool,
) -> tuple[Any, torch.Tensor, dict[str, float], torch.Tensor | None, torch.Tensor | None]:
    """Run one frozen no-grad step of ``actor`` returning ``(directive, h, telem, ep_b, ep_v)``."""
    with torch.no_grad():
        if hasattr(actor, "step_memory_state"):
            step_res = actor.step_memory_state(
                obs,
                state,
                dt_prev=dt_prev,
                dt_next=dt_next,
                season_phase=season_phase,
                observer_only=observer_only,
                deterministic=deterministic,
            )
            if len(step_res) == 5:
                directive, h_next, telem, ep_buf, ep_valid = step_res
                return (
                    directive,
                    h_next.detach(),
                    dict(telem),
                    None if ep_buf is None else ep_buf.detach(),
                    None if ep_valid is None else ep_valid.detach(),
                )
            directive, h_next, telem = step_res
            h_next_det = h_next.detach()
            ep_buf_next = state.episodic_buf
            ep_valid_next = state.episodic_valid
            if (
                ep_buf_next is not None
                and ep_valid_next is not None
                and ep_buf_next.shape[-1] == h_next_det.shape[-1]
            ):
                ep_buf_next, ep_valid_next = advance_episodic_ring_buffer(
                    ep_buf_next,
                    ep_valid_next,
                    h_next_det,
                    episode_start=False,
                    is_dormant=False,
                    is_zero_time_retry=False,
                )
            return directive, h_next_det, dict(telem), ep_buf_next, ep_valid_next

        if hasattr(actor, "forward_step"):
            device = state.actor_h.device
            obs_t = _extract_obs_tensors(obs, device)
            ep_mem_in = None if state.episodic_buf is None else state.episodic_buf.unsqueeze(0)
            ep_val_in = None if state.episodic_valid is None else state.episodic_valid.unsqueeze(0)
            res = actor.forward_step(
                obs_t,
                h_prev=state.actor_h,
                prev_executed_action=state.prev_executed_action.unsqueeze(0),
                prev_feedback=state.prev_feedback.unsqueeze(0),
                dt_prev=dt_prev,
                dt_next=dt_next,
                season_phase=season_phase,
                is_zero_time_retry=False,
                episodic_memory=ep_mem_in,
                episodic_valid_mask=ep_val_in,
                return_telemetry=True,
                return_episodic_next=True,
            )
            # ElderActorV2.forward_step(..., return_episodic_next=True) returns:
            # (s_t, h_next, mod_families, mod_activities, encoded, gates, ep_buf_next, ep_val_next).
            h_next_t: torch.Tensor = res[1].detach()
            telem_raw = res[5] if len(res) > 5 and isinstance(res[5], Mapping) else {}
            telem_out: dict[str, float] = {}
            for k, v in telem_raw.items():
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    telem_out[str(k)] = float(v)
            ep_buf_out: torch.Tensor | None = (
                None if len(res) <= 6 or res[6] is None else res[6].squeeze(0).detach()
            )
            ep_valid_out: torch.Tensor | None = (
                None if len(res) <= 7 or res[7] is None else res[7].squeeze(0).detach()
            )
            if observer_only:
                return None, h_next_t, telem_out, ep_buf_out, ep_valid_out
            directive_payload: dict[str, Any] = {
                "campId": state.camp_id,
                "deterministic": deterministic,
            }
            return directive_payload, h_next_t, telem_out, ep_buf_out, ep_valid_out

    raise TypeError(
        f"actor ({type(actor).__name__}) must implement step_memory_state or forward_step"
    )


def _reset_bridge(bridge_or_env: Any, world_seed: int) -> Any:
    if hasattr(bridge_or_env, "reset"):
        try:
            return bridge_or_env.reset(world_seed=world_seed)
        except TypeError:
            return bridge_or_env.reset(world_seed)
    raise TypeError(f"bridge_or_env ({type(bridge_or_env).__name__}) has no reset() method")


def _step_bridge(
    bridge_or_env: Any,
    directives: Mapping[int, Any] | None,
    *,
    use_teacher: bool,
) -> Any:
    if use_teacher and hasattr(bridge_or_env, "step_teacher"):
        return bridge_or_env.step_teacher()
    if hasattr(bridge_or_env, "step_labor"):
        return bridge_or_env.step_labor({} if directives is None else directives)
    if hasattr(bridge_or_env, "step"):
        return bridge_or_env.step(directives)
    raise TypeError(
        f"bridge_or_env ({type(bridge_or_env).__name__}) has no step_labor/step/step_teacher method"
    )


def _try_fork_bridge(bridge_or_env: Any) -> str | None:
    if not hasattr(bridge_or_env, "fork"):
        return None
    fork_res = bridge_or_env.fork()
    if isinstance(fork_res, tuple) and fork_res:
        return str(fork_res[0])
    return str(fork_res)


@dataclass
class _CampTraceBuffer:
    camp_id: int
    parent_camp_id: int
    fork_decision_idx: int
    rows: list[dict[str, Any]]


def collect_r6_dagger_episode(
    bridge_or_env: Any,
    actor: Any,
    mem_table: RecurrentStateTable,
    world_seed: int,
    *,
    config: R6DAggerConfig | None = None,
    decay_rates: DormantDecayRates,
) -> R6DAggerEpisodeResult:
    """Collect a contiguous multi-camp recurrent DAgger trajectory with observer warmup.

    * Enforces sealed-seed (``3000-3059``) and reserved-world (``90154-90159``) guards.
    * In ``prefix_mode="teacher"``, runs frozen ``actor`` in observer mode over
      ``0..prefix_turns-1`` feeding H12's ``executed_action`` into ``GRU-dt`` with
      ``loss_valid_actor=False``.
    * Snapshots ``mem_table`` alongside ``bridge.fork()`` at ``start_turn``.
    * Along actor turns, feeds ONLY ``executed_action`` (NEVER ``teacher_action``) into
      ``mem_table`` / ``GRU-dt``, while storing both ``executed_action`` and
      ``teacher_action`` in contiguous per-camp trajectory arrays (zero dropped rows).
    """
    seed = guard_dagger_world_seed(world_seed, context="collect_r6_dagger_episode")
    cfg = R6DAggerConfig() if config is None else config
    decay_rates.validate(mem_table.spec)

    spec = mem_table.spec
    branch_id = cfg.branch_id
    prefix_len = cfg.effective_prefix_turns

    step_resp = _reset_bridge(bridge_or_env, seed)
    world_days = float(_extract_field(step_resp, "world_days", "worldDays", 0.0))
    init_villages = _extract_villages(step_resp)

    # Initialize founding camps in mem_table (all episodeStart=True on reset).
    wire_init: list[dict[str, Any]] = []
    camp_buffers: dict[int, _CampTraceBuffer] = {}
    for v in init_villages:
        wd = _village_to_wire_dict(v)
        wd["episodeStart"] = True
        wire_init.append(wd)
        cid = int(wd["campId"])
        pid = int(wd.get("parentCampId", -1))
        camp_buffers[cid] = _CampTraceBuffer(
            camp_id=cid, parent_camp_id=pid, fork_decision_idx=0, rows=[]
        )

    mem_table.on_step_villages(
        seed, branch_id, wire_init, world_days=world_days, decay_rates=decay_rates
    )

    total_turns = prefix_len + cfg.rollout_turns
    start_fork_id: str | None = None
    start_fork_snapshot: RecurrentStateSnapshot | None = None
    num_prefix_done = 0
    num_actor_done = 0

    for turn_idx in range(total_turns):
        is_prefix = turn_idx < prefix_len

        # Snapshot memory table alongside bridge.fork() at exact actor-takeover boundary.
        if turn_idx == prefix_len and start_fork_snapshot is None:
            active_now, dormant_now = mem_table.camp_ids(seed, branch_id)
            start_fork_id = _try_fork_bridge(bridge_or_env)
            start_fork_snapshot = mem_table.snapshot(
                seed,
                branch_id,
                expected_active_camps=active_now,
                expected_dormant_camps=dormant_now,
            )

        cur_villages = _extract_villages(step_resp)
        cur_world_days = float(_extract_field(step_resp, "world_days", "worldDays", 0.0))
        cur_season = int(_extract_field(step_resp, "season", "season", 0))
        cur_phase = float(_extract_field(step_resp, "season_phase", "seasonPhase", 0.0))
        cur_cum_years = float(
            _extract_field(step_resp, "cumulative_episode_years", "cumulativeEpisodeYears", 0.0)
        )
        cur_truncated = bool(
            _extract_field(step_resp, "horizon_truncated", "horizonTruncated", False)
        )

        # Gather pre-action candidate hidden states for every active camp.
        pending_h: dict[int, torch.Tensor] = {}
        pending_ep: dict[int, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
        directives: dict[int, Any] = {}
        active_pre_views: dict[int, Any] = {}
        dormant_pre_views: dict[int, Any] = {}

        for v in cur_villages:
            cid = int(_extract_field(v, "camp_id", "campId"))
            terminated = bool(_extract_field(v, "terminated", "terminated", False))
            if terminated:
                continue
            is_dormant = bool(_extract_field(v, "is_dormant", "isDormant", False))
            if is_dormant:
                dormant_pre_views[cid] = v
                continue
            if not mem_table.has(seed, branch_id, cid):
                pid = int(_extract_field(v, "parent_camp_id", "parentCampId", -1))
                mem_table.reset_camp(
                    seed, branch_id, cid, parent_camp_id=pid, last_days=cur_world_days
                )
            state = mem_table.get(seed, branch_id, cid)
            dt_prev = float(_extract_field(v, "dt_prev_years", "dtPrevYears", 0.0))
            dt_next = float(_extract_field(v, "dt_next_years", "dtNextYears", 20.0))
            obs = _extract_field(v, "observation", "observation")

            directive, h_cand, _, ep_buf_next, ep_valid_next = _actor_forward_or_step(
                actor,
                obs,
                state,
                dt_prev=dt_prev,
                dt_next=dt_next,
                season_phase=cur_phase,
                observer_only=is_prefix,
                deterministic=cfg.deterministic_actor,
            )
            pending_h[cid] = h_cand
            pending_ep[cid] = (ep_buf_next, ep_valid_next)
            active_pre_views[cid] = v
            if not is_prefix and directive is not None:
                directives[cid] = directive

        if not active_pre_views and not dormant_pre_views:
            break

        # Advance simulator by one physical turn (teacher during prefix, actor afterwards).
        next_resp = _step_bridge(
            bridge_or_env,
            None if is_prefix else directives,
            use_teacher=is_prefix,
        )
        next_world_days = float(
            _extract_field(next_resp, "world_days", "worldDays", cur_world_days)
        )
        next_truncated = bool(
            _extract_field(next_resp, "horizon_truncated", "horizonTruncated", False)
        )
        next_villages = _extract_villages(next_resp)
        next_by_camp: dict[int, Any] = {
            int(_extract_field(v, "camp_id", "campId")): v for v in next_villages
        }

        # Record rows and commit Attempt-0 h_cand + physically executed action ONLY.
        for cid, pre_v in sorted(active_pre_views.items()):
            post_v = next_by_camp.get(cid)
            exec_raw = (
                None
                if post_v is None
                else _extract_field(post_v, "executed_action", "executedAction")
            )
            teacher_raw = (
                None
                if post_v is None
                else _extract_field(post_v, "teacher_action", "teacherAction")
            )
            if teacher_raw is None and post_v is not None:
                teacher_raw = _extract_field(post_v, "teacher", "teacher")
            fb_raw = (
                None
                if post_v is None
                else _extract_field(post_v, "realized_feedback", "realizedFeedback")
            )
            if fb_raw is None and post_v is not None:
                fb_raw = _extract_field(post_v, "feedback", "feedback")

            exec_vec = _coerce_vector(exec_raw, spec.prev_action_dim, is_action_summary=True)
            teacher_present = teacher_raw is not None
            teacher_vec = _coerce_vector(
                teacher_raw, spec.prev_action_dim, is_action_summary=True
            )
            fb_vec = _coerce_vector(fb_raw, spec.prev_feedback_dim)

            post_terminated = bool(
                False
                if post_v is None
                else _extract_field(post_v, "terminated", "terminated", False)
            )
            dt_prev_row = float(_extract_field(pre_v, "dt_prev_years", "dtPrevYears", 0.0))
            dt_next_row = float(_extract_field(pre_v, "dt_next_years", "dtNextYears", 20.0))

            if cid not in camp_buffers:
                pid = int(_extract_field(pre_v, "parent_camp_id", "parentCampId", -1))
                camp_buffers[cid] = _CampTraceBuffer(
                    camp_id=cid,
                    parent_camp_id=pid,
                    fork_decision_idx=turn_idx,
                    rows=[],
                )
            buf = camp_buffers[cid]
            dec_idx = len(buf.rows)
            buf.rows.append(
                {
                    "turn_idx": turn_idx,
                    "decision_idx": dec_idx,
                    "dt_prev_years": dt_prev_row,
                    "dt_next_years": dt_next_row,
                    "season": cur_season,
                    "season_phase": cur_phase,
                    "world_days": cur_world_days,
                    "cumulative_episode_years": cur_cum_years,
                    "episode_start": dec_idx == 0,
                    "terminated": post_terminated,
                    "horizon_truncated": bool(cur_truncated or next_truncated),
                    "is_retry": False,
                    "is_dormant": False,
                    "loss_valid_actor": (not is_prefix) and teacher_present,
                    "loss_valid_critic": not is_prefix,
                    "executed_action": exec_vec.numpy(),
                    "teacher_action": teacher_vec.numpy(),
                    "realized_feedback": fb_vec.numpy(),
                    "is_prefix": is_prefix,
                    "teacher_action_valid": teacher_present,
                }
            )

            # Commit ONLY Attempt-0 h_t and physically executed_action (NEVER teacher_action!).
            prev_state = mem_table.get(seed, branch_id, cid)
            ep_buf_c, ep_val_c = pending_ep[cid]
            mem_table.commit_step(
                seed,
                branch_id,
                cid,
                actor_h=pending_h[cid],
                task_critic_h=prev_state.task_critic_h,
                cost_feas_h=prev_state.cost_feas_h,
                cost_guard_h=prev_state.cost_guard_h,
                executed_action=exec_vec,
                feedback=fb_vec,
                world_days=next_world_days,
                is_zero_time_retry=False,
                task_critic_pop_h=prev_state.task_critic_pop_h,
                episodic_buf=prev_state.episodic_buf if ep_buf_c is None else ep_buf_c,
                episodic_valid=prev_state.episodic_valid if ep_val_c is None else ep_val_c,
                task_critic_episodic_buf=prev_state.task_critic_episodic_buf,
                task_critic_episodic_valid=prev_state.task_critic_episodic_valid,
            )

        # Preserve dormant camps contiguously in episode buffers (loss_valid=False, zero drops).
        for cid, pre_v in sorted(dormant_pre_views.items()):
            post_v = next_by_camp.get(cid)
            post_terminated = bool(
                False
                if post_v is None
                else _extract_field(post_v, "terminated", "terminated", False)
            )
            dt_prev_row = float(_extract_field(pre_v, "dt_prev_years", "dtPrevYears", 0.0))
            dt_next_row = float(_extract_field(pre_v, "dt_next_years", "dtNextYears", 20.0))
            buf = camp_buffers[cid]
            dec_idx = len(buf.rows)
            buf.rows.append(
                {
                    "turn_idx": turn_idx,
                    "decision_idx": dec_idx,
                    "dt_prev_years": dt_prev_row,
                    "dt_next_years": dt_next_row,
                    "season": cur_season,
                    "season_phase": cur_phase,
                    "world_days": cur_world_days,
                    "cumulative_episode_years": cur_cum_years,
                    "episode_start": dec_idx == 0,
                    "terminated": post_terminated,
                    "horizon_truncated": bool(cur_truncated or next_truncated),
                    "is_retry": False,
                    "is_dormant": True,
                    "loss_valid_actor": False,
                    "loss_valid_critic": False,
                    "executed_action": np.zeros((spec.prev_action_dim,), dtype=np.float32),
                    "teacher_action": np.zeros((spec.prev_action_dim,), dtype=np.float32),
                    "realized_feedback": np.zeros((spec.prev_feedback_dim,), dtype=np.float32),
                    "is_prefix": is_prefix,
                    "teacher_action_valid": False,
                }
            )

        # Apply lifecycle transitions: dormant semigroup decay, daughter h_0=0, extinction drop.
        next_wire = [_village_to_wire_dict(v) for v in next_villages]
        mem_table.on_step_villages(
            seed,
            branch_id,
            next_wire,
            world_days=next_world_days,
            decay_rates=decay_rates,
        )
        for wd in next_wire:
            cid = int(wd["campId"])
            if (
                not wd.get("terminated", False)
                and (wd.get("founded", False) or wd.get("episodeStart", False))
                and cid not in camp_buffers
            ):
                camp_buffers[cid] = _CampTraceBuffer(
                    camp_id=cid,
                    parent_camp_id=int(wd.get("parentCampId", -1)),
                    fork_decision_idx=turn_idx + 1,
                    rows=[],
                )

        if is_prefix:
            num_prefix_done += 1
        else:
            num_actor_done += 1

        step_resp = next_resp
        if next_truncated:
            break

    if start_fork_snapshot is None:
        active_end, dormant_end = mem_table.camp_ids(seed, branch_id)
        start_fork_snapshot = mem_table.snapshot(
            seed,
            branch_id,
            expected_active_camps=active_end,
            expected_dormant_camps=dormant_end,
        )

    # Assemble contiguous EPISODE_INDEX_DTYPE + mandatory 15 step columns + payload arrays.
    non_empty = [buf for _, buf in sorted(camp_buffers.items()) if buf.rows]
    total_steps = sum(len(buf.rows) for buf in non_empty)
    episodes = np.zeros((len(non_empty),), dtype=EPISODE_INDEX_DTYPE)
    b_hash = _branch_hash(branch_id)

    all_rows: list[dict[str, Any]] = []
    offset = 0
    for ep_i, buf in enumerate(non_empty):
        ep_len = len(buf.rows)
        episodes[ep_i]["ep_start"] = offset
        episodes[ep_i]["ep_len"] = ep_len
        episodes[ep_i]["world_seed"] = seed
        episodes[ep_i]["camp_id"] = buf.camp_id
        episodes[ep_i]["parent_camp_id"] = buf.parent_camp_id
        episodes[ep_i]["branch_id_hash"] = b_hash
        episodes[ep_i]["parent_branch_id_hash"] = b_hash
        episodes[ep_i]["fork_decision_idx"] = buf.fork_decision_idx
        episodes[ep_i]["source_type"] = cfg.source_type
        episodes[ep_i]["continuation_policy_id"] = cfg.continuation_policy_id
        episodes[ep_i]["background_policy_id"] = cfg.background_policy_id
        episodes[ep_i]["split_world_id"] = seed
        all_rows.extend(buf.rows)
        offset += ep_len

    step_arrays: dict[str, NDArray[Any]] = {
        "turn_idx": np.array([r["turn_idx"] for r in all_rows], dtype=np.int32),
        "decision_idx": np.array([r["decision_idx"] for r in all_rows], dtype=np.int32),
        "dt_prev_years": np.array([r["dt_prev_years"] for r in all_rows], dtype=np.float32),
        "dt_next_years": np.array([r["dt_next_years"] for r in all_rows], dtype=np.float32),
        "season": np.array([r["season"] for r in all_rows], dtype=np.int32),
        "season_phase": np.array([r["season_phase"] for r in all_rows], dtype=np.float32),
        "world_days": np.array([r["world_days"] for r in all_rows], dtype=np.float64),
        "cumulative_episode_years": np.array(
            [r["cumulative_episode_years"] for r in all_rows], dtype=np.float32
        ),
        "episode_start": np.array([r["episode_start"] for r in all_rows], dtype=np.bool_),
        "terminated": np.array([r["terminated"] for r in all_rows], dtype=np.bool_),
        "horizon_truncated": np.array([r["horizon_truncated"] for r in all_rows], dtype=np.bool_),
        "is_retry": np.array([r["is_retry"] for r in all_rows], dtype=np.bool_),
        "is_dormant": np.array([r["is_dormant"] for r in all_rows], dtype=np.bool_),
        "loss_valid_actor": np.array([r["loss_valid_actor"] for r in all_rows], dtype=np.bool_),
        "loss_valid_critic": np.array([r["loss_valid_critic"] for r in all_rows], dtype=np.bool_),
    }

    if total_steps > 0:
        exec_stack = np.stack([r["executed_action"] for r in all_rows], axis=0).astype(np.float32)
        teach_stack = np.stack([r["teacher_action"] for r in all_rows], axis=0).astype(np.float32)
        fb_stack = np.stack([r["realized_feedback"] for r in all_rows], axis=0).astype(np.float32)
    else:
        exec_stack = np.zeros((0, spec.prev_action_dim), dtype=np.float32)
        teach_stack = np.zeros((0, spec.prev_action_dim), dtype=np.float32)
        fb_stack = np.zeros((0, spec.prev_feedback_dim), dtype=np.float32)

    payload_arrays: dict[str, NDArray[Any]] = {
        "executed_action": exec_stack,
        "teacher_action": teach_stack,
        "realized_feedback": fb_stack,
        "is_prefix": np.array([r["is_prefix"] for r in all_rows], dtype=np.bool_),
        "teacher_action_valid": np.array(
            [r["teacher_action_valid"] for r in all_rows], dtype=np.bool_
        ),
    }

    final_active, final_dormant = mem_table.camp_ids(seed, branch_id)
    final_states = {
        cid: mem_table.get(seed, branch_id, cid).clone_detached()
        for cid in sorted(final_active | final_dormant)
    }

    return R6DAggerEpisodeResult(
        world_seed=seed,
        branch_id=branch_id,
        start_turn=prefix_len,
        start_fork_id=start_fork_id,
        start_fork_snapshot=start_fork_snapshot,
        episodes=episodes,
        step_arrays=step_arrays,
        payload_arrays=payload_arrays,
        num_prefix_turns=num_prefix_done,
        num_actor_turns=num_actor_done,
        camp_final_states=final_states,
    )


def write_dagger_trajectory_shard(
    directory: Path | str,
    results: R6DAggerEpisodeResult | Sequence[R6DAggerEpisodeResult],
    *,
    csr_activities: CsrActivityArrays | None = None,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write one or more :class:`R6DAggerEpisodeResult`s as a verified r6 trajectory shard."""
    bundle = [results] if isinstance(results, R6DAggerEpisodeResult) else list(results)
    if not bundle:
        raise ValueError("results must contain at least one R6DAggerEpisodeResult")

    world_seeds = sorted({guard_dagger_world_seed(r.world_seed) for r in bundle})

    ep_chunks: list[NDArray[Any]] = []
    offset = 0
    for res in bundle:
        if len(res.episodes) == 0:
            continue
        ep_copy = res.episodes.copy()
        ep_copy["ep_start"] = ep_copy["ep_start"] + offset
        ep_chunks.append(ep_copy)
        offset += int(np.sum(ep_copy["ep_len"]))

    if not ep_chunks:
        raise ValueError("Cannot write DAgger shard with zero collected episodes")

    episodes = np.concatenate(ep_chunks, axis=0)
    step_keys = tuple(bundle[0].step_arrays.keys())
    step_arrays = {
        col: np.concatenate([r.step_arrays[col] for r in bundle if len(r.episodes) > 0], axis=0)
        for col in step_keys
    }
    payload_keys = tuple(bundle[0].payload_arrays.keys())
    payload_arrays = {
        name: np.concatenate(
            [r.payload_arrays[name] for r in bundle if len(r.episodes) > 0], axis=0
        )
        for name in payload_keys
    }

    shard_meta: dict[str, Any] = {
        "source": "r6_dagger",
        "partition": FITTING_PARTITION,
        "world_seeds": world_seeds,
    }
    if meta is not None:
        shard_meta.update(meta)

    return write_trajectory_shard(
        directory,
        episodes=episodes,
        step_arrays=step_arrays,
        payload_arrays=payload_arrays,
        csr_activities=csr_activities,
        meta=shard_meta,
    )
