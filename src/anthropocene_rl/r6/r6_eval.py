"""Stateful closed-loop evaluation controller for Anthropocene RL Round 6 (r6).

Implements the Round-6 stateful evaluation contract
(``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md``, Section 7.4 and ``IF-2`` / ``IF-7``):

* Maintains a per-world :class:`RecurrentStateTable` across full episodes, dormant
  semigroup decay intervals, fission daughter spawns (``h_0 = 0``), and camp extinctions.
* Supports evaluation modes:
  - ``"full"``: Actor controls every decision from turn 0.
  - ``"takeover:K"``: H12 teacher controls turns ``0..K-1`` while the actor steps in
    **observer mode** feeding H12's actually ``executedAction`` into ``GRU-dt`` so
    ``h_t`` stays physically synchronized across the turn-``K`` handover.
  - ``"swap"`` / ``"swap:GROUPS"``: Selected action head groups are overridden by H12
    (via ``swap_merger`` or env support), and ``GRU-dt`` commits the **actually executed**
    post-merge action so ``h_t`` stays synchronized across every swapped turn.
* Computes exact ``float64`` continuous-time discounted ``qol_years`` and
  ``population_years`` (via :func:`discounted_interval_reward` /
  :func:`continuous_discount`), ``welfare_ratio_vs_h12``, ``extinction_rate``, and
  :class:`StabilityVerdict` telemetry via :class:`R6StabilityMonitor`.
* Enforces ``AGENTS.md`` sealed-seed guard refusing confirmation seeds ``3000-3059``
  unless an explicit ``allow_sealed_confirmation=True`` override is supplied.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch

from .r6_dagger import (
    SEALED_CONFIRMATION_END,
    SEALED_CONFIRMATION_START,
    _actor_forward_or_step,
    _coerce_vector,
    _extract_field,
    _extract_villages,
    _reset_bridge,
    _step_bridge,
    _village_to_wire_dict,
)
from .r6_memory import DormantDecayRates, ElderMemorySpec, RecurrentStateTable
from .r6_returns import HORIZON_YEARS, continuous_discount, discounted_interval_reward
from .r6_stability import (
    R6StabilityMonitor,
    R6TripwireThresholds,
    StabilityStatus,
    StabilityVerdict,
    compute_gru_hidden_rms_norm,
)

EVAL_REPORT_SCHEMA = "elder-r6-stateful-eval-v1"

EvalModeKind = Literal["full", "takeover", "swap"]
SwapMergerFn = Callable[[int, Any, tuple[str, ...]], Any]

_STATUS_RANK: dict[StabilityStatus, int] = {
    "ok": 0,
    "warn": 1,
    "rollback": 2,
    "abort": 3,
}

__all__ = [
    "EVAL_REPORT_SCHEMA",
    "EvalModeKind",
    "ParsedEvalMode",
    "R6EvalConfig",
    "R6EvalEpisodeResult",
    "R6EvalPanelResult",
    "R6StatefulEvalController",
    "SwapMergerFn",
    "guard_eval_world_seed",
    "parse_eval_mode",
]


def _require_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def guard_eval_world_seed(
    world_seed: int,
    *,
    allow_sealed_confirmation: bool = False,
    context: str = "r6_eval",
) -> int:
    """Refuse sealed confirmation seeds ``3000-3059`` unless explicitly authorized."""
    seed = _require_int(world_seed, "world_seed")
    if not isinstance(allow_sealed_confirmation, bool):
        raise ValueError("allow_sealed_confirmation must be a bool")
    if (
        not allow_sealed_confirmation
        and SEALED_CONFIRMATION_START <= seed <= SEALED_CONFIRMATION_END
    ):
        raise ValueError(
            f"{context} refuses sealed confirmation seed {seed} "
            f"({SEALED_CONFIRMATION_START}-{SEALED_CONFIRMATION_END}; pass "
            "allow_sealed_confirmation=True only for an explicitly authorized milestone)"
        )
    return seed


@dataclass(frozen=True)
class ParsedEvalMode:
    """Parsed representation of ``"full"``, ``"takeover:K"``, or ``"swap[:g1,g2]"``."""

    raw: str
    kind: EvalModeKind
    takeover_turn: int = 0
    swap_groups: tuple[str, ...] = ()


def parse_eval_mode(mode: str) -> ParsedEvalMode:
    """Parse canonical evaluation mode strings."""
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError(f"mode must be a non-empty string, got {mode!r}")
    text = mode.strip()
    if text == "full":
        return ParsedEvalMode(raw="full", kind="full", takeover_turn=0, swap_groups=())
    if text.startswith("takeover:"):
        k_str = text.split(":", 1)[1].strip()
        try:
            k_val = int(k_str)
        except ValueError as err:
            raise ValueError(f"Invalid takeover mode {mode!r}; expected 'takeover:<K>'") from err
        if k_val < 0:
            raise ValueError(f"takeover turn K must be >= 0, got {k_val}")
        return ParsedEvalMode(raw=text, kind="takeover", takeover_turn=k_val, swap_groups=())
    if text == "swap":
        return ParsedEvalMode(raw="swap", kind="swap", takeover_turn=0, swap_groups=())
    if text.startswith("swap:"):
        groups = tuple(g.strip() for g in text.split(":", 1)[1].split(",") if g.strip())
        if not groups:
            raise ValueError(f"Invalid swap mode {mode!r}; specify groups after 'swap:'")
        return ParsedEvalMode(raw=text, kind="swap", takeover_turn=0, swap_groups=groups)
    raise ValueError(
        f"Unsupported eval mode {mode!r}; expected 'full', 'takeover:<K>', or 'swap[:GROUPS]'"
    )


@dataclass(frozen=True)
class R6EvalConfig:
    """Configuration for :class:`R6StatefulEvalController`."""

    mode: str = "full"
    max_turns: int = 64
    horizon_years: float = HORIZON_YEARS
    branch_id: str = "eval"
    deterministic: bool = True
    allow_sealed_confirmation: bool = False
    qol_weight: float = 0.5

    def __post_init__(self) -> None:
        parse_eval_mode(self.mode)
        _require_int(self.max_turns, "max_turns", min_value=1)
        if (
            isinstance(self.horizon_years, bool)
            or not isinstance(self.horizon_years, (int, float))
            or not math.isfinite(float(self.horizon_years))
            or float(self.horizon_years) <= 0.0
        ):
            raise ValueError(f"horizon_years must be finite > 0, got {self.horizon_years!r}")
        if not isinstance(self.branch_id, str) or not self.branch_id:
            raise ValueError("branch_id must be a non-empty str")
        if not isinstance(self.deterministic, bool):
            raise ValueError("deterministic must be a bool")
        if not isinstance(self.allow_sealed_confirmation, bool):
            raise ValueError("allow_sealed_confirmation must be a bool")
        if (
            isinstance(self.qol_weight, bool)
            or not isinstance(self.qol_weight, (int, float))
            or not (0.0 <= float(self.qol_weight) <= 1.0)
        ):
            raise ValueError(f"qol_weight must lie in [0.0, 1.0], got {self.qol_weight!r}")


@dataclass(frozen=True)
class R6EvalEpisodeResult:
    """Per-world closed-loop evaluation summary with continuous-time welfare and telemetry."""

    world_seed: int
    mode: str
    turns_executed: int
    observer_turns: int
    actor_turns: int
    qol_years: float
    population_years: float
    h12_qol_years: float | None
    h12_population_years: float | None
    welfare_ratio_vs_h12: float | None
    extinct: bool
    extinction_rate: float
    final_active_camps: frozenset[int]
    final_dormant_camps: frozenset[int]
    stability_verdict: StabilityVerdict
    handover_hidden_states: Mapping[int, torch.Tensor]

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics to a JSON-compatible dictionary."""
        return {
            "schema": EVAL_REPORT_SCHEMA,
            "world_seed": self.world_seed,
            "mode": self.mode,
            "turns_executed": self.turns_executed,
            "observer_turns": self.observer_turns,
            "actor_turns": self.actor_turns,
            "qol_years": float(self.qol_years),
            "population_years": float(self.population_years),
            "h12_qol_years": None if self.h12_qol_years is None else float(self.h12_qol_years),
            "h12_population_years": (
                None if self.h12_population_years is None else float(self.h12_population_years)
            ),
            "welfare_ratio_vs_h12": (
                None if self.welfare_ratio_vs_h12 is None else float(self.welfare_ratio_vs_h12)
            ),
            "extinct": self.extinct,
            "extinction_rate": float(self.extinction_rate),
            "final_active_camps": sorted(self.final_active_camps),
            "final_dormant_camps": sorted(self.final_dormant_camps),
            "stability_status": self.stability_verdict.status,
            "stability_reasons": list(self.stability_verdict.reasons),
            "stability_metrics": dict(self.stability_verdict.metrics),
        }


@dataclass(frozen=True)
class R6EvalPanelResult:
    """Aggregated closed-loop evaluation summary across a multi-world panel."""

    mode: str
    world_seeds: tuple[int, ...]
    mean_qol_years: float
    mean_population_years: float
    mean_welfare_ratio_vs_h12: float | None
    mean_extinction_rate: float
    worst_stability_status: StabilityStatus
    per_world: tuple[R6EvalEpisodeResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": EVAL_REPORT_SCHEMA,
            "mode": self.mode,
            "world_seeds": list(self.world_seeds),
            "mean_qol_years": float(self.mean_qol_years),
            "mean_population_years": float(self.mean_population_years),
            "mean_welfare_ratio_vs_h12": (
                None
                if self.mean_welfare_ratio_vs_h12 is None
                else float(self.mean_welfare_ratio_vs_h12)
            ),
            "mean_extinction_rate": float(self.mean_extinction_rate),
            "worst_stability_status": self.worst_stability_status,
            "per_world": [r.to_dict() for r in self.per_world],
        }


def _compute_welfare_ratio(
    qol_years: float,
    population_years: float,
    h12_qol_years: float | None,
    h12_population_years: float | None,
    *,
    qol_weight: float,
) -> float | None:
    if h12_qol_years is None or h12_population_years is None:
        return None
    if h12_qol_years <= 0.0 or h12_population_years <= 0.0:
        return None
    q_ratio = qol_years / h12_qol_years
    p_ratio = population_years / h12_population_years
    return float(qol_weight * q_ratio + (1.0 - qol_weight) * p_ratio)


class R6StatefulEvalController:
    """Stateful evaluator owning a per-world :class:`RecurrentStateTable` and stability monitor."""

    def __init__(
        self,
        actor: Any,
        *,
        spec: ElderMemorySpec | None = None,
        decay_rates: DormantDecayRates | None = None,
        thresholds: R6TripwireThresholds | None = None,
    ) -> None:
        self.actor = actor
        self.spec: ElderMemorySpec = ElderMemorySpec() if spec is None else spec
        self.mem_table: RecurrentStateTable = RecurrentStateTable(self.spec)
        self.decay_rates: DormantDecayRates = (
            DormantDecayRates.log_spaced(self.spec) if decay_rates is None else decay_rates
        )
        self.decay_rates.validate(self.spec)
        self.stability_monitor: R6StabilityMonitor = R6StabilityMonitor(thresholds)

    def evaluate_world(
        self,
        bridge_or_env: Any,
        world_seed: int,
        *,
        config: R6EvalConfig | None = None,
        h12_baseline: tuple[float, float] | None = None,
        swap_merger: SwapMergerFn | None = None,
    ) -> R6EvalEpisodeResult:
        """Run one stateful closed-loop evaluation episode on ``world_seed``."""
        cfg = R6EvalConfig() if config is None else config
        seed = guard_eval_world_seed(
            world_seed,
            allow_sealed_confirmation=cfg.allow_sealed_confirmation,
            context="R6StatefulEvalController.evaluate_world",
        )
        parsed = parse_eval_mode(cfg.mode)
        branch_id = cfg.branch_id

        # Clear any stale entries for (seed, branch_id) before resetting.
        old_active, old_dormant = self.mem_table.camp_ids(seed, branch_id)
        for old_cid in old_active | old_dormant:
            self.mem_table.drop_camp(seed, branch_id, old_cid)

        step_resp = _reset_bridge(bridge_or_env, seed)
        init_days = float(_extract_field(step_resp, "world_days", "worldDays", 0.0))
        init_villages = _extract_villages(step_resp)

        wire_init: list[dict[str, Any]] = []
        seen_camps: set[int] = set()
        terminated_camps: set[int] = set()
        for v in init_villages:
            wd = _village_to_wire_dict(v)
            wd["episodeStart"] = True
            wire_init.append(wd)
            seen_camps.add(int(wd["campId"]))

        self.mem_table.on_step_villages(
            seed, branch_id, wire_init, world_days=init_days, decay_rates=self.decay_rates
        )

        # Continuous-time discounted accumulators (float64).
        qol_years = 0.0
        pop_years = 0.0
        cum_discount = 1.0
        turns_executed = 0
        observer_turns = 0
        actor_turns = 0
        handover_hidden: dict[int, torch.Tensor] = {}

        # Collected stability telemetry across turns.
        hidden_tensors: list[torch.Tensor] = []
        sat_readings: list[float] = []
        attn_ent_readings: list[float] = []

        for turn_idx in range(cfg.max_turns):
            is_observer_turn = parsed.kind == "takeover" and turn_idx < parsed.takeover_turn
            is_swap_turn = parsed.kind == "swap"

            cur_villages = _extract_villages(step_resp)
            cur_days = float(_extract_field(step_resp, "world_days", "worldDays", 0.0))
            cur_phase = float(_extract_field(step_resp, "season_phase", "seasonPhase", 0.0))

            pending_h: dict[int, torch.Tensor] = {}
            pending_ep: dict[int, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
            directives: dict[int, Any] = {}
            active_camps_this_turn: set[int] = set()
            dormant_camps_this_turn: set[int] = set()

            for v in cur_villages:
                cid = int(_extract_field(v, "camp_id", "campId"))
                seen_camps.add(cid)
                if bool(_extract_field(v, "terminated", "terminated", False)):
                    terminated_camps.add(cid)
                    continue
                if bool(_extract_field(v, "is_dormant", "isDormant", False)):
                    dormant_camps_this_turn.add(cid)
                    continue

                active_camps_this_turn.add(cid)
                if not self.mem_table.has(seed, branch_id, cid):
                    pid = int(_extract_field(v, "parent_camp_id", "parentCampId", -1))
                    self.mem_table.reset_camp(
                        seed, branch_id, cid, parent_camp_id=pid, last_days=cur_days
                    )

                state = self.mem_table.get(seed, branch_id, cid)
                dt_prev = float(_extract_field(v, "dt_prev_years", "dtPrevYears", 0.0))
                dt_next = float(_extract_field(v, "dt_next_years", "dtNextYears", 20.0))
                obs = _extract_field(v, "observation", "observation")

                directive, h_cand, telem, ep_buf_next, ep_valid_next = _actor_forward_or_step(
                    self.actor,
                    obs,
                    state,
                    dt_prev=dt_prev,
                    dt_next=dt_next,
                    season_phase=cur_phase,
                    observer_only=is_observer_turn,
                    deterministic=cfg.deterministic,
                )
                pending_h[cid] = h_cand
                pending_ep[cid] = (ep_buf_next, ep_valid_next)
                hidden_tensors.append(h_cand.detach())
                if "gru_gate_saturation" in telem:
                    sat_readings.append(telem["gru_gate_saturation"])
                if "min_attn_entropy" in telem:
                    attn_ent_readings.append(telem["min_attn_entropy"])

                if not is_observer_turn:
                    if is_swap_turn and swap_merger is not None:
                        directives[cid] = swap_merger(cid, directive, parsed.swap_groups)
                    elif is_swap_turn and isinstance(directive, Mapping):
                        merged = dict(directive)
                        merged["swapGroups"] = list(parsed.swap_groups)
                        directives[cid] = merged
                    elif directive is not None:
                        directives[cid] = directive

            if not active_camps_this_turn and not dormant_camps_this_turn:
                break

            next_resp = _step_bridge(
                bridge_or_env,
                None if is_observer_turn else directives,
                use_teacher=is_observer_turn,
            )
            next_days = float(_extract_field(next_resp, "world_days", "worldDays", cur_days))
            next_truncated = bool(
                _extract_field(next_resp, "horizon_truncated", "horizonTruncated", False)
            )
            next_villages = _extract_villages(next_resp)
            next_by_camp: dict[int, Any] = {
                int(_extract_field(v, "camp_id", "campId")): v for v in next_villages
            }

            # Accumulate continuous-time discounted QoL-years and Population-years in float64.
            step_dt = 0.0
            step_qol_sum = 0.0
            step_pop_sum = 0.0
            qol_count = 0
            for v in next_villages:
                cid = int(_extract_field(v, "camp_id", "campId"))
                seen_camps.add(cid)
                v_dt = float(_extract_field(v, "dt_prev_years", "dtPrevYears", 0.0))
                if v_dt > step_dt:
                    step_dt = v_dt
                if bool(_extract_field(v, "terminated", "terminated", False)):
                    terminated_camps.add(cid)
                    continue
                if bool(_extract_field(v, "is_dormant", "isDormant", False)):
                    continue
                qol_val = _extract_field(v, "qol", "qol")
                pop_val = _extract_field(v, "population", "population")
                if qol_val is not None:
                    step_qol_sum += float(qol_val)
                    qol_count += 1
                if pop_val is not None:
                    step_pop_sum += float(pop_val)

            if step_dt > 0.0:
                mean_qol = (step_qol_sum / qol_count) if qol_count > 0 else 0.0
                qol_years += cum_discount * float(
                    discounted_interval_reward(
                        mean_qol, step_dt, horizon_years=cfg.horizon_years
                    )
                )
                pop_years += cum_discount * float(
                    discounted_interval_reward(
                        step_pop_sum, step_dt, horizon_years=cfg.horizon_years
                    )
                )
                cum_discount *= float(
                    continuous_discount(step_dt, horizon_years=cfg.horizon_years)
                )

            # Commit Attempt-0 h_cand + ACTUALLY EXECUTED action into RecurrentStateTable.
            for cid in sorted(active_camps_this_turn):
                post_v = next_by_camp.get(cid)
                exec_raw = (
                    None
                    if post_v is None
                    else _extract_field(post_v, "executed_action", "executedAction")
                )
                fb_raw = (
                    None
                    if post_v is None
                    else _extract_field(post_v, "realized_feedback", "realizedFeedback")
                )
                if fb_raw is None and post_v is not None:
                    fb_raw = _extract_field(post_v, "feedback", "feedback")

                exec_vec = _coerce_vector(
                    exec_raw, self.spec.prev_action_dim, is_action_summary=True
                )
                fb_vec = _coerce_vector(fb_raw, self.spec.prev_feedback_dim)
                prev_state = self.mem_table.get(seed, branch_id, cid)
                ep_buf_c, ep_val_c = pending_ep[cid]
                self.mem_table.commit_step(
                    seed,
                    branch_id,
                    cid,
                    actor_h=pending_h[cid],
                    task_critic_h=prev_state.task_critic_h,
                    cost_feas_h=prev_state.cost_feas_h,
                    cost_guard_h=prev_state.cost_guard_h,
                    executed_action=exec_vec,
                    feedback=fb_vec,
                    world_days=next_days,
                    is_zero_time_retry=False,
                    task_critic_pop_h=prev_state.task_critic_pop_h,
                    episodic_buf=prev_state.episodic_buf if ep_buf_c is None else ep_buf_c,
                    episodic_valid=prev_state.episodic_valid if ep_val_c is None else ep_val_c,
                    task_critic_episodic_buf=prev_state.task_critic_episodic_buf,
                    task_critic_episodic_valid=prev_state.task_critic_episodic_valid,
                )

            # Apply dormant decay, fission daughter zero-init, and extinction drop.
            next_wire = [_village_to_wire_dict(v) for v in next_villages]
            self.mem_table.on_step_villages(
                seed,
                branch_id,
                next_wire,
                world_days=next_days,
                decay_rates=self.decay_rates,
            )

            # Capture exact synchronized hidden states at takeover boundary (end of turn K-1).
            if parsed.kind == "takeover" and turn_idx == parsed.takeover_turn - 1:
                act_h, dorm_h = self.mem_table.camp_ids(seed, branch_id)
                for cid in sorted(act_h | dorm_h):
                    handover_hidden[cid] = (
                        self.mem_table.get(seed, branch_id, cid).actor_h.detach().clone()
                    )

            turns_executed += 1
            if is_observer_turn:
                observer_turns += 1
            else:
                actor_turns += 1

            step_resp = next_resp
            if next_truncated:
                break

        final_active, final_dormant = self.mem_table.camp_ids(seed, branch_id)
        extinct = len(final_active) == 0 and len(final_dormant) == 0
        extinction_rate = len(terminated_camps) / max(1, len(seen_camps))

        # Evaluate stability monitor over episode telemetry.
        rms_norm: float | None = None
        if hidden_tensors:
            stacked = torch.cat(hidden_tensors, dim=0)
            rms_norm = compute_gru_hidden_rms_norm(stacked)
        mean_sat = (math.fsum(sat_readings) / len(sat_readings)) if sat_readings else None
        min_ent = min(attn_ent_readings) if attn_ent_readings else None
        verdict = self.stability_monitor.evaluate(
            gru_gate_saturation=mean_sat,
            gru_hidden_rms_norm=rms_norm,
            min_attn_entropy=min_ent,
        )

        h12_qol = None if h12_baseline is None else float(h12_baseline[0])
        h12_pop = None if h12_baseline is None else float(h12_baseline[1])
        welfare_ratio = _compute_welfare_ratio(
            qol_years, pop_years, h12_qol, h12_pop, qol_weight=cfg.qol_weight
        )

        return R6EvalEpisodeResult(
            world_seed=seed,
            mode=cfg.mode,
            turns_executed=turns_executed,
            observer_turns=observer_turns,
            actor_turns=actor_turns,
            qol_years=qol_years,
            population_years=pop_years,
            h12_qol_years=h12_qol,
            h12_population_years=h12_pop,
            welfare_ratio_vs_h12=welfare_ratio,
            extinct=extinct,
            extinction_rate=extinction_rate,
            final_active_camps=final_active,
            final_dormant_camps=final_dormant,
            stability_verdict=verdict,
            handover_hidden_states=handover_hidden,
        )

    def evaluate_panel(
        self,
        bridge_or_env: Any,
        world_seeds: Sequence[int],
        *,
        config: R6EvalConfig | None = None,
        h12_baselines: Mapping[int, tuple[float, float]] | None = None,
        swap_merger: SwapMergerFn | None = None,
    ) -> R6EvalPanelResult:
        """Evaluate across a sequence of world seeds, enforcing sealed-seed guard upfront."""
        cfg = R6EvalConfig() if config is None else config
        if not world_seeds:
            raise ValueError("world_seeds must be non-empty")
        validated_seeds = tuple(
            guard_eval_world_seed(
                s,
                allow_sealed_confirmation=cfg.allow_sealed_confirmation,
                context="R6StatefulEvalController.evaluate_panel",
            )
            for s in world_seeds
        )

        results: list[R6EvalEpisodeResult] = []
        worst_status: StabilityStatus = "ok"
        for seed in validated_seeds:
            baseline = None if h12_baselines is None else h12_baselines.get(seed)
            res = self.evaluate_world(
                bridge_or_env,
                seed,
                config=cfg,
                h12_baseline=baseline,
                swap_merger=swap_merger,
            )
            results.append(res)
            if _STATUS_RANK[res.stability_verdict.status] > _STATUS_RANK[worst_status]:
                worst_status = res.stability_verdict.status

        n = len(results)
        mean_qol = math.fsum(r.qol_years for r in results) / n
        mean_pop = math.fsum(r.population_years for r in results) / n
        mean_ext = math.fsum(r.extinction_rate for r in results) / n
        ratios = [r.welfare_ratio_vs_h12 for r in results if r.welfare_ratio_vs_h12 is not None]
        mean_ratio = (math.fsum(ratios) / len(ratios)) if ratios else None

        return R6EvalPanelResult(
            mode=cfg.mode,
            world_seeds=validated_seeds,
            mean_qol_years=mean_qol,
            mean_population_years=mean_pop,
            mean_welfare_ratio_vs_h12=mean_ratio,
            mean_extinction_rate=mean_ext,
            worst_stability_status=worst_status,
            per_world=tuple(results),
        )
