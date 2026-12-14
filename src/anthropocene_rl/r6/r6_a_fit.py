"""Stage-1 A-fit, Amendment-A gates, WP-C Stage-2 A refit, and Amendment-B warmup for r6.

Implements ``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md`` Sections 5.2, 5.3, and 7.4:

- **Stage-1 A-fit** (:func:`fit_r6_advantage_stage1`): fits :class:`ElderActionAdvantageV2`
  on H12-anchored folded-lambda numerical differences using noise-normalized anchored Huber
  loss (``1 / SE^2``, ``delta = 1.345``, zero unweighted candidate-menu centering).
- **Amendment-A Gates** (:func:`evaluate_amendment_a_gates`): float64 per-head
  ``signal`` (Pearson correlation), ``ordering`` (pairwise concordance), and ``slope``
  (calibration regression slope) checks.
- **WP-C Online Stage-2 A-Refit** (:func:`fit_r6_advantage_wp_c_stage2`): consumes
  :class:`PairedBranchRecord` pairs (``G_a - G_b`` weighted by ``(1 / p) * inv_var``,
  evaluated at ``root_mem_snapshot``) plus optional unbranched ``SingleBatch``
  (``G - V(s_t, h_t)``), updating :class:`ElderActionAdvantageV2` under strict stop-gradient
  with an explicit bitwise ``v_guard`` check asserting critic ``V`` parameters are 100%
  unchanged.
- **Amendment-B Warmup** (:func:`warmup_actor_update`): opt-in KL-capped
  (``WARMUP_KL_CAP = 0.005``) actor update using verified Stage-2 advantage with automatic
  transactional rollback of weights and AdamW moments on KL breach.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .r6_action_codec import (
    ActionSchema13Sample,
    ConditionalActionMasks,
    EntityActionAnnotations,
)
from .r6_actor_optim import restore_actor_and_optimizer, snapshot_actor_and_optimizer
from .r6_branches import PairedBranchRecord
from .r6_model import (
    ActionLatents,
    ElderActionAdvantageV2,
    ElderActorV2,
    ElderCostCriticsV2,
    ElderTaskCriticV2,
    EncodedObservation,
)

AFIT_CONFIG_SCHEMA: Final[str] = "elder-r6-a-fit-config-v1"
WARMUP_KL_CAP: Final[float] = 0.005
ADVANTAGE_HEAD_NAMES: Final[tuple[str, ...]] = ("qol", "pop", "feas", "guard")


def _require_pos_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {out}")
    return out


def _require_nonneg_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {out}")
    return out


@dataclass(frozen=True)
class R6AFitConfig:
    """Locked Stage-1 / WP-C Stage-2 A-fit and Amendment-A/B hyperparameters."""

    lr: float = 3e-4
    weight_decay: float = 1e-4
    huber_delta: float = 1.345
    max_grad_norm: float = 1.0
    warmup_kl_cap: float = WARMUP_KL_CAP
    min_signal: float = 0.10
    min_ordering: float = 0.55
    slope_bounds: tuple[float, float] = (0.25, 2.0)
    unbranched_weight: float = 0.25

    def __post_init__(self) -> None:
        _require_pos_float(self.lr, "lr")
        _require_nonneg_float(self.weight_decay, "weight_decay")
        _require_pos_float(self.huber_delta, "huber_delta")
        _require_pos_float(self.max_grad_norm, "max_grad_norm")
        _require_pos_float(self.warmup_kl_cap, "warmup_kl_cap")
        _require_nonneg_float(self.min_signal, "min_signal")
        ordering = _require_nonneg_float(self.min_ordering, "min_ordering")
        if ordering > 1.0:
            raise ValueError(f"min_ordering must be in [0, 1], got {ordering}")
        if (
            not isinstance(self.slope_bounds, tuple)
            or len(self.slope_bounds) != 2
            or not (0.0 < self.slope_bounds[0] < self.slope_bounds[1])
        ):
            raise ValueError(
                f"slope_bounds must be (low, high) with 0 < low < high, got {self.slope_bounds!r}"
            )
        _require_nonneg_float(self.unbranched_weight, "unbranched_weight")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": AFIT_CONFIG_SCHEMA,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "huber_delta": self.huber_delta,
            "max_grad_norm": self.max_grad_norm,
            "warmup_kl_cap": self.warmup_kl_cap,
            "min_signal": self.min_signal,
            "min_ordering": self.min_ordering,
            "slope_bounds": list(self.slope_bounds),
            "unbranched_weight": self.unbranched_weight,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> R6AFitConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("R6AFitConfig payload must be a Mapping")
        data = dict(payload)
        schema = data.pop("schema", None)
        if schema is not None and schema != AFIT_CONFIG_SCHEMA:
            raise ValueError(f"unexpected R6AFitConfig schema {schema!r}")
        if "slope_bounds" in data:
            sb = data["slope_bounds"]
            data["slope_bounds"] = (float(sb[0]), float(sb[1]))
        return cls(**data)


# ---------------------------------------------------------------------------
# Amendment-A Per-Head Calibration Gates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeadAmendmentAMetrics:
    """Float64 Amendment-A calibration metrics for one objective head."""

    head: str
    signal: float
    ordering: float
    slope: float
    passed: bool
    count: int


@dataclass(frozen=True)
class AmendmentAGateReport:
    """Aggregated Amendment-A promotion gate report across all evaluated heads."""

    per_head: dict[str, HeadAmendmentAMetrics]
    all_passed: bool


def _pearson_and_slope_f64(
    preds: np.ndarray[Any, Any],
    targets: np.ndarray[Any, Any],
    weights: np.ndarray[Any, Any] | None = None,
) -> tuple[float, float]:
    n = int(preds.size)
    if n < 2:
        return 0.0, 0.0
    p = preds.astype(np.float64, copy=False)
    t = targets.astype(np.float64, copy=False)
    if weights is None:
        w = np.ones(n, dtype=np.float64) / float(n)
    else:
        w_raw = np.asarray(weights, dtype=np.float64)
        w_sum = float(np.sum(w_raw))
        if w_sum <= 0.0:
            return 0.0, 0.0
        w = w_raw / w_sum

    p_mean = float(np.sum(w * p))
    t_mean = float(np.sum(w * t))
    dp = p - p_mean
    dt = t - t_mean
    var_p = float(np.sum(w * dp * dp))
    var_t = float(np.sum(w * dt * dt))
    cov = float(np.sum(w * dp * dt))
    if var_p <= 1e-18 or var_t <= 1e-18:
        return 0.0, 0.0
    corr = cov / math.sqrt(var_p * var_t)
    slope = cov / var_p
    return float(corr), float(slope)


def _concordance_f64(preds: np.ndarray[Any, Any], targets: np.ndarray[Any, Any]) -> float:
    n = int(preds.size)
    if n < 2:
        return 0.5
    p = preds.astype(np.float64, copy=False)
    t = targets.astype(np.float64, copy=False)
    if n > 2048:
        idx = np.linspace(0, n - 1, 2048, dtype=np.int64)
        p, t = p[idx], t[idx]
    dp = p[:, None] - p[None, :]
    dt = t[:, None] - t[None, :]
    tri = np.triu(np.ones((p.size, p.size), dtype=np.bool_), k=1)
    valid = tri & (dt != 0.0)
    total = int(valid.sum())
    if total == 0:
        return 0.5
    prod = dp[valid] * dt[valid]
    conc = float((prod > 0.0).sum()) + 0.5 * float((prod == 0.0).sum())
    return conc / float(total)


def evaluate_amendment_a_gates(
    predictions: Mapping[str, torch.Tensor | np.ndarray[Any, Any]],
    targets: Mapping[str, torch.Tensor | np.ndarray[Any, Any]],
    config: R6AFitConfig,
    *,
    weights: Mapping[str, torch.Tensor | np.ndarray[Any, Any]] | None = None,
) -> AmendmentAGateReport:
    """Evaluate per-head Amendment-A gates: ``signal``, ``ordering``, and ``slope``."""
    per_head: dict[str, HeadAmendmentAMetrics] = {}
    low_slope, high_slope = config.slope_bounds
    for head in sorted(predictions):
        if head not in targets:
            raise KeyError(f"targets missing head {head!r}")
        p_raw = predictions[head]
        t_raw = targets[head]
        p_np = (
            p_raw.detach().cpu().to(torch.float64).numpy().reshape(-1)
            if isinstance(p_raw, torch.Tensor)
            else np.asarray(p_raw, dtype=np.float64).reshape(-1)
        )
        t_np = (
            t_raw.detach().cpu().to(torch.float64).numpy().reshape(-1)
            if isinstance(t_raw, torch.Tensor)
            else np.asarray(t_raw, dtype=np.float64).reshape(-1)
        )
        if p_np.shape != t_np.shape:
            raise ValueError(f"head {head!r} shape mismatch: {p_np.shape} != {t_np.shape}")
        w_np: np.ndarray[Any, Any] | None = None
        if weights is not None and head in weights:
            w_raw = weights[head]
            w_np = (
                w_raw.detach().cpu().to(torch.float64).numpy().reshape(-1)
                if isinstance(w_raw, torch.Tensor)
                else np.asarray(w_raw, dtype=np.float64).reshape(-1)
            )
        signal, slope = _pearson_and_slope_f64(p_np, t_np, w_np)
        ordering = _concordance_f64(p_np, t_np)
        passed = (
            signal >= config.min_signal
            and ordering >= config.min_ordering
            and low_slope <= slope <= high_slope
        )
        per_head[head] = HeadAmendmentAMetrics(
            head=head,
            signal=signal,
            ordering=ordering,
            slope=slope,
            passed=passed,
            count=int(p_np.size),
        )
    all_ok = bool(per_head) and all(m.passed for m in per_head.values())
    return AmendmentAGateReport(per_head=per_head, all_passed=all_ok)


# ---------------------------------------------------------------------------
# Stage-1 A-Fit (H12-Anchored Folded-Lambda Noise-Normalized Huber)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage1AnchorBatch:
    """Batch of H12-anchored candidate pairs for Stage-1 A-fit (no menu centering)."""

    encoded_critic: EncodedObservation
    critic_h_t: torch.Tensor  # [B, gru_dim]
    candidate_action: ActionSchema13Sample | EntityActionAnnotations
    anchor_action: ActionSchema13Sample | EntityActionAnnotations
    population: torch.Tensor  # [B] int64
    target_diff: Mapping[str, torch.Tensor]  # per-head G(cand) - G(anchor) [B]
    se_diff: Mapping[str, torch.Tensor]  # per-head SE > 0 [B]
    horizon_years: torch.Tensor | float = 400.0
    continuation_policy: torch.Tensor | int = 0
    branch_stream_type: torch.Tensor | int = 0
    personality: torch.Tensor | None = None
    conditional_masks_cand: ConditionalActionMasks | None = None
    conditional_masks_anchor: ConditionalActionMasks | None = None
    scout_dispatch_population: torch.Tensor | None = None


@dataclass(frozen=True)
class Stage1AFitMetrics:
    """Float64 metrics emitted by :func:`fit_r6_advantage_stage1`."""

    total_loss: float
    loss_per_head: dict[str, float]
    gate_report: AmendmentAGateReport
    steps: int


def fit_r6_advantage_stage1(
    advantage_head: ElderActionAdvantageV2,
    batches: Sequence[Stage1AnchorBatch],
    config: R6AFitConfig,
    *,
    optimizer: torch.optim.Optimizer,
    epochs: int = 1,
) -> Stage1AFitMetrics:
    """Fit ``ElderActionAdvantageV2`` on H12-anchored differences with ``1/SE^2`` Huber loss.

    Zero unweighted candidate-menu centering: each candidate is compared directly against
    its paired H12 anchor via ``pred_diff = A(s, h, a_cand) - A(s, h, a_anchor)``.
    """
    if not batches:
        raise ValueError("fit_r6_advantage_stage1 requires at least one batch")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs must be int >= 1, got {epochs!r}")

    device = next(advantage_head.parameters()).device
    advantage_head.train()

    sum_total = 0.0
    sum_head = {h: 0.0 for h in ADVANTAGE_HEAD_NAMES}
    steps = 0

    for _ in range(epochs):
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            pred_cand = advantage_head(
                batch.encoded_critic,
                batch.critic_h_t,
                batch.candidate_action,
                population=batch.population,
                conditional_masks=batch.conditional_masks_cand,
                scout_dispatch_population=batch.scout_dispatch_population,
                horizon_years=batch.horizon_years,
                continuation_policy=batch.continuation_policy,
                branch_stream_type=batch.branch_stream_type,
                personality=batch.personality,
            )
            pred_anchor = advantage_head(
                batch.encoded_critic,
                batch.critic_h_t,
                batch.anchor_action,
                population=batch.population,
                conditional_masks=batch.conditional_masks_anchor,
                scout_dispatch_population=batch.scout_dispatch_population,
                horizon_years=batch.horizon_years,
                continuation_policy=batch.continuation_policy,
                branch_stream_type=batch.branch_stream_type,
                personality=batch.personality,
            )

            total_loss = torch.zeros((), dtype=torch.float32, device=device)
            active_heads = 0
            for head in ADVANTAGE_HEAD_NAMES:
                if head not in batch.target_diff:
                    continue
                target = batch.target_diff[head].to(device=device, dtype=torch.float32)
                se = batch.se_diff[head].to(device=device, dtype=torch.float32).clamp(min=1e-6)
                pred_diff = pred_cand[head] - pred_anchor[head]
                # Standardized residual u = (pred - target) / SE -> quadratic region is
                # exact 0.5 * (pred - target)^2 / SE^2, linear above huber_delta (1.345).
                std_resid = (pred_diff - target) / se
                h_loss = F.huber_loss(
                    std_resid,
                    torch.zeros_like(std_resid),
                    delta=config.huber_delta,
                    reduction="mean",
                )
                total_loss = total_loss + h_loss
                sum_head[head] += float(h_loss.detach().item())
                active_heads += 1

            if active_heads == 0:
                continue
            total_loss = total_loss / float(active_heads)
            torch.autograd.backward(total_loss)
            nn.utils.clip_grad_norm_(advantage_head.parameters(), config.max_grad_norm)
            optimizer.step()
            sum_total += float(total_loss.detach().item())
            steps += 1

    # Evaluate Amendment-A gates on the supplied batches under no_grad.
    was_train = advantage_head.training
    advantage_head.eval()
    eval_preds: dict[str, list[torch.Tensor]] = {h: [] for h in ADVANTAGE_HEAD_NAMES}
    eval_targs: dict[str, list[torch.Tensor]] = {h: [] for h in ADVANTAGE_HEAD_NAMES}
    eval_weights: dict[str, list[torch.Tensor]] = {h: [] for h in ADVANTAGE_HEAD_NAMES}
    try:
        with torch.no_grad():
            for batch in batches:
                pc = advantage_head(
                    batch.encoded_critic,
                    batch.critic_h_t,
                    batch.candidate_action,
                    population=batch.population,
                    conditional_masks=batch.conditional_masks_cand,
                    scout_dispatch_population=batch.scout_dispatch_population,
                    horizon_years=batch.horizon_years,
                    continuation_policy=batch.continuation_policy,
                    branch_stream_type=batch.branch_stream_type,
                    personality=batch.personality,
                )
                pa = advantage_head(
                    batch.encoded_critic,
                    batch.critic_h_t,
                    batch.anchor_action,
                    population=batch.population,
                    conditional_masks=batch.conditional_masks_anchor,
                    scout_dispatch_population=batch.scout_dispatch_population,
                    horizon_years=batch.horizon_years,
                    continuation_policy=batch.continuation_policy,
                    branch_stream_type=batch.branch_stream_type,
                    personality=batch.personality,
                )
                for head in ADVANTAGE_HEAD_NAMES:
                    if head not in batch.target_diff:
                        continue
                    eval_preds[head].append((pc[head] - pa[head]).detach().cpu())
                    eval_targs[head].append(batch.target_diff[head].detach().cpu())
                    se = batch.se_diff[head].detach().cpu().to(torch.float64).clamp(min=1e-6)
                    eval_weights[head].append(1.0 / (se * se))
    finally:
        advantage_head.train(was_train)

    preds_cat = {h: torch.cat(v, dim=0) for h, v in eval_preds.items() if v}
    targs_cat = {h: torch.cat(v, dim=0) for h, v in eval_targs.items() if v}
    weights_cat = {h: torch.cat(v, dim=0) for h, v in eval_weights.items() if v}
    gate_report = evaluate_amendment_a_gates(preds_cat, targs_cat, config, weights=weights_cat)

    denom = float(max(steps, 1))
    return Stage1AFitMetrics(
        total_loss=sum_total / denom,
        loss_per_head={h: v / denom for h, v in sum_head.items()},
        gate_report=gate_report,
        steps=steps,
    )


# ---------------------------------------------------------------------------
# WP-C Online Stage-2 A-Refit with Strict Bitwise v_guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairedBranchAdvantageSample:
    """One WP-B ``PairedBranchRecord`` paired with root obs and candidate actions ``(a, b)``."""

    record: PairedBranchRecord
    root_obs: Mapping[str, torch.Tensor]  # [1, ...] single-decision root observation
    action_a: ActionSchema13Sample | EntityActionAnnotations
    action_b: ActionSchema13Sample | EntityActionAnnotations
    population: torch.Tensor  # [1] int64
    return_diffs: Mapping[str, float] | None = None  # optional per-head (G_a - G_b)
    personality: torch.Tensor | None = None
    horizon_years: float = 400.0
    continuation_policy: int = 1  # actor_pi
    branch_stream_type: int = 5  # wpb


@dataclass(frozen=True)
class UnbranchedSingleBatch:
    """Optional unbranched on-policy batch ``G - V(s_t, h_t)`` mixed into WP-C Stage-2."""

    encoded_critic: EncodedObservation
    critic_h_t: torch.Tensor  # [B, gru_dim]
    action: ActionSchema13Sample | EntityActionAnnotations
    population: torch.Tensor  # [B] int64
    target_advantages: Mapping[str, torch.Tensor]  # per-head G - V(s_t, h_t) [B]
    personality: torch.Tensor | None = None
    horizon_years: torch.Tensor | float = 400.0
    continuation_policy: torch.Tensor | int = 1
    branch_stream_type: torch.Tensor | int = 4  # ppo


@dataclass(frozen=True)
class Stage2WPCMetrics:
    """Float64 metrics and bitwise ``v_guard`` verification for WP-C Stage-2 refit."""

    total_loss: float
    paired_loss: float
    unbranched_loss: float
    paired_count: int
    v_guard_passed: bool
    grad_norm: float


def _snapshot_module_params(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in module.named_parameters()}


def _assert_v_guard_unchanged(
    modules: Sequence[nn.Module],
    snapshots: Sequence[Mapping[str, torch.Tensor]],
) -> None:
    for mod, snap in zip(modules, snapshots, strict=True):
        for name, param in mod.named_parameters():
            if not torch.equal(param.detach(), snap[name]):
                raise RuntimeError(
                    f"v_guard violation: critic V parameter {name!r} mutated during Stage-2 A refit"
                )


def fit_r6_advantage_wp_c_stage2(
    advantage_head: ElderActionAdvantageV2,
    task_critic: ElderTaskCriticV2,
    paired_samples: Sequence[PairedBranchAdvantageSample],
    config: R6AFitConfig,
    *,
    optimizer: torch.optim.Optimizer,
    unbranched_batch: UnbranchedSingleBatch | None = None,
    cost_critics: ElderCostCriticsV2 | None = None,
) -> Stage2WPCMetrics:
    """WP-C online Stage-2 A-refit on ``PairedBranchRecord`` pairs + strict bitwise ``v_guard``.

    Weights each paired branch difference ``G_a - G_b`` by ``(1 / branch_prob) * inv_var_weight``
    evaluated on the exact stored ``record.root_mem_snapshot`` hidden state under strict
    stop-gradient, and verifies bitwise immutability of every critic ``V`` parameter.
    """
    if not paired_samples and unbranched_batch is None:
        raise ValueError("fit_r6_advantage_wp_c_stage2 requires paired_samples or unbranched_batch")

    guarded_modules: list[nn.Module] = [task_critic]
    if cost_critics is not None:
        guarded_modules.append(cost_critics)
    v_snapshots = [_snapshot_module_params(m) for m in guarded_modules]

    device = next(advantage_head.parameters()).device
    advantage_head.train()
    optimizer.zero_grad(set_to_none=True)

    was_tc_train = task_critic.training
    task_critic.eval()

    paired_loss = torch.zeros((), dtype=torch.float32, device=device)
    paired_weight_sum = 0.0
    try:
        for sample in paired_samples:
            rec = sample.record
            if rec.focal_camp_id not in rec.root_mem_snapshot.entries:
                raise KeyError(
                    f"focal_camp_id={rec.focal_camp_id} missing from root_mem_snapshot"
                )
            root_state = rec.root_mem_snapshot.entries[rec.focal_camp_id]
            root_h = root_state.task_critic_h.to(device=device, dtype=torch.float32).reshape(1, -1)

            with torch.no_grad():
                encoded_root = task_critic.encoder(
                    sample.root_obs, personality=sample.personality, return_attn_entropy=False
                )

            pred_a = advantage_head(
                encoded_root,
                root_h,
                sample.action_a,
                population=sample.population.to(device=device),
                horizon_years=sample.horizon_years,
                continuation_policy=sample.continuation_policy,
                branch_stream_type=sample.branch_stream_type,
                personality=sample.personality,
            )
            pred_b = advantage_head(
                encoded_root,
                root_h,
                sample.action_b,
                population=sample.population.to(device=device),
                horizon_years=sample.horizon_years,
                continuation_policy=sample.continuation_policy,
                branch_stream_type=sample.branch_stream_type,
                personality=sample.personality,
            )

            ht_inv_var_w = (1.0 / rec.branch_prob) * rec.inv_var_weight
            diffs: Mapping[str, float] = (
                sample.return_diffs
                if sample.return_diffs is not None
                else {"qol": rec.return_difference}
            )
            sample_head_loss = torch.zeros((), dtype=torch.float32, device=device)
            n_heads = 0
            for head, diff_val in diffs.items():
                if head not in pred_a:
                    raise KeyError(f"unknown objective head {head!r} in return_diffs")
                target_t = torch.tensor([float(diff_val)], dtype=torch.float32, device=device)
                pred_diff = pred_a[head] - pred_b[head]
                sample_head_loss = sample_head_loss + F.huber_loss(
                    pred_diff, target_t, delta=config.huber_delta, reduction="mean"
                )
                n_heads += 1
            if n_heads > 0:
                paired_loss = paired_loss + float(ht_inv_var_w) * (
                    sample_head_loss / float(n_heads)
                )
                paired_weight_sum += float(ht_inv_var_w)
    finally:
        task_critic.train(was_tc_train)

    if paired_weight_sum > 0.0:
        paired_loss = paired_loss / float(paired_weight_sum)

    unbranched_loss = torch.zeros((), dtype=torch.float32, device=device)
    if unbranched_batch is not None and config.unbranched_weight > 0.0:
        pred_u = advantage_head(
            unbranched_batch.encoded_critic,
            unbranched_batch.critic_h_t,
            unbranched_batch.action,
            population=unbranched_batch.population.to(device=device),
            horizon_years=unbranched_batch.horizon_years,
            continuation_policy=unbranched_batch.continuation_policy,
            branch_stream_type=unbranched_batch.branch_stream_type,
            personality=unbranched_batch.personality,
        )
        u_heads = 0
        for head, targ in unbranched_batch.target_advantages.items():
            if head not in pred_u:
                raise KeyError(f"unknown objective head {head!r} in unbranched target_advantages")
            unbranched_loss = unbranched_loss + F.huber_loss(
                pred_u[head],
                targ.to(device=device, dtype=torch.float32),
                delta=config.huber_delta,
                reduction="mean",
            )
            u_heads += 1
        if u_heads > 0:
            unbranched_loss = unbranched_loss / float(u_heads)

    total_loss = paired_loss + (
        config.unbranched_weight * unbranched_loss if unbranched_batch is not None else 0.0
    )
    torch.autograd.backward(total_loss)
    grad_norm = float(
        nn.utils.clip_grad_norm_(advantage_head.parameters(), config.max_grad_norm).item()
    )
    optimizer.step()

    # Strict bitwise v_guard check: critic V parameters MUST be 100% unchanged!
    _assert_v_guard_unchanged(guarded_modules, v_snapshots)

    return Stage2WPCMetrics(
        total_loss=float(total_loss.detach().item()),
        paired_loss=float(paired_loss.detach().item()),
        unbranched_loss=float(unbranched_loss.detach().item()),
        paired_count=len(paired_samples),
        v_guard_passed=True,
        grad_norm=grad_norm,
    )


# ---------------------------------------------------------------------------
# Amendment-B KL-Capped Warmup Actor Update with Transactional Rollback
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WarmupActorUpdateResult:
    """Result of Amendment-B KL-capped :func:`warmup_actor_update`."""

    applied: bool
    rolled_back: bool
    approx_kl: float
    kl_cap: float
    surrogate_loss: float
    grad_norm: float


def _nonnegative_k3_kl_f64(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    m = mask.to(device=new_logp.device, dtype=torch.bool)
    if not bool(m.any().item()):
        return 0.0
    log_ratio = (new_logp[m].to(torch.float64) - old_logp[m].to(torch.float64)).clamp(-50.0, 50.0)
    k3 = torch.expm1(log_ratio) - log_ratio
    val = float(k3.mean().item())
    return max(0.0, val) if math.isfinite(val) else float("inf")


def warmup_actor_update(
    actor: ElderActorV2,
    optimizer: torch.optim.Optimizer,
    obs_seq: Mapping[str, torch.Tensor],
    obs_masks_seq: Mapping[str, torch.Tensor],
    actions_seq: ActionSchema13Sample,
    latents_seq: ActionLatents,
    advantages: torch.Tensor,
    *,
    dt_prev_seq: torch.Tensor,
    dt_next_seq: torch.Tensor,
    season_phase_seq: torch.Tensor,
    config: R6AFitConfig,
    prev_executed_action_seq: torch.Tensor | None = None,
    prev_feedback_seq: torch.Tensor | None = None,
    personality_seq: torch.Tensor | None = None,
    h_init: torch.Tensor | None = None,
    episode_start: torch.Tensor | None = None,
    is_dormant: torch.Tensor | None = None,
    is_zero_time_retry: torch.Tensor | None = None,
    episodic_buf_init: torch.Tensor | None = None,
    episodic_valid_init: torch.Tensor | None = None,
    loss_valid_actor: torch.Tensor | None = None,
    clip_eps: float = 0.2,
) -> WarmupActorUpdateResult:
    """Opt-in Amendment-B KL-capped (``WARMUP_KL_CAP = 0.005``) actor warmup update.

    Snapshots ``actor`` and ``optimizer`` before stepping and transactionally rolls back
    both weights and optimizer moments if post-step nonnegative k3 approx-KL exceeds
    ``config.warmup_kl_cap`` (or becomes non-finite).
    """
    _require_pos_float(clip_eps, "clip_eps")
    device = next(actor.parameters()).device
    snap = snapshot_actor_and_optimizer(actor, optimizer)

    bsz, seq_len = dt_prev_seq.shape
    active = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
    if is_dormant is not None:
        active = active & (~is_dormant.to(device=device, dtype=torch.bool))
    if loss_valid_actor is not None:
        active = active & loss_valid_actor.to(device=device, dtype=torch.bool)
    if not bool(active.any().item()):
        return WarmupActorUpdateResult(
            applied=False,
            rolled_back=False,
            approx_kl=0.0,
            kl_cap=config.warmup_kl_cap,
            surrogate_loss=0.0,
            grad_norm=0.0,
        )

    was_train = actor.training
    actor.eval()
    with torch.no_grad():
        old_out = actor.evaluate_sequence(
            obs_seq,
            obs_masks_seq,
            actions_seq,
            latents_seq,
            dt_prev_seq=dt_prev_seq,
            dt_next_seq=dt_next_seq,
            season_phase_seq=season_phase_seq,
            prev_executed_action_seq=prev_executed_action_seq,
            prev_feedback_seq=prev_feedback_seq,
            personality_seq=personality_seq,
            h_init=h_init,
            episode_start=episode_start,
            is_dormant=is_dormant,
            is_zero_time_retry=is_zero_time_retry,
            episodic_buf_init=episodic_buf_init,
            episodic_valid_init=episodic_valid_init,
            action_history_dropout=0.0,
        )
        old_logp = old_out.total_log_prob.detach()

    actor.train()
    optimizer.zero_grad(set_to_none=True)
    cur_out = actor.evaluate_sequence(
        obs_seq,
        obs_masks_seq,
        actions_seq,
        latents_seq,
        dt_prev_seq=dt_prev_seq,
        dt_next_seq=dt_next_seq,
        season_phase_seq=season_phase_seq,
        prev_executed_action_seq=prev_executed_action_seq,
        prev_feedback_seq=prev_feedback_seq,
        personality_seq=personality_seq,
        h_init=h_init,
        episode_start=episode_start,
        is_dormant=is_dormant,
        is_zero_time_retry=is_zero_time_retry,
        episodic_buf_init=episodic_buf_init,
        episodic_valid_init=episodic_valid_init,
        action_history_dropout=0.0,
    )
    adv = advantages.to(device=device, dtype=torch.float32).detach()
    log_ratio = (cur_out.total_log_prob - old_logp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
    mask_f = active.to(dtype=torch.float32)
    surrogate_loss = -(torch.minimum(surr1, surr2) * mask_f).sum() / mask_f.sum().clamp(min=1.0)

    torch.autograd.backward(surrogate_loss)
    grad_norm = float(nn.utils.clip_grad_norm_(actor.parameters(), config.max_grad_norm).item())
    optimizer.step()

    actor.eval()
    with torch.no_grad():
        post_out = actor.evaluate_sequence(
            obs_seq,
            obs_masks_seq,
            actions_seq,
            latents_seq,
            dt_prev_seq=dt_prev_seq,
            dt_next_seq=dt_next_seq,
            season_phase_seq=season_phase_seq,
            prev_executed_action_seq=prev_executed_action_seq,
            prev_feedback_seq=prev_feedback_seq,
            personality_seq=personality_seq,
            h_init=h_init,
            episode_start=episode_start,
            is_dormant=is_dormant,
            is_zero_time_retry=is_zero_time_retry,
            episodic_buf_init=episodic_buf_init,
            episodic_valid_init=episodic_valid_init,
            action_history_dropout=0.0,
        )
        approx_kl = _nonnegative_k3_kl_f64(post_out.total_log_prob, old_logp, active)

    actor.train(was_train)
    surr_val = float(surrogate_loss.detach().item())
    if (
        not math.isfinite(surr_val)
        or not math.isfinite(approx_kl)
        or approx_kl > config.warmup_kl_cap
    ):
        restore_actor_and_optimizer(actor, optimizer, snap)
        return WarmupActorUpdateResult(
            applied=False,
            rolled_back=True,
            approx_kl=approx_kl,
            kl_cap=config.warmup_kl_cap,
            surrogate_loss=surr_val,
            grad_norm=grad_norm,
        )

    return WarmupActorUpdateResult(
        applied=True,
        rolled_back=False,
        approx_kl=approx_kl,
        kl_cap=config.warmup_kl_cap,
        surrogate_loss=surr_val,
        grad_norm=grad_norm,
    )


__all__ = [
    "ADVANTAGE_HEAD_NAMES",
    "AFIT_CONFIG_SCHEMA",
    "WARMUP_KL_CAP",
    "AmendmentAGateReport",
    "HeadAmendmentAMetrics",
    "PairedBranchAdvantageSample",
    "R6AFitConfig",
    "Stage1AFitMetrics",
    "Stage1AnchorBatch",
    "Stage2WPCMetrics",
    "UnbranchedSingleBatch",
    "WarmupActorUpdateResult",
    "evaluate_amendment_a_gates",
    "fit_r6_advantage_stage1",
    "fit_r6_advantage_wp_c_stage2",
    "warmup_actor_update",
]
