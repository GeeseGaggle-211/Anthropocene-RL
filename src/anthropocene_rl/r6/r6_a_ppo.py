"""Unbiased Causal Stage-by-Stage Q-Prop and B2 parallel parity estimators for Round 6 PPO.

Implements the zero-bias autoregressive control-variate estimator locked in
``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md`` §4.3 (``Q7``, ``Q9``, ``IF-5``):

- **Causal Stage-by-Stage Q-Prop (``autoregressive=True``):** For stage ``m`` of the
  4-stage autoregressive policy ``pi_theta(a) = prod_m pi_{theta,m}(a_m | H_t, a_{<m})``,
  the counterfactual surrogate ``f_m(H_t, a_{<m}, a_m)`` is evaluated using the frozen
  reference actor's deterministic downstream continuation ``a_det_ref_{>m}(H_t, a_{<m}, a_m)``
  with recomputed conditional downstream masks (never holding realized ``a_{>m}`` fixed,
  which breaks conditional independence and introduces gradient bias).
  The stage objective combines the PPO-clipped score-function surrogate on
  ``A_tilde_m = GAE - eta_m * (f_m(a_m) - stopgrad(E_m))`` with the explicit differentiable
  expectation correction ``+ eta_m * E_m(theta)``:
  - Discrete stages: exact enumeration over legal options.
  - Continuous stages: self-normalized importance-weighted value estimate paired with an
    exact leave-one-out importance-weighted gradient carrier over ``M >= 2`` keyed draws.
- **Lagged D7 Variance Gate:** Float64 optimal linear control-variate coefficient
  ``eta* = clip(Cov(G, f) / Var(f), 0, eta_max)``, gated to ``0.0`` whenever
  ``R^2 < min_r2`` or ``Var(f) <= 1e-12``.
- **Parallel B2 Parity Mode (``autoregressive=False``):** Drop-in compatibility wrapper
  for ``M1``/``M2`` factorized-head ablations matching ``r5`` ``labor_a_ppo.py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
import torch

DEFAULT_ETA_MAX: Final[float] = 1.0
DEFAULT_MIN_CORR_SQ: Final[float] = 0.25
DEFAULT_CONTINUOUS_LOO_DRAWS: Final[int] = 16
DEFAULT_CLIP_EPS: Final[float] = 0.2
_VAR_FLOOR: Final[float] = 1e-12
_LEGAL_LOGP_THRESHOLD: Final[float] = -1e8


@dataclass(frozen=True)
class CausalQPropConfig:
    """Hyperparameters governing Causal Stage-by-Stage Q-Prop and B2 parity mode."""

    autoregressive: bool = True
    eta_max: float = DEFAULT_ETA_MAX
    variance_gate_min_corr_sq: float = DEFAULT_MIN_CORR_SQ
    continuous_loo_draws: int = DEFAULT_CONTINUOUS_LOO_DRAWS
    clip_eps: float = DEFAULT_CLIP_EPS

    def __post_init__(self) -> None:
        if not isinstance(self.autoregressive, bool):
            raise ValueError(
                f"autoregressive must be bool, got {type(self.autoregressive).__name__}"
            )
        if not math.isfinite(self.eta_max) or self.eta_max < 0.0:
            raise ValueError(f"eta_max must be finite and >= 0, got {self.eta_max!r}")
        if (
            not math.isfinite(self.variance_gate_min_corr_sq)
            or not (0.0 <= self.variance_gate_min_corr_sq <= 1.0)
        ):
            raise ValueError(
                "variance_gate_min_corr_sq must be in [0, 1], "
                f"got {self.variance_gate_min_corr_sq!r}"
            )
        if (
            not isinstance(self.continuous_loo_draws, int)
            or isinstance(self.continuous_loo_draws, bool)
            or self.continuous_loo_draws < 2
        ):
            raise ValueError(
                "continuous_loo_draws must be an integer >= 2, "
                f"got {self.continuous_loo_draws!r}"
            )
        if not math.isfinite(self.clip_eps) or self.clip_eps <= 0.0:
            raise ValueError(f"clip_eps must be finite and > 0, got {self.clip_eps!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "autoregressive": self.autoregressive,
            "eta_max": self.eta_max,
            "variance_gate_min_corr_sq": self.variance_gate_min_corr_sq,
            "continuous_loo_draws": self.continuous_loo_draws,
            "clip_eps": self.clip_eps,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CausalQPropConfig:
        return cls(
            autoregressive=bool(payload.get("autoregressive", True)),
            eta_max=float(payload.get("eta_max", DEFAULT_ETA_MAX)),
            variance_gate_min_corr_sq=float(
                payload.get("variance_gate_min_corr_sq", DEFAULT_MIN_CORR_SQ)
            ),
            continuous_loo_draws=int(
                payload.get("continuous_loo_draws", DEFAULT_CONTINUOUS_LOO_DRAWS)
            ),
            clip_eps=float(payload.get("clip_eps", DEFAULT_CLIP_EPS)),
        )


@dataclass(frozen=True)
class QPropStageLoss:
    """Loss breakdown and diagnostics for one Q-Prop policy stage or head."""

    loss: torch.Tensor
    per_row_loss: torch.Tensor
    surrogate_loss: torch.Tensor
    expectation_loss: torch.Tensor
    residual_advantage: torch.Tensor
    expectation: torch.Tensor
    clip_fraction: float
    active_count: int


def _to_float64_1d(
    values: torch.Tensor | np.ndarray[Any, Any] | Sequence[float],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    if isinstance(values, torch.Tensor):
        arr = values.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        arr = np.asarray(values, dtype=np.float64)
    return arr.reshape(-1)


def lagged_d7_variance_gate(
    advantage_preds: torch.Tensor | np.ndarray[Any, Any] | Sequence[float],
    gae_targets: torch.Tensor | np.ndarray[Any, Any] | Sequence[float],
    *,
    min_r2: float = DEFAULT_MIN_CORR_SQ,
    eta_max: float = DEFAULT_ETA_MAX,
    active_mask: torch.Tensor | np.ndarray[Any, Any] | Sequence[bool] | None = None,
) -> tuple[float, float]:
    """Compute float64 optimal control-variate ``(eta, r2)`` with D7 ``R^2`` admission gate.

    Returns ``(eta, r2)`` where ``eta = clip(Cov(G, f) / Var(f), 0, eta_max)`` whenever
    ``Var(f) > 1e-12`` and ``R^2 >= min_r2``, and ``0.0`` otherwise.
    """
    if not math.isfinite(min_r2) or not (0.0 <= min_r2 <= 1.0):
        raise ValueError(f"min_r2 must be in [0, 1], got {min_r2!r}")
    if not math.isfinite(eta_max) or eta_max < 0.0:
        raise ValueError(f"eta_max must be finite and >= 0, got {eta_max!r}")

    f = _to_float64_1d(advantage_preds)
    g = _to_float64_1d(gae_targets)
    if f.shape != g.shape:
        raise ValueError(
            f"advantage_preds shape {f.shape} does not match gae_targets shape {g.shape}"
        )

    if active_mask is not None:
        if isinstance(active_mask, torch.Tensor):
            mask = active_mask.detach().to(device="cpu", dtype=torch.bool).numpy().reshape(-1)
        else:
            mask = np.asarray(active_mask, dtype=np.bool_).reshape(-1)
        if mask.shape != f.shape:
            raise ValueError(
                f"active_mask shape {mask.shape} does not match inputs shape {f.shape}"
            )
        f = f[mask]
        g = g[mask]

    if f.size < 2:
        return 0.0, 0.0
    if not (bool(np.all(np.isfinite(f))) and bool(np.all(np.isfinite(g)))):
        raise ValueError("advantage_preds and gae_targets must be finite on active rows")

    f_centered = f - float(np.mean(f))
    g_centered = g - float(np.mean(g))
    var_f = float(np.mean(f_centered * f_centered))
    if var_f <= _VAR_FLOOR:
        return 0.0, 0.0

    var_g = float(np.mean(g_centered * g_centered))
    if var_g <= _VAR_FLOOR:
        return 0.0, 0.0

    cov_fg = float(np.mean(f_centered * g_centered))
    r2 = min(max((cov_fg * cov_fg) / (var_f * var_g), 0.0), 1.0)
    if r2 < min_r2:
        return 0.0, r2

    raw_eta = cov_fg / var_f
    eta = min(max(raw_eta, 0.0), eta_max)
    return float(eta), float(r2)


def leave_one_out_centred(scores: torch.Tensor) -> torch.Tensor:
    """Return ``f_j - mean_{i != j}(f_i)`` along the draw dimension ``[B, M]`` (``M >= 2``)."""
    if scores.ndim < 1 or scores.shape[-1] < 2:
        raise ValueError(
            "leave-one-out baseline requires draw dimension M >= 2, "
            f"got shape {tuple(scores.shape)}"
        )
    m = scores.shape[-1]
    total = scores.sum(dim=-1, keepdim=True)
    return scores - (total - scores) / float(m - 1)


def _validate_eta(
    eta: float | torch.Tensor,
    *,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(eta, torch.Tensor):
        if eta.ndim == 0:
            eta_t = eta.detach().to(device=device, dtype=dtype).expand(batch_size)
        elif eta.ndim == 1 and eta.shape[0] == batch_size:
            eta_t = eta.detach().to(device=device, dtype=dtype)
        else:
            raise ValueError(
                f"eta tensor must be scalar or shape ({batch_size},), got {tuple(eta.shape)}"
            )
        if not bool(torch.isfinite(eta_t).all()) or bool((eta_t < 0).any()):
            raise ValueError("eta must be finite and non-negative")
        return eta_t

    eta_f = float(eta)
    if not math.isfinite(eta_f) or eta_f < 0.0:
        raise ValueError(f"eta must be finite and non-negative, got {eta!r}")
    return torch.full((batch_size,), eta_f, dtype=dtype, device=device)


def _validate_clip_and_reduction(clip_eps: float, reduction: Literal["mean", "sum"]) -> None:
    if not math.isfinite(clip_eps) or clip_eps <= 0.0:
        raise ValueError(f"clip_eps must be finite and > 0, got {clip_eps!r}")
    if reduction not in ("mean", "sum"):
        raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction!r}")


def _reduce_active(
    per_row: torch.Tensor,
    active_count: int,
    reduction: Literal["mean", "sum"],
) -> torch.Tensor:
    total = per_row.sum()
    if reduction == "sum" or active_count == 0:
        return total
    return total / float(active_count)


def causal_qprop_discrete_stage_loss(
    log_probs: torch.Tensor,
    a_m: torch.Tensor,
    old_logp_m: torch.Tensor,
    gae: torch.Tensor,
    head_active: torch.Tensor,
    eta_m: float | torch.Tensor,
    f_m_all: torch.Tensor,
    *,
    legal_mask: torch.Tensor | None = None,
    start_expectation: torch.Tensor | None = None,
    clip_eps: float = DEFAULT_CLIP_EPS,
    reduction: Literal["mean", "sum"] = "mean",
) -> QPropStageLoss:
    """Exact zero-bias Causal Stage-by-Stage Q-Prop loss for a discrete stage ``m``.

    Args:
        log_probs: Stage-``m`` masked log-probabilities ``[B, K]`` (illegal options
            masked to ``<= -1e8``, e.g. ``-1e9``). Differentiable w.r.t. policy params.
        a_m: Sampled action indices ``[B]`` (int64).
        old_logp_m: Behavior-policy log-probabilities ``[B]`` at sampled ``a_m``.
        gae: Combined GAE advantage targets ``[B]``.
        head_active: Boolean mask ``[B]`` marking active rows; inactive rows contribute
            exact ``0.0`` loss and exact ``0.0`` gradient with zero NaNs.
        eta_m: Non-negative control-variate weight (scalar float or ``[B]`` tensor).
        f_m_all: Counterfactual advantage scores ``[B, K]`` where
            ``f_m_all[b, k] = A(H_t, a_{<m}, a_m=k, a_det_ref_{>m}(H_t, a_{<m}, k))``.
        legal_mask: Optional boolean legal-option mask ``[B, K]``. When ``None``, inferred
            as ``torch.isfinite(log_probs) & (log_probs > -1e8)``.
        start_expectation: Optional detached baseline ``E_m^start [B]`` fixed at iteration
            start; defaults to ``expectation.detach()``.
        clip_eps: PPO clipping epsilon (``> 0``).
        reduction: ``"mean"`` (mean over active rows, ``0.0`` if none active) or ``"sum"``.
    """
    _validate_clip_and_reduction(clip_eps, reduction)
    if log_probs.ndim != 2 or not torch.is_floating_point(log_probs):
        raise ValueError(
            f"log_probs must be 2D floating-point [B, K], got {tuple(log_probs.shape)} "
            f"{log_probs.dtype}"
        )
    batch_size, num_options = log_probs.shape
    dtype = log_probs.dtype
    device = log_probs.device

    if f_m_all.shape != (batch_size, num_options):
        raise ValueError(
            f"f_m_all must have shape {(batch_size, num_options)}, got {tuple(f_m_all.shape)}"
        )
    for name, tensor in (
        ("a_m", a_m),
        ("old_logp_m", old_logp_m),
        ("gae", gae),
        ("head_active", head_active),
    ):
        if tensor.shape != (batch_size,):
            raise ValueError(f"{name} must have shape ({batch_size},), got {tuple(tensor.shape)}")
    if head_active.dtype != torch.bool:
        raise ValueError(f"head_active must have bool dtype, got {head_active.dtype}")
    if a_m.dtype == torch.bool or torch.is_floating_point(a_m):
        raise ValueError(f"a_m must have integer dtype, got {a_m.dtype}")

    active = head_active.to(device=device)
    active_count = int(active.sum().item())
    eta_t = _validate_eta(eta_m, batch_size=batch_size, dtype=dtype, device=device)

    if legal_mask is None:
        legal = torch.isfinite(log_probs.detach()) & (log_probs.detach() > _LEGAL_LOGP_THRESHOLD)
    else:
        if legal_mask.shape != (batch_size, num_options) or legal_mask.dtype != torch.bool:
            raise ValueError(
                f"legal_mask must be bool {(batch_size, num_options)}, "
                f"got {tuple(legal_mask.shape)} {legal_mask.dtype}"
            )
        legal = legal_mask.to(device=device)

    if active_count > 0:
        if not bool(legal[active].any(dim=-1).all()):
            raise ValueError("active row has no legal options in discrete Q-Prop stage")
        active_actions = a_m.to(device=device, dtype=torch.long)[active]
        if bool((active_actions < 0).any()) or bool((active_actions >= num_options).any()):
            raise ValueError(f"sampled a_m out of range [0, {num_options}) on active row")
        active_legal = legal[active].gather(1, active_actions.unsqueeze(-1)).squeeze(-1)
        if not bool(active_legal.all()):
            raise ValueError("sampled a_m selects an illegal option on active row")

    valid_opt = legal & active.unsqueeze(-1)
    zeros_2d = torch.zeros_like(log_probs)
    zeros_1d = torch.zeros((batch_size,), dtype=dtype, device=device)

    # Mask log_probs and f_m_all BEFORE exp/multiply so inactive/illegal slots never emit NaN.
    safe_log_probs = torch.where(valid_opt, log_probs, zeros_2d)
    probs = torch.where(valid_opt, torch.exp(safe_log_probs), zeros_2d)
    safe_f_all = torch.where(valid_opt, f_m_all.detach().to(device=device, dtype=dtype), zeros_2d)

    # Exact differentiable expectation E_m(theta) = sum_{k in legal} pi_{theta,m}(k) * f_m(k).
    expectation = torch.where(active, (probs * safe_f_all).sum(dim=-1), zeros_1d)

    safe_a = torch.where(
        active,
        a_m.to(device=device, dtype=torch.long),
        torch.zeros_like(a_m, device=device, dtype=torch.long),
    )
    selected_logp = safe_log_probs.gather(1, safe_a.unsqueeze(-1)).squeeze(-1)
    selected_old_logp = torch.where(
        active, old_logp_m.detach().to(device=device, dtype=dtype), zeros_1d
    )
    f_selected = safe_f_all.gather(1, safe_a.unsqueeze(-1)).squeeze(-1)
    safe_gae = torch.where(active, gae.detach().to(device=device, dtype=dtype), zeros_1d)

    if start_expectation is None:
        baseline = expectation.detach()
    else:
        if start_expectation.shape != (batch_size,):
            raise ValueError(
                f"start_expectation must have shape ({batch_size},), "
                f"got {tuple(start_expectation.shape)}"
            )
        baseline = torch.where(
            active, start_expectation.detach().to(device=device, dtype=dtype), zeros_1d
        )

    residual_adv = torch.where(active, safe_gae - eta_t * (f_selected - baseline), zeros_1d)

    log_ratio = torch.where(active, selected_logp - selected_old_logp, zeros_1d)
    ratio = torch.exp(log_ratio)
    unclipped = ratio * residual_adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * residual_adv
    surrogate_obj = torch.where(active, torch.minimum(unclipped, clipped), zeros_1d)
    expectation_obj = torch.where(active, eta_t * expectation, zeros_1d)

    per_row_surrogate_loss = -surrogate_obj
    per_row_expectation_loss = -expectation_obj
    per_row_loss = per_row_surrogate_loss + per_row_expectation_loss

    clip_fraction = (
        float(((ratio - 1.0).abs() > clip_eps)[active].to(dtype=torch.float64).mean().item())
        if active_count > 0
        else 0.0
    )

    return QPropStageLoss(
        loss=_reduce_active(per_row_loss, active_count, reduction),
        per_row_loss=per_row_loss,
        surrogate_loss=_reduce_active(per_row_surrogate_loss, active_count, reduction),
        expectation_loss=_reduce_active(per_row_expectation_loss, active_count, reduction),
        residual_advantage=residual_adv,
        expectation=expectation,
        clip_fraction=clip_fraction,
        active_count=active_count,
    )


def causal_qprop_continuous_stage_loss(
    logp_m: torch.Tensor,
    old_logp_m: torch.Tensor,
    gae: torch.Tensor,
    head_active: torch.Tensor,
    eta_m: float | torch.Tensor,
    f_m_sampled: torch.Tensor,
    draw_logp_m: torch.Tensor,
    draw_old_logp_m: torch.Tensor,
    draw_f_m: torch.Tensor,
    *,
    start_expectation: torch.Tensor | None = None,
    clip_eps: float = DEFAULT_CLIP_EPS,
    reduction: Literal["mean", "sum"] = "mean",
) -> QPropStageLoss:
    """Zero-bias LOO importance-weighted Causal Q-Prop loss for a continuous stage ``m``.

    Uses ``M >= 2`` independent keyed counterfactual draws ``a_tilde^{(1..M)}`` from the
    behavior policy, evaluated via ``f_m(H_t, a_{<m}, a_tilde^{(j)})`` under the frozen
    reference deterministic continuation:

    - Value of ``E_m(theta)``: self-normalized importance-weighted estimate over the ``M``
      draws (reduces to ``mean_j f_m(a_tilde^{(j)})`` at ``pi_theta == pi_old``).
    - Gradient of ``E_m(theta)``: exact unbiased leave-one-out importance-weighted carrier
      ``mean_j w_j(theta) * grad log pi_{theta,m}(a_tilde^{(j)}) * (f_j - mean_{i!=j} f_i)``,
      eliminating the ``(M-1)/M`` shrinkage bias of naive SNIS differentiation while keeping
      low variance and exact ``0.0`` loss/gradient on inactive heads.
    """
    _validate_clip_and_reduction(clip_eps, reduction)
    if logp_m.ndim != 1 or not torch.is_floating_point(logp_m):
        raise ValueError(
            f"logp_m must be 1D floating-point [B], got {tuple(logp_m.shape)} {logp_m.dtype}"
        )
    batch_size = logp_m.shape[0]
    dtype = logp_m.dtype
    device = logp_m.device

    for name, tensor in (
        ("old_logp_m", old_logp_m),
        ("gae", gae),
        ("head_active", head_active),
        ("f_m_sampled", f_m_sampled),
    ):
        if tensor.shape != (batch_size,):
            raise ValueError(f"{name} must have shape ({batch_size},), got {tuple(tensor.shape)}")
    if head_active.dtype != torch.bool:
        raise ValueError(f"head_active must have bool dtype, got {head_active.dtype}")

    if draw_logp_m.ndim != 2 or draw_logp_m.shape[0] != batch_size:
        raise ValueError(
            f"draw_logp_m must have shape ({batch_size}, M), got {tuple(draw_logp_m.shape)}"
        )
    num_draws = draw_logp_m.shape[1]
    if num_draws < 2:
        raise ValueError(
            f"continuous LOO Q-Prop requires at least 2 draws (M >= 2), got M={num_draws}"
        )
    for name, tensor in (("draw_old_logp_m", draw_old_logp_m), ("draw_f_m", draw_f_m)):
        if tensor.shape != (batch_size, num_draws):
            raise ValueError(
                f"{name} must have shape {(batch_size, num_draws)}, got {tuple(tensor.shape)}"
            )

    active = head_active.to(device=device)
    active_2d = active.unsqueeze(-1)
    active_count = int(active.sum().item())
    eta_t = _validate_eta(eta_m, batch_size=batch_size, dtype=dtype, device=device)

    zeros_1d = torch.zeros((batch_size,), dtype=dtype, device=device)
    zeros_2d = torch.zeros((batch_size, num_draws), dtype=dtype, device=device)

    safe_logp = torch.where(active, logp_m, zeros_1d)
    safe_old_logp = torch.where(
        active, old_logp_m.detach().to(device=device, dtype=dtype), zeros_1d
    )
    safe_gae = torch.where(active, gae.detach().to(device=device, dtype=dtype), zeros_1d)
    safe_f_sampled = torch.where(
        active, f_m_sampled.detach().to(device=device, dtype=dtype), zeros_1d
    )

    safe_draw_logp = torch.where(active_2d, draw_logp_m.to(device=device, dtype=dtype), zeros_2d)
    safe_draw_old_logp = torch.where(
        active_2d, draw_old_logp_m.detach().to(device=device, dtype=dtype), zeros_2d
    )
    safe_draw_f = torch.where(
        active_2d, draw_f_m.detach().to(device=device, dtype=dtype), zeros_2d
    )

    # Self-normalized IS estimate for value E_m(theta) + unbiased LOO gradient carrier.
    log_w = torch.where(active_2d, safe_draw_logp - safe_draw_old_logp, zeros_2d)
    snis_weights = torch.softmax(log_w.detach(), dim=-1)
    e_value = torch.where(active, (snis_weights * safe_draw_f).sum(dim=-1), zeros_1d)

    imp_w = torch.where(active_2d, torch.exp(log_w), zeros_2d)
    loo_centred = leave_one_out_centred(safe_draw_f)
    grad_carrier = (imp_w * loo_centred).mean(dim=-1)
    expectation = torch.where(active, e_value + (grad_carrier - grad_carrier.detach()), zeros_1d)

    if start_expectation is None:
        baseline = expectation.detach()
    else:
        if start_expectation.shape != (batch_size,):
            raise ValueError(
                f"start_expectation must have shape ({batch_size},), "
                f"got {tuple(start_expectation.shape)}"
            )
        baseline = torch.where(
            active, start_expectation.detach().to(device=device, dtype=dtype), zeros_1d
        )

    residual_adv = torch.where(active, safe_gae - eta_t * (safe_f_sampled - baseline), zeros_1d)

    log_ratio = torch.where(active, safe_logp - safe_old_logp, zeros_1d)
    ratio = torch.exp(log_ratio)
    unclipped = ratio * residual_adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * residual_adv
    surrogate_obj = torch.where(active, torch.minimum(unclipped, clipped), zeros_1d)
    expectation_obj = torch.where(active, eta_t * expectation, zeros_1d)

    per_row_surrogate_loss = -surrogate_obj
    per_row_expectation_loss = -expectation_obj
    per_row_loss = per_row_surrogate_loss + per_row_expectation_loss

    clip_fraction = (
        float(((ratio - 1.0).abs() > clip_eps)[active].to(dtype=torch.float64).mean().item())
        if active_count > 0
        else 0.0
    )

    return QPropStageLoss(
        loss=_reduce_active(per_row_loss, active_count, reduction),
        per_row_loss=per_row_loss,
        surrogate_loss=_reduce_active(per_row_surrogate_loss, active_count, reduction),
        expectation_loss=_reduce_active(per_row_expectation_loss, active_count, reduction),
        residual_advantage=residual_adv,
        expectation=expectation,
        clip_fraction=clip_fraction,
        active_count=active_count,
    )


def parallel_qprop_head_loss(
    *,
    head_kind: Literal["discrete", "continuous"],
    old_logp: torch.Tensor,
    gae: torch.Tensor,
    head_active: torch.Tensor,
    eta: float | torch.Tensor,
    log_probs: torch.Tensor | None = None,
    actions: torch.Tensor | None = None,
    a_scores_all: torch.Tensor | None = None,
    legal_mask: torch.Tensor | None = None,
    logp: torch.Tensor | None = None,
    a_sampled: torch.Tensor | None = None,
    draw_logp: torch.Tensor | None = None,
    draw_old_logp: torch.Tensor | None = None,
    draw_scores: torch.Tensor | None = None,
    start_expectation: torch.Tensor | None = None,
    clip_eps: float | None = None,
    reduction: Literal["mean", "sum"] = "mean",
    config: CausalQPropConfig | None = None,
) -> QPropStageLoss:
    """Drop-in ``r5`` B2 parallel-head Q-Prop parity wrapper (``autoregressive=False`` only).

    Under conditionally independent (factorized) heads, holding other heads ``a_{-h}`` fixed
    at their sampled values is unbiased. Passing ``config`` with ``autoregressive=True`` is
    refused fail-closed to prevent autoregressive fixed-downstream bias.
    """
    if config is not None and config.autoregressive:
        raise ValueError(
            "parallel_qprop_head_loss is only valid when config.autoregressive=False; "
            "use causal_qprop_discrete_stage_loss or causal_qprop_continuous_stage_loss "
            "for autoregressive policies"
        )
    effective_clip = (
        clip_eps
        if clip_eps is not None
        else (config.clip_eps if config is not None else DEFAULT_CLIP_EPS)
    )

    if head_kind == "discrete":
        if log_probs is None or actions is None or a_scores_all is None:
            raise ValueError(
                "parallel_qprop_head_loss(head_kind='discrete') requires "
                "log_probs, actions, and a_scores_all"
            )
        return causal_qprop_discrete_stage_loss(
            log_probs=log_probs,
            a_m=actions,
            old_logp_m=old_logp,
            gae=gae,
            head_active=head_active,
            eta_m=eta,
            f_m_all=a_scores_all,
            legal_mask=legal_mask,
            start_expectation=start_expectation,
            clip_eps=effective_clip,
            reduction=reduction,
        )

    if head_kind == "continuous":
        if (
            logp is None
            or a_sampled is None
            or draw_logp is None
            or draw_old_logp is None
            or draw_scores is None
        ):
            raise ValueError(
                "parallel_qprop_head_loss(head_kind='continuous') requires "
                "logp, a_sampled, draw_logp, draw_old_logp, and draw_scores"
            )
        return causal_qprop_continuous_stage_loss(
            logp_m=logp,
            old_logp_m=old_logp,
            gae=gae,
            head_active=head_active,
            eta_m=eta,
            f_m_sampled=a_sampled,
            draw_logp_m=draw_logp,
            draw_old_logp_m=draw_old_logp,
            draw_f_m=draw_scores,
            start_expectation=start_expectation,
            clip_eps=effective_clip,
            reduction=reduction,
        )

    raise ValueError(f"unsupported head_kind {head_kind!r}; expected 'discrete' or 'continuous'")
