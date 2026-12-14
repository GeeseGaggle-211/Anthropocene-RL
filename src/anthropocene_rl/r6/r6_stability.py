"""Plasticity, saturation, and recurrent health tripwires for Anthropocene RL Round 6 (r6).

Implements the six unified recurrent/Transformer health tripwires and Phase-2 memory gates
(``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md``, Sections 1.3, 7.5, and ``IF-8``):

1. **GRU Gate Saturation:** Fraction of ``r_t, z_t`` with ``|gate - 0.5| > 0.49``
   (``> 25%`` for 3 consecutive checks -> ``warn``; ``> 70%`` -> ``abort``).
2. **GRU Hidden Norm & Decay Health:** ``||h_t||_2 / sqrt(D)`` outside ``[0.1, 8.0]``
   or non-finite -> immediate transactional ``rollback``; logs half-lives ``ln(2)/lambda``
   and per-group gradient norms.
3. **Attention Entropy Collapse:** Any Transformer head normalized attention entropy
   ``< 0.05`` -> ``warn``.
4. **Dormant Neurons & Feature Rank (``srank``):** Dormant units
   (``< 0.01 * layer_mean``) ``> 20%``, OR ``srank(z_t)`` / ``srank(h_t)`` drops
   ``> 50%`` from P1 baseline -> ``warn``.
5. **HL-Gauss Boundary-Bin Saturation:** Hard ``< 0.1%`` P2 promotion gate (``abort`` on
   breach in ``mode="p2"``); during online P4 PPO: ``> 0.5%`` -> ``warn`` /
   ``> 2.0%`` -> ``abort``.
6. **Temporal Memory Utility Gate (Astra Section 41) & Option C1 GTrXL Warrant Check:**
   Matched 5-seed ablation verifying ``GRU-dt`` outperforms stateless ``Entity Transformer v2``
   on both held-out calibration and unseen-world welfare, plus explicit ``gtrxl_warrant_check``
   testing whether a statistically significant long-lag (``> 8`` turns) discrete-event recall
   gap persists across ``D_gru`` scaling (``256 -> 512``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import torch
import torch.nn.functional as F

STABILITY_MONITOR_SCHEMA = "elder-r6-stability-monitor-v1"

StabilityStatus = Literal["ok", "warn", "rollback", "abort"]
HLGaussMode = Literal["p2", "ppo"]

_STATUS_RANK: dict[StabilityStatus, int] = {
    "ok": 0,
    "warn": 1,
    "rollback": 2,
    "abort": 3,
}

_THRESHOLD_KEYS = frozenset(
    {
        "gru_sat_margin",
        "gru_sat_warn",
        "gru_sat_warn_consecutive",
        "gru_sat_abort",
        "gru_norm_min",
        "gru_norm_max",
        "attn_entropy_warn",
        "dormant_ratio_threshold",
        "dormant_warn",
        "srank_drop_warn",
        "hl_gauss_p2_gate",
        "hl_gauss_ppo_warn",
        "hl_gauss_ppo_abort",
    }
)

__all__ = [
    "STABILITY_MONITOR_SCHEMA",
    "GTrXLWarrantResult",
    "HLGaussMode",
    "R6StabilityMonitor",
    "R6TripwireThresholds",
    "StabilityStatus",
    "StabilityVerdict",
    "TemporalMemoryUtilityResult",
    "compute_attention_normalized_entropy",
    "compute_dormant_fraction",
    "compute_effective_rank",
    "compute_gru_gate_saturation",
    "compute_gru_half_lives_years",
    "compute_gru_hidden_rms_norm",
    "evaluate_temporal_memory_utility",
    "gtrxl_warrant_check",
]


def _escalate(current: StabilityStatus, candidate: StabilityStatus) -> StabilityStatus:
    return candidate if _STATUS_RANK[candidate] > _STATUS_RANK[current] else current


def _require_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    result = int(value)
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {result}")
    return result


def _require_float(
    value: Any,
    name: str,
    *,
    strictly_positive: bool = False,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_max: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a float, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}")
    if strictly_positive and result <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {result!r}")
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {result!r}")
    if max_value is not None and result > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {result!r}")
    if strict_max is not None and result >= strict_max:
        raise ValueError(f"{name} must be < {strict_max}, got {result!r}")
    return result


def _as_float64_seq(values: Sequence[float], name: str) -> list[float]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of floats, not {type(values).__name__}")
    out: list[float] = []
    for idx, val in enumerate(values):
        out.append(_require_float(val, f"{name}[{idx}]"))
    if not out:
        raise ValueError(f"{name} must be non-empty")
    return out


def _sample_mean_and_t_stat(diffs: Sequence[float]) -> tuple[float, float, float]:
    """Return ``(mean, std, one_sample_t_stat)`` in float64."""
    n = len(diffs)
    mean = math.fsum(diffs) / n
    if n < 2:
        t_val = math.copysign(math.inf, mean) if mean != 0.0 else 0.0
        return mean, 0.0, t_val
    var = math.fsum((d - mean) ** 2 for d in diffs) / (n - 1)
    std = math.sqrt(max(0.0, var))
    if std == 0.0:
        if mean > 0.0:
            return mean, 0.0, math.inf
        if mean < 0.0:
            return mean, 0.0, -math.inf
        return 0.0, 0.0, 0.0
    se = std / math.sqrt(n)
    return mean, std, mean / se


@dataclass(frozen=True)
class R6TripwireThresholds:
    """Locked canonical Round-6 plasticity, saturation, and recurrent health thresholds."""

    gru_sat_margin: float = 0.49
    gru_sat_warn: float = 0.25
    gru_sat_warn_consecutive: int = 3
    gru_sat_abort: float = 0.70
    gru_norm_min: float = 0.1
    gru_norm_max: float = 8.0
    attn_entropy_warn: float = 0.05
    dormant_ratio_threshold: float = 0.01
    dormant_warn: float = 0.20
    srank_drop_warn: float = 0.50
    hl_gauss_p2_gate: float = 0.001
    hl_gauss_ppo_warn: float = 0.005
    hl_gauss_ppo_abort: float = 0.02

    def __post_init__(self) -> None:
        _require_float(
            self.gru_sat_margin, "gru_sat_margin", strictly_positive=True, strict_max=0.5
        )
        sat_warn = _require_float(
            self.gru_sat_warn, "gru_sat_warn", strictly_positive=True, max_value=1.0
        )
        _require_int(self.gru_sat_warn_consecutive, "gru_sat_warn_consecutive", min_value=1)
        sat_abort = _require_float(
            self.gru_sat_abort, "gru_sat_abort", strictly_positive=True, max_value=1.0
        )
        if sat_abort <= sat_warn:
            raise ValueError(
                f"gru_sat_abort ({sat_abort}) must be > gru_sat_warn ({sat_warn})"
            )

        norm_min = _require_float(self.gru_norm_min, "gru_norm_min", strictly_positive=True)
        norm_max = _require_float(self.gru_norm_max, "gru_norm_max", strictly_positive=True)
        if norm_max <= norm_min:
            raise ValueError(f"gru_norm_max ({norm_max}) must be > gru_norm_min ({norm_min})")

        _require_float(
            self.attn_entropy_warn, "attn_entropy_warn", strictly_positive=True, max_value=1.0
        )
        _require_float(
            self.dormant_ratio_threshold,
            "dormant_ratio_threshold",
            strictly_positive=True,
            strict_max=1.0,
        )
        _require_float(self.dormant_warn, "dormant_warn", strictly_positive=True, max_value=1.0)
        _require_float(
            self.srank_drop_warn, "srank_drop_warn", strictly_positive=True, max_value=1.0
        )

        p2_gate = _require_float(
            self.hl_gauss_p2_gate, "hl_gauss_p2_gate", strictly_positive=True, max_value=1.0
        )
        ppo_warn = _require_float(
            self.hl_gauss_ppo_warn, "hl_gauss_ppo_warn", strictly_positive=True, max_value=1.0
        )
        ppo_abort = _require_float(
            self.hl_gauss_ppo_abort, "hl_gauss_ppo_abort", strictly_positive=True, max_value=1.0
        )
        if ppo_warn < p2_gate:
            raise ValueError(
                f"hl_gauss_ppo_warn ({ppo_warn}) must be >= hl_gauss_p2_gate ({p2_gate})"
            )
        if ppo_abort <= ppo_warn:
            raise ValueError(
                f"hl_gauss_ppo_abort ({ppo_abort}) must be > hl_gauss_ppo_warn ({ppo_warn})"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize thresholds to a plain dictionary."""
        return {
            "gru_sat_margin": float(self.gru_sat_margin),
            "gru_sat_warn": float(self.gru_sat_warn),
            "gru_sat_warn_consecutive": int(self.gru_sat_warn_consecutive),
            "gru_sat_abort": float(self.gru_sat_abort),
            "gru_norm_min": float(self.gru_norm_min),
            "gru_norm_max": float(self.gru_norm_max),
            "attn_entropy_warn": float(self.attn_entropy_warn),
            "dormant_ratio_threshold": float(self.dormant_ratio_threshold),
            "dormant_warn": float(self.dormant_warn),
            "srank_drop_warn": float(self.srank_drop_warn),
            "hl_gauss_p2_gate": float(self.hl_gauss_p2_gate),
            "hl_gauss_ppo_warn": float(self.hl_gauss_ppo_warn),
            "hl_gauss_ppo_abort": float(self.hl_gauss_ppo_abort),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> R6TripwireThresholds:
        """Construct and validate ``R6TripwireThresholds`` from a mapping."""
        if not isinstance(payload, Mapping):
            raise ValueError(f"thresholds payload must be a Mapping, got {type(payload).__name__}")
        unknown = set(payload.keys()) - _THRESHOLD_KEYS
        if unknown:
            raise ValueError(f"Unknown R6TripwireThresholds keys: {sorted(unknown)}")
        defaults = cls()
        return cls(
            gru_sat_margin=payload.get("gru_sat_margin", defaults.gru_sat_margin),
            gru_sat_warn=payload.get("gru_sat_warn", defaults.gru_sat_warn),
            gru_sat_warn_consecutive=payload.get(
                "gru_sat_warn_consecutive", defaults.gru_sat_warn_consecutive
            ),
            gru_sat_abort=payload.get("gru_sat_abort", defaults.gru_sat_abort),
            gru_norm_min=payload.get("gru_norm_min", defaults.gru_norm_min),
            gru_norm_max=payload.get("gru_norm_max", defaults.gru_norm_max),
            attn_entropy_warn=payload.get("attn_entropy_warn", defaults.attn_entropy_warn),
            dormant_ratio_threshold=payload.get(
                "dormant_ratio_threshold", defaults.dormant_ratio_threshold
            ),
            dormant_warn=payload.get("dormant_warn", defaults.dormant_warn),
            srank_drop_warn=payload.get("srank_drop_warn", defaults.srank_drop_warn),
            hl_gauss_p2_gate=payload.get("hl_gauss_p2_gate", defaults.hl_gauss_p2_gate),
            hl_gauss_ppo_warn=payload.get("hl_gauss_ppo_warn", defaults.hl_gauss_ppo_warn),
            hl_gauss_ppo_abort=payload.get("hl_gauss_ppo_abort", defaults.hl_gauss_ppo_abort),
        )


# ---------------------------------------------------------------------------
# Pure diagnostic calculators (float64 reductions)
# ---------------------------------------------------------------------------


def compute_gru_gate_saturation(
    r_gate: torch.Tensor,
    z_gate: torch.Tensor | None = None,
    *,
    margin: float = 0.49,
) -> float:
    """Return fraction of GRU gate activations with ``|gate - 0.5| > margin``.

    Accepts either a single gate tensor or both reset (``r_gate``) and update (``z_gate``)
    gates. Returns ``nan`` if any gate contains non-finite values.
    """
    margin_f = _require_float(margin, "margin", strictly_positive=True, strict_max=0.5)
    tensors: list[torch.Tensor] = [r_gate]
    if z_gate is not None:
        tensors.append(z_gate)

    saturated_count = 0
    total_count = 0
    for idx, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"gate[{idx}] must be a torch.Tensor, got {type(tensor).__name__}")
        if not tensor.is_floating_point():
            raise ValueError(f"gate[{idx}] must be floating-point, got {tensor.dtype}")
        if tensor.numel() == 0:
            raise ValueError(f"gate[{idx}] must be non-empty")
        vals = tensor.detach().double()
        if not bool(torch.isfinite(vals).all().item()):
            return float("nan")
        saturated_count += int(((vals - 0.5).abs() > margin_f).sum().item())
        total_count += vals.numel()

    return float(saturated_count / total_count)


def compute_gru_hidden_rms_norm(h: torch.Tensor) -> float:
    """Compute mean per-vector RMS norm ``||h_t||_2 / sqrt(D)`` in ``float64``.

    Returns ``nan`` or ``inf`` when ``h`` contains non-finite entries so downstream
    tripwires trigger an immediate transactional rollback.
    """
    if not isinstance(h, torch.Tensor):
        raise ValueError(f"h must be a torch.Tensor, got {type(h).__name__}")
    if not h.is_floating_point():
        raise ValueError(f"h must be floating-point, got {h.dtype}")
    if h.ndim < 1 or h.numel() == 0:
        raise ValueError(f"h must be a non-empty tensor with ndim >= 1, got {tuple(h.shape)}")

    vals = h.detach().double()
    if not bool(torch.isfinite(vals).all().item()):
        if bool(torch.isnan(vals).any().item()):
            return float("nan")
        return float("inf")
    rms = torch.sqrt(vals.pow(2).mean(dim=-1))
    return float(rms.mean().item())


def compute_gru_half_lives_years(
    decay_rates: torch.Tensor,
    *,
    from_bias: bool = False,
) -> dict[str, float]:
    """Compute summary statistics of per-channel half-lives ``ln(2) / lambda`` in years.

    When ``from_bias=True``, ``decay_rates`` is interpreted as raw ``b_lambda`` and passed
    through ``softplus`` in ``float64`` first.
    """
    if not isinstance(decay_rates, torch.Tensor):
        raise ValueError(
            f"decay_rates must be a torch.Tensor, got {type(decay_rates).__name__}"
        )
    if not decay_rates.is_floating_point():
        raise ValueError(f"decay_rates must be floating-point, got {decay_rates.dtype}")
    if decay_rates.numel() == 0:
        raise ValueError("decay_rates must be non-empty")

    vals = decay_rates.detach().reshape(-1).double()
    if not bool(torch.isfinite(vals).all().item()):
        raise ValueError("decay_rates contains non-finite values")
    lam = F.softplus(vals) if from_bias else vals
    if not bool((lam > 0.0).all().item()):
        raise ValueError("decay_rates must be strictly positive")

    half_lives = math.log(2.0) / lam
    return {
        "min": float(half_lives.min().item()),
        "p10": float(torch.quantile(half_lives, 0.10).item()),
        "median": float(torch.quantile(half_lives, 0.50).item()),
        "mean": float(half_lives.mean().item()),
        "p90": float(torch.quantile(half_lives, 0.90).item()),
        "max": float(half_lives.max().item()),
    }


def _broadcast_key_mask(
    key_mask: torch.Tensor,
    batch: int,
    heads: int,
    queries: int,
    keys: int,
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(key_mask, torch.Tensor):
        raise ValueError(f"key_mask must be a torch.Tensor, got {type(key_mask).__name__}")
    mask_bool = key_mask.to(device=device, dtype=torch.bool)
    shape = tuple(mask_bool.shape)
    if shape == (keys,):
        return mask_bool.view(1, 1, 1, keys).expand(batch, heads, queries, keys)
    if shape == (batch, keys):
        return mask_bool.view(batch, 1, 1, keys).expand(batch, heads, queries, keys)
    if shape == (queries, keys):
        return mask_bool.view(1, 1, queries, keys).expand(batch, heads, queries, keys)
    if shape == (batch, queries, keys):
        return mask_bool.view(batch, 1, queries, keys).expand(batch, heads, queries, keys)
    if shape == (batch, 1, 1, keys):
        return mask_bool.expand(batch, heads, queries, keys)
    if shape == (batch, heads, queries, keys):
        return mask_bool
    raise ValueError(
        f"key_mask shape {shape} is incompatible with attention shape "
        f"({batch}, {heads}, {queries}, {keys})"
    )


def compute_attention_normalized_entropy(
    attn_weights: torch.Tensor,
    key_mask: torch.Tensor | None = None,
    *,
    query_mask: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute per-head normalized attention entropy ``H(p) / log(K_valid)`` in ``float64``.

    Supports shapes ``[B, H, Q, K]``, ``[H, Q, K]``, or ``[Q, K]`` and returns a 1D
    ``float64`` tensor of shape ``[H]`` (with ``H = 1`` for 2D input). Queries with
    ``<= 1`` legal keys are excluded from the head average (a head with no multi-key
    queries reports ``1.0``).
    """
    eps_f = _require_float(eps, "eps", strictly_positive=True)
    if not isinstance(attn_weights, torch.Tensor):
        raise ValueError(
            f"attn_weights must be a torch.Tensor, got {type(attn_weights).__name__}"
        )
    if not attn_weights.is_floating_point():
        raise ValueError(f"attn_weights must be floating-point, got {attn_weights.dtype}")
    if attn_weights.ndim not in (2, 3, 4) or attn_weights.numel() == 0:
        raise ValueError(
            f"attn_weights must be a non-empty 2D, 3D, or 4D tensor, got "
            f"{tuple(attn_weights.shape)}"
        )

    if attn_weights.ndim == 2:
        weights_4d = attn_weights.detach().double().unsqueeze(0).unsqueeze(0)
    elif attn_weights.ndim == 3:
        weights_4d = attn_weights.detach().double().unsqueeze(0)
    else:
        weights_4d = attn_weights.detach().double()

    batch, heads, queries, keys = weights_4d.shape
    if not bool(torch.isfinite(weights_4d).all().item()):
        return torch.full((heads,), float("nan"), dtype=torch.float64, device=weights_4d.device)

    if key_mask is not None:
        k_mask = _broadcast_key_mask(key_mask, batch, heads, queries, keys, weights_4d.device)
        p = torch.where(k_mask, weights_4d, torch.zeros_like(weights_4d))
        valid_k = k_mask.sum(dim=-1)  # [B, H, Q]
    else:
        p = weights_4d
        valid_k = torch.full(
            (batch, heads, queries), keys, dtype=torch.int64, device=weights_4d.device
        )

    terms = torch.where(
        p > 0.0,
        p * torch.log(p.clamp_min(eps_f)),
        torch.zeros_like(p),
    )
    entropy = -terms.sum(dim=-1)  # [B, H, Q]
    informative = valid_k >= 2  # [B, H, Q]

    if query_mask is not None:
        if not isinstance(query_mask, torch.Tensor):
            raise ValueError(
                f"query_mask must be a torch.Tensor, got {type(query_mask).__name__}"
            )
        qm = query_mask.to(device=weights_4d.device, dtype=torch.bool)
        if tuple(qm.shape) == (queries,):
            qm_3d = qm.view(1, 1, queries).expand(batch, heads, queries)
        elif tuple(qm.shape) == (batch, queries):
            qm_3d = qm.view(batch, 1, queries).expand(batch, heads, queries)
        else:
            raise ValueError(
                f"query_mask shape {tuple(qm.shape)} incompatible with ({batch}, {queries})"
            )
        informative = informative & qm_3d

    log_k = torch.log(valid_k.clamp_min(2).double())
    norm_ent = (entropy / log_k).clamp(0.0, 1.0)

    masked_ent = torch.where(informative, norm_ent, torch.zeros_like(norm_ent))
    denom = informative.double().sum(dim=(0, 2))  # [H]
    numer = masked_ent.sum(dim=(0, 2))  # [H]
    return torch.where(denom > 0.0, numer / denom.clamp_min(1.0), torch.ones_like(denom))


def compute_dormant_fraction(
    activations: torch.Tensor,
    *,
    ratio_threshold: float = 0.01,
) -> float:
    """Compute ReDo dormant unit fraction (units with mean ``|a_i| < ratio * layer_mean``).

    Last dimension indexes units/neurons. Returns ``1.0`` if all activations are identically
    zero (total collapse) and ``nan`` if activations contain non-finite values.
    """
    ratio = _require_float(
        ratio_threshold, "ratio_threshold", strictly_positive=True, strict_max=1.0
    )
    if not isinstance(activations, torch.Tensor):
        raise ValueError(
            f"activations must be a torch.Tensor, got {type(activations).__name__}"
        )
    if not activations.is_floating_point():
        raise ValueError(f"activations must be floating-point, got {activations.dtype}")
    if activations.ndim < 1 or activations.numel() == 0:
        raise ValueError(
            f"activations must be non-empty with ndim >= 1, got {tuple(activations.shape)}"
        )

    vals = activations.detach().double()
    if not bool(torch.isfinite(vals).all().item()):
        return float("nan")

    if vals.ndim == 1:
        unit_scores = vals.abs()
    else:
        reduce_dims = tuple(range(vals.ndim - 1))
        unit_scores = vals.abs().mean(dim=reduce_dims)

    layer_mean = float(unit_scores.mean().item())
    if layer_mean == 0.0:
        return 1.0
    dormant = unit_scores < (ratio * layer_mean)
    return float(dormant.double().mean().item())


def compute_effective_rank(
    features: torch.Tensor,
    *,
    center: bool = False,
    eps: float = 1e-12,
) -> float:
    """Compute float64 SVD Shannon effective rank ``exp(H(sigma / ||sigma||_1))`` (``srank``).

    Reshapes ``[..., D]`` into ``[N, D]``. Returns ``0.0`` for an all-zero matrix and
    ``nan`` for non-finite inputs.
    """
    eps_f = _require_float(eps, "eps", strictly_positive=True)
    if not isinstance(features, torch.Tensor):
        raise ValueError(f"features must be a torch.Tensor, got {type(features).__name__}")
    if not features.is_floating_point():
        raise ValueError(f"features must be floating-point, got {features.dtype}")
    if features.ndim < 2 or features.numel() == 0:
        raise ValueError(
            f"features must be a non-empty tensor with ndim >= 2, got {tuple(features.shape)}"
        )

    mat = features.detach().reshape(-1, features.shape[-1]).double()
    if not bool(torch.isfinite(mat).all().item()):
        return float("nan")
    if center:
        mat = mat - mat.mean(dim=0, keepdim=True)

    svals = torch.linalg.svdvals(mat)
    total = float(svals.sum().item())
    if total <= eps_f:
        return 0.0
    probs = svals / total
    terms = torch.where(
        probs > 0.0,
        probs * torch.log(probs.clamp_min(eps_f)),
        torch.zeros_like(probs),
    )
    entropy = float((-terms.sum()).item())
    return float(math.exp(entropy))


# ---------------------------------------------------------------------------
# Tripwire #6 (Astra Section 41) & Phase-2 Option C1 GTrXL Warrant Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TemporalMemoryUtilityResult:
    """Outcome of the Astra Section 41 matched-seed temporal memory utility gate."""

    passed: bool
    n_seeds: int
    mean_calibration_gain: float
    mean_welfare_gain: float
    calibration_t_stat: float
    welfare_t_stat: float
    calibration_win_rate: float
    welfare_win_rate: float
    reasons: tuple[str, ...]


def evaluate_temporal_memory_utility(
    gru_calibration_scores: Sequence[float],
    stateless_calibration_scores: Sequence[float],
    gru_welfare_scores: Sequence[float],
    stateless_welfare_scores: Sequence[float],
    *,
    min_paired_seeds: int = 5,
    min_calibration_gain: float = 0.0,
    min_welfare_gain: float = 0.0,
    min_paired_t_stat: float = 0.0,
    calibration_higher_is_better: bool = True,
) -> TemporalMemoryUtilityResult:
    """Evaluate Astra Section 41 gate: matched-seed ``GRU-dt`` vs stateless Entity Transformer.

    Requires ``n_seeds >= min_paired_seeds`` (default ``5`` per VM sampling scale) and
    positive paired improvement on BOTH held-out calibration and unseen-world welfare.
    """
    min_seeds = _require_int(min_paired_seeds, "min_paired_seeds", min_value=1)
    min_cal = _require_float(min_calibration_gain, "min_calibration_gain")
    min_wel = _require_float(min_welfare_gain, "min_welfare_gain")
    min_t = _require_float(min_paired_t_stat, "min_paired_t_stat", min_value=0.0)
    if not isinstance(calibration_higher_is_better, bool):
        raise ValueError("calibration_higher_is_better must be a bool")

    gru_cal = _as_float64_seq(gru_calibration_scores, "gru_calibration_scores")
    base_cal = _as_float64_seq(stateless_calibration_scores, "stateless_calibration_scores")
    gru_wel = _as_float64_seq(gru_welfare_scores, "gru_welfare_scores")
    base_wel = _as_float64_seq(stateless_welfare_scores, "stateless_welfare_scores")

    n_seeds = len(gru_cal)
    if not (len(base_cal) == n_seeds and len(gru_wel) == n_seeds and len(base_wel) == n_seeds):
        raise ValueError(
            "All four paired score sequences must have equal length, got "
            f"({len(gru_cal)}, {len(base_cal)}, {len(gru_wel)}, {len(base_wel)})"
        )

    sign = 1.0 if calibration_higher_is_better else -1.0
    cal_diffs = [sign * (g - s) for g, s in zip(gru_cal, base_cal, strict=True)]
    wel_diffs = [g - s for g, s in zip(gru_wel, base_wel, strict=True)]

    mean_cal, _, cal_t = _sample_mean_and_t_stat(cal_diffs)
    mean_wel, _, wel_t = _sample_mean_and_t_stat(wel_diffs)
    cal_wins = sum(1 for d in cal_diffs if d > 0.0) / n_seeds
    wel_wins = sum(1 for d in wel_diffs if d > 0.0) / n_seeds

    reasons: list[str] = []
    if n_seeds < min_seeds:
        reasons.append(f"insufficient_paired_seeds({n_seeds}<{min_seeds})")
    if mean_cal <= min_cal:
        reasons.append(f"calibration_gain_below_threshold({mean_cal:.6g}<={min_cal:.6g})")
    if mean_wel <= min_wel:
        reasons.append(f"welfare_gain_below_threshold({mean_wel:.6g}<={min_wel:.6g})")
    if cal_t < min_t:
        reasons.append(f"calibration_t_stat_below_threshold({cal_t:.4g}<{min_t:.4g})")
    if wel_t < min_t:
        reasons.append(f"welfare_t_stat_below_threshold({wel_t:.4g}<{min_t:.4g})")

    return TemporalMemoryUtilityResult(
        passed=len(reasons) == 0,
        n_seeds=n_seeds,
        mean_calibration_gain=mean_cal,
        mean_welfare_gain=mean_wel,
        calibration_t_stat=cal_t,
        welfare_t_stat=wel_t,
        calibration_win_rate=cal_wins,
        welfare_win_rate=wel_wins,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class GTrXLWarrantResult:
    """Outcome of the Q6 Phase-2 Option C1 (``W=16`` GTrXL episodic attention) warrant check."""

    warranted: bool
    lag_turns: int
    n_seeds: int
    mean_gap_d256: float
    mean_gap_d512: float
    scaling_closure_fraction: float
    t_stat_d512: float
    reasons: tuple[str, ...]


def gtrxl_warrant_check(
    long_lag_gaps_d256: Sequence[float],
    long_lag_gaps_d512: Sequence[float],
    *,
    lag_turns: int,
    min_lag_turns: int = 8,
    min_paired_seeds: int = 5,
    min_persistent_gap: float = 0.02,
    max_scaling_closure_fraction: float = 0.50,
    min_t_stat: float = 2.0,
) -> GTrXLWarrantResult:
    """Decide whether a long-lag (``> 8`` turns) discrete-event recall gap warrants Option C1.

    Per Q6 / Section 1.3, Option C1 (``W=16`` GTrXL episodic cross-attention) is warranted
    ONLY IF:
    1. The diagnostic probes strictly long-lag contingencies (``lag_turns > min_lag_turns``).
    2. At least ``min_paired_seeds`` paired seeds are evaluated.
    3. A positive recall gap exists at ``D_gru = 256`` and persists at ``D_gru = 512``
       (``mean_gap_d512 >= min_persistent_gap`` and statistically significant ``t >= min_t_stat``).
    4. Scaling ``D_gru`` from ``256 -> 512`` did NOT already close most of the gap
       (``scaling_closure_fraction <= max_scaling_closure_fraction``).
    """
    lag_i = _require_int(lag_turns, "lag_turns", min_value=1)
    min_lag_i = _require_int(min_lag_turns, "min_lag_turns", min_value=1)
    min_seeds = _require_int(min_paired_seeds, "min_paired_seeds", min_value=1)
    min_gap = _require_float(min_persistent_gap, "min_persistent_gap", strictly_positive=True)
    max_closure = _require_float(
        max_scaling_closure_fraction,
        "max_scaling_closure_fraction",
        min_value=0.0,
        max_value=1.0,
    )
    min_t = _require_float(min_t_stat, "min_t_stat", min_value=0.0)

    gaps_256 = _as_float64_seq(long_lag_gaps_d256, "long_lag_gaps_d256")
    gaps_512 = _as_float64_seq(long_lag_gaps_d512, "long_lag_gaps_d512")
    if len(gaps_256) != len(gaps_512):
        raise ValueError(
            f"long_lag_gaps_d256 ({len(gaps_256)}) and long_lag_gaps_d512 ({len(gaps_512)}) "
            "must have equal length"
        )
    n_seeds = len(gaps_256)

    mean_256, _, _ = _sample_mean_and_t_stat(gaps_256)
    mean_512, _, t_512 = _sample_mean_and_t_stat(gaps_512)
    if mean_256 > 0.0:
        closure = (mean_256 - mean_512) / mean_256
    else:
        closure = 1.0 if mean_512 <= 0.0 else 0.0

    reasons: list[str] = []
    if lag_i <= min_lag_i:
        reasons.append(f"lag_not_long_enough({lag_i}<={min_lag_i})")
    if n_seeds < min_seeds:
        reasons.append(f"insufficient_paired_seeds({n_seeds}<{min_seeds})")
    if mean_256 < min_gap:
        reasons.append(f"d256_gap_below_threshold({mean_256:.6g}<{min_gap:.6g})")
    if mean_512 < min_gap:
        reasons.append(f"d512_gap_not_persistent({mean_512:.6g}<{min_gap:.6g})")
    if t_512 < min_t:
        reasons.append(f"d512_gap_not_significant(t={t_512:.4g}<{min_t:.4g})")
    if mean_256 > 0.0 and closure > max_closure:
        reasons.append(f"gru_scaling_closed_gap(closure={closure:.3f}>{max_closure:.3f})")

    return GTrXLWarrantResult(
        warranted=len(reasons) == 0,
        lag_turns=lag_i,
        n_seeds=n_seeds,
        mean_gap_d256=mean_256,
        mean_gap_d512=mean_512,
        scaling_closure_fraction=closure,
        t_stat_d512=t_512,
        reasons=tuple(reasons),
    )


# ---------------------------------------------------------------------------
# Stateful Stability Monitor & Verdict
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StabilityVerdict:
    """Structured result emitted by :meth:`R6StabilityMonitor.evaluate`."""

    status: StabilityStatus
    reasons: tuple[str, ...]
    metrics: Mapping[str, float]


class R6StabilityMonitor:
    """Stateful monitor tracking Round-6 recurrent/Transformer health tripwires."""

    def __init__(
        self,
        thresholds: R6TripwireThresholds | None = None,
        *,
        p1_baseline_srank_z: float | None = None,
        p1_baseline_srank_h: float | None = None,
    ) -> None:
        if thresholds is not None and not isinstance(thresholds, R6TripwireThresholds):
            raise ValueError(
                f"thresholds must be an R6TripwireThresholds or None, got "
                f"{type(thresholds).__name__}"
            )
        self._thresholds: R6TripwireThresholds = (
            R6TripwireThresholds() if thresholds is None else thresholds
        )
        self._p1_baseline_srank_z: float | None = None
        self._p1_baseline_srank_h: float | None = None
        self.set_p1_baseline(srank_z=p1_baseline_srank_z, srank_h=p1_baseline_srank_h)
        self._consecutive_gru_sat_warns: int = 0
        self._checks_run: int = 0

    @property
    def thresholds(self) -> R6TripwireThresholds:
        """Return active tripwire thresholds."""
        return self._thresholds

    @property
    def p1_baseline_srank_z(self) -> float | None:
        """Return P1 baseline effective rank for encoder output ``z_t`` (if set)."""
        return self._p1_baseline_srank_z

    @property
    def p1_baseline_srank_h(self) -> float | None:
        """Return P1 baseline effective rank for GRU hidden state ``h_t`` (if set)."""
        return self._p1_baseline_srank_h

    @property
    def consecutive_gru_sat_warns(self) -> int:
        """Return current consecutive GRU gate saturation warning streak."""
        return self._consecutive_gru_sat_warns

    @property
    def checks_run(self) -> int:
        """Return total number of :meth:`evaluate` calls processed."""
        return self._checks_run

    def set_p1_baseline(
        self,
        *,
        srank_z: float | None = None,
        srank_h: float | None = None,
    ) -> None:
        """Set P1 baseline ``srank(z_t)`` and/or ``srank(h_t)`` for plasticity drop checks."""
        if srank_z is not None:
            self._p1_baseline_srank_z = _require_float(
                srank_z, "srank_z", strictly_positive=True
            )
        if srank_h is not None:
            self._p1_baseline_srank_h = _require_float(
                srank_h, "srank_h", strictly_positive=True
            )

    def evaluate(
        self,
        *,
        gru_r_gate: torch.Tensor | None = None,
        gru_z_gate: torch.Tensor | None = None,
        gru_gate_saturation: float | None = None,
        gru_h: torch.Tensor | None = None,
        gru_hidden_rms_norm: float | None = None,
        decay_rates: torch.Tensor | None = None,
        decay_from_bias: bool = False,
        group_grad_norms: Mapping[str, float] | None = None,
        attn_weights: torch.Tensor | None = None,
        attn_key_mask: torch.Tensor | None = None,
        attn_query_mask: torch.Tensor | None = None,
        min_attn_entropy: float | None = None,
        layer_activations: torch.Tensor | None = None,
        dormant_fraction: float | None = None,
        z_features: torch.Tensor | None = None,
        srank_z: float | None = None,
        h_features: torch.Tensor | None = None,
        srank_h: float | None = None,
        hl_gauss_boundary_mass: float | None = None,
        mode: HLGaussMode = "ppo",
        memory_utility: TemporalMemoryUtilityResult | None = None,
    ) -> StabilityVerdict:
        """Evaluate supplied diagnostics against all 6 tripwires and return a verdict."""
        if mode not in ("p2", "ppo"):
            raise ValueError(f"mode must be 'p2' or 'ppo', got {mode!r}")

        status: StabilityStatus = "ok"
        reasons: list[str] = []
        metrics: dict[str, float] = {}
        t = self._thresholds

        # 1. GRU Gate Saturation
        sat_val: float | None = None
        if gru_gate_saturation is not None:
            sat_val = float(gru_gate_saturation)
        elif gru_r_gate is not None:
            sat_val = compute_gru_gate_saturation(
                gru_r_gate, gru_z_gate, margin=t.gru_sat_margin
            )
        elif gru_z_gate is not None:
            sat_val = compute_gru_gate_saturation(gru_z_gate, margin=t.gru_sat_margin)

        if sat_val is not None:
            metrics["gru_gate_saturation"] = sat_val
            if not math.isfinite(sat_val):
                status = _escalate(status, "rollback")
                reasons.append("gru_gate_saturation_non_finite")
            elif sat_val > t.gru_sat_abort:
                self._consecutive_gru_sat_warns += 1
                status = _escalate(status, "abort")
                reasons.append(f"gru_gate_saturation_abort({sat_val:.4f}>{t.gru_sat_abort:.4f})")
            elif sat_val > t.gru_sat_warn:
                self._consecutive_gru_sat_warns += 1
                if self._consecutive_gru_sat_warns >= t.gru_sat_warn_consecutive:
                    status = _escalate(status, "warn")
                    reasons.append(
                        f"gru_gate_saturation_warn({sat_val:.4f}>{t.gru_sat_warn:.4f},"
                        f"consecutive={self._consecutive_gru_sat_warns})"
                    )
            else:
                self._consecutive_gru_sat_warns = 0
            metrics["gru_sat_consecutive"] = float(self._consecutive_gru_sat_warns)

        # 2. GRU Hidden Norm, Decay Health & Per-Group Grad Norms
        norm_val: float | None = None
        if gru_hidden_rms_norm is not None:
            norm_val = float(gru_hidden_rms_norm)
        elif gru_h is not None:
            norm_val = compute_gru_hidden_rms_norm(gru_h)

        if norm_val is not None:
            metrics["gru_hidden_rms_norm"] = norm_val
            if not math.isfinite(norm_val):
                status = _escalate(status, "rollback")
                reasons.append("gru_hidden_norm_non_finite")
            elif norm_val < t.gru_norm_min or norm_val > t.gru_norm_max:
                status = _escalate(status, "rollback")
                reasons.append(
                    f"gru_hidden_norm_out_of_range({norm_val:.4f} not in "
                    f"[{t.gru_norm_min:.4g}, {t.gru_norm_max:.4g}])"
                )

        if decay_rates is not None:
            hl_stats = compute_gru_half_lives_years(decay_rates, from_bias=decay_from_bias)
            metrics["gru_half_life_min_y"] = hl_stats["min"]
            metrics["gru_half_life_median_y"] = hl_stats["median"]
            metrics["gru_half_life_max_y"] = hl_stats["max"]

        if group_grad_norms is not None:
            for gname, gval in group_grad_norms.items():
                gf = float(gval)
                metrics[f"grad_norm_{gname}"] = gf
                if not math.isfinite(gf):
                    status = _escalate(status, "rollback")
                    reasons.append(f"grad_norm_{gname}_non_finite")

        # 3. Attention Entropy Collapse
        min_ent_val: float | None = None
        if min_attn_entropy is not None:
            min_ent_val = float(min_attn_entropy)
        elif attn_weights is not None:
            per_head_ent = compute_attention_normalized_entropy(
                attn_weights, attn_key_mask, query_mask=attn_query_mask
            )
            if not bool(torch.isfinite(per_head_ent).all().item()):
                min_ent_val = float("nan")
            else:
                min_ent_val = float(per_head_ent.min().item())
                metrics["mean_attn_entropy"] = float(per_head_ent.mean().item())

        if min_ent_val is not None:
            metrics["min_attn_entropy"] = min_ent_val
            if not math.isfinite(min_ent_val):
                status = _escalate(status, "rollback")
                reasons.append("attn_entropy_non_finite")
            elif min_ent_val < t.attn_entropy_warn:
                status = _escalate(status, "warn")
                reasons.append(
                    f"attn_entropy_collapse({min_ent_val:.4f}<{t.attn_entropy_warn:.4f})"
                )

        # 4. Dormant Neurons & Feature Rank (srank)
        dormant_val: float | None = None
        if dormant_fraction is not None:
            dormant_val = float(dormant_fraction)
        elif layer_activations is not None:
            dormant_val = compute_dormant_fraction(
                layer_activations, ratio_threshold=t.dormant_ratio_threshold
            )

        if dormant_val is not None:
            metrics["dormant_fraction"] = dormant_val
            if not math.isfinite(dormant_val):
                status = _escalate(status, "rollback")
                reasons.append("dormant_fraction_non_finite")
            elif dormant_val > t.dormant_warn:
                status = _escalate(status, "warn")
                reasons.append(f"dormant_neurons_warn({dormant_val:.4f}>{t.dormant_warn:.4f})")

        cur_srank_z: float | None = (
            float(srank_z)
            if srank_z is not None
            else (compute_effective_rank(z_features) if z_features is not None else None)
        )
        if cur_srank_z is not None:
            metrics["srank_z"] = cur_srank_z
            if not math.isfinite(cur_srank_z):
                status = _escalate(status, "rollback")
                reasons.append("srank_z_non_finite")
            elif self._p1_baseline_srank_z is not None:
                drop_z = (self._p1_baseline_srank_z - cur_srank_z) / self._p1_baseline_srank_z
                metrics["srank_z_drop"] = drop_z
                if drop_z > t.srank_drop_warn:
                    status = _escalate(status, "warn")
                    reasons.append(f"srank_z_drop_warn({drop_z:.4f}>{t.srank_drop_warn:.4f})")

        cur_srank_h: float | None = (
            float(srank_h)
            if srank_h is not None
            else (compute_effective_rank(h_features) if h_features is not None else None)
        )
        if cur_srank_h is not None:
            metrics["srank_h"] = cur_srank_h
            if not math.isfinite(cur_srank_h):
                status = _escalate(status, "rollback")
                reasons.append("srank_h_non_finite")
            elif self._p1_baseline_srank_h is not None:
                drop_h = (self._p1_baseline_srank_h - cur_srank_h) / self._p1_baseline_srank_h
                metrics["srank_h_drop"] = drop_h
                if drop_h > t.srank_drop_warn:
                    status = _escalate(status, "warn")
                    reasons.append(f"srank_h_drop_warn({drop_h:.4f}>{t.srank_drop_warn:.4f})")

        # 5. HL-Gauss Boundary-Bin Saturation
        if hl_gauss_boundary_mass is not None:
            bm = float(hl_gauss_boundary_mass)
            metrics["hl_gauss_boundary_mass"] = bm
            if not math.isfinite(bm):
                status = _escalate(status, "rollback")
                reasons.append("hl_gauss_boundary_mass_non_finite")
            elif mode == "p2":
                if bm >= t.hl_gauss_p2_gate:
                    status = _escalate(status, "abort")
                    reasons.append(f"hl_gauss_p2_gate_failed({bm:.6f}>={t.hl_gauss_p2_gate:.6f})")
            elif bm > t.hl_gauss_ppo_abort:
                status = _escalate(status, "abort")
                reasons.append(
                    f"hl_gauss_ppo_abort({bm:.6f}>{t.hl_gauss_ppo_abort:.6f})"
                )
            elif bm > t.hl_gauss_ppo_warn:
                status = _escalate(status, "warn")
                reasons.append(f"hl_gauss_ppo_warn({bm:.6f}>{t.hl_gauss_ppo_warn:.6f})")

        # 6. Temporal Memory Utility Gate (Astra Section 41)
        if memory_utility is not None:
            metrics["memory_utility_cal_gain"] = memory_utility.mean_calibration_gain
            metrics["memory_utility_welfare_gain"] = memory_utility.mean_welfare_gain
            if not memory_utility.passed:
                status = _escalate(status, "abort")
                reasons.append(
                    f"temporal_memory_utility_failed({','.join(memory_utility.reasons)})"
                )

        self._checks_run += 1
        return StabilityVerdict(
            status=status,
            reasons=tuple(reasons),
            metrics=MappingProxyType(metrics),
        )

    def state_dict(self) -> dict[str, Any]:
        """Serialize monitor counters, thresholds, and P1 baselines for checkpointing."""
        return {
            "schema": STABILITY_MONITOR_SCHEMA,
            "thresholds": self._thresholds.to_dict(),
            "p1_baseline_srank_z": self._p1_baseline_srank_z,
            "p1_baseline_srank_h": self._p1_baseline_srank_h,
            "consecutive_gru_sat_warns": self._consecutive_gru_sat_warns,
            "checks_run": self._checks_run,
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        """Restore monitor state atomically from a serialized ``state_dict``."""
        if not isinstance(payload, Mapping):
            raise ValueError(f"payload must be a Mapping, got {type(payload).__name__}")
        schema = payload.get("schema")
        if schema != STABILITY_MONITOR_SCHEMA:
            raise ValueError(
                f"Unsupported stability monitor schema {schema!r}; "
                f"expected {STABILITY_MONITOR_SCHEMA!r}"
            )
        thresholds = R6TripwireThresholds.from_dict(payload["thresholds"])
        base_z_raw = payload.get("p1_baseline_srank_z")
        base_h_raw = payload.get("p1_baseline_srank_h")
        base_z = (
            None
            if base_z_raw is None
            else _require_float(base_z_raw, "p1_baseline_srank_z", strictly_positive=True)
        )
        base_h = (
            None
            if base_h_raw is None
            else _require_float(base_h_raw, "p1_baseline_srank_h", strictly_positive=True)
        )
        consec = _require_int(
            payload["consecutive_gru_sat_warns"], "consecutive_gru_sat_warns", min_value=0
        )
        checks = _require_int(payload["checks_run"], "checks_run", min_value=0)

        self._thresholds = thresholds
        self._p1_baseline_srank_z = base_z
        self._p1_baseline_srank_h = base_h
        self._consecutive_gru_sat_warns = consec
        self._checks_run = checks
