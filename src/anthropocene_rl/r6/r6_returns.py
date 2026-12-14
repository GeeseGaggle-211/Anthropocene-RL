"""Continuous-time returns, SmoothCalendar cost scaling, dormant-gap GAE, and HL-Gauss.

All reductions, continuous-time exponentials, GAE recursions, and HL-Gauss target
projections execute in ``float64`` to preserve semigroup invariance across
``SmoothCalendar`` step sizes spanning 4 orders of magnitude (``20y`` down to ``1d``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, overload

import numpy as np
import torch
from numpy.typing import NDArray

from .r6_normalizer import symexp, symlog

HORIZON_YEARS = 400.0
REFERENCE_TURN_YEARS = 20.0
DEFAULT_GAE_LAMBDA_REF = 0.95
YOUNG_DAUGHTER_YEARS = 40.0
DEFAULT_HL_GAUSS_BINS = 101
DEFAULT_HL_GAUSS_SIGMA_RATIO = 0.75
HL_GAUSS_SUPPORT_SCHEMA = "elder-r6-symlog-hl-gauss-v1"

ArrayLike = NDArray[Any] | torch.Tensor


def _check_positive_horizon(horizon_years: float) -> float:
    if isinstance(horizon_years, bool) or not isinstance(horizon_years, (int, float)):
        raise ValueError(f"horizon_years must be numeric, got {horizon_years!r}")
    h = float(horizon_years)
    if math.isnan(h) or h <= 0.0:
        raise ValueError(f"horizon_years must be positive, got {h}")
    return h


def _check_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {out}")
    return out


def _check_nonnegative_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {out}")
    return out


def _as_float64_tensor(value: float | ArrayLike, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool:
            raise TypeError("expected numeric tensor, got bool")
        return value.to(device=device, dtype=torch.float64)
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.bool_) or not np.issubdtype(value.dtype, np.number):
            raise TypeError(f"expected numeric ndarray, got dtype {value.dtype}")
        return torch.as_tensor(value, dtype=torch.float64, device=device)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"expected float, ndarray, or tensor, got {type(value).__name__}")
    return torch.tensor(float(value), dtype=torch.float64, device=device)


def _as_bool_tensor(value: bool | ArrayLike, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.dtype != torch.bool:
            raise TypeError(f"expected bool tensor, got {value.dtype}")
        return value.to(device=device)
    if isinstance(value, np.ndarray):
        if value.dtype != np.bool_:
            raise TypeError(f"expected bool ndarray, got {value.dtype}")
        return torch.as_tensor(value, dtype=torch.bool, device=device)
    if isinstance(value, (bool, np.bool_)):
        return torch.tensor(bool(value), dtype=torch.bool, device=device)
    raise TypeError(f"expected bool, bool ndarray, or bool tensor, got {type(value).__name__}")


def _as_float64_ndarray(value: float | NDArray[Any]) -> NDArray[np.float64]:
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.bool_) or not np.issubdtype(value.dtype, np.number):
            raise TypeError(f"expected numeric ndarray, got dtype {value.dtype}")
        return value.astype(np.float64, copy=False)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"expected float or ndarray, got {type(value).__name__}")
    return np.asarray(float(value), dtype=np.float64)


def _as_bool_ndarray(value: bool | NDArray[Any]) -> NDArray[np.bool_]:
    if isinstance(value, np.ndarray):
        if value.dtype != np.bool_:
            raise TypeError(f"expected bool ndarray, got {value.dtype}")
        return value
    if isinstance(value, (bool, np.bool_)):
        return np.asarray(bool(value), dtype=np.bool_)
    raise TypeError(f"expected bool or bool ndarray, got {type(value).__name__}")


def _first_tensor_device(*values: Any) -> torch.device | None:
    for val in values:
        if isinstance(val, torch.Tensor):
            return val.device
    return None


@overload
def discounted_interval_reward(
    rate: float,
    dt_years: float,
    *,
    horizon_years: float = HORIZON_YEARS,
) -> float: ...


@overload
def discounted_interval_reward(
    rate: torch.Tensor | float,
    dt_years: torch.Tensor,
    *,
    horizon_years: float = HORIZON_YEARS,
) -> torch.Tensor: ...


@overload
def discounted_interval_reward(
    rate: torch.Tensor,
    dt_years: torch.Tensor | float,
    *,
    horizon_years: float = HORIZON_YEARS,
) -> torch.Tensor: ...


@overload
def discounted_interval_reward(
    rate: NDArray[Any] | float,
    dt_years: NDArray[Any],
    *,
    horizon_years: float = HORIZON_YEARS,
) -> NDArray[np.float64]: ...


@overload
def discounted_interval_reward(
    rate: NDArray[Any],
    dt_years: NDArray[Any] | float,
    *,
    horizon_years: float = HORIZON_YEARS,
) -> NDArray[np.float64]: ...


def discounted_interval_reward(
    rate: float | ArrayLike,
    dt_years: float | ArrayLike,
    *,
    horizon_years: float = HORIZON_YEARS,
) -> float | NDArray[np.float64] | torch.Tensor:
    """Exact continuous-time discounted interval integral.

    Computes ``rate * horizon_years * (1 - exp(-dt_years / horizon_years))`` in
    ``float64`` using ``-expm1(-dt / horizon)`` to eliminate cancellation at small
    ``SmoothCalendar`` step sizes (down to ``1d``). Guarantees exact ``horizon_years``
    infinite-horizon bound for both ``qol_years`` and ``population_years``.
    """
    h = _check_positive_horizon(horizon_years)
    device = _first_tensor_device(rate, dt_years)
    if device is not None:
        r_t = _as_float64_tensor(rate, device)
        dt_t = _as_float64_tensor(dt_years, device)
        if not bool(torch.isfinite(r_t).all().item()):
            raise ValueError("rate must be finite")
        if not bool(torch.isfinite(dt_t).all().item()) or bool((dt_t < 0.0).any().item()):
            raise ValueError("dt_years must be finite and non-negative")
        if math.isinf(h):
            return r_t * dt_t
        return r_t * h * (-torch.expm1(-dt_t / h))

    if isinstance(rate, np.ndarray) or isinstance(dt_years, np.ndarray):
        assert not isinstance(rate, torch.Tensor) and not isinstance(dt_years, torch.Tensor)
        r_np = _as_float64_ndarray(rate)
        dt_np = _as_float64_ndarray(dt_years)
        if not np.isfinite(r_np).all():
            raise ValueError("rate must be finite")
        if not np.isfinite(dt_np).all() or bool((dt_np < 0.0).any()):
            raise ValueError("dt_years must be finite and non-negative")
        if math.isinf(h):
            out_inf: NDArray[np.float64] = np.asarray(r_np * dt_np, dtype=np.float64)
            return out_inf
        out_np: NDArray[np.float64] = np.asarray(
            r_np * h * (-np.expm1(-dt_np / h)), dtype=np.float64
        )
        return out_np

    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise TypeError(f"rate must be numeric, got {type(rate).__name__}")
    r_f = float(rate)
    if not math.isfinite(r_f):
        raise ValueError(f"rate must be finite, got {r_f}")
    dt_f = _check_nonnegative_finite(dt_years, "dt_years")
    if math.isinf(h):
        return r_f * dt_f
    return r_f * h * (-math.expm1(-dt_f / h))


@overload
def continuous_discount(
    dt_years: float,
    *,
    horizon_years: float = HORIZON_YEARS,
) -> float: ...


@overload
def continuous_discount(
    dt_years: torch.Tensor,
    *,
    horizon_years: float = HORIZON_YEARS,
) -> torch.Tensor: ...


@overload
def continuous_discount(
    dt_years: NDArray[Any],
    *,
    horizon_years: float = HORIZON_YEARS,
) -> NDArray[np.float64]: ...


def continuous_discount(
    dt_years: float | ArrayLike,
    *,
    horizon_years: float = HORIZON_YEARS,
) -> float | NDArray[np.float64] | torch.Tensor:
    """Continuous-time discount factor ``exp(-dt_years / horizon_years)``."""
    h = _check_positive_horizon(horizon_years)
    if isinstance(dt_years, torch.Tensor):
        dt_t = _as_float64_tensor(dt_years, dt_years.device)
        if not bool(torch.isfinite(dt_t).all().item()) or bool((dt_t < 0.0).any().item()):
            raise ValueError("dt_years must be finite and non-negative")
        if math.isinf(h):
            return torch.ones_like(dt_t, dtype=torch.float64)
        return torch.exp(-dt_t / h)
    if isinstance(dt_years, np.ndarray):
        dt_np = _as_float64_ndarray(dt_years)
        if not np.isfinite(dt_np).all() or bool((dt_np < 0.0).any()):
            raise ValueError("dt_years must be finite and non-negative")
        if math.isinf(h):
            return np.ones_like(dt_np, dtype=np.float64)
        out_np: NDArray[np.float64] = np.asarray(np.exp(-dt_np / h), dtype=np.float64)
        return out_np
    dt_f = _check_nonnegative_finite(dt_years, "dt_years")
    if math.isinf(h):
        return 1.0
    return math.exp(-dt_f / h)


@overload
def continuous_gae_lambda(
    dt_years: float,
    *,
    lam_ref: float = DEFAULT_GAE_LAMBDA_REF,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> float: ...


@overload
def continuous_gae_lambda(
    dt_years: torch.Tensor,
    *,
    lam_ref: float = DEFAULT_GAE_LAMBDA_REF,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> torch.Tensor: ...


@overload
def continuous_gae_lambda(
    dt_years: NDArray[Any],
    *,
    lam_ref: float = DEFAULT_GAE_LAMBDA_REF,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> NDArray[np.float64]: ...


def continuous_gae_lambda(
    dt_years: float | ArrayLike,
    *,
    lam_ref: float = DEFAULT_GAE_LAMBDA_REF,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> float | NDArray[np.float64] | torch.Tensor:
    """Time-scale-invariant GAE trace decay ``lam_ref ** (dt_years / ref_turn_years)``."""
    if isinstance(lam_ref, bool) or not isinstance(lam_ref, (int, float)):
        raise ValueError(f"lam_ref must be numeric, got {lam_ref!r}")
    lam = float(lam_ref)
    if not math.isfinite(lam) or not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam_ref must be finite and in [0, 1], got {lam}")
    ref_turn = _check_positive_finite(ref_turn_years, "ref_turn_years")

    if isinstance(dt_years, torch.Tensor):
        dt_t = _as_float64_tensor(dt_years, dt_years.device)
        if not bool(torch.isfinite(dt_t).all().item()) or bool((dt_t < 0.0).any().item()):
            raise ValueError("dt_years must be finite and non-negative")
        exponent = dt_t / ref_turn
        if lam == 0.0:
            return torch.where(
                exponent == 0.0,
                torch.ones_like(exponent),
                torch.zeros_like(exponent),
            )
        return torch.pow(torch.tensor(lam, dtype=torch.float64, device=dt_t.device), exponent)

    if isinstance(dt_years, np.ndarray):
        dt_np = _as_float64_ndarray(dt_years)
        if not np.isfinite(dt_np).all() or bool((dt_np < 0.0).any()):
            raise ValueError("dt_years must be finite and non-negative")
        exponent_np = dt_np / ref_turn
        if lam == 0.0:
            return np.where(exponent_np == 0.0, 1.0, 0.0).astype(np.float64)
        out_np: NDArray[np.float64] = np.asarray(np.power(lam, exponent_np), dtype=np.float64)
        return out_np

    dt_f = _check_nonnegative_finite(dt_years, "dt_years")
    if lam == 0.0:
        return 1.0 if dt_f == 0.0 else 0.0
    return float(lam ** (dt_f / ref_turn))


@overload
def scale_settlement_guard_cost(
    raw_indicator: float,
    dt_years: float,
    *,
    is_dormant: bool,
    age_years: float,
    young_daughter_years: float = YOUNG_DAUGHTER_YEARS,
    horizon_years: float = HORIZON_YEARS,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> float: ...


@overload
def scale_settlement_guard_cost(
    raw_indicator: torch.Tensor,
    dt_years: torch.Tensor | float,
    *,
    is_dormant: torch.Tensor | bool,
    age_years: torch.Tensor | float,
    young_daughter_years: float = YOUNG_DAUGHTER_YEARS,
    horizon_years: float = HORIZON_YEARS,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> torch.Tensor: ...


@overload
def scale_settlement_guard_cost(
    raw_indicator: float,
    dt_years: torch.Tensor,
    *,
    is_dormant: torch.Tensor | bool,
    age_years: torch.Tensor | float,
    young_daughter_years: float = YOUNG_DAUGHTER_YEARS,
    horizon_years: float = HORIZON_YEARS,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> torch.Tensor: ...


@overload
def scale_settlement_guard_cost(
    raw_indicator: float,
    dt_years: float,
    *,
    is_dormant: torch.Tensor,
    age_years: torch.Tensor | float,
    young_daughter_years: float = YOUNG_DAUGHTER_YEARS,
    horizon_years: float = HORIZON_YEARS,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> torch.Tensor: ...


@overload
def scale_settlement_guard_cost(
    raw_indicator: float,
    dt_years: float,
    *,
    is_dormant: bool,
    age_years: torch.Tensor,
    young_daughter_years: float = YOUNG_DAUGHTER_YEARS,
    horizon_years: float = HORIZON_YEARS,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> torch.Tensor: ...


@overload
def scale_settlement_guard_cost(
    raw_indicator: NDArray[Any],
    dt_years: NDArray[Any] | float,
    *,
    is_dormant: NDArray[Any] | bool,
    age_years: NDArray[Any] | float,
    young_daughter_years: float = YOUNG_DAUGHTER_YEARS,
    horizon_years: float = HORIZON_YEARS,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> NDArray[np.float64]: ...


@overload
def scale_settlement_guard_cost(
    raw_indicator: float,
    dt_years: NDArray[Any],
    *,
    is_dormant: NDArray[Any] | bool,
    age_years: NDArray[Any] | float,
    young_daughter_years: float = YOUNG_DAUGHTER_YEARS,
    horizon_years: float = HORIZON_YEARS,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> NDArray[np.float64]: ...


@overload
def scale_settlement_guard_cost(
    raw_indicator: float,
    dt_years: float,
    *,
    is_dormant: NDArray[Any],
    age_years: NDArray[Any] | float,
    young_daughter_years: float = YOUNG_DAUGHTER_YEARS,
    horizon_years: float = HORIZON_YEARS,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> NDArray[np.float64]: ...


@overload
def scale_settlement_guard_cost(
    raw_indicator: float,
    dt_years: float,
    *,
    is_dormant: bool,
    age_years: NDArray[Any],
    young_daughter_years: float = YOUNG_DAUGHTER_YEARS,
    horizon_years: float = HORIZON_YEARS,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> NDArray[np.float64]: ...


def scale_settlement_guard_cost(
    raw_indicator: float | ArrayLike,
    dt_years: float | ArrayLike,
    *,
    is_dormant: bool | ArrayLike,
    age_years: float | ArrayLike,
    young_daughter_years: float = YOUNG_DAUGHTER_YEARS,
    horizon_years: float = HORIZON_YEARS,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> float | NDArray[np.float64] | torch.Tensor:
    """Scale ``settlement_guard`` cost invariantly under ``SmoothCalendar``.

    Emits exact ``0.0`` when ``is_dormant`` is True or ``age_years <= young_daughter_years``,
    otherwise ``raw_indicator * (horizon_years * (1 - exp(-dt_years / horizon_years)))
    / ref_turn_years``.
    """
    young = _check_nonnegative_finite(young_daughter_years, "young_daughter_years")
    h = _check_positive_horizon(horizon_years)
    ref_turn = _check_positive_finite(ref_turn_years, "ref_turn_years")

    device = _first_tensor_device(raw_indicator, dt_years, is_dormant, age_years)
    if device is not None:
        raw_t = _as_float64_tensor(raw_indicator, device)
        dt_t = _as_float64_tensor(dt_years, device)
        dorm_t = _as_bool_tensor(is_dormant, device)
        age_t = _as_float64_tensor(age_years, device)
        if not bool(torch.isfinite(raw_t).all().item()):
            raise ValueError("raw_indicator must be finite")
        if not bool(torch.isfinite(dt_t).all().item()) or bool((dt_t < 0.0).any().item()):
            raise ValueError("dt_years must be finite and non-negative")
        if bool(torch.isnan(age_t).any().item()) or bool((age_t < 0.0).any().item()):
            raise ValueError("age_years must be non-negative and not NaN")
        interval = dt_t if math.isinf(h) else h * (-torch.expm1(-dt_t / h))
        scaled = raw_t * (interval / ref_turn)
        suppressed = dorm_t | (age_t <= young)
        return torch.where(suppressed, torch.zeros_like(scaled), scaled)

    if any(isinstance(v, np.ndarray) for v in (raw_indicator, dt_years, is_dormant, age_years)):
        assert not isinstance(raw_indicator, torch.Tensor)
        assert not isinstance(dt_years, torch.Tensor)
        assert not isinstance(is_dormant, torch.Tensor)
        assert not isinstance(age_years, torch.Tensor)
        raw_np = _as_float64_ndarray(raw_indicator)
        dt_np = _as_float64_ndarray(dt_years)
        dorm_np = _as_bool_ndarray(is_dormant)
        age_np = _as_float64_ndarray(age_years)
        if not np.isfinite(raw_np).all():
            raise ValueError("raw_indicator must be finite")
        if not np.isfinite(dt_np).all() or bool((dt_np < 0.0).any()):
            raise ValueError("dt_years must be finite and non-negative")
        if bool(np.isnan(age_np).any()) or bool((age_np < 0.0).any()):
            raise ValueError("age_years must be non-negative and not NaN")
        interval_np = dt_np if math.isinf(h) else h * (-np.expm1(-dt_np / h))
        scaled_np = raw_np * (interval_np / ref_turn)
        suppressed_np = dorm_np | (age_np <= young)
        out_np: NDArray[np.float64] = np.asarray(
            np.where(suppressed_np, 0.0, scaled_np), dtype=np.float64
        )
        return out_np

    if isinstance(raw_indicator, bool) or not isinstance(raw_indicator, (int, float)):
        raise TypeError(f"raw_indicator must be numeric, got {type(raw_indicator).__name__}")
    raw_f = float(raw_indicator)
    if not math.isfinite(raw_f):
        raise ValueError(f"raw_indicator must be finite, got {raw_f}")
    dt_f = _check_nonnegative_finite(dt_years, "dt_years")
    if not isinstance(is_dormant, (bool, np.bool_)):
        raise TypeError(f"is_dormant must be bool, got {type(is_dormant).__name__}")
    if isinstance(age_years, bool) or not isinstance(age_years, (int, float)):
        raise TypeError(f"age_years must be numeric, got {type(age_years).__name__}")
    age_f = float(age_years)
    if math.isnan(age_f) or age_f < 0.0:
        raise ValueError(f"age_years must be non-negative and not NaN, got {age_f}")
    if bool(is_dormant) or age_f <= young:
        return 0.0
    interval_f = dt_f if math.isinf(h) else h * (-math.expm1(-dt_f / h))
    return raw_f * (interval_f / ref_turn)


@overload
def scale_feasibility_cost(
    raw_violation: float,
    dt_years: float,
    *,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> float: ...


@overload
def scale_feasibility_cost(
    raw_violation: torch.Tensor | float,
    dt_years: torch.Tensor,
    *,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> torch.Tensor: ...


@overload
def scale_feasibility_cost(
    raw_violation: torch.Tensor,
    dt_years: torch.Tensor | float,
    *,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> torch.Tensor: ...


@overload
def scale_feasibility_cost(
    raw_violation: NDArray[Any] | float,
    dt_years: NDArray[Any],
    *,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> NDArray[np.float64]: ...


@overload
def scale_feasibility_cost(
    raw_violation: NDArray[Any],
    dt_years: NDArray[Any] | float,
    *,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> NDArray[np.float64]: ...


def scale_feasibility_cost(
    raw_violation: float | ArrayLike,
    dt_years: float | ArrayLike,
    *,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> float | NDArray[np.float64] | torch.Tensor:
    """Scale ``feasibility`` cost to a per-``ref_turn_years`` rate."""
    ref_turn = _check_positive_finite(ref_turn_years, "ref_turn_years")
    device = _first_tensor_device(raw_violation, dt_years)
    if device is not None:
        raw_t = _as_float64_tensor(raw_violation, device)
        dt_t = _as_float64_tensor(dt_years, device)
        if not bool(torch.isfinite(raw_t).all().item()):
            raise ValueError("raw_violation must be finite")
        if not bool(torch.isfinite(dt_t).all().item()) or bool((dt_t < 0.0).any().item()):
            raise ValueError("dt_years must be finite and non-negative")
        return raw_t * (dt_t / ref_turn)

    if isinstance(raw_violation, np.ndarray) or isinstance(dt_years, np.ndarray):
        assert not isinstance(raw_violation, torch.Tensor)
        assert not isinstance(dt_years, torch.Tensor)
        raw_np = _as_float64_ndarray(raw_violation)
        dt_np = _as_float64_ndarray(dt_years)
        if not np.isfinite(raw_np).all():
            raise ValueError("raw_violation must be finite")
        if not np.isfinite(dt_np).all() or bool((dt_np < 0.0).any()):
            raise ValueError("dt_years must be finite and non-negative")
        out_np: NDArray[np.float64] = np.asarray(raw_np * (dt_np / ref_turn), dtype=np.float64)
        return out_np

    if isinstance(raw_violation, bool) or not isinstance(raw_violation, (int, float)):
        raise TypeError(f"raw_violation must be numeric, got {type(raw_violation).__name__}")
    raw_f = float(raw_violation)
    if not math.isfinite(raw_f):
        raise ValueError(f"raw_violation must be finite, got {raw_f}")
    dt_f = _check_nonnegative_finite(dt_years, "dt_years")
    return raw_f * (dt_f / ref_turn)


class ContinuousGAEResult(NamedTuple):
    """Output of :func:`compute_continuous_gae`.

    ``advantages`` and ``returns`` are ``torch.float32`` tensors matching the input
    trajectory shape (``[T]`` or ``[B, T]``). ``diagnostics`` contains exact
    ``float64`` reduction metrics computed before casting.
    """

    advantages: torch.Tensor
    returns: torch.Tensor
    diagnostics: dict[str, float]


def _to_2d_float64(value: ArrayLike, name: str) -> tuple[NDArray[np.float64], bool]:
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool:
            raise TypeError(f"{name} must be numeric, not boolean")
        arr = value.detach().cpu().to(torch.float64).numpy()
    else:
        raw = np.asarray(value)
        if np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.number):
            raise TypeError(f"{name} must be numeric, got dtype {raw.dtype}")
        arr = raw.astype(np.float64, copy=False)
    if arr.ndim == 1:
        return arr[np.newaxis, :], True
    if arr.ndim == 2:
        return arr, False
    raise ValueError(f"{name} must be 1D [T] or 2D [B, T], got shape {arr.shape}")


def _to_2d_bool(
    value: ArrayLike | None,
    name: str,
    shape: tuple[int, int],
    *,
    default: bool,
) -> NDArray[np.bool_]:
    if value is None:
        return np.full(shape, default, dtype=np.bool_)
    if isinstance(value, torch.Tensor):
        if value.dtype != torch.bool:
            raise TypeError(f"{name} must have bool dtype, got {value.dtype}")
        arr = value.detach().cpu().numpy().astype(np.bool_, copy=False)
    else:
        raw = np.asarray(value)
        if raw.dtype != np.bool_:
            raise TypeError(f"{name} must have bool dtype, got {raw.dtype}")
        arr = raw
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ValueError(f"{name} must be 1D [T] or 2D [B, T], got shape {arr.shape}")
    if arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} does not match expected {shape}")
    return arr


def _to_bootstrap_1d(bootstrap_value: float | ArrayLike, batch_size: int) -> NDArray[np.float64]:
    if isinstance(bootstrap_value, torch.Tensor):
        if bootstrap_value.dtype == torch.bool:
            raise TypeError("bootstrap_value must be numeric, not boolean")
        arr = bootstrap_value.detach().cpu().to(torch.float64).numpy()
    elif isinstance(bootstrap_value, np.ndarray):
        if np.issubdtype(bootstrap_value.dtype, np.bool_) or not np.issubdtype(
            bootstrap_value.dtype, np.number
        ):
            raise TypeError(f"bootstrap_value must be numeric, got dtype {bootstrap_value.dtype}")
        arr = bootstrap_value.astype(np.float64, copy=False)
    else:
        if isinstance(bootstrap_value, bool) or not isinstance(bootstrap_value, (int, float)):
            raise TypeError(
                f"bootstrap_value must be float, ndarray, or tensor, got "
                f"{type(bootstrap_value).__name__}"
            )
        arr = np.asarray(float(bootstrap_value), dtype=np.float64)

    if arr.ndim == 0:
        out = np.full(batch_size, float(arr.item()), dtype=np.float64)
    elif arr.ndim == 1 and arr.shape[0] == batch_size:
        out = arr.astype(np.float64, copy=False)
    else:
        raise ValueError(
            f"bootstrap_value must be scalar or shape ({batch_size},), got shape {arr.shape}"
        )
    if not np.isfinite(out).all():
        raise ValueError("bootstrap_value must be finite")
    return out


def compute_continuous_gae(
    rewards: ArrayLike,
    values: ArrayLike,
    dt_years: ArrayLike,
    is_dormant: ArrayLike | None = None,
    is_retry: ArrayLike | None = None,
    terminated: ArrayLike | None = None,
    valid_mask: ArrayLike | None = None,
    bootstrap_value: float | ArrayLike = 0.0,
    *,
    horizon_years: float = HORIZON_YEARS,
    lam_ref: float = DEFAULT_GAE_LAMBDA_REF,
    ref_turn_years: float = REFERENCE_TURN_YEARS,
) -> ContinuousGAEResult:
    """Compute dormant-gap and retry-aware continuous-time GAE in ``float64``.

    Handles:
    1. Active-to-active transitions with ``gamma = exp(-dt / horizon_years)`` and
       ``lam = lam_ref ** (dt / ref_turn_years)``.
    2. Dormant-gap bridging: across ``m`` consecutive dormant steps (``is_dormant=True``,
       where no critic value exists) between active steps ``t`` and ``t'``, accumulates
       discounted lineage rewards earned during dormancy and compounds
       ``Delta T = dt_t + sum(dt_dorm)`` into ``gamma_gap`` and ``lam_gap`` without
       ever inserting a dummy ``V = 0``.
    3. Zero-time retry edges (``is_retry=True``): preserves r5's exact 2-attempt edge
       with ``gamma = 1.0``, ``lam = 1.0``, and effective ``dt = 0.0``.
    4. Terminal transitions (``terminated=True``): exact zero bootstrap.
    """
    h = _check_positive_horizon(horizon_years)
    if isinstance(lam_ref, bool) or not isinstance(lam_ref, (int, float)):
        raise ValueError(f"lam_ref must be numeric, got {lam_ref!r}")
    lam_r = float(lam_ref)
    if not math.isfinite(lam_r) or not (0.0 <= lam_r <= 1.0):
        raise ValueError(f"lam_ref must be finite and in [0, 1], got {lam_r}")
    ref_turn = _check_positive_finite(ref_turn_years, "ref_turn_years")

    out_device = _first_tensor_device(rewards, values, dt_years) or torch.device("cpu")

    rew_2d, was_1d = _to_2d_float64(rewards, "rewards")
    val_2d, val_1d = _to_2d_float64(values, "values")
    dt_2d, dt_1d = _to_2d_float64(dt_years, "dt_years")
    if not (was_1d == val_1d == dt_1d):
        raise ValueError("rewards, values, and dt_years must all have the same rank (1D or 2D)")
    if rew_2d.shape != val_2d.shape or rew_2d.shape != dt_2d.shape:
        raise ValueError(
            f"rewards {rew_2d.shape}, values {val_2d.shape}, and dt_years {dt_2d.shape} "
            "must share identical shapes"
        )

    batch_size, seq_len = rew_2d.shape
    dorm_2d = _to_2d_bool(is_dormant, "is_dormant", (batch_size, seq_len), default=False)
    retry_2d = _to_2d_bool(is_retry, "is_retry", (batch_size, seq_len), default=False)
    term_2d = _to_2d_bool(terminated, "terminated", (batch_size, seq_len), default=False)
    valid_2d = _to_2d_bool(valid_mask, "valid_mask", (batch_size, seq_len), default=True)
    boot_1d = _to_bootstrap_1d(bootstrap_value, batch_size)

    if bool((valid_2d & dorm_2d & retry_2d).any()):
        raise ValueError("a step cannot be simultaneously dormant and a zero-time retry edge")

    active_valid = valid_2d & (~dorm_2d)
    if bool(valid_2d.any()):
        if not np.isfinite(rew_2d[valid_2d]).all():
            raise ValueError("rewards must be finite on all valid steps")
        if not np.isfinite(dt_2d[valid_2d]).all() or bool((dt_2d[valid_2d] < 0.0).any()):
            raise ValueError("dt_years must be finite and non-negative on all valid steps")
    if bool(active_valid.any()) and not np.isfinite(val_2d[active_valid]).all():
        raise ValueError("values must be finite on all valid active steps")

    adv_f64 = np.zeros((batch_size, seq_len), dtype=np.float64)
    ret_f64 = np.zeros((batch_size, seq_len), dtype=np.float64)
    td_err_f64 = np.zeros((batch_size, seq_len), dtype=np.float64)

    bridged_gaps = 0
    max_gap_years = 0.0
    first_active_returns: list[float] = []

    for b in range(batch_size):
        next_active_value = float(boot_1d[b])
        next_active_adv = 0.0
        dormant_dt = 0.0
        dormant_reward = 0.0
        dormant_count = 0
        first_active_ret: float | None = None

        for t in range(seq_len - 1, -1, -1):
            if not bool(valid_2d[b, t]):
                continue

            r_t = float(rew_2d[b, t])
            dt_t = float(dt_2d[b, t])
            is_term = bool(term_2d[b, t])

            if bool(dorm_2d[b, t]):
                if is_term:
                    next_active_value = 0.0
                    next_active_adv = 0.0
                    dormant_dt = dt_t
                    dormant_reward = r_t
                    dormant_count = 1
                else:
                    gamma_d = 1.0 if math.isinf(h) else math.exp(-dt_t / h)
                    dormant_reward = r_t + gamma_d * dormant_reward
                    dormant_dt = dt_t + dormant_dt
                    dormant_count += 1
                continue

            v_t = float(val_2d[b, t])
            is_ret_edge = bool(retry_2d[b, t])

            if is_term:
                delta_t = r_t - v_t
                adv_t = delta_t
                ret_t = r_t
            elif is_ret_edge and dormant_count == 0:
                # Exact r5 2-attempt zero-time retry edge: gamma=1.0, lam=1.0, dt=0.0.
                delta_t = r_t + next_active_value - v_t
                adv_t = delta_t + next_active_adv
                ret_t = v_t + adv_t
            else:
                eff_dt = 0.0 if is_ret_edge else dt_t
                if dormant_count > 0:
                    bridged_gaps += 1
                total_dt = eff_dt + dormant_dt
                if total_dt > max_gap_years:
                    max_gap_years = total_dt
                gamma_step = 1.0 if (eff_dt == 0.0 or math.isinf(h)) else math.exp(-eff_dt / h)
                gamma_gap = 1.0 if (total_dt == 0.0 or math.isinf(h)) else math.exp(-total_dt / h)
                if total_dt == 0.0:
                    lam_gap = 1.0
                elif lam_r == 0.0:
                    lam_gap = 0.0
                else:
                    lam_gap = lam_r ** (total_dt / ref_turn)
                r_gap = r_t + gamma_step * dormant_reward
                delta_t = r_gap + gamma_gap * next_active_value - v_t
                adv_t = delta_t + gamma_gap * lam_gap * next_active_adv
                ret_t = v_t + adv_t

            adv_f64[b, t] = adv_t
            ret_f64[b, t] = ret_t
            td_err_f64[b, t] = delta_t
            first_active_ret = ret_t

            next_active_value = v_t
            next_active_adv = adv_t
            dormant_dt = 0.0
            dormant_reward = 0.0
            dormant_count = 0

        if first_active_ret is not None:
            first_active_returns.append(first_active_ret)

    active_count = int(active_valid.sum())
    dormant_total = int((valid_2d & dorm_2d).sum())
    retry_total = int((active_valid & retry_2d).sum())

    if active_count > 0:
        act_adv = adv_f64[active_valid]
        act_ret = ret_f64[active_valid]
        act_td = td_err_f64[active_valid]
        mean_adv = float(np.mean(act_adv))
        std_adv = float(np.std(act_adv))
        mean_ret = float(np.mean(act_ret))
        max_abs_td = float(np.max(np.abs(act_td)))
    else:
        mean_adv = 0.0
        std_adv = 0.0
        mean_ret = 0.0
        max_abs_td = 0.0

    diagnostics: dict[str, float] = {
        "active_steps": float(active_count),
        "dormant_steps": float(dormant_total),
        "retry_steps": float(retry_total),
        "bridged_gaps": float(bridged_gaps),
        "max_gap_years": float(max_gap_years),
        "mean_advantage": mean_adv,
        "std_advantage": std_adv,
        "mean_return": mean_ret,
        "max_abs_td_error": max_abs_td,
        "first_active_return_mean": (
            float(np.mean(first_active_returns)) if first_active_returns else 0.0
        ),
    }

    if was_1d:
        adv_out = torch.as_tensor(adv_f64[0], dtype=torch.float32, device=out_device)
        ret_out = torch.as_tensor(ret_f64[0], dtype=torch.float32, device=out_device)
    else:
        adv_out = torch.as_tensor(adv_f64, dtype=torch.float32, device=out_device)
        ret_out = torch.as_tensor(ret_f64, dtype=torch.float32, device=out_device)
    return ContinuousGAEResult(advantages=adv_out, returns=ret_out, diagnostics=diagnostics)


@dataclass(frozen=True)
class SymlogHLGaussSupport:
    """Dynamic P0 Symlog HL-Gauss categorical value support specification."""

    low: float
    high: float
    num_bins: int = DEFAULT_HL_GAUSS_BINS
    sigma_ratio: float = DEFAULT_HL_GAUSS_SIGMA_RATIO
    ref_scale: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.low, bool) or not isinstance(self.low, (int, float)):
            raise ValueError(f"low must be a finite float, got {self.low!r}")
        if isinstance(self.high, bool) or not isinstance(self.high, (int, float)):
            raise ValueError(f"high must be a finite float, got {self.high!r}")
        low = float(self.low)
        high = float(self.high)
        if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
            raise ValueError(f"support requires finite low < high, got [{low}, {high}]")
        if isinstance(self.num_bins, bool) or not isinstance(self.num_bins, int):
            raise ValueError(f"num_bins must be an int >= 2, got {self.num_bins!r}")
        if self.num_bins < 2:
            raise ValueError(f"num_bins must be >= 2, got {self.num_bins}")
        sigma_ratio = _check_positive_finite(self.sigma_ratio, "sigma_ratio")
        ref_scale = _check_positive_finite(self.ref_scale, "ref_scale")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)
        object.__setattr__(self, "sigma_ratio", sigma_ratio)
        object.__setattr__(self, "ref_scale", ref_scale)

    @property
    def bin_width(self) -> float:
        return (self.high - self.low) / float(self.num_bins)

    @property
    def sigma(self) -> float:
        return self.sigma_ratio * self.bin_width

    def bin_edges(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        return torch.linspace(
            self.low,
            self.high,
            self.num_bins + 1,
            dtype=dtype,
            device=device,
        )

    def bin_centers(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        edges = self.bin_edges(device=device, dtype=dtype)
        return 0.5 * (edges[:-1] + edges[1:])

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": HL_GAUSS_SUPPORT_SCHEMA,
            "low": self.low,
            "high": self.high,
            "num_bins": self.num_bins,
            "sigma_ratio": self.sigma_ratio,
            "ref_scale": self.ref_scale,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SymlogHLGaussSupport:
        if not isinstance(payload, Mapping):
            raise ValueError("SymlogHLGaussSupport payload must be a mapping")
        if "schema" in payload and payload["schema"] != HL_GAUSS_SUPPORT_SCHEMA:
            raise ValueError(
                f"expected schema {HL_GAUSS_SUPPORT_SCHEMA!r}, got {payload['schema']!r}"
            )
        for key in ("low", "high"):
            if key not in payload:
                raise ValueError(f"SymlogHLGaussSupport payload missing required key {key!r}")
        return cls(
            low=payload["low"],
            high=payload["high"],
            num_bins=payload.get("num_bins", DEFAULT_HL_GAUSS_BINS),
            sigma_ratio=payload.get("sigma_ratio", DEFAULT_HL_GAUSS_SIGMA_RATIO),
            ref_scale=payload.get("ref_scale", 1.0),
        )

    @classmethod
    def fit_qol(
        cls,
        ref_scale: float,
        *,
        horizon_years: float = HORIZON_YEARS,
        low: float = -0.25,
        margin: float = 0.35,
        num_bins: int = DEFAULT_HL_GAUSS_BINS,
        sigma_ratio: float = DEFAULT_HL_GAUSS_SIGMA_RATIO,
    ) -> SymlogHLGaussSupport:
        """Fit dynamic P0 QoL-years support: ``high = symlog(horizon_years / ref_scale) + margin``.

        Prevents the r5 ``high = 2.75`` clipping pathology whenever ``s_q < 27.32``.
        """
        s_q = _check_positive_finite(ref_scale, "ref_scale")
        h = _check_positive_finite(horizon_years, "horizon_years")
        m = _check_nonnegative_finite(margin, "margin")
        high = symlog(h / s_q) + m
        return cls(
            low=low,
            high=high,
            num_bins=num_bins,
            sigma_ratio=sigma_ratio,
            ref_scale=s_q,
        )

    @classmethod
    def fit_population(
        cls,
        ref_scale: float,
        train_returns: ArrayLike,
        *,
        low: float = -0.25,
        min_high: float = 3.5,
        margin: float = 0.50,
        num_bins: int = DEFAULT_HL_GAUSS_BINS,
        sigma_ratio: float = DEFAULT_HL_GAUSS_SIGMA_RATIO,
    ) -> SymlogHLGaussSupport:
        """Fit dynamic P0 population-years support from the P0 fitting bank.

        ``high = max(min_high, max_train_symlog + margin)``.
        """
        s_n = _check_positive_finite(ref_scale, "ref_scale")
        m = _check_nonnegative_finite(margin, "margin")
        if isinstance(min_high, bool) or not isinstance(min_high, (int, float)):
            raise ValueError(f"min_high must be a finite float, got {min_high!r}")
        min_h = float(min_high)
        if not math.isfinite(min_h):
            raise ValueError(f"min_high must be finite, got {min_h}")

        if isinstance(train_returns, torch.Tensor):
            if train_returns.dtype == torch.bool:
                raise TypeError("train_returns must be numeric, not boolean")
            arr = train_returns.detach().cpu().to(torch.float64).numpy()
        else:
            raw = np.asarray(train_returns)
            if np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.number):
                raise TypeError(f"train_returns must be numeric, got dtype {raw.dtype}")
            arr = raw.astype(np.float64, copy=False)

        if arr.size == 0:
            raise ValueError("train_returns must be non-empty")
        if not np.isfinite(arr).all():
            raise ValueError("train_returns must be finite")

        max_train_symlog = float(np.max(symlog(arr / s_n)))
        high = max(min_h, max_train_symlog + m)
        return cls(
            low=low,
            high=high,
            num_bins=num_bins,
            sigma_ratio=sigma_ratio,
            ref_scale=s_n,
        )


def hl_gauss_target_probs(
    targets: ArrayLike,
    support: SymlogHLGaussSupport,
) -> torch.Tensor:
    """Project scalar returns ``G`` onto exact float64 HL-Gauss bin probabilities."""
    if not isinstance(support, SymlogHLGaussSupport):
        raise TypeError("support must be a SymlogHLGaussSupport")
    if isinstance(targets, torch.Tensor):
        if targets.dtype == torch.bool:
            raise TypeError("targets must be numeric, not boolean")
        device = targets.device
        t_f64 = targets.to(dtype=torch.float64)
    else:
        arr = _as_float64_ndarray(targets)
        device = torch.device("cpu")
        t_f64 = torch.as_tensor(arr, dtype=torch.float64, device=device)

    if t_f64.numel() > 0 and not bool(torch.isfinite(t_f64).all().item()):
        raise ValueError("targets must be finite")

    z = torch.clamp(symlog(t_f64 / support.ref_scale), min=support.low, max=support.high)
    edges = support.bin_edges(device=device, dtype=torch.float64)
    denom = math.sqrt(2.0) * support.sigma
    erf_edges = torch.erf((edges - z.unsqueeze(-1)) / denom)
    raw_probs = 0.5 * (erf_edges[..., 1:] - erf_edges[..., :-1])
    raw_probs = torch.clamp_min(raw_probs, 0.0)
    total = raw_probs.sum(dim=-1, keepdim=True)
    return raw_probs / total


def hl_gauss_expected_value(
    probs: torch.Tensor,
    support: SymlogHLGaussSupport,
    *,
    from_logits: bool = False,
) -> torch.Tensor:
    """Decode expected physical return ``ref_scale * sum(p_k * symexp(center_k))``."""
    if not isinstance(support, SymlogHLGaussSupport):
        raise TypeError("support must be a SymlogHLGaussSupport")
    if not isinstance(probs, torch.Tensor) or not probs.is_floating_point():
        raise TypeError("probs must be a floating-point torch.Tensor")
    if probs.ndim < 1 or probs.shape[-1] != support.num_bins:
        raise ValueError(
            f"probs trailing dimension {probs.shape[-1] if probs.ndim >= 1 else None} "
            f"must match support.num_bins={support.num_bins}"
        )

    p_f64 = torch.softmax(probs.to(torch.float64), dim=-1) if from_logits else probs.to(
        torch.float64
    )
    centers = support.bin_centers(device=probs.device, dtype=torch.float64)
    values_f64 = support.ref_scale * torch.sum(p_f64 * symexp(centers), dim=-1)
    return values_f64.to(dtype=probs.dtype)


def hl_gauss_loss(
    logits: torch.Tensor,
    targets: ArrayLike,
    support: SymlogHLGaussSupport,
    *,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Cross-entropy loss between critic ``logits`` and float64 HL-Gauss target distributions."""
    if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
        raise TypeError("logits must be a floating-point torch.Tensor")
    if logits.ndim < 1 or logits.shape[-1] != support.num_bins:
        raise ValueError(
            f"logits trailing dimension {logits.shape[-1] if logits.ndim >= 1 else None} "
            f"must match support.num_bins={support.num_bins}"
        )
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"unsupported reduction {reduction!r}")

    with torch.no_grad():
        target_probs = hl_gauss_target_probs(targets, support).to(device=logits.device)
    if target_probs.shape != logits.shape:
        raise ValueError(
            f"targets shape {tuple(target_probs.shape[:-1])} does not match "
            f"logits leading shape {tuple(logits.shape[:-1])}"
        )

    log_probs = torch.log_softmax(logits.to(torch.float64), dim=-1)
    per_sample = -(target_probs * log_probs).sum(dim=-1)
    if reduction == "none":
        return per_sample.to(dtype=logits.dtype)
    if reduction == "sum":
        return per_sample.sum().to(dtype=logits.dtype)
    if per_sample.numel() == 0:
        return torch.zeros((), dtype=logits.dtype, device=logits.device)
    return per_sample.mean().to(dtype=logits.dtype)


def hl_gauss_boundary_mass(
    probs: torch.Tensor,
    *,
    from_logits: bool = False,
    reduction: Literal["mean", "max", "none"] = "mean",
) -> torch.Tensor:
    """Fraction of probability mass sitting in bin ``0`` or bin ``K - 1``.

    Used for the P2 ``< 0.1%`` boundary-bin promotion gate and the P4 online PPO
    ``> 0.5%`` warn / ``> 2.0%`` abort tripwire.
    """
    if not isinstance(probs, torch.Tensor) or not probs.is_floating_point():
        raise TypeError("probs must be a floating-point torch.Tensor")
    if probs.ndim < 1 or probs.shape[-1] < 2:
        raise ValueError(f"probs must have at least 2 bins on last dim, got {tuple(probs.shape)}")
    if reduction not in ("mean", "max", "none"):
        raise ValueError(f"unsupported reduction {reduction!r}")

    p_f64 = torch.softmax(probs.to(torch.float64), dim=-1) if from_logits else probs.to(
        torch.float64
    )
    boundary = p_f64[..., 0] + p_f64[..., -1]
    if reduction == "none":
        return boundary
    if boundary.numel() == 0:
        return torch.zeros((), dtype=torch.float64, device=probs.device)
    if reduction == "max":
        return boundary.max()
    return boundary.mean()


__all__ = [
    "DEFAULT_GAE_LAMBDA_REF",
    "DEFAULT_HL_GAUSS_BINS",
    "DEFAULT_HL_GAUSS_SIGMA_RATIO",
    "HL_GAUSS_SUPPORT_SCHEMA",
    "HORIZON_YEARS",
    "REFERENCE_TURN_YEARS",
    "YOUNG_DAUGHTER_YEARS",
    "ContinuousGAEResult",
    "SymlogHLGaussSupport",
    "compute_continuous_gae",
    "continuous_discount",
    "continuous_gae_lambda",
    "discounted_interval_reward",
    "hl_gauss_boundary_mass",
    "hl_gauss_expected_value",
    "hl_gauss_loss",
    "hl_gauss_target_probs",
    "scale_feasibility_cost",
    "scale_settlement_guard_cost",
]
