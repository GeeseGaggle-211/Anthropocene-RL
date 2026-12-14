"""Recurrent memory state and lifecycle table for Anthropocene RL Round 6 (r6).

Implements the locked ``ElderMemoryState`` / ``RecurrentStateTable`` contract
(``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md``, Sections 2.2, 3.1, 3.3, 7.3,
and ``IF-2`` / ``IF-3`` / ``IF-7``):

* Exact per-camp byte footprint:
  - Default Option C1 (``episodic_window=16, episodic_dim=256, split_task_gru=False``):
    ``3,457 + 2 * (16 * 256 * 4 + 16) = 36,257`` B (``~35.4 KiB``/camp) covering
    actor and task-critic causal episodic ring buffers plus validity masks.
  - Option A1 ablation (``episodic_window=0, split_task_gru=False``): exact ``3,457`` B
    (``4,481`` B with ``split_task_gru=True``; tensor payload + ``33`` B scalar metadata).
* Continuous-time semigroup-exact exponential decay in ``float64`` before
  casting back to the hidden tensor's dtype so subdivided ``SmoothCalendar``
  dormant steps match lumped decay cleanly.
* Fail-closed lifecycle transitions:
  - Refuse any state mutation when ``is_zero_time_retry`` / ``isZeroTimeRetry``
    is ``True``.
  - Pure exponential decay on ``isDormant`` camps without mutating
    ``prev_executed_action``, ``prev_feedback``, or episodic ring buffers.
  - Zero-initialization of newly ``founded`` / ``episodeStart`` daughters
    without touching the parent camp's hidden state or episodic ring buffers.
  - Dropping ``terminated`` camps.
  - Deep-cloned detached ``snapshot()`` / ``restore()`` with camp-set
    verification and schema/spec-validated ``state_dict()`` round-tripping.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch

MEMORY_STATE_SCHEMA = "elder-r6-memory-state-v1"

DEFAULT_ACTOR_H_DIM = 256
DEFAULT_TASK_CRITIC_H_DIM = 256
DEFAULT_COST_CRITIC_H_DIM = 128
DEFAULT_PREV_ACTION_DIM = 64
DEFAULT_PREV_FEEDBACK_DIM = 24
DEFAULT_EPISODIC_WINDOW = 16
DEFAULT_EPISODIC_DIM = 256

# Scalar metadata footprint per ElderMemoryState:
#   last_days (float64, 8 B) + dormant_elapsed_years (float64, 8 B)
#   + camp_id (int64, 8 B) + parent_camp_id (int64, 8 B) + is_dormant (bool, 1 B) = 33 B.
METADATA_NBYTES = 33

RecurrentStateKey = tuple[int, str, int]  # (world_seed, branch_id, camp_id)

_SPEC_KEYS = frozenset(
    {
        "actor_h_dim",
        "task_critic_h_dim",
        "cost_critic_h_dim",
        "prev_action_dim",
        "prev_feedback_dim",
        "split_task_gru",
        "episodic_window",
        "episodic_dim",
    }
)

_STATE_DICT_REQUIRED_KEYS = frozenset(
    {
        "actor_h",
        "task_critic_h",
        "cost_feas_h",
        "cost_guard_h",
        "prev_executed_action",
        "prev_feedback",
        "last_days",
        "dormant_elapsed_years",
        "camp_id",
        "parent_camp_id",
        "is_dormant",
    }
)

__all__ = [
    "DEFAULT_ACTOR_H_DIM",
    "DEFAULT_COST_CRITIC_H_DIM",
    "DEFAULT_EPISODIC_DIM",
    "DEFAULT_EPISODIC_WINDOW",
    "DEFAULT_PREV_ACTION_DIM",
    "DEFAULT_PREV_FEEDBACK_DIM",
    "DEFAULT_TASK_CRITIC_H_DIM",
    "MEMORY_STATE_SCHEMA",
    "METADATA_NBYTES",
    "DormantDecayRates",
    "ElderMemorySpec",
    "ElderMemoryState",
    "RecurrentStateKey",
    "RecurrentStateSnapshot",
    "RecurrentStateTable",
    "advance_episodic_ring_buffer",
    "apply_semigroup_decay",
    "log_spaced_decay_rates",
]


def _require_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    result = int(value)
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {result}")
    return result


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_finite_float(
    value: Any,
    name: str,
    *,
    non_negative: bool = False,
    positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {result!r}")
    if non_negative and result < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {result!r}")
    return result


def _validate_float32_tensor(
    tensor: Any,
    name: str,
    expected_shape: tuple[int, ...],
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name} must have dtype float32, got {tensor.dtype}")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}")
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} contains non-finite values")
    return tensor


def _validate_bool_tensor(
    tensor: Any,
    name: str,
    expected_shape: tuple[int, ...],
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype != torch.bool:
        raise ValueError(f"{name} must have dtype bool, got {tensor.dtype}")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}")
    return tensor


def _validate_decay_rate_tensor(
    tensor: Any,
    name: str,
    dim: int,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"{name} must have dtype float32 or float64, got {tensor.dtype}")
    shape = tuple(tensor.shape)
    if shape not in ((dim,), (1, dim)):
        raise ValueError(f"{name} must have shape ({dim},) or (1, {dim}), got {shape}")
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} contains non-finite values")
    if not bool((tensor > 0.0).all().item()):
        raise ValueError(f"{name} must be strictly positive")
    return tensor


def _clone_detached_tensor(
    tensor: Any,
    name: str = "tensor",
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    detached = tensor.detach()
    if device is None:
        return detached.clone()
    return detached.to(device=device, copy=True)


def _make_key(world_seed: int, branch_id: str, camp_id: int) -> RecurrentStateKey:
    seed = _require_int(world_seed, "world_seed")
    if not isinstance(branch_id, str):
        raise ValueError(f"branch_id must be a str, got {type(branch_id).__name__}")
    cid = _require_int(camp_id, "camp_id", min_value=0)
    return (seed, branch_id, cid)


@dataclass(frozen=True)
class ElderMemorySpec:
    """Shape and optional-extension specification for ``ElderMemoryState``."""

    actor_h_dim: int = DEFAULT_ACTOR_H_DIM
    task_critic_h_dim: int = DEFAULT_TASK_CRITIC_H_DIM
    cost_critic_h_dim: int = DEFAULT_COST_CRITIC_H_DIM
    prev_action_dim: int = DEFAULT_PREV_ACTION_DIM
    prev_feedback_dim: int = DEFAULT_PREV_FEEDBACK_DIM
    split_task_gru: bool = False
    episodic_window: int = DEFAULT_EPISODIC_WINDOW
    episodic_dim: int = DEFAULT_EPISODIC_DIM

    def __post_init__(self) -> None:
        _require_int(self.actor_h_dim, "actor_h_dim", min_value=1)
        _require_int(self.task_critic_h_dim, "task_critic_h_dim", min_value=1)
        _require_int(self.cost_critic_h_dim, "cost_critic_h_dim", min_value=1)
        _require_int(self.prev_action_dim, "prev_action_dim", min_value=1)
        _require_int(self.prev_feedback_dim, "prev_feedback_dim", min_value=1)
        _require_bool(self.split_task_gru, "split_task_gru")
        _require_int(self.episodic_window, "episodic_window", min_value=0)
        _require_int(self.episodic_dim, "episodic_dim", min_value=1)

    def expected_nbytes(self) -> int:
        """Return exact per-camp byte footprint for states matching this spec."""
        num_floats = (
            self.actor_h_dim
            + self.task_critic_h_dim
            + (self.task_critic_h_dim if self.split_task_gru else 0)
            + 2 * self.cost_critic_h_dim
            + self.prev_action_dim
            + self.prev_feedback_dim
        )
        episodic_bytes = (
            2 * (self.episodic_window * self.episodic_dim * 4 + self.episodic_window)
            if self.episodic_window > 0
            else 0
        )
        return num_floats * 4 + episodic_bytes + METADATA_NBYTES

    def to_dict(self) -> dict[str, Any]:
        """Serialize this spec to a plain dictionary."""
        return {
            "actor_h_dim": self.actor_h_dim,
            "task_critic_h_dim": self.task_critic_h_dim,
            "cost_critic_h_dim": self.cost_critic_h_dim,
            "prev_action_dim": self.prev_action_dim,
            "prev_feedback_dim": self.prev_feedback_dim,
            "split_task_gru": self.split_task_gru,
            "episodic_window": self.episodic_window,
            "episodic_dim": self.episodic_dim,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ElderMemorySpec:
        """Construct and validate an ``ElderMemorySpec`` from a mapping."""
        if not isinstance(payload, Mapping):
            raise ValueError(f"spec payload must be a Mapping, got {type(payload).__name__}")
        unknown = set(payload.keys()) - _SPEC_KEYS
        if unknown:
            raise ValueError(f"Unknown ElderMemorySpec keys: {sorted(unknown)}")
        return cls(
            actor_h_dim=payload.get("actor_h_dim", DEFAULT_ACTOR_H_DIM),
            task_critic_h_dim=payload.get("task_critic_h_dim", DEFAULT_TASK_CRITIC_H_DIM),
            cost_critic_h_dim=payload.get("cost_critic_h_dim", DEFAULT_COST_CRITIC_H_DIM),
            prev_action_dim=payload.get("prev_action_dim", DEFAULT_PREV_ACTION_DIM),
            prev_feedback_dim=payload.get("prev_feedback_dim", DEFAULT_PREV_FEEDBACK_DIM),
            split_task_gru=payload.get("split_task_gru", False),
            episodic_window=payload.get("episodic_window", DEFAULT_EPISODIC_WINDOW),
            episodic_dim=payload.get("episodic_dim", DEFAULT_EPISODIC_DIM),
        )


@dataclass(frozen=True)
class ElderMemoryState:
    """Immutable per-camp recurrent hidden state, episodic buffers, and 1-step feedback."""

    actor_h: torch.Tensor
    task_critic_h: torch.Tensor
    cost_feas_h: torch.Tensor
    cost_guard_h: torch.Tensor
    prev_executed_action: torch.Tensor
    prev_feedback: torch.Tensor
    last_days: float
    dormant_elapsed_years: float
    camp_id: int
    parent_camp_id: int
    is_dormant: bool
    task_critic_pop_h: torch.Tensor | None = None
    episodic_buf: torch.Tensor | None = None
    episodic_valid: torch.Tensor | None = None
    task_critic_episodic_buf: torch.Tensor | None = None
    task_critic_episodic_valid: torch.Tensor | None = None

    def validate(self, spec: ElderMemorySpec) -> None:
        """Validate tensor dtypes, shapes, finiteness, device consistency, and metadata."""
        if not isinstance(spec, ElderMemorySpec):
            raise ValueError(f"spec must be an ElderMemorySpec, got {type(spec).__name__}")

        tensors: list[tuple[str, torch.Tensor]] = [
            ("actor_h", _validate_float32_tensor(self.actor_h, "actor_h", (1, spec.actor_h_dim))),
            (
                "task_critic_h",
                _validate_float32_tensor(
                    self.task_critic_h, "task_critic_h", (1, spec.task_critic_h_dim)
                ),
            ),
            (
                "cost_feas_h",
                _validate_float32_tensor(
                    self.cost_feas_h, "cost_feas_h", (1, spec.cost_critic_h_dim)
                ),
            ),
            (
                "cost_guard_h",
                _validate_float32_tensor(
                    self.cost_guard_h, "cost_guard_h", (1, spec.cost_critic_h_dim)
                ),
            ),
            (
                "prev_executed_action",
                _validate_float32_tensor(
                    self.prev_executed_action, "prev_executed_action", (spec.prev_action_dim,)
                ),
            ),
            (
                "prev_feedback",
                _validate_float32_tensor(
                    self.prev_feedback, "prev_feedback", (spec.prev_feedback_dim,)
                ),
            ),
        ]

        if spec.split_task_gru:
            if self.task_critic_pop_h is None:
                raise ValueError("task_critic_pop_h is required when spec.split_task_gru=True")
            tensors.append(
                (
                    "task_critic_pop_h",
                    _validate_float32_tensor(
                        self.task_critic_pop_h,
                        "task_critic_pop_h",
                        (1, spec.task_critic_h_dim),
                    ),
                )
            )
        elif self.task_critic_pop_h is not None:
            raise ValueError("task_critic_pop_h must be None when spec.split_task_gru=False")

        if spec.episodic_window > 0:
            if self.episodic_buf is None:
                raise ValueError("episodic_buf is required when spec.episodic_window > 0")
            if self.episodic_valid is None:
                raise ValueError("episodic_valid is required when spec.episodic_window > 0")
            if self.task_critic_episodic_buf is None:
                raise ValueError(
                    "task_critic_episodic_buf is required when spec.episodic_window > 0"
                )
            if self.task_critic_episodic_valid is None:
                raise ValueError(
                    "task_critic_episodic_valid is required when spec.episodic_window > 0"
                )
            tensors.append(
                (
                    "episodic_buf",
                    _validate_float32_tensor(
                        self.episodic_buf,
                        "episodic_buf",
                        (spec.episodic_window, spec.episodic_dim),
                    ),
                )
            )
            tensors.append(
                (
                    "episodic_valid",
                    _validate_bool_tensor(
                        self.episodic_valid,
                        "episodic_valid",
                        (spec.episodic_window,),
                    ),
                )
            )
            tensors.append(
                (
                    "task_critic_episodic_buf",
                    _validate_float32_tensor(
                        self.task_critic_episodic_buf,
                        "task_critic_episodic_buf",
                        (spec.episodic_window, spec.episodic_dim),
                    ),
                )
            )
            tensors.append(
                (
                    "task_critic_episodic_valid",
                    _validate_bool_tensor(
                        self.task_critic_episodic_valid,
                        "task_critic_episodic_valid",
                        (spec.episodic_window,),
                    ),
                )
            )
        else:
            if self.episodic_buf is not None:
                raise ValueError("episodic_buf must be None when spec.episodic_window == 0")
            if self.episodic_valid is not None:
                raise ValueError("episodic_valid must be None when spec.episodic_window == 0")
            if self.task_critic_episodic_buf is not None:
                raise ValueError(
                    "task_critic_episodic_buf must be None when spec.episodic_window == 0"
                )
            if self.task_critic_episodic_valid is not None:
                raise ValueError(
                    "task_critic_episodic_valid must be None when spec.episodic_window == 0"
                )

        expected_device = tensors[0][1].device
        for name, tensor in tensors[1:]:
            if tensor.device != expected_device:
                raise ValueError(
                    f"{name} is on device {tensor.device}, expected {expected_device}"
                )

        _require_finite_float(self.last_days, "last_days")
        _require_finite_float(
            self.dormant_elapsed_years, "dormant_elapsed_years", non_negative=True
        )
        _require_int(self.camp_id, "camp_id", min_value=0)
        _require_int(self.parent_camp_id, "parent_camp_id", min_value=-1)
        _require_bool(self.is_dormant, "is_dormant")

    @classmethod
    def zeros(
        cls,
        spec: ElderMemorySpec,
        *,
        camp_id: int,
        parent_camp_id: int = -1,
        last_days: float = 0.0,
        device: torch.device | str | None = None,
    ) -> ElderMemoryState:
        """Create a zero-initialized active ``ElderMemoryState`` matching ``spec``."""
        if not isinstance(spec, ElderMemorySpec):
            raise ValueError(f"spec must be an ElderMemorySpec, got {type(spec).__name__}")
        cid = _require_int(camp_id, "camp_id", min_value=0)
        pid = _require_int(parent_camp_id, "parent_camp_id", min_value=-1)
        days = _require_finite_float(last_days, "last_days")
        has_ep = spec.episodic_window > 0
        state = cls(
            actor_h=torch.zeros((1, spec.actor_h_dim), dtype=torch.float32, device=device),
            task_critic_h=torch.zeros(
                (1, spec.task_critic_h_dim), dtype=torch.float32, device=device
            ),
            cost_feas_h=torch.zeros(
                (1, spec.cost_critic_h_dim), dtype=torch.float32, device=device
            ),
            cost_guard_h=torch.zeros(
                (1, spec.cost_critic_h_dim), dtype=torch.float32, device=device
            ),
            prev_executed_action=torch.zeros(
                (spec.prev_action_dim,), dtype=torch.float32, device=device
            ),
            prev_feedback=torch.zeros(
                (spec.prev_feedback_dim,), dtype=torch.float32, device=device
            ),
            last_days=days,
            dormant_elapsed_years=0.0,
            camp_id=cid,
            parent_camp_id=pid,
            is_dormant=False,
            task_critic_pop_h=(
                torch.zeros((1, spec.task_critic_h_dim), dtype=torch.float32, device=device)
                if spec.split_task_gru
                else None
            ),
            episodic_buf=(
                torch.zeros(
                    (spec.episodic_window, spec.episodic_dim), dtype=torch.float32, device=device
                )
                if has_ep
                else None
            ),
            episodic_valid=(
                torch.zeros((spec.episodic_window,), dtype=torch.bool, device=device)
                if has_ep
                else None
            ),
            task_critic_episodic_buf=(
                torch.zeros(
                    (spec.episodic_window, spec.episodic_dim), dtype=torch.float32, device=device
                )
                if has_ep
                else None
            ),
            task_critic_episodic_valid=(
                torch.zeros((spec.episodic_window,), dtype=torch.bool, device=device)
                if has_ep
                else None
            ),
        )
        state.validate(spec)
        return state

    def clone_detached(
        self,
        *,
        device: torch.device | str | None = None,
    ) -> ElderMemoryState:
        """Return a deep-cloned, autograd-detached copy of this memory state."""
        return ElderMemoryState(
            actor_h=_clone_detached_tensor(self.actor_h, device=device),
            task_critic_h=_clone_detached_tensor(self.task_critic_h, device=device),
            cost_feas_h=_clone_detached_tensor(self.cost_feas_h, device=device),
            cost_guard_h=_clone_detached_tensor(self.cost_guard_h, device=device),
            prev_executed_action=_clone_detached_tensor(self.prev_executed_action, device=device),
            prev_feedback=_clone_detached_tensor(self.prev_feedback, device=device),
            last_days=float(self.last_days),
            dormant_elapsed_years=float(self.dormant_elapsed_years),
            camp_id=int(self.camp_id),
            parent_camp_id=int(self.parent_camp_id),
            is_dormant=bool(self.is_dormant),
            task_critic_pop_h=(
                None
                if self.task_critic_pop_h is None
                else _clone_detached_tensor(self.task_critic_pop_h, device=device)
            ),
            episodic_buf=(
                None
                if self.episodic_buf is None
                else _clone_detached_tensor(self.episodic_buf, device=device)
            ),
            episodic_valid=(
                None
                if self.episodic_valid is None
                else _clone_detached_tensor(self.episodic_valid, device=device)
            ),
            task_critic_episodic_buf=(
                None
                if self.task_critic_episodic_buf is None
                else _clone_detached_tensor(self.task_critic_episodic_buf, device=device)
            ),
            task_critic_episodic_valid=(
                None
                if self.task_critic_episodic_valid is None
                else _clone_detached_tensor(self.task_critic_episodic_valid, device=device)
            ),
        )

    def nbytes(self) -> int:
        """Return exact byte footprint (tensor storage bytes + 33 B scalar metadata)."""
        tensors: list[torch.Tensor] = [
            self.actor_h,
            self.task_critic_h,
            self.cost_feas_h,
            self.cost_guard_h,
            self.prev_executed_action,
            self.prev_feedback,
        ]
        for opt_t in (
            self.task_critic_pop_h,
            self.episodic_buf,
            self.episodic_valid,
            self.task_critic_episodic_buf,
            self.task_critic_episodic_valid,
        ):
            if opt_t is not None:
                tensors.append(opt_t)
        tensor_bytes = sum(t.numel() * t.element_size() for t in tensors)
        return tensor_bytes + METADATA_NBYTES

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize to a CPU, detached, checkpoint-safe dictionary."""
        return {
            "actor_h": self.actor_h.detach().cpu().clone(),
            "task_critic_h": self.task_critic_h.detach().cpu().clone(),
            "cost_feas_h": self.cost_feas_h.detach().cpu().clone(),
            "cost_guard_h": self.cost_guard_h.detach().cpu().clone(),
            "prev_executed_action": self.prev_executed_action.detach().cpu().clone(),
            "prev_feedback": self.prev_feedback.detach().cpu().clone(),
            "task_critic_pop_h": (
                None
                if self.task_critic_pop_h is None
                else self.task_critic_pop_h.detach().cpu().clone()
            ),
            "episodic_buf": (
                None if self.episodic_buf is None else self.episodic_buf.detach().cpu().clone()
            ),
            "episodic_valid": (
                None if self.episodic_valid is None else self.episodic_valid.detach().cpu().clone()
            ),
            "task_critic_episodic_buf": (
                None
                if self.task_critic_episodic_buf is None
                else self.task_critic_episodic_buf.detach().cpu().clone()
            ),
            "task_critic_episodic_valid": (
                None
                if self.task_critic_episodic_valid is None
                else self.task_critic_episodic_valid.detach().cpu().clone()
            ),
            "last_days": float(self.last_days),
            "dormant_elapsed_years": float(self.dormant_elapsed_years),
            "camp_id": int(self.camp_id),
            "parent_camp_id": int(self.parent_camp_id),
            "is_dormant": bool(self.is_dormant),
        }

    @classmethod
    def from_state_dict(
        cls,
        payload: Mapping[str, Any],
        spec: ElderMemorySpec,
        *,
        device: torch.device | str | None = None,
    ) -> ElderMemoryState:
        """Deserialize and validate an ``ElderMemoryState`` against ``spec``."""
        if not isinstance(payload, Mapping):
            raise ValueError(f"state payload must be a Mapping, got {type(payload).__name__}")
        missing = _STATE_DICT_REQUIRED_KEYS - set(payload.keys())
        if missing:
            raise ValueError(f"ElderMemoryState payload missing keys: {sorted(missing)}")

        def _extract_tensor(key: str) -> torch.Tensor:
            val = payload[key]
            if not isinstance(val, torch.Tensor):
                raise ValueError(f"{key} must be a torch.Tensor, got {type(val).__name__}")
            return _clone_detached_tensor(val, device=device)

        def _extract_optional_tensor(key: str) -> torch.Tensor | None:
            val = payload.get(key)
            if val is None:
                return None
            if not isinstance(val, torch.Tensor):
                raise ValueError(f"{key} must be a torch.Tensor or None, got {type(val).__name__}")
            return _clone_detached_tensor(val, device=device)

        state = cls(
            actor_h=_extract_tensor("actor_h"),
            task_critic_h=_extract_tensor("task_critic_h"),
            cost_feas_h=_extract_tensor("cost_feas_h"),
            cost_guard_h=_extract_tensor("cost_guard_h"),
            prev_executed_action=_extract_tensor("prev_executed_action"),
            prev_feedback=_extract_tensor("prev_feedback"),
            last_days=_require_finite_float(payload["last_days"], "last_days"),
            dormant_elapsed_years=_require_finite_float(
                payload["dormant_elapsed_years"], "dormant_elapsed_years", non_negative=True
            ),
            camp_id=_require_int(payload["camp_id"], "camp_id", min_value=0),
            parent_camp_id=_require_int(payload["parent_camp_id"], "parent_camp_id", min_value=-1),
            is_dormant=_require_bool(payload["is_dormant"], "is_dormant"),
            task_critic_pop_h=_extract_optional_tensor("task_critic_pop_h"),
            episodic_buf=_extract_optional_tensor("episodic_buf"),
            episodic_valid=_extract_optional_tensor("episodic_valid"),
            task_critic_episodic_buf=_extract_optional_tensor("task_critic_episodic_buf"),
            task_critic_episodic_valid=_extract_optional_tensor("task_critic_episodic_valid"),
        )
        state.validate(spec)
        return state


def _coerce_step_bool_mask(
    flag: torch.Tensor | bool | None,
    ref_b: torch.Tensor,
    bsz: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    if flag is None:
        return torch.zeros_like(ref_b, dtype=torch.bool, device=device)
    if isinstance(flag, bool):
        return (
            torch.ones_like(ref_b, dtype=torch.bool, device=device)
            if flag
            else torch.zeros_like(ref_b, dtype=torch.bool, device=device)
        )
    if not isinstance(flag, torch.Tensor):
        raise ValueError(f"{name} must be bool, Tensor, or None, got {type(flag).__name__}")
    if flag.dtype != torch.bool:
        raise ValueError(f"{name} must have dtype bool, got {flag.dtype}")
    if flag.ndim == 0 and bsz == 1:
        return flag.to(device=device).reshape(1)
    if tuple(flag.shape) != (bsz,):
        raise ValueError(f"{name} must have shape {(bsz,)}, got {tuple(flag.shape)}")
    return flag.to(device=device)


def advance_episodic_ring_buffer(
    buf: torch.Tensor,
    valid: torch.Tensor,
    h_next: torch.Tensor,
    *,
    episode_start: torch.Tensor | bool | None = None,
    is_dormant: torch.Tensor | bool | None = None,
    is_zero_time_retry: torch.Tensor | bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance a causal episodic ring buffer by one step using pure functional tensor ops.

    Accepts either batched ``(buf [B, W, D], valid [B, W], h_next [B, D])`` or unbatched
    single-camp ``(buf [W, D], valid [W], h_next [D] or [1, D])`` tensors and preserves
    input rank on return:

    * Resets ``(buf, valid)`` to ``(zeros, False)`` on ``episode_start`` BEFORE shifting.
    * Shifts ``[buf[:, 1:], h_next]`` and ``[valid[:, 1:], True]`` ONLY on active
      non-dormant, non-retry steps.
    * Leaves ``(buf, valid)`` unchanged on ``is_dormant`` and ``is_zero_time_retry``.
    """
    if not isinstance(buf, torch.Tensor) or not buf.is_floating_point():
        raise ValueError("buf must be a floating-point torch.Tensor")
    if not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool:
        raise ValueError("valid must be a bool torch.Tensor")
    if not isinstance(h_next, torch.Tensor) or not h_next.is_floating_point():
        raise ValueError("h_next must be a floating-point torch.Tensor")

    if buf.ndim == 2:
        unbatched = True
        window, dim = buf.shape
        if tuple(valid.shape) != (window,):
            raise ValueError(f"valid must have shape {(window,)}, got {tuple(valid.shape)}")
        if h_next.ndim == 1 and h_next.shape[0] == dim:
            h_b = h_next.unsqueeze(0)
        elif h_next.ndim == 2 and tuple(h_next.shape) == (1, dim):
            h_b = h_next
        else:
            raise ValueError(
                f"h_next must have shape {(dim,)} or {(1, dim)} for unbatched buf, "
                f"got {tuple(h_next.shape)}"
            )
        buf_b = buf.unsqueeze(0)
        valid_b = valid.unsqueeze(0)
        bsz = 1
    elif buf.ndim == 3:
        unbatched = False
        bsz, window, dim = buf.shape
        if tuple(valid.shape) != (bsz, window):
            raise ValueError(f"valid must have shape {(bsz, window)}, got {tuple(valid.shape)}")
        if tuple(h_next.shape) != (bsz, dim):
            raise ValueError(f"h_next must have shape {(bsz, dim)}, got {tuple(h_next.shape)}")
        buf_b = buf
        valid_b = valid
        h_b = h_next
    else:
        raise ValueError(
            f"buf must have shape [B, W, D] or [W, D], got {tuple(buf.shape)}"
        )

    device = buf_b.device
    valid_b = valid_b.to(device=device)
    h_b = h_b.to(device=device, dtype=buf_b.dtype)

    ref_b = h_b[:, 0]
    ep_mask = _coerce_step_bool_mask(episode_start, ref_b, bsz, device, "episode_start")
    dorm_mask = _coerce_step_bool_mask(is_dormant, ref_b, bsz, device, "is_dormant")
    retry_mask = _coerce_step_bool_mask(
        is_zero_time_retry, ref_b, bsz, device, "is_zero_time_retry"
    )

    if not torch.onnx.is_in_onnx_export() and bool((dorm_mask & retry_mask).any().item()):
        raise ValueError("a step cannot be both dormant and a zero-time retry")

    if window == 0:
        out_buf = buf_b.clone()
        out_valid = valid_b.clone()
        return (out_buf.squeeze(0), out_valid.squeeze(0)) if unbatched else (out_buf, out_valid)

    # 1. Reset to zeros / False on episode_start BEFORE shifting (pure bool ops for ORT opset 17).
    buf_eff = torch.where(ep_mask[:, None, None], torch.zeros_like(buf_b), buf_b)
    valid_eff = (~ep_mask[:, None]) & valid_b

    # 2. Candidate shifted buffer pushing h_next into newest slot W-1 (dynamic-batch ONNX safe).
    shifted_buf = torch.cat((buf_eff[:, 1:, :], h_b.unsqueeze(1)), dim=1)
    ones_col = torch.ones_like(valid_eff[:, :1])
    shifted_valid = torch.cat((valid_eff[:, 1:], ones_col), dim=1)

    # 3. Shift ONLY on active non-dormant non-retry steps.
    should_push = (~dorm_mask) & (~retry_mask)
    push_col = should_push[:, None]
    next_buf = torch.where(should_push[:, None, None], shifted_buf, buf_eff)
    next_valid = (push_col & shifted_valid) | ((~push_col) & valid_eff)

    if unbatched:
        return next_buf.squeeze(0), next_valid.squeeze(0)
    return next_buf, next_valid


def apply_semigroup_decay(
    h: torch.Tensor,
    decay_rates: torch.Tensor,
    dt_years: float,
) -> torch.Tensor:
    """Apply continuous-time semigroup-exact exponential decay to a hidden state.

    Computes ``exp(-decay_rates.double() * dt_years)`` in ``float64`` before
    multiplying ``h`` in ``float64`` and casting back to ``h.dtype``, so
    subdivided ``SmoothCalendar`` decay matches lumped decay cleanly.
    """
    if not isinstance(h, torch.Tensor):
        raise ValueError(f"h must be a torch.Tensor, got {type(h).__name__}")
    if not h.is_floating_point():
        raise ValueError(f"h must be a floating-point tensor, got dtype {h.dtype}")
    if not bool(torch.isfinite(h).all().item()):
        raise ValueError("h contains non-finite values")

    if not isinstance(decay_rates, torch.Tensor):
        raise ValueError(f"decay_rates must be a torch.Tensor, got {type(decay_rates).__name__}")
    if not decay_rates.is_floating_point():
        raise ValueError(
            f"decay_rates must be a floating-point tensor, got dtype {decay_rates.dtype}"
        )
    if h.ndim < 1:
        raise ValueError(f"h must have at least 1 dimension, got shape {tuple(h.shape)}")
    rates_shape = tuple(decay_rates.shape)
    if rates_shape != tuple(h.shape) and not (
        decay_rates.ndim == 1 and rates_shape[0] == h.shape[-1]
    ):
        raise ValueError(
            f"decay_rates shape {rates_shape} is incompatible with h shape {tuple(h.shape)}"
        )
    if not bool(torch.isfinite(decay_rates).all().item()):
        raise ValueError("decay_rates contains non-finite values")
    if not bool((decay_rates > 0.0).all().item()):
        raise ValueError("decay_rates must be strictly positive")

    dt = _require_finite_float(dt_years, "dt_years", non_negative=True)
    if dt == 0.0:
        return h.clone()

    rates_f64 = decay_rates.to(device=h.device, dtype=torch.float64)
    decay_factor = torch.exp(-rates_f64 * dt)
    decayed = h.to(dtype=torch.float64) * decay_factor
    return decayed.to(dtype=h.dtype)


def log_spaced_decay_rates(
    dim: int,
    *,
    min_half_life_years: float = 0.25,
    max_half_life_years: float = 200.0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return ``float32`` channel decay rates ``ln(2) / half_life`` log-spaced over half-lives."""
    d = _require_int(dim, "dim", min_value=1)
    min_hl = _require_finite_float(min_half_life_years, "min_half_life_years", positive=True)
    max_hl = _require_finite_float(max_half_life_years, "max_half_life_years", positive=True)
    if max_hl < min_hl:
        raise ValueError(
            f"max_half_life_years ({max_hl}) must be >= min_half_life_years ({min_hl})"
        )
    log_half_lives = torch.linspace(
        math.log(min_hl),
        math.log(max_hl),
        steps=d,
        dtype=torch.float64,
        device=device,
    )
    half_lives = torch.exp(log_half_lives)
    rates = math.log(2.0) / half_lives
    return rates.to(dtype=torch.float32)


@dataclass(frozen=True)
class DormantDecayRates:
    """Per-network strictly positive decay rates ``lambda = softplus(b_lambda)``."""

    actor: torch.Tensor
    task_critic: torch.Tensor
    cost_feas: torch.Tensor
    cost_guard: torch.Tensor
    task_critic_pop: torch.Tensor | None = None

    def validate(self, spec: ElderMemorySpec) -> None:
        """Validate decay rate shapes, dtypes, finiteness, and strict positivity."""
        if not isinstance(spec, ElderMemorySpec):
            raise ValueError(f"spec must be an ElderMemorySpec, got {type(spec).__name__}")
        _validate_decay_rate_tensor(self.actor, "actor", spec.actor_h_dim)
        _validate_decay_rate_tensor(self.task_critic, "task_critic", spec.task_critic_h_dim)
        _validate_decay_rate_tensor(self.cost_feas, "cost_feas", spec.cost_critic_h_dim)
        _validate_decay_rate_tensor(self.cost_guard, "cost_guard", spec.cost_critic_h_dim)
        if spec.split_task_gru:
            if self.task_critic_pop is None:
                raise ValueError("task_critic_pop is required when spec.split_task_gru=True")
            _validate_decay_rate_tensor(
                self.task_critic_pop, "task_critic_pop", spec.task_critic_h_dim
            )
        elif self.task_critic_pop is not None:
            raise ValueError("task_critic_pop must be None when spec.split_task_gru=False")

    @classmethod
    def log_spaced(
        cls,
        spec: ElderMemorySpec,
        *,
        min_half_life_years: float = 0.25,
        max_half_life_years: float = 200.0,
        device: torch.device | str | None = None,
    ) -> DormantDecayRates:
        """Build default log-spaced ``[0.25y, 200y]`` half-life decay rates for ``spec``."""
        rates = cls(
            actor=log_spaced_decay_rates(
                spec.actor_h_dim,
                min_half_life_years=min_half_life_years,
                max_half_life_years=max_half_life_years,
                device=device,
            ),
            task_critic=log_spaced_decay_rates(
                spec.task_critic_h_dim,
                min_half_life_years=min_half_life_years,
                max_half_life_years=max_half_life_years,
                device=device,
            ),
            cost_feas=log_spaced_decay_rates(
                spec.cost_critic_h_dim,
                min_half_life_years=min_half_life_years,
                max_half_life_years=max_half_life_years,
                device=device,
            ),
            cost_guard=log_spaced_decay_rates(
                spec.cost_critic_h_dim,
                min_half_life_years=min_half_life_years,
                max_half_life_years=max_half_life_years,
                device=device,
            ),
            task_critic_pop=(
                log_spaced_decay_rates(
                    spec.task_critic_h_dim,
                    min_half_life_years=min_half_life_years,
                    max_half_life_years=max_half_life_years,
                    device=device,
                )
                if spec.split_task_gru
                else None
            ),
        )
        rates.validate(spec)
        return rates


@dataclass(frozen=True)
class RecurrentStateSnapshot:
    """Immutable deep-cloned snapshot of one ``(world_seed, branch_id)`` slice."""

    world_seed: int
    branch_id: str
    spec: ElderMemorySpec
    entries: Mapping[int, ElderMemoryState]

    @property
    def active_camp_ids(self) -> frozenset[int]:
        """Return active camp IDs captured in this snapshot."""
        return frozenset(cid for cid, st in self.entries.items() if not st.is_dormant)

    @property
    def dormant_camp_ids(self) -> frozenset[int]:
        """Return dormant camp IDs captured in this snapshot."""
        return frozenset(cid for cid, st in self.entries.items() if st.is_dormant)

    @property
    def all_camp_ids(self) -> frozenset[int]:
        """Return union of active and dormant camp IDs captured in this snapshot."""
        return frozenset(self.entries.keys())

    def nbytes(self) -> int:
        """Return total byte footprint of all camp entries in this snapshot."""
        return sum(st.nbytes() for st in self.entries.values())


class RecurrentStateTable:
    """Mutable table of per-camp ``ElderMemoryState`` entries keyed by ``RecurrentStateKey``.

    Keys are ``(world_seed, branch_id, camp_id)``. All stored tensors are detached
    and isolated from caller-owned buffers.
    """

    def __init__(self, spec: ElderMemorySpec | None = None) -> None:
        if spec is not None and not isinstance(spec, ElderMemorySpec):
            raise ValueError(f"spec must be an ElderMemorySpec or None, got {type(spec).__name__}")
        self._spec: ElderMemorySpec = ElderMemorySpec() if spec is None else spec
        self._entries: dict[RecurrentStateKey, ElderMemoryState] = {}

    @property
    def spec(self) -> ElderMemorySpec:
        """Return the ``ElderMemorySpec`` enforced by this table."""
        return self._spec

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: RecurrentStateKey) -> bool:
        return key in self._entries

    def __iter__(self) -> Iterator[RecurrentStateKey]:
        return iter(self._entries)

    def keys(self) -> frozenset[RecurrentStateKey]:
        """Return a snapshot of all ``(world_seed, branch_id, camp_id)`` keys."""
        return frozenset(self._entries.keys())

    def nbytes(self) -> int:
        """Return total byte footprint of all entries currently in the table."""
        return sum(state.nbytes() for state in self._entries.values())

    def clear(self) -> None:
        """Remove all entries from the table."""
        self._entries.clear()

    def reset_camp(
        self,
        world_seed: int,
        branch_id: str,
        camp_id: int,
        *,
        parent_camp_id: int = -1,
        last_days: float = 0.0,
        device: torch.device | str | None = None,
    ) -> ElderMemoryState:
        """Zero-initialize (or reset) a camp's recurrent memory state."""
        key = _make_key(world_seed, branch_id, camp_id)
        state = ElderMemoryState.zeros(
            self._spec,
            camp_id=key[2],
            parent_camp_id=parent_camp_id,
            last_days=last_days,
            device=device,
        )
        self._entries[key] = state
        return state

    def has(self, world_seed: int, branch_id: str, camp_id: int) -> bool:
        """Return ``True`` iff an entry exists for ``(world_seed, branch_id, camp_id)``."""
        key = _make_key(world_seed, branch_id, camp_id)
        return key in self._entries

    def get(self, world_seed: int, branch_id: str, camp_id: int) -> ElderMemoryState:
        """Return the ``ElderMemoryState`` for ``(world_seed, branch_id, camp_id)``."""
        key = _make_key(world_seed, branch_id, camp_id)
        if key not in self._entries:
            raise KeyError(f"No memory state found for key {key!r}")
        return self._entries[key]

    def drop_camp(
        self,
        world_seed: int,
        branch_id: str,
        camp_id: int,
        *,
        missing_ok: bool = True,
    ) -> ElderMemoryState | None:
        """Drop a terminated camp from the table and return its previous state if present."""
        key = _make_key(world_seed, branch_id, camp_id)
        if key not in self._entries:
            if not missing_ok:
                raise KeyError(f"No memory state found for key {key!r}")
            return None
        return self._entries.pop(key)

    def camp_ids(
        self,
        world_seed: int,
        branch_id: str,
    ) -> tuple[frozenset[int], frozenset[int]]:
        """Return ``(active_camp_ids, dormant_camp_ids)`` for ``(world_seed, branch_id)``."""
        seed = _require_int(world_seed, "world_seed")
        if not isinstance(branch_id, str):
            raise ValueError(f"branch_id must be a str, got {type(branch_id).__name__}")
        active: set[int] = set()
        dormant: set[int] = set()
        for (entry_seed, entry_branch, entry_camp), state in self._entries.items():
            if entry_seed == seed and entry_branch == branch_id:
                if state.is_dormant:
                    dormant.add(entry_camp)
                else:
                    active.add(entry_camp)
        return frozenset(active), frozenset(dormant)

    def commit_step(
        self,
        world_seed: int,
        branch_id: str,
        camp_id: int,
        *,
        actor_h: torch.Tensor,
        task_critic_h: torch.Tensor,
        cost_feas_h: torch.Tensor,
        cost_guard_h: torch.Tensor,
        executed_action: torch.Tensor,
        feedback: torch.Tensor,
        world_days: float,
        is_zero_time_retry: bool = False,
        task_critic_pop_h: torch.Tensor | None = None,
        episodic_buf: torch.Tensor | None = None,
        episodic_valid: torch.Tensor | None = None,
        task_critic_episodic_buf: torch.Tensor | None = None,
        task_critic_episodic_valid: torch.Tensor | None = None,
        parent_camp_id: int | None = None,
    ) -> ElderMemoryState:
        """Commit Attempt-0's pre-action ``h_t`` and finalized step ``(executed_action, feedback)``.

        Sets ``last_days = world_days``, resets ``dormant_elapsed_years = 0.0`` and
        ``is_dormant = False``, and refuses to mutate state if ``is_zero_time_retry=True``.
        """
        if _require_bool(is_zero_time_retry, "is_zero_time_retry"):
            raise ValueError("Cannot commit_step on a zero-time legality retry")

        key = _make_key(world_seed, branch_id, camp_id)
        days = _require_finite_float(world_days, "world_days")
        existing = self._entries.get(key)

        if parent_camp_id is None:
            resolved_parent = -1 if existing is None else existing.parent_camp_id
        else:
            resolved_parent = _require_int(parent_camp_id, "parent_camp_id", min_value=-1)

        actor_h_cloned = _clone_detached_tensor(actor_h, "actor_h")
        target_device = actor_h_cloned.device

        def _resolve_ep_buf(
            provided: torch.Tensor | None,
            existing_val: torch.Tensor | None,
            name: str,
        ) -> torch.Tensor | None:
            if provided is not None:
                return _clone_detached_tensor(provided, name)
            if self._spec.episodic_window > 0:
                if existing_val is not None:
                    return _clone_detached_tensor(existing_val, name)
                return torch.zeros(
                    (self._spec.episodic_window, self._spec.episodic_dim),
                    dtype=torch.float32,
                    device=target_device,
                )
            return None

        def _resolve_ep_valid(
            provided: torch.Tensor | None,
            existing_val: torch.Tensor | None,
            name: str,
        ) -> torch.Tensor | None:
            if provided is not None:
                return _clone_detached_tensor(provided, name)
            if self._spec.episodic_window > 0:
                if existing_val is not None:
                    return _clone_detached_tensor(existing_val, name)
                return torch.zeros(
                    (self._spec.episodic_window,),
                    dtype=torch.bool,
                    device=target_device,
                )
            return None

        resolved_episodic = _resolve_ep_buf(
            episodic_buf,
            None if existing is None else existing.episodic_buf,
            "episodic_buf",
        )
        resolved_episodic_valid = _resolve_ep_valid(
            episodic_valid,
            None if existing is None else existing.episodic_valid,
            "episodic_valid",
        )
        resolved_tc_episodic = _resolve_ep_buf(
            task_critic_episodic_buf,
            None if existing is None else existing.task_critic_episodic_buf,
            "task_critic_episodic_buf",
        )
        resolved_tc_episodic_valid = _resolve_ep_valid(
            task_critic_episodic_valid,
            None if existing is None else existing.task_critic_episodic_valid,
            "task_critic_episodic_valid",
        )

        next_state = ElderMemoryState(
            actor_h=actor_h_cloned,
            task_critic_h=_clone_detached_tensor(task_critic_h, "task_critic_h"),
            cost_feas_h=_clone_detached_tensor(cost_feas_h, "cost_feas_h"),
            cost_guard_h=_clone_detached_tensor(cost_guard_h, "cost_guard_h"),
            prev_executed_action=_clone_detached_tensor(executed_action, "executed_action"),
            prev_feedback=_clone_detached_tensor(feedback, "feedback"),
            last_days=days,
            dormant_elapsed_years=0.0,
            camp_id=key[2],
            parent_camp_id=resolved_parent,
            is_dormant=False,
            task_critic_pop_h=(
                None
                if task_critic_pop_h is None
                else _clone_detached_tensor(task_critic_pop_h, "task_critic_pop_h")
            ),
            episodic_buf=resolved_episodic,
            episodic_valid=resolved_episodic_valid,
            task_critic_episodic_buf=resolved_tc_episodic,
            task_critic_episodic_valid=resolved_tc_episodic_valid,
        )
        next_state.validate(self._spec)
        self._entries[key] = next_state
        return next_state

    def apply_dormant_step(
        self,
        world_seed: int,
        branch_id: str,
        camp_id: int,
        *,
        dt_prev_years: float,
        world_days: float,
        decay_rates: DormantDecayRates,
        is_zero_time_retry: bool = False,
    ) -> ElderMemoryState:
        """Apply pure semigroup decay to a dormant camp; action/feedback/episodic stay fixed."""
        if _require_bool(is_zero_time_retry, "is_zero_time_retry"):
            raise ValueError("Cannot apply_dormant_step on a zero-time legality retry")

        key = _make_key(world_seed, branch_id, camp_id)
        dt = _require_finite_float(dt_prev_years, "dt_prev_years", non_negative=True)
        days = _require_finite_float(world_days, "world_days")
        if not isinstance(decay_rates, DormantDecayRates):
            raise ValueError(
                f"decay_rates must be a DormantDecayRates, got {type(decay_rates).__name__}"
            )
        decay_rates.validate(self._spec)

        current = self.get(key[0], key[1], key[2])
        with torch.no_grad():
            actor_h = apply_semigroup_decay(current.actor_h, decay_rates.actor, dt).detach()
            task_critic_h = apply_semigroup_decay(
                current.task_critic_h, decay_rates.task_critic, dt
            ).detach()
            cost_feas_h = apply_semigroup_decay(
                current.cost_feas_h, decay_rates.cost_feas, dt
            ).detach()
            cost_guard_h = apply_semigroup_decay(
                current.cost_guard_h, decay_rates.cost_guard, dt
            ).detach()
            if self._spec.split_task_gru:
                if current.task_critic_pop_h is None or decay_rates.task_critic_pop is None:
                    raise ValueError(
                        "task_critic_pop_h and decay_rates.task_critic_pop are required when "
                        "split_task_gru=True"
                    )
                task_critic_pop_h: torch.Tensor | None = apply_semigroup_decay(
                    current.task_critic_pop_h, decay_rates.task_critic_pop, dt
                ).detach()
            else:
                task_critic_pop_h = None

        next_state = ElderMemoryState(
            actor_h=actor_h,
            task_critic_h=task_critic_h,
            cost_feas_h=cost_feas_h,
            cost_guard_h=cost_guard_h,
            prev_executed_action=_clone_detached_tensor(current.prev_executed_action),
            prev_feedback=_clone_detached_tensor(current.prev_feedback),
            last_days=days,
            dormant_elapsed_years=current.dormant_elapsed_years + dt,
            camp_id=current.camp_id,
            parent_camp_id=current.parent_camp_id,
            is_dormant=True,
            task_critic_pop_h=task_critic_pop_h,
            episodic_buf=(
                None
                if current.episodic_buf is None
                else _clone_detached_tensor(current.episodic_buf)
            ),
            episodic_valid=(
                None
                if current.episodic_valid is None
                else _clone_detached_tensor(current.episodic_valid)
            ),
            task_critic_episodic_buf=(
                None
                if current.task_critic_episodic_buf is None
                else _clone_detached_tensor(current.task_critic_episodic_buf)
            ),
            task_critic_episodic_valid=(
                None
                if current.task_critic_episodic_valid is None
                else _clone_detached_tensor(current.task_critic_episodic_valid)
            ),
        )
        next_state.validate(self._spec)
        self._entries[key] = next_state
        return next_state

    def on_step_villages(
        self,
        world_seed: int,
        branch_id: str,
        villages: Iterable[Mapping[str, Any]],
        *,
        world_days: float,
        decay_rates: DormantDecayRates | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        """Apply post-step village lifecycle transitions atomically from canonical wire rows.

        Canonical camelCase village keys:
        ``campId``, ``parentCampId``, ``isDormant``, ``episodeStart``, ``dtPrevYears``,
        ``isZeroTimeRetry``, ``terminated``, ``founded``.

        Rules:
        * Any village with ``isZeroTimeRetry == True`` raises ``ValueError`` before any mutation.
        * ``terminated == True`` drops the camp from the table.
        * ``founded == True`` or ``episodeStart == True`` (and not terminated) zero-initializes
          the camp with its ``parentCampId`` while leaving any parent camp entry untouched.
        * ``isDormant == True`` (and not terminated) applies pure semigroup decay using
          ``decay_rates`` and ``dtPrevYears``.
        * Active surviving non-reset camps are left untouched (their state is updated by
          ``commit_step``).
        """
        seed = _require_int(world_seed, "world_seed")
        if not isinstance(branch_id, str):
            raise ValueError(f"branch_id must be a str, got {type(branch_id).__name__}")
        days = _require_finite_float(world_days, "world_days")

        if decay_rates is not None:
            if not isinstance(decay_rates, DormantDecayRates):
                raise ValueError(
                    f"decay_rates must be a DormantDecayRates or None, got "
                    f"{type(decay_rates).__name__}"
                )
            decay_rates.validate(self._spec)

        parsed: list[tuple[int, int, bool, bool, bool, bool, float]] = []
        seen_camps: set[int] = set()
        needs_decay = False

        for idx, row in enumerate(villages):
            if not isinstance(row, Mapping):
                raise ValueError(f"villages[{idx}] must be a Mapping, got {type(row).__name__}")
            if "campId" not in row:
                raise ValueError(f"villages[{idx}] is missing required key 'campId'")
            camp_id = _require_int(row["campId"], f"villages[{idx}].campId", min_value=0)
            if camp_id in seen_camps:
                raise ValueError(f"Duplicate campId {camp_id} in villages payload")
            seen_camps.add(camp_id)

            is_retry = _require_bool(
                row.get("isZeroTimeRetry", False), f"villages[{idx}].isZeroTimeRetry"
            )
            if is_retry:
                raise ValueError(
                    f"Refusing to mutate RecurrentStateTable on isZeroTimeRetry=True "
                    f"(campId={camp_id})"
                )

            terminated = _require_bool(row.get("terminated", False), f"villages[{idx}].terminated")
            founded = _require_bool(row.get("founded", False), f"villages[{idx}].founded")
            episode_start = _require_bool(
                row.get("episodeStart", False), f"villages[{idx}].episodeStart"
            )
            is_dormant = _require_bool(row.get("isDormant", False), f"villages[{idx}].isDormant")
            parent_camp_id = _require_int(
                row.get("parentCampId", -1), f"villages[{idx}].parentCampId", min_value=-1
            )

            dt_prev_years = 0.0
            if not terminated and is_dormant:
                if "dtPrevYears" not in row:
                    raise ValueError(
                        f"villages[{idx}] (campId={camp_id}) is dormant and missing 'dtPrevYears'"
                    )
                dt_prev_years = _require_finite_float(
                    row["dtPrevYears"], f"villages[{idx}].dtPrevYears", non_negative=True
                )
                needs_decay = True
                if not (founded or episode_start) and not self.has(seed, branch_id, camp_id):
                    raise KeyError(
                        f"Dormant campId={camp_id} not found in table for ({seed}, {branch_id!r})"
                    )
            elif "dtPrevYears" in row and row["dtPrevYears"] is not None:
                dt_prev_years = _require_finite_float(
                    row["dtPrevYears"], f"villages[{idx}].dtPrevYears", non_negative=True
                )

            parsed.append(
                (
                    camp_id,
                    parent_camp_id,
                    terminated,
                    founded,
                    episode_start,
                    is_dormant,
                    dt_prev_years,
                )
            )

        if needs_decay and decay_rates is None:
            raise ValueError("decay_rates is required when any village is dormant")

        # Pre-resolve default device for newly founded/reset camps when caller omits device.
        inferred_branch_device: torch.device | str | None = device
        if inferred_branch_device is None:
            for (entry_seed, entry_branch, _), entry_state in self._entries.items():
                if entry_seed == seed and entry_branch == branch_id:
                    inferred_branch_device = entry_state.actor_h.device
                    break

        for (
            camp_id,
            parent_camp_id,
            terminated,
            founded,
            episode_start,
            is_dormant,
            dt_prev_years,
        ) in parsed:
            if terminated:
                self.drop_camp(seed, branch_id, camp_id, missing_ok=True)
                continue

            if founded or episode_start:
                target_device: torch.device | str | None = device
                if target_device is None:
                    parent_key = (seed, branch_id, parent_camp_id)
                    if parent_camp_id >= 0 and parent_key in self._entries:
                        target_device = self._entries[parent_key].actor_h.device
                    else:
                        target_device = inferred_branch_device
                self.reset_camp(
                    seed,
                    branch_id,
                    camp_id,
                    parent_camp_id=parent_camp_id,
                    last_days=days,
                    device=target_device,
                )

            if is_dormant:
                assert decay_rates is not None
                self.apply_dormant_step(
                    seed,
                    branch_id,
                    camp_id,
                    dt_prev_years=dt_prev_years,
                    world_days=days,
                    decay_rates=decay_rates,
                )

    def snapshot(
        self,
        world_seed: int,
        branch_id: str,
        *,
        expected_active_camps: Iterable[int] | None = None,
        expected_dormant_camps: Iterable[int] | None = None,
    ) -> RecurrentStateSnapshot:
        """Capture an immutable deep-cloned detached snapshot of ``(world_seed, branch_id)``."""
        seed = _require_int(world_seed, "world_seed")
        if not isinstance(branch_id, str):
            raise ValueError(f"branch_id must be a str, got {type(branch_id).__name__}")

        active_ids, dormant_ids = self.camp_ids(seed, branch_id)
        exp_active: frozenset[int] | None = None
        exp_dormant: frozenset[int] | None = None

        if expected_active_camps is not None:
            exp_active = frozenset(
                _require_int(c, "expected_active_camps", min_value=0)
                for c in expected_active_camps
            )
        if expected_dormant_camps is not None:
            exp_dormant = frozenset(
                _require_int(c, "expected_dormant_camps", min_value=0)
                for c in expected_dormant_camps
            )
        if exp_active is not None and exp_dormant is not None:
            overlap = exp_active & exp_dormant
            if overlap:
                raise ValueError(
                    f"expected_active_camps and expected_dormant_camps overlap on {sorted(overlap)}"
                )
        if exp_active is not None and active_ids != exp_active:
            raise ValueError(
                f"Active camp set mismatch for ({seed}, {branch_id!r}): "
                f"expected {sorted(exp_active)}, found {sorted(active_ids)}"
            )
        if exp_dormant is not None and dormant_ids != exp_dormant:
            raise ValueError(
                f"Dormant camp set mismatch for ({seed}, {branch_id!r}): "
                f"expected {sorted(exp_dormant)}, found {sorted(dormant_ids)}"
            )

        cloned: dict[int, ElderMemoryState] = {}
        for (entry_seed, entry_branch, entry_camp), state in self._entries.items():
            if entry_seed == seed and entry_branch == branch_id:
                cloned[entry_camp] = state.clone_detached()

        return RecurrentStateSnapshot(
            world_seed=seed,
            branch_id=branch_id,
            spec=self._spec,
            entries=MappingProxyType(cloned),
        )

    def restore(
        self,
        snapshot: RecurrentStateSnapshot,
        *,
        branch_id: str | None = None,
        expected_active_camps: Iterable[int] | None = None,
        expected_dormant_camps: Iterable[int] | None = None,
    ) -> None:
        """Restore a deep-cloned detached copy of ``snapshot`` into the table.

        Replaces all entries for ``(snapshot.world_seed, branch_id or snapshot.branch_id)``
        without touching other worlds/branches and without mutating ``snapshot``.
        """
        if not isinstance(snapshot, RecurrentStateSnapshot):
            raise ValueError(
                f"snapshot must be a RecurrentStateSnapshot, got {type(snapshot).__name__}"
            )
        if snapshot.spec != self._spec:
            raise ValueError(
                f"Snapshot spec {snapshot.spec} does not match table spec {self._spec}"
            )

        target_branch = snapshot.branch_id if branch_id is None else branch_id
        if not isinstance(target_branch, str):
            raise ValueError(f"branch_id must be a str, got {type(target_branch).__name__}")

        exp_active: frozenset[int] | None = None
        exp_dormant: frozenset[int] | None = None
        if expected_active_camps is not None:
            exp_active = frozenset(
                _require_int(c, "expected_active_camps", min_value=0)
                for c in expected_active_camps
            )
        if expected_dormant_camps is not None:
            exp_dormant = frozenset(
                _require_int(c, "expected_dormant_camps", min_value=0)
                for c in expected_dormant_camps
            )
        if exp_active is not None and exp_dormant is not None:
            overlap = exp_active & exp_dormant
            if overlap:
                raise ValueError(
                    f"expected_active_camps and expected_dormant_camps overlap on {sorted(overlap)}"
                )
        if exp_active is not None and snapshot.active_camp_ids != exp_active:
            raise ValueError(
                f"Restore active camp set mismatch: expected {sorted(exp_active)}, "
                f"snapshot has {sorted(snapshot.active_camp_ids)}"
            )
        if exp_dormant is not None and snapshot.dormant_camp_ids != exp_dormant:
            raise ValueError(
                f"Restore dormant camp set mismatch: expected {sorted(exp_dormant)}, "
                f"snapshot has {sorted(snapshot.dormant_camp_ids)}"
            )

        # Clone and validate all snapshot entries before mutating the table.
        restored: dict[RecurrentStateKey, ElderMemoryState] = {}
        for camp_id, state in snapshot.entries.items():
            key = _make_key(snapshot.world_seed, target_branch, camp_id)
            cloned = state.clone_detached()
            cloned.validate(self._spec)
            if cloned.camp_id != camp_id:
                raise ValueError(
                    f"Snapshot entry key camp_id={camp_id} disagrees with state.camp_id="
                    f"{cloned.camp_id}"
                )
            restored[key] = cloned

        to_remove = [
            key
            for key in self._entries
            if key[0] == snapshot.world_seed and key[1] == target_branch
        ]
        for key in to_remove:
            del self._entries[key]
        self._entries.update(restored)

    def state_dict(self) -> dict[str, Any]:
        """Serialize the entire table with schema and spec metadata for checkpointing."""
        entries_payload: list[dict[str, Any]] = []
        for world_seed, branch_id, camp_id in sorted(self._entries.keys()):
            state = self._entries[(world_seed, branch_id, camp_id)]
            entries_payload.append(
                {
                    "world_seed": world_seed,
                    "branch_id": branch_id,
                    "camp_id": camp_id,
                    "state": state.to_state_dict(),
                }
            )
        return {
            "schema": MEMORY_STATE_SCHEMA,
            "spec": self._spec.to_dict(),
            "entries": entries_payload,
        }

    def load_state_dict(
        self,
        payload: Mapping[str, Any],
        *,
        device: torch.device | str | None = None,
    ) -> None:
        """Load and validate a serialized ``RecurrentStateTable`` state dict atomically."""
        if not isinstance(payload, Mapping):
            raise ValueError(f"state_dict payload must be a Mapping, got {type(payload).__name__}")
        schema = payload.get("schema")
        if schema != MEMORY_STATE_SCHEMA:
            raise ValueError(
                f"Unsupported memory state schema {schema!r}; expected {MEMORY_STATE_SCHEMA!r}"
            )

        spec_payload = payload.get("spec")
        if not isinstance(spec_payload, Mapping):
            raise ValueError("state_dict payload is missing valid 'spec' mapping")
        missing_spec_keys = _SPEC_KEYS - set(spec_payload.keys())
        if missing_spec_keys:
            raise ValueError(f"state_dict 'spec' is missing keys: {sorted(missing_spec_keys)}")
        loaded_spec = ElderMemorySpec.from_dict(spec_payload)
        if loaded_spec != self._spec:
            raise ValueError(
                f"state_dict spec {loaded_spec} does not match table spec {self._spec}"
            )

        entries_payload = payload.get("entries")
        if not isinstance(entries_payload, list):
            raise ValueError(
                f"state_dict 'entries' must be a list, got {type(entries_payload).__name__}"
            )

        new_entries: dict[RecurrentStateKey, ElderMemoryState] = {}
        for idx, item in enumerate(entries_payload):
            if not isinstance(item, Mapping):
                raise ValueError(f"entries[{idx}] must be a Mapping, got {type(item).__name__}")
            for req_key in ("world_seed", "branch_id", "camp_id", "state"):
                if req_key not in item:
                    raise ValueError(f"entries[{idx}] is missing required key {req_key!r}")
            key = _make_key(item["world_seed"], item["branch_id"], item["camp_id"])
            if key in new_entries:
                raise ValueError(f"Duplicate key {key!r} in state_dict entries")
            state = ElderMemoryState.from_state_dict(item["state"], self._spec, device=device)
            if state.camp_id != key[2]:
                raise ValueError(
                    f"entries[{idx}] camp_id={key[2]} disagrees with state.camp_id={state.camp_id}"
                )
            new_entries[key] = state

        self._entries = new_entries
