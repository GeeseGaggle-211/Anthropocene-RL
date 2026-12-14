"""Three-group AdamW optimizer, rollback-safe warmup, and transactional snapshots for r6 Actor.

Implements the Round-6 actor optimizer contract (``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md``,
Section 7.4 P4 and ``IF-8``):

* Canonical 3-group hierarchy ``ACTOR_PARAM_GROUPS = ("encoder", "gru", "heads")`` with
  locked defaults ``1e-6`` / ``1e-5`` / ``3e-5``, ``weight_decay = 1e-4``, and
  ``warmup_steps = 12``.
* Deterministic 6-group ``AdamW`` layout (each of the 3 groups split into ``decay=True`` and
  ``decay=False``, excluding 1D parameters, norms, biases, embeddings, register tokens, and
  GRU-dt decay/residual constants ``b_lambda`` / ``alpha`` from weight decay). Empty groups
  are retained so optimizer state layouts remain invariant across architectures and checkpoints.
* Setting any group's learning rate to ``0.0`` cleanly freezes that group's parameters under
  decoupled ``AdamW`` while preserving parameter registration, gradient norms, and optimizer
  state layout.
* Rollback-safe linear warmup ``apply_warmup_schedule(optimizer, step, warmup_steps)`` always
  computes effective rates directly from immutable ``base_lr`` metadata.
* Full transactional ``snapshot_actor_and_optimizer`` / ``restore_actor_and_optimizer`` for
  KL-breach and stability-tripwire rollbacks (restoring weights, buffers, AND AdamW moments
  and step counts with deep-cloned isolation).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

ACTOR_OPTIMIZER_SCHEMA = "elder-r6-actor-optimizer-v1"
ACTOR_PARAM_GROUPS: tuple[str, str, str] = ("encoder", "gru", "heads")

DEFAULT_ENCODER_LR = 1e-6
DEFAULT_GRU_LR = 1e-5
DEFAULT_HEAD_LR = 3e-5
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_WARMUP_STEPS = 12

_GRU_EXACT_SEGMENTS = frozenset(
    {
        "gru",
        "gru_dt",
        "gru_cell",
        "temporal",
        "recurrent",
        "pre_gru",
        "post_gru",
        "fuse",
        "temporal_fuse",
        "input_fuse",
        "m2e",
        "m2e_film",
        "memory_film",
        "memory_to_entity",
        "episodic",
        "episodic_attn",
        "episodic_memory",
        "gtrxl",
        "b_lambda",
    }
)

_ENCODER_EXACT_SEGMENTS = frozenset(
    {
        "encoder",
        "obs_encoder",
        "entity_encoder",
        "spatial_encoder",
        "local_encoder",
        "global_encoder",
        "local_blocks",
        "global_blocks",
        "local_transformer",
        "global_transformer",
        "entity_transformer",
        "global_registers",
        "register_tokens",
        "register_readout",
        "input_proj",
        "entity_proj",
        "core_proj",
        "family_proj",
        "feature_proj",
        "token_proj",
    }
)

_NO_DECAY_LEAF_NAMES = frozenset(
    {
        "bias",
        "b_lambda",
        "b_z",
        "b_g",
        "gate_bias",
        "alpha",
        "gamma",
        "beta",
        "log_std",
        "registers",
        "register_tokens",
        "global_registers",
    }
)

_NO_DECAY_SEGMENT_MARKERS = frozenset(
    {
        "embed",
        "embedding",
        "emb",
        "norm",
        "rmsnorm",
        "layernorm",
        "register_tokens",
        "global_registers",
    }
)

_SPEC_KEYS = frozenset(
    {
        "encoder_lr",
        "gru_lr",
        "head_lr",
        "weight_decay",
        "warmup_steps",
        "betas",
        "eps",
    }
)

__all__ = [
    "ACTOR_OPTIMIZER_SCHEMA",
    "ACTOR_PARAM_GROUPS",
    "DEFAULT_ENCODER_LR",
    "DEFAULT_GRU_LR",
    "DEFAULT_HEAD_LR",
    "DEFAULT_WARMUP_STEPS",
    "DEFAULT_WEIGHT_DECAY",
    "ActorOptimizerSnapshot",
    "R6ActorOptimConfig",
    "adam_steps_taken",
    "apply_warmup_schedule",
    "build_r6_actor_optimizer",
    "classify_actor_param_group",
    "measure_group_grad_norms",
    "restore_actor_and_optimizer",
    "should_apply_weight_decay",
    "snapshot_actor_and_optimizer",
]


def _require_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be >= 0, got {result}")
    return result


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}")
    if strictly_positive and result <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {result!r}")
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {result!r}")
    return result


def _deep_clone_obj(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _deep_clone_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_clone_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_deep_clone_obj(v) for v in obj)
    return obj


@dataclass(frozen=True)
class R6ActorOptimConfig:
    """Configuration for the Round-6 three-group actor ``AdamW`` optimizer."""

    encoder_lr: float = DEFAULT_ENCODER_LR
    gru_lr: float = DEFAULT_GRU_LR
    head_lr: float = DEFAULT_HEAD_LR
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    warmup_steps: int = DEFAULT_WARMUP_STEPS
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    def __post_init__(self) -> None:
        enc = _require_finite_float(self.encoder_lr, "encoder_lr", min_value=0.0)
        gru = _require_finite_float(self.gru_lr, "gru_lr", min_value=0.0)
        head = _require_finite_float(self.head_lr, "head_lr", min_value=0.0)
        if not (enc > 0.0 or gru > 0.0 or head > 0.0):
            raise ValueError("At least one of encoder_lr, gru_lr, head_lr must be > 0.0")
        _require_finite_float(self.weight_decay, "weight_decay", min_value=0.0)
        _require_nonneg_int(self.warmup_steps, "warmup_steps")
        if not isinstance(self.betas, tuple) or len(self.betas) != 2:
            raise ValueError("betas must be a 2-tuple of floats in (0.0, 1.0)")
        b1 = _require_finite_float(self.betas[0], "betas[0]")
        b2 = _require_finite_float(self.betas[1], "betas[1]")
        if not (0.0 < b1 < 1.0 and 0.0 < b2 < 1.0):
            raise ValueError(f"betas must lie strictly in (0.0, 1.0), got {(b1, b2)!r}")
        _require_finite_float(self.eps, "eps", strictly_positive=True)

    def base_lr(self, group_name: str) -> float:
        """Return configured base learning rate for a canonical group name."""
        if group_name == "encoder":
            return float(self.encoder_lr)
        if group_name == "gru":
            return float(self.gru_lr)
        if group_name == "heads":
            return float(self.head_lr)
        raise KeyError(f"Unknown actor parameter group {group_name!r}")

    def warmup_factor(self, step: int) -> float:
        """Return linear warmup multiplier ``min(1, (step + 1) / warmup_steps)``."""
        step_i = _require_nonneg_int(step, "step")
        if self.warmup_steps == 0:
            return 1.0
        return min(1.0, (step_i + 1) / self.warmup_steps)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return {
            "schema": ACTOR_OPTIMIZER_SCHEMA,
            "encoder_lr": float(self.encoder_lr),
            "gru_lr": float(self.gru_lr),
            "head_lr": float(self.head_lr),
            "weight_decay": float(self.weight_decay),
            "warmup_steps": int(self.warmup_steps),
            "betas": [float(self.betas[0]), float(self.betas[1])],
            "eps": float(self.eps),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> R6ActorOptimConfig:
        """Construct and validate ``R6ActorOptimConfig`` from a mapping."""
        if not isinstance(payload, Mapping):
            raise ValueError(f"config payload must be a Mapping, got {type(payload).__name__}")
        schema = payload.get("schema")
        if schema is not None and schema != ACTOR_OPTIMIZER_SCHEMA:
            raise ValueError(
                f"Unsupported actor optimizer schema {schema!r}; "
                f"expected {ACTOR_OPTIMIZER_SCHEMA!r}"
            )
        unknown = set(payload.keys()) - _SPEC_KEYS - {"schema"}
        if unknown:
            raise ValueError(f"Unknown R6ActorOptimConfig keys: {sorted(unknown)}")
        betas_raw = payload.get("betas", (0.9, 0.999))
        if not isinstance(betas_raw, (list, tuple)) or len(betas_raw) != 2:
            raise ValueError("betas must be a 2-element sequence")
        return cls(
            encoder_lr=payload.get("encoder_lr", DEFAULT_ENCODER_LR),
            gru_lr=payload.get("gru_lr", DEFAULT_GRU_LR),
            head_lr=payload.get("head_lr", DEFAULT_HEAD_LR),
            weight_decay=payload.get("weight_decay", DEFAULT_WEIGHT_DECAY),
            warmup_steps=payload.get("warmup_steps", DEFAULT_WARMUP_STEPS),
            betas=(float(betas_raw[0]), float(betas_raw[1])),
            eps=payload.get("eps", 1e-8),
        )


def classify_actor_param_group(name: str) -> str:
    """Classify an actor parameter name into ``"encoder"``, ``"gru"``, or ``"heads"``."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Parameter name must be a non-empty string")
    parts = [segment.lower() for segment in name.split(".") if segment]
    if not parts:
        raise ValueError("Parameter name must contain at least one non-empty segment")

    for seg in parts:
        if (
            seg in _GRU_EXACT_SEGMENTS
            or seg.startswith(("gru_", "m2e_", "temporal_", "recurrent_", "gtrxl_", "episodic_"))
            or seg.endswith("_gru")
        ):
            return "gru"

    for seg in parts:
        if (
            seg in _ENCODER_EXACT_SEGMENTS
            or seg.startswith("encoder_")
            or seg.endswith("_encoder")
        ):
            return "encoder"

    return "heads"


def _no_decay_module_prefixes(actor: nn.Module) -> set[str]:
    no_decay_types: tuple[type[nn.Module], ...] = (nn.Embedding, nn.LayerNorm)
    rms_norm_cls = getattr(nn, "RMSNorm", None)
    if isinstance(rms_norm_cls, type) and issubclass(rms_norm_cls, nn.Module):
        no_decay_types = (*no_decay_types, rms_norm_cls)

    prefixes: set[str] = set()
    for mod_name, mod in actor.named_modules():
        if isinstance(mod, no_decay_types):
            prefixes.add(mod_name)
    return prefixes


def should_apply_weight_decay(
    name: str,
    param: torch.Tensor,
    *,
    no_decay_prefixes: frozenset[str] | set[str] | None = None,
) -> bool:
    """Return ``True`` iff ``param`` should receive decoupled weight decay.

    Excludes:
    * All 0D/1D parameters (biases, LayerNorm/RMSNorm scales, ``b_lambda``, ``b_z``, ``b_g``,
      ``gate_bias``, ``alpha``).
    * Any parameter whose name indicates bias, norm, embedding, register token, or
      GRU-dt / GTrXL decay/gate/residual constant (``b_lambda``, ``b_g``, ``gate_bias``,
      ``alpha``).
    * Any parameter owned by ``nn.Embedding``, ``nn.LayerNorm``, or ``nn.RMSNorm`` when
      ``no_decay_prefixes`` is supplied.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Parameter name must be a non-empty string")
    if param.ndim < 2:
        return False

    parts = [segment.lower() for segment in name.split(".") if segment]
    leaf = parts[-1]
    if leaf in _NO_DECAY_LEAF_NAMES or leaf.endswith("_bias") or leaf.startswith("bias_"):
        return False

    for seg in parts[:-1]:
        if (
            seg in _NO_DECAY_SEGMENT_MARKERS
            or "norm" in seg
            or "embed" in seg
            or seg.startswith(("ln_", "emb_"))
        ):
            return False

    if no_decay_prefixes:
        parent = name.rsplit(".", 1)[0] if "." in name else ""
        if parent in no_decay_prefixes:
            return False

    return True


def build_r6_actor_optimizer(
    actor: nn.Module,
    config: R6ActorOptimConfig | None = None,
) -> torch.optim.AdamW:
    """Build a deterministic 3-group (x decay/no-decay) ``AdamW`` optimizer for an r6 actor.

    Each param group carries metadata keys: ``group_name`` (``"encoder"|"gru"|"heads"``),
    ``base_lr``, ``decay`` (``bool``), ``name`` (``"<group>:<decay|no_decay>"``), and
    ``param_names`` (ordered parameter names). Initial warmup for ``step=0`` is applied.
    """
    cfg = R6ActorOptimConfig() if config is None else config
    if not isinstance(cfg, R6ActorOptimConfig):
        raise ValueError(f"config must be an R6ActorOptimConfig, got {type(cfg).__name__}")

    named_params = list(actor.named_parameters())
    if not named_params:
        raise ValueError("Actor module has no parameters")

    no_decay_prefixes = _no_decay_module_prefixes(actor)
    buckets: dict[tuple[str, bool], tuple[list[nn.Parameter], list[str]]] = {
        (group_name, decay): ([], [])
        for group_name in ACTOR_PARAM_GROUPS
        for decay in (True, False)
    }

    for name, param in named_params:
        group_name = classify_actor_param_group(name)
        decay = should_apply_weight_decay(name, param, no_decay_prefixes=no_decay_prefixes)
        params_list, names_list = buckets[(group_name, decay)]
        params_list.append(param)
        names_list.append(name)

    param_groups: list[dict[str, Any]] = []
    for group_name in ACTOR_PARAM_GROUPS:
        base_lr = cfg.base_lr(group_name)
        for decay in (True, False):
            params_list, names_list = buckets[(group_name, decay)]
            param_groups.append(
                {
                    "params": params_list,
                    "param_names": names_list,
                    "group_name": group_name,
                    "name": f"{group_name}:{'decay' if decay else 'no_decay'}",
                    "base_lr": base_lr,
                    "lr": base_lr,
                    "weight_decay": float(cfg.weight_decay) if decay else 0.0,
                    "decay": decay,
                }
            )

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=float(cfg.head_lr),
        betas=cfg.betas,
        eps=float(cfg.eps),
        weight_decay=float(cfg.weight_decay),
    )
    apply_warmup_schedule(optimizer, 0, cfg.warmup_steps)
    return optimizer


def adam_steps_taken(optimizer: torch.optim.Optimizer) -> int:
    """Return maximum per-parameter AdamW ``step`` count recorded in ``optimizer.state``."""
    steps = 0
    for state in optimizer.state.values():
        if isinstance(state, Mapping):
            step = state.get("step")
            if step is not None:
                if isinstance(step, torch.Tensor):
                    steps = max(steps, int(step.detach().item()))
                else:
                    steps = max(steps, int(float(step)))
    return steps


def apply_warmup_schedule(
    optimizer: torch.optim.Optimizer,
    step: int,
    warmup_steps: int,
) -> float:
    """Apply rollback-safe linear warmup directly from each group's ``base_lr``.

    Computes ``factor = 1.0`` when ``warmup_steps == 0`` else
    ``min(1.0, (step + 1) / warmup_steps)``, and sets every param group's ``lr`` to
    ``base_lr * factor`` (preserving exact ``0.0`` for frozen groups).
    """
    step_i = _require_nonneg_int(step, "step")
    warmup_i = _require_nonneg_int(warmup_steps, "warmup_steps")
    factor = 1.0 if warmup_i == 0 else min(1.0, (step_i + 1) / warmup_i)

    for idx, group in enumerate(optimizer.param_groups):
        if "base_lr" not in group:
            raise ValueError(
                f"optimizer.param_groups[{idx}] is missing 'base_lr' metadata "
                "(build optimizer via build_r6_actor_optimizer)"
            )
        base_lr = _require_finite_float(
            group["base_lr"], f"param_groups[{idx}].base_lr", min_value=0.0
        )
        group["lr"] = base_lr if factor == 1.0 else base_lr * factor
    return factor


def measure_group_grad_norms(actor: nn.Module) -> dict[str, float]:
    """Compute float64 L2 gradient norm per canonical group (``encoder``, ``gru``, ``heads``)."""
    sq_sums: dict[str, float] = {group: 0.0 for group in ACTOR_PARAM_GROUPS}
    for name, param in actor.named_parameters():
        if param.grad is None:
            continue
        group_name = classify_actor_param_group(name)
        grad_f64 = param.grad.detach().double()
        sq_sums[group_name] += float(grad_f64.pow(2).sum().item())
    return {group: math.sqrt(val) for group, val in sq_sums.items()}


@dataclass(frozen=True)
class ActorOptimizerSnapshot:
    """Deep-cloned transactional snapshot of actor weights/buffers and optimizer state."""

    actor_state: dict[str, torch.Tensor]
    optimizer_state: dict[str, Any]
    steps_taken: int


def snapshot_actor_and_optimizer(
    actor: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> ActorOptimizerSnapshot:
    """Capture a deep-cloned, detached snapshot of actor parameters/buffers and optimizer state."""
    actor_state = {key: tensor.detach().clone() for key, tensor in actor.state_dict().items()}
    opt_state = _deep_clone_obj(optimizer.state_dict())
    return ActorOptimizerSnapshot(
        actor_state=actor_state,
        optimizer_state=opt_state,
        steps_taken=adam_steps_taken(optimizer),
    )


def restore_actor_and_optimizer(
    actor: nn.Module,
    optimizer: torch.optim.Optimizer,
    snapshot: ActorOptimizerSnapshot,
) -> None:
    """Restore actor weights/buffers and optimizer moments/step counts from ``snapshot``.

    Clones snapshot payloads on restore so the same ``ActorOptimizerSnapshot`` can safely
    be restored multiple times without storage aliasing.
    """
    if not isinstance(snapshot, ActorOptimizerSnapshot):
        raise ValueError(
            f"snapshot must be an ActorOptimizerSnapshot, got {type(snapshot).__name__}"
        )
    actor.load_state_dict(
        {key: tensor.detach().clone() for key, tensor in snapshot.actor_state.items()},
        strict=True,
    )
    optimizer.load_state_dict(_deep_clone_obj(snapshot.optimizer_state))
