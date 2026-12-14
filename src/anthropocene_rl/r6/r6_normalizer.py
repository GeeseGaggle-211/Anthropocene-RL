"""Physical-scale observation normalization and dead-column guarding for Round 6.

Replaces r5's tight +-10 z-score rail clipping with declared per-feature physical
transforms:

- ``flag``, ``unit``, ``signed_unit``, ``angle_sin``, ``angle_cos`` are never
  z-scored and pass through in their native physical scale.
- ``symlog`` fits a robust physical center (median) and scale (normal-consistent
  IQR with std fallback and 1e-6 floor) on present rows and applies monotonic
  ``symlog((x - center) / scale)`` clamped only at +-32.0 (covering ~7.9e13
  scaled physical units).
- ``log1p`` applies ``log1p(max(x, 0) / scale_ref)`` clamped only at +-32.0.
- Features that are constant within ``DEAD_STD_REL_TOL * max(1, |mean|)`` are
  flagged in ``NormalizerManifest.dead_mask``, emit exact 0.0, and can have
  their first-layer projection weight columns zeroed via
  :func:`zero_dead_input_columns`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

NORMALIZER_SCHEMA = "elder-r6-normalizer-v1"
SYMLOG_SAFETY_CLAMP = 32.0
DEAD_STD_REL_TOL = 1e-6
MIN_SCALE_FLOOR = 1e-6
_IQR_TO_STD = 1.3489795003921634  # 2 * Phi^{-1}(0.75)

TransformKind = Literal[
    "flag",
    "unit",
    "signed_unit",
    "symlog",
    "log1p",
    "angle_sin",
    "angle_cos",
]
VALID_TRANSFORM_KINDS: tuple[TransformKind, ...] = (
    "flag",
    "unit",
    "signed_unit",
    "symlog",
    "log1p",
    "angle_sin",
    "angle_cos",
)
_PASSTHROUGH_TRANSFORMS: frozenset[str] = frozenset(
    {"flag", "unit", "signed_unit", "angle_sin", "angle_cos"}
)


@overload
def symlog(x: torch.Tensor) -> torch.Tensor: ...


@overload
def symlog(x: NDArray[Any]) -> NDArray[Any]: ...


@overload
def symlog(x: int | float) -> float: ...


def symlog(x: torch.Tensor | NDArray[Any] | int | float) -> torch.Tensor | NDArray[Any] | float:
    """Monotonic signed logarithm: ``sign(x) * log1p(|x|)``."""
    if isinstance(x, torch.Tensor):
        if x.dtype == torch.bool:
            raise TypeError("symlog does not accept boolean tensors")
        work = x if x.is_floating_point() else x.to(torch.float32)
        return torch.sign(work) * torch.log1p(torch.abs(work))
    if isinstance(x, np.ndarray):
        if np.issubdtype(x.dtype, np.bool_):
            raise TypeError("symlog does not accept boolean arrays")
        if not np.issubdtype(x.dtype, np.number):
            raise TypeError(f"symlog requires a numeric array, got dtype {x.dtype}")
        work_np = x if np.issubdtype(x.dtype, np.floating) else x.astype(np.float64)
        out_np: NDArray[Any] = np.sign(work_np) * np.log1p(np.abs(work_np))
        return out_np
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"symlog requires a tensor, ndarray, or float, got {type(x).__name__}")
    val = float(x)
    if val == 0.0:
        return 0.0
    return math.copysign(math.log1p(abs(val)), val)


@overload
def symexp(y: torch.Tensor) -> torch.Tensor: ...


@overload
def symexp(y: NDArray[Any]) -> NDArray[Any]: ...


@overload
def symexp(y: int | float) -> float: ...


def symexp(y: torch.Tensor | NDArray[Any] | int | float) -> torch.Tensor | NDArray[Any] | float:
    """Exact inverse of :func:`symlog`: ``sign(y) * expm1(|y|)``."""
    if isinstance(y, torch.Tensor):
        if y.dtype == torch.bool:
            raise TypeError("symexp does not accept boolean tensors")
        work = y if y.is_floating_point() else y.to(torch.float32)
        return torch.sign(work) * torch.expm1(torch.abs(work))
    if isinstance(y, np.ndarray):
        if np.issubdtype(y.dtype, np.bool_):
            raise TypeError("symexp does not accept boolean arrays")
        if not np.issubdtype(y.dtype, np.number):
            raise TypeError(f"symexp requires a numeric array, got dtype {y.dtype}")
        work_np = y if np.issubdtype(y.dtype, np.floating) else y.astype(np.float64)
        out_np: NDArray[Any] = np.sign(work_np) * np.expm1(np.abs(work_np))
        return out_np
    if isinstance(y, bool) or not isinstance(y, (int, float)):
        raise TypeError(f"symexp requires a tensor, ndarray, or float, got {type(y).__name__}")
    val = float(y)
    if val == 0.0:
        return 0.0
    return math.copysign(math.expm1(abs(val)), val)


def _check_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _check_positive_float(value: Any, name: str) -> float:
    out = _check_finite_float(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {out}")
    return out


@dataclass(frozen=True)
class FeatureSpec:
    """Declared physical transform specification for one observation column."""

    name: str
    transform: TransformKind
    scale_ref: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("FeatureSpec.name must be a non-empty string")
        if self.transform not in VALID_TRANSFORM_KINDS:
            raise ValueError(
                f"FeatureSpec({self.name!r}).transform must be one of "
                f"{VALID_TRANSFORM_KINDS}, got {self.transform!r}"
            )
        scale_ref = _check_positive_float(self.scale_ref, f"FeatureSpec({self.name!r}).scale_ref")
        object.__setattr__(self, "scale_ref", scale_ref)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "transform": self.transform,
            "scale_ref": self.scale_ref,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FeatureSpec:
        if not isinstance(payload, Mapping):
            raise ValueError("FeatureSpec payload must be a mapping")
        transform = payload.get("transform")
        if transform not in VALID_TRANSFORM_KINDS:
            raise ValueError(f"unknown transform kind {transform!r}")
        return cls(
            name=str(payload["name"]) if "name" in payload else "",
            transform=transform,
            scale_ref=payload.get("scale_ref", 1.0),
        )


@dataclass(frozen=True)
class NormalizerManifest:
    """Immutable fitted normalization parameters and audit metadata for all families."""

    schema: str
    family_specs: dict[str, tuple[FeatureSpec, ...]]
    center: dict[str, tuple[float, ...]]
    scale: dict[str, tuple[float, ...]]
    dead_mask: dict[str, tuple[bool, ...]]
    fit_worlds: tuple[int, ...] = ()
    clip_count_report: dict[str, int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.schema != NORMALIZER_SCHEMA:
            raise ValueError(
                f"NormalizerManifest.schema must be {NORMALIZER_SCHEMA!r}, got {self.schema!r}"
            )
        if not isinstance(self.family_specs, Mapping) or not self.family_specs:
            raise ValueError("NormalizerManifest.family_specs must be a non-empty mapping")

        specs_clean: dict[str, tuple[FeatureSpec, ...]] = {}
        center_clean: dict[str, tuple[float, ...]] = {}
        scale_clean: dict[str, tuple[float, ...]] = {}
        dead_clean: dict[str, tuple[bool, ...]] = {}
        raw_clips = {} if self.clip_count_report is None else self.clip_count_report
        clips_clean: dict[str, int] = {}

        expected_keys = set(self.family_specs)
        for field_name, mapping in (
            ("center", self.center),
            ("scale", self.scale),
            ("dead_mask", self.dead_mask),
        ):
            if not isinstance(mapping, Mapping) or set(mapping) != expected_keys:
                raise ValueError(
                    f"NormalizerManifest.{field_name} keys must match family_specs exactly"
                )
        if not isinstance(raw_clips, Mapping):
            raise ValueError("NormalizerManifest.clip_count_report must be a mapping")
        if raw_clips and set(raw_clips) != expected_keys:
            raise ValueError(
                "NormalizerManifest.clip_count_report keys must match family_specs exactly"
            )

        for fam in sorted(expected_keys):
            if not isinstance(fam, str) or not fam:
                raise ValueError("family name must be a non-empty string")
            spec_tuple = tuple(self.family_specs[fam])
            if not spec_tuple or any(not isinstance(s, FeatureSpec) for s in spec_tuple):
                raise ValueError(f"family {fam!r} must have at least one FeatureSpec")
            width = len(spec_tuple)
            if len({s.name for s in spec_tuple}) != width:
                raise ValueError(f"family {fam!r} has duplicate feature names")

            c_vals = tuple(
                _check_finite_float(v, f"center[{fam!r}][{i}]")
                for i, v in enumerate(self.center[fam])
            )
            s_vals = tuple(
                _check_positive_float(v, f"scale[{fam!r}][{i}]")
                for i, v in enumerate(self.scale[fam])
            )
            raw_dead = tuple(self.dead_mask[fam])
            if any(not isinstance(v, (bool, np.bool_)) for v in raw_dead):
                raise ValueError(f"dead_mask[{fam!r}] entries must be booleans")
            d_vals = tuple(bool(v) for v in raw_dead)
            if len(c_vals) != width or len(s_vals) != width or len(d_vals) != width:
                raise ValueError(f"family {fam!r} parameter widths must match {width}")

            clip_val = raw_clips.get(fam, 0)
            if isinstance(clip_val, bool) or not isinstance(clip_val, int) or clip_val < 0:
                raise ValueError(
                    f"clip_count_report[{fam!r}] must be a non-negative int, got {clip_val!r}"
                )

            specs_clean[fam] = spec_tuple
            center_clean[fam] = c_vals
            scale_clean[fam] = s_vals
            dead_clean[fam] = d_vals
            clips_clean[fam] = clip_val

        worlds_clean: list[int] = []
        for w in self.fit_worlds:
            if isinstance(w, bool) or not isinstance(w, (int, np.integer)):
                raise ValueError(f"fit_worlds entries must be integers, got {w!r}")
            worlds_clean.append(int(w))

        object.__setattr__(self, "family_specs", specs_clean)
        object.__setattr__(self, "center", center_clean)
        object.__setattr__(self, "scale", scale_clean)
        object.__setattr__(self, "dead_mask", dead_clean)
        object.__setattr__(self, "fit_worlds", tuple(worlds_clean))
        object.__setattr__(self, "clip_count_report", clips_clean)

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize manifest to a JSON-safe dictionary."""
        return {
            "schema": self.schema,
            "family_specs": {
                fam: [spec.to_dict() for spec in specs]
                for fam, specs in self.family_specs.items()
            },
            "center": {fam: list(vals) for fam, vals in self.center.items()},
            "scale": {fam: list(vals) for fam, vals in self.scale.items()},
            "dead_mask": {fam: list(vals) for fam, vals in self.dead_mask.items()},
            "fit_worlds": list(self.fit_worlds),
            "clip_count_report": dict(self.clip_count_report),
        }

    @classmethod
    def from_state_dict(cls, payload: Mapping[str, Any]) -> NormalizerManifest:
        """Deserialize and strictly validate a manifest state dict."""
        if not isinstance(payload, Mapping):
            raise ValueError("NormalizerManifest state_dict must be a mapping")
        required = {
            "schema",
            "family_specs",
            "center",
            "scale",
            "dead_mask",
            "fit_worlds",
            "clip_count_report",
        }
        missing = required - set(payload)
        if missing:
            raise ValueError(f"NormalizerManifest state_dict missing keys: {sorted(missing)}")
        raw_specs = payload["family_specs"]
        if not isinstance(raw_specs, Mapping):
            raise ValueError("NormalizerManifest.family_specs must be a mapping")
        family_specs = {
            str(fam): tuple(FeatureSpec.from_dict(item) for item in items)
            for fam, items in raw_specs.items()
        }
        raw_center = payload["center"]
        raw_scale = payload["scale"]
        raw_dead = payload["dead_mask"]
        raw_clips = payload["clip_count_report"]
        if not (
            isinstance(raw_center, Mapping)
            and isinstance(raw_scale, Mapping)
            and isinstance(raw_dead, Mapping)
            and isinstance(raw_clips, Mapping)
        ):
            raise ValueError("NormalizerManifest per-family parameter blocks must be mappings")
        return cls(
            schema=str(payload["schema"]),
            family_specs=family_specs,
            center={str(fam): tuple(vals) for fam, vals in raw_center.items()},
            scale={str(fam): tuple(vals) for fam, vals in raw_scale.items()},
            dead_mask={str(fam): tuple(vals) for fam, vals in raw_dead.items()},
            fit_worlds=tuple(payload["fit_worlds"]),
            clip_count_report={str(fam): val for fam, val in raw_clips.items()},
        )


def _to_numpy_float64(values: NDArray[Any] | torch.Tensor, name: str) -> NDArray[np.float64]:
    if isinstance(values, torch.Tensor):
        if values.dtype == torch.bool:
            raise TypeError(f"{name} must be numeric, not boolean")
        return values.detach().cpu().to(torch.float64).numpy()
    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must be a numeric array, got dtype {arr.dtype}")
    return arr.astype(np.float64, copy=False)


def _to_numpy_bool(present: NDArray[Any] | torch.Tensor, name: str) -> NDArray[np.bool_]:
    if isinstance(present, torch.Tensor):
        if present.dtype != torch.bool:
            raise TypeError(f"{name} present mask must have bool dtype, got {present.dtype}")
        return present.detach().cpu().numpy().astype(np.bool_, copy=False)
    arr = np.asarray(present)
    if arr.dtype != np.bool_:
        raise TypeError(f"{name} present mask must have bool dtype, got {arr.dtype}")
    return arr


def zero_dead_input_columns(
    linear_layer: nn.Linear,
    dead_mask: torch.Tensor | NDArray[Any] | Sequence[bool],
) -> int:
    """Zero ``linear_layer.weight[:, dead_mask]`` under ``torch.no_grad()``.

    Returns the number of input columns zeroed.
    """
    if not isinstance(linear_layer, nn.Linear):
        raise TypeError(f"expected torch.nn.Linear, got {type(linear_layer).__name__}")
    if isinstance(dead_mask, torch.Tensor):
        if dead_mask.dtype != torch.bool:
            raise TypeError(f"dead_mask must have bool dtype, got {dead_mask.dtype}")
        mask = dead_mask.to(device=linear_layer.weight.device)
    else:
        mask_np = np.asarray(dead_mask)
        if mask_np.dtype != np.bool_:
            raise TypeError(f"dead_mask must have bool dtype, got {mask_np.dtype}")
        mask = torch.as_tensor(mask_np, dtype=torch.bool, device=linear_layer.weight.device)
    if mask.ndim != 1:
        raise ValueError(f"dead_mask must be 1D, got shape {tuple(mask.shape)}")
    if mask.shape[0] != linear_layer.in_features:
        raise ValueError(
            f"dead_mask length {mask.shape[0]} does not match "
            f"linear_layer.in_features={linear_layer.in_features}"
        )
    count = int(mask.sum().item())
    if count > 0:
        with torch.no_grad():
            linear_layer.weight[:, mask] = 0.0
    return count


class R6FeatureNormalizer:
    """Physical-scale observation normalizer with dead-column zeroing and rail audit."""

    def __init__(self, manifest: NormalizerManifest) -> None:
        if not isinstance(manifest, NormalizerManifest):
            raise TypeError("manifest must be a NormalizerManifest")
        self._manifest = manifest
        self._center_t: dict[str, torch.Tensor] = {}
        self._scale_t: dict[str, torch.Tensor] = {}
        self._dead_t: dict[str, torch.Tensor] = {}
        self._symlog_mask_t: dict[str, torch.Tensor] = {}
        self._log1p_mask_t: dict[str, torch.Tensor] = {}

        for fam, specs in manifest.family_specs.items():
            self._center_t[fam] = torch.tensor(manifest.center[fam], dtype=torch.float64)
            self._scale_t[fam] = torch.tensor(manifest.scale[fam], dtype=torch.float64)
            self._dead_t[fam] = torch.tensor(manifest.dead_mask[fam], dtype=torch.bool)
            self._symlog_mask_t[fam] = torch.tensor(
                [s.transform == "symlog" for s in specs], dtype=torch.bool
            )
            self._log1p_mask_t[fam] = torch.tensor(
                [s.transform == "log1p" for s in specs], dtype=torch.bool
            )

    @property
    def manifest(self) -> NormalizerManifest:
        return self._manifest

    def dead_mask_tensor(
        self,
        family: str,
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Return the boolean dead-column mask tensor ``[F]`` for ``family``."""
        if family not in self._dead_t:
            raise KeyError(f"unknown normalizer family {family!r}")
        mask = self._dead_t[family]
        return mask.to(device=device) if device is not None else mask.clone()

    @classmethod
    def fit(
        cls,
        family_specs: Mapping[str, Sequence[FeatureSpec]],
        family_arrays: Mapping[str, NDArray[Any] | torch.Tensor],
        *,
        family_present: Mapping[str, NDArray[Any] | torch.Tensor] | None = None,
        fit_worlds: Sequence[int] = (),
    ) -> R6FeatureNormalizer:
        """Fit per-family physical-scale parameters and dead masks on TRAIN arrays."""
        if not family_specs:
            raise ValueError("family_specs must be non-empty")
        if set(family_arrays) != set(family_specs):
            raise ValueError(
                f"family_arrays keys {sorted(family_arrays)} must match "
                f"family_specs keys {sorted(family_specs)}"
            )
        if family_present is not None:
            extra_present = set(family_present) - set(family_specs)
            if extra_present:
                raise ValueError(f"unexpected families in family_present: {sorted(extra_present)}")

        specs_map: dict[str, tuple[FeatureSpec, ...]] = {}
        center_map: dict[str, tuple[float, ...]] = {}
        scale_map: dict[str, tuple[float, ...]] = {}
        dead_map: dict[str, tuple[bool, ...]] = {}

        for fam in sorted(family_specs):
            specs = tuple(family_specs[fam])
            if not specs:
                raise ValueError(f"family {fam!r} must have at least one FeatureSpec")
            arr = _to_numpy_float64(family_arrays[fam], f"family_arrays[{fam!r}]")
            if arr.ndim < 1 or arr.shape[-1] != len(specs):
                raise ValueError(
                    f"family {fam!r} trailing width {arr.shape[-1] if arr.ndim >= 1 else None} "
                    f"does not match {len(specs)} FeatureSpecs"
                )
            leading_shape = arr.shape[:-1]
            if family_present is not None and fam in family_present:
                mask = _to_numpy_bool(family_present[fam], f"family_present[{fam!r}]")
                if mask.shape != leading_shape:
                    raise ValueError(
                        f"family {fam!r} present mask shape {mask.shape} != {leading_shape}"
                    )
            else:
                mask = np.ones(leading_shape, dtype=np.bool_)

            flat_vals = arr.reshape(-1, len(specs))
            flat_mask = mask.reshape(-1)
            present_rows = flat_vals[flat_mask]
            if present_rows.size > 0 and not np.isfinite(present_rows).all():
                raise ValueError(f"family {fam!r} contains non-finite values on present rows")

            centers: list[float] = []
            scales: list[float] = []
            dead_flags: list[bool] = []
            for idx, spec in enumerate(specs):
                if present_rows.shape[0] == 0:
                    centers.append(0.0)
                    scales.append(spec.scale_ref if spec.transform == "log1p" else 1.0)
                    dead_flags.append(True)
                    continue

                col = present_rows[:, idx]
                mean_raw = float(np.mean(col))
                std_raw = float(np.std(col))
                is_dead = std_raw <= DEAD_STD_REL_TOL * max(1.0, abs(mean_raw))

                if spec.transform in _PASSTHROUGH_TRANSFORMS:
                    centers.append(0.0)
                    scales.append(1.0)
                    dead_flags.append(is_dead)
                elif spec.transform == "log1p":
                    scaled = np.log1p(np.maximum(col, 0.0) / spec.scale_ref)
                    mean_t = float(np.mean(scaled))
                    std_t = float(np.std(scaled))
                    is_dead_t = is_dead or (std_t <= DEAD_STD_REL_TOL * max(1.0, abs(mean_t)))
                    centers.append(0.0)
                    scales.append(spec.scale_ref)
                    dead_flags.append(is_dead_t)
                elif spec.transform == "symlog":
                    if is_dead:
                        centers.append(float(np.median(col)))
                        scales.append(max(spec.scale_ref, MIN_SCALE_FLOOR))
                        dead_flags.append(True)
                    else:
                        q25, med, q75 = np.percentile(col, [25.0, 50.0, 75.0])
                        iqr_scale = float((q75 - q25) / _IQR_TO_STD)
                        robust_scale = iqr_scale if iqr_scale > MIN_SCALE_FLOOR else std_raw
                        centers.append(float(med))
                        scales.append(max(robust_scale, MIN_SCALE_FLOOR))
                        dead_flags.append(False)
                else:  # pragma: no cover - guarded by FeatureSpec
                    raise ValueError(f"unsupported transform {spec.transform!r}")

            specs_map[fam] = specs
            center_map[fam] = tuple(centers)
            scale_map[fam] = tuple(scales)
            dead_map[fam] = tuple(dead_flags)

        provisional_manifest = NormalizerManifest(
            schema=NORMALIZER_SCHEMA,
            family_specs=specs_map,
            center=center_map,
            scale=scale_map,
            dead_mask=dead_map,
            fit_worlds=tuple(fit_worlds),
            clip_count_report={fam: 0 for fam in specs_map},
        )
        provisional = cls(provisional_manifest)

        clip_counts: dict[str, int] = {}
        for fam in sorted(specs_map):
            present = None if family_present is None else family_present.get(fam)
            _, clip_count = provisional.transform_family(fam, family_arrays[fam], present=present)
            clip_counts[fam] = clip_count

        final_manifest = NormalizerManifest(
            schema=NORMALIZER_SCHEMA,
            family_specs=specs_map,
            center=center_map,
            scale=scale_map,
            dead_mask=dead_map,
            fit_worlds=tuple(fit_worlds),
            clip_count_report=clip_counts,
        )
        return cls(final_manifest)

    def transform_family(
        self,
        family: str,
        values: NDArray[Any] | torch.Tensor,
        *,
        present: NDArray[Any] | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Normalize one entity family to float32 and return ``(tensor, clamp_count)``.

        Absent rows (``present == False``) and dead columns (``dead_mask == True``)
        always emit exact ``0.0``.
        """
        if family not in self._manifest.family_specs:
            raise KeyError(f"unknown normalizer family {family!r}")
        specs = self._manifest.family_specs[family]
        width = len(specs)

        if isinstance(values, torch.Tensor):
            if values.dtype == torch.bool:
                raise TypeError(f"family {family!r} values must be numeric, not boolean")
            device = values.device
            raw_t = values.to(dtype=torch.float64)
        else:
            arr = _to_numpy_float64(values, f"values[{family!r}]")
            device = torch.device("cpu")
            raw_t = torch.as_tensor(arr, dtype=torch.float64, device=device)

        if raw_t.ndim < 1 or raw_t.shape[-1] != width:
            raise ValueError(
                f"family {family!r} trailing width {raw_t.shape[-1] if raw_t.ndim >= 1 else None} "
                f"does not match expected width {width}"
            )

        leading_shape = raw_t.shape[:-1]
        if present is None:
            present_t = torch.ones(leading_shape, dtype=torch.bool, device=device)
        elif isinstance(present, torch.Tensor):
            if present.dtype != torch.bool:
                raise TypeError(f"family {family!r} present mask must have bool dtype")
            present_t = present.to(device=device)
        else:
            present_np = _to_numpy_bool(present, f"present[{family!r}]")
            present_t = torch.as_tensor(present_np, dtype=torch.bool, device=device)

        if present_t.shape != leading_shape:
            raise ValueError(
                f"family {family!r} present shape {tuple(present_t.shape)} != {leading_shape}"
            )

        present_exp = present_t.unsqueeze(-1)
        # Validate finiteness strictly on present rows, then zero absent rows before arithmetic
        # so NaN/Inf padding in absent slots can never poison downstream operations.
        if bool(present_t.any().item()) and not bool(
            torch.isfinite(raw_t[present_t]).all().item()
        ):
            raise ValueError(f"family {family!r} contains non-finite values on present rows")
        safe_x = torch.where(present_exp, raw_t, torch.zeros_like(raw_t))

        center_t = self._center_t[family].to(device=device)
        scale_t = self._scale_t[family].to(device=device)
        dead_t = self._dead_t[family].to(device=device)
        symlog_mask = self._symlog_mask_t[family].to(device=device)
        log1p_mask = self._log1p_mask_t[family].to(device=device)

        out = safe_x.clone()
        clamped_mask = torch.zeros_like(safe_x, dtype=torch.bool)

        if bool(symlog_mask.any().item()):
            sym_vals = symlog((safe_x - center_t) / scale_t)
            sym_clamped = torch.clamp(sym_vals, -SYMLOG_SAFETY_CLAMP, SYMLOG_SAFETY_CLAMP)
            sym_hit = torch.abs(sym_vals) > SYMLOG_SAFETY_CLAMP
            out = torch.where(symlog_mask, sym_clamped, out)
            clamped_mask = clamped_mask | (symlog_mask & sym_hit)

        if bool(log1p_mask.any().item()):
            log_vals = torch.log1p(torch.clamp_min(safe_x, 0.0) / scale_t)
            log_clamped = torch.clamp(log_vals, -SYMLOG_SAFETY_CLAMP, SYMLOG_SAFETY_CLAMP)
            log_hit = torch.abs(log_vals) > SYMLOG_SAFETY_CLAMP
            out = torch.where(log1p_mask, log_clamped, out)
            clamped_mask = clamped_mask | (log1p_mask & log_hit)

        active_cell_mask = present_exp & (~dead_t)
        clip_count = int((clamped_mask & active_cell_mask).sum().item())

        out = torch.where(active_cell_mask, out, torch.zeros_like(out))
        out_f32 = out.to(dtype=torch.float32)
        # Canonicalize -0.0 to +0.0 for deterministic downstream checks.
        out_f32 = torch.where(out_f32 == 0.0, torch.zeros_like(out_f32), out_f32)
        return out_f32, clip_count

    def audit_rail_clipping(
        self,
        family_arrays: Mapping[str, NDArray[Any] | torch.Tensor],
        *,
        family_present: Mapping[str, NDArray[Any] | torch.Tensor] | None = None,
    ) -> dict[str, float]:
        """Compute per-family fraction of present values hitting ``+-SYMLOG_SAFETY_CLAMP``.

        Returns values in ``[0.0, 1.0]`` (0.0 means 0.0% rail clipping for the P0 gate).
        """
        report: dict[str, float] = {}
        for fam in sorted(family_arrays):
            if fam not in self._manifest.family_specs:
                raise KeyError(f"unknown normalizer family {fam!r}")
            values = family_arrays[fam]
            present = None if family_present is None else family_present.get(fam)
            normed, clip_count = self.transform_family(fam, values, present=present)
            width = len(self._manifest.family_specs[fam])
            if present is None:
                present_rows = int(normed.numel() // width) if width > 0 else 0
            elif isinstance(present, torch.Tensor):
                present_rows = int(present.to(torch.bool).sum().item())
            else:
                present_rows = int(_to_numpy_bool(present, f"present[{fam!r}]").sum())
            total_present = present_rows * width
            report[fam] = 0.0 if total_present == 0 else float(clip_count) / float(total_present)
        return report

    zero_dead_input_columns = staticmethod(zero_dead_input_columns)

    def to_state_dict(self) -> dict[str, Any]:
        return self._manifest.to_state_dict()

    @classmethod
    def from_state_dict(cls, payload: Mapping[str, Any]) -> R6FeatureNormalizer:
        return cls(NormalizerManifest.from_state_dict(payload))


__all__ = [
    "DEAD_STD_REL_TOL",
    "MIN_SCALE_FLOOR",
    "NORMALIZER_SCHEMA",
    "SYMLOG_SAFETY_CLAMP",
    "VALID_TRANSFORM_KINDS",
    "FeatureSpec",
    "NormalizerManifest",
    "R6FeatureNormalizer",
    "TransformKind",
    "symexp",
    "symlog",
    "zero_dead_input_columns",
]
