"""Contiguous trajectory shards, CSR activity packing, and R2D2 chunk sampling for Round 6.

Implements the ``model9-r6-trajectory-shard-v1`` immutable on-disk shard format
(``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md`` §7.2, ``IF-6``):

- One immutable directory per shard containing ``episodes.npy`` (contiguous
  episode index with exact ``EPISODE_INDEX_DTYPE``), ``step__<col>.npy`` (all 15
  mandatory step arrays plus any extra step columns), optional
  ``payload__<name>.npy`` arrays, optional CSR-packed local activities
  (``csr__act_{indptr,role_idx,act_id,features}.npy``), and ``meta.json`` written
  last with a SHA-256 payload manifest.
- Memory-mapped copy-on-write shard reading via
  :func:`anthropocene_rl.autonomous_v7.labor_teacher_data.load_shard_array` with
  world-partition, diagnostic-posture, and confirmation-seed guards enforced
  across both ``meta.json`` and ``episodes.npy``.
- Contiguous sequence chunk sampling (:class:`SequenceChunkSampler`) supporting
  both full-episode mode (``ep_len <= max_full_episode_len``) and R2D2 burn-in
  tiling (``ep_len > max_full_episode_len``) where every timestep ``0..ep_len-1``
  is trained exactly once, burn-in prefixes remain contiguous with
  ``burn_in_mask=True`` and ``loss_valid_*=False``, and mid-episode dormant or
  invalid rows are never dropped.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from anthropocene_rl.autonomous_v7.labor_teacher_data import (
    load_shard_array,
    raise_open_file_limit,
)
from anthropocene_rl.autonomous_v7.labor_worlds import (
    refuse_diagnostic_posture,
    require_training_record,
    require_training_worlds,
)
from anthropocene_rl.autonomous_v7.protocol import scan as _raw_scan
from anthropocene_rl.autonomous_v7.provenance import (
    ProvenanceError,
    checkpoint_hash,
    digest,
)

# protocol.scan is untyped in frozen autonomous_v7; bind a typed alias for mypy --strict.
_scan: Final[Callable[[Any, str], None]] = cast(Callable[[Any, str], None], _raw_scan)

TRAJECTORY_SHARD_SCHEMA: Final[str] = "model9-r6-trajectory-shard-v1"

SOURCE_TEACHER: Final[int] = 0
SOURCE_DAGGER: Final[int] = 1
SOURCE_SEARCH: Final[int] = 2
SOURCE_CONTINUATION: Final[int] = 3
SOURCE_PPO: Final[int] = 4
SOURCE_WPB: Final[int] = 5

VALID_SOURCE_TYPES: Final[frozenset[int]] = frozenset(
    {
        SOURCE_TEACHER,
        SOURCE_DAGGER,
        SOURCE_SEARCH,
        SOURCE_CONTINUATION,
        SOURCE_PPO,
        SOURCE_WPB,
    }
)

EPISODE_INDEX_DTYPE: Final[np.dtype[Any]] = np.dtype(
    [
        ("ep_start", "<i8"),
        ("ep_len", "<i4"),
        ("world_seed", "<i8"),
        ("camp_id", "<i4"),
        ("parent_camp_id", "<i4"),
        ("branch_id_hash", "<u8"),
        ("parent_branch_id_hash", "<u8"),
        ("fork_decision_idx", "<i4"),
        ("source_type", "<i1"),
        ("continuation_policy_id", "<i2"),
        ("background_policy_id", "<i2"),
        ("split_world_id", "<i8"),
    ]
)

MANDATORY_STEP_COLUMNS: Final[tuple[str, ...]] = (
    "turn_idx",
    "decision_idx",
    "dt_prev_years",
    "dt_next_years",
    "season",
    "season_phase",
    "world_days",
    "cumulative_episode_years",
    "episode_start",
    "terminated",
    "horizon_truncated",
    "is_retry",
    "is_dormant",
    "loss_valid_actor",
    "loss_valid_critic",
)

_MANDATORY_BOOL_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "episode_start",
        "terminated",
        "horizon_truncated",
        "is_retry",
        "is_dormant",
        "loss_valid_actor",
        "loss_valid_critic",
    }
)
_MANDATORY_INT_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "turn_idx",
        "decision_idx",
        "season",
    }
)
_MANDATORY_FLOAT_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "dt_prev_years",
        "dt_next_years",
        "season_phase",
        "world_days",
        "cumulative_episode_years",
    }
)

ARRAY_NAME: Final[re.Pattern[str]] = re.compile(r"[a-z][a-z0-9_]*")

_STEP_PREFIX: Final[str] = "step__"
_PAYLOAD_PREFIX: Final[str] = "payload__"
_EPISODES_FILENAME: Final[str] = "episodes.npy"
_CSR_INDPTR_FILENAME: Final[str] = "csr__act_indptr.npy"
_CSR_ROLE_IDX_FILENAME: Final[str] = "csr__act_role_idx.npy"
_CSR_ACT_ID_FILENAME: Final[str] = "csr__act_act_id.npy"
_CSR_FEATURES_FILENAME: Final[str] = "csr__act_features.npy"
_CSR_FILENAMES: Final[frozenset[str]] = frozenset(
    {
        _CSR_INDPTR_FILENAME,
        _CSR_ROLE_IDX_FILENAME,
        _CSR_ACT_ID_FILENAME,
        _CSR_FEATURES_FILENAME,
    }
)

DEFAULT_NUM_ROLES: Final[int] = 14
DEFAULT_NUM_ACTIVITIES: Final[int] = 32
DEFAULT_MAX_FULL_EPISODE_LEN: Final[int] = 64
DEFAULT_TRAIN_LEN: Final[int] = 32
DEFAULT_BURN_IN_LEN: Final[int] = 8

_META_WORLD_SINGLE_KEYS: Final[tuple[str, ...]] = ("world_seed", "split_world_id", "world")
_META_WORLD_LIST_KEYS: Final[tuple[str, ...]] = ("world_seeds", "split_world_ids", "worlds")
_META_NESTED_KEYS: Final[tuple[str, ...]] = ("options", "source", "source_record", "metadata")


def _is_int_like(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_array_name(name: str, kind: str) -> None:
    if not isinstance(name, str) or not ARRAY_NAME.fullmatch(name):
        raise ProvenanceError(f"invalid r6 {kind} array name {name!r}")


def _refuse_object_array(array: Any, label: str) -> NDArray[Any]:
    if not isinstance(array, np.ndarray):
        raise ProvenanceError(f"{label} must be a numpy ndarray, got {type(array).__name__}")
    if array.dtype.hasobject:
        raise ProvenanceError(f"{label} uses forbidden object dtype {array.dtype!r}")
    return array


def _safe_load_shard_array(path: Path) -> NDArray[Any]:
    try:
        array: NDArray[Any] = load_shard_array(path)
    except (ValueError, OSError) as error:
        raise ProvenanceError(f"failed to load r6 shard array {path.name}: {error}") from error
    if array.dtype.hasobject:
        raise ProvenanceError(f"r6 shard array {path.name} uses forbidden object dtype")
    return array


def _payload_manifest(directory: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in sorted(directory.glob("*.npy")):
        array = _safe_load_shard_array(path)
        out[path.name] = {
            "sha256": checkpoint_hash(path),
            "dtype": array.dtype.str,
            "shape": list(array.shape),
        }
    return out


# ---------------------------------------------------------------------------
# CSR Activity Packing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CsrActivityArrays:
    """CSR-packed local activity observations storing only present ``(role, act)`` entries."""

    indptr: NDArray[np.int64]
    role_idx: NDArray[np.uint8]
    act_id: NDArray[np.uint8]
    features: NDArray[np.float32]

    def __post_init__(self) -> None:
        self.validate()

    def validate(self, expected_steps: int | None = None) -> None:
        """Validate CSR shapes, dtypes, and non-decreasing pointer invariants."""
        indptr = _refuse_object_array(self.indptr, "csr.indptr")
        role_idx = _refuse_object_array(self.role_idx, "csr.role_idx")
        act_id = _refuse_object_array(self.act_id, "csr.act_id")
        features = _refuse_object_array(self.features, "csr.features")

        if indptr.ndim != 1 or indptr.shape[0] < 1 or indptr.dtype != np.dtype(np.int64):
            raise ValueError(
                f"csr.indptr must be 1D int64 with len >= 1, got {indptr.shape} {indptr.dtype}"
            )
        if int(indptr[0]) != 0:
            raise ValueError(f"csr.indptr must start at 0, got {int(indptr[0])}")
        if indptr.shape[0] > 1 and not bool(np.all(indptr[1:] >= indptr[:-1])):
            raise ValueError("csr.indptr must be monotonically non-decreasing")

        nnz = int(indptr[-1])
        if role_idx.ndim != 1 or role_idx.shape != (nnz,) or role_idx.dtype != np.dtype(np.uint8):
            raise ValueError(
                f"csr.role_idx must be uint8 ({nnz},), got {role_idx.shape} {role_idx.dtype}"
            )
        if act_id.ndim != 1 or act_id.shape != (nnz,) or act_id.dtype != np.dtype(np.uint8):
            raise ValueError(
                f"csr.act_id must be uint8 ({nnz},), got {act_id.shape} {act_id.dtype}"
            )
        if (
            features.ndim != 2
            or features.shape[0] != nnz
            or features.dtype != np.dtype(np.float32)
        ):
            raise ValueError(
                f"csr.features must be 2D float32 ({nnz}, F), got {features.shape} {features.dtype}"
            )
        if expected_steps is not None and self.num_steps != expected_steps:
            raise ValueError(
                f"csr step count {self.num_steps} does not match expected {expected_steps}"
            )

    @property
    def num_steps(self) -> int:
        return int(self.indptr.shape[0] - 1)

    @property
    def nnz(self) -> int:
        return int(self.role_idx.shape[0])

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[1])

    @property
    def nbytes(self) -> int:
        return int(
            self.indptr.nbytes
            + self.role_idx.nbytes
            + self.act_id.nbytes
            + self.features.nbytes
        )


def pack_activities_csr(
    features: NDArray[Any],
    present: NDArray[Any],
) -> CsrActivityArrays:
    """Pack dense ``[N, R, A, F]`` activity features and bool ``[N, R, A]`` mask into CSR."""
    feats = _refuse_object_array(features, "features")
    mask = _refuse_object_array(present, "present")

    if feats.ndim != 4:
        raise ValueError(f"features must be 4D [N, R, A, F], got shape {feats.shape}")
    if mask.ndim != 3:
        raise ValueError(f"present must be 3D [N, R, A], got shape {mask.shape}")
    if feats.shape[:3] != mask.shape:
        raise ValueError(
            f"features leading shape {feats.shape[:3]} does not match present shape {mask.shape}"
        )
    if mask.dtype != np.dtype(np.bool_):
        raise ValueError(f"present must have bool dtype, got {mask.dtype}")
    if feats.dtype == np.dtype(np.bool_) or not np.issubdtype(feats.dtype, np.number):
        raise ValueError(f"features must have numeric dtype, got {feats.dtype}")

    num_steps, num_roles, num_activities, feat_dim = feats.shape
    if num_roles <= 0 or num_roles > 255:
        raise ValueError(f"num_roles must be in 1..255 for uint8 CSR packing, got {num_roles}")
    if num_activities <= 0 or num_activities > 255:
        raise ValueError(
            f"num_activities must be in 1..255 for uint8 CSR packing, got {num_activities}"
        )

    counts = mask.sum(axis=(1, 2), dtype=np.int64)
    indptr = np.empty(num_steps + 1, dtype=np.int64)
    indptr[0] = 0
    if num_steps > 0:
        np.cumsum(counts, out=indptr[1:])

    step_idx, role_idx, act_id = np.nonzero(mask)
    packed_role = np.ascontiguousarray(role_idx, dtype=np.uint8)
    packed_act = np.ascontiguousarray(act_id, dtype=np.uint8)
    packed_features = np.ascontiguousarray(
        feats[step_idx, role_idx, act_id], dtype=np.float32
    ).reshape(-1, feat_dim)

    return CsrActivityArrays(
        indptr=indptr,
        role_idx=packed_role,
        act_id=packed_act,
        features=packed_features,
    )


def unpack_activities_csr(
    csr: CsrActivityArrays,
    start: int,
    stop: int,
    *,
    num_roles: int = DEFAULT_NUM_ROLES,
    num_activities: int = DEFAULT_NUM_ACTIVITIES,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Losslessly unpack CSR slice ``[start, stop)`` into ``[T, R, A, F]`` and ``[T, R, A]``."""
    if not _is_int_like(start) or not _is_int_like(stop):
        raise ValueError("start and stop must be integers")
    start_i = int(start)
    stop_i = int(stop)
    if start_i < 0 or stop_i < start_i or stop_i > csr.num_steps:
        raise ValueError(
            f"CSR slice [{start_i}, {stop_i}) out of bounds for num_steps={csr.num_steps}"
        )
    if not _is_int_like(num_roles) or num_roles <= 0 or num_roles > 255:
        raise ValueError(f"num_roles must be in 1..255, got {num_roles}")
    if not _is_int_like(num_activities) or num_activities <= 0 or num_activities > 255:
        raise ValueError(f"num_activities must be in 1..255, got {num_activities}")

    t_len = stop_i - start_i
    out_features = np.zeros(
        (t_len, int(num_roles), int(num_activities), csr.feature_dim), dtype=np.float32
    )
    out_present = np.zeros((t_len, int(num_roles), int(num_activities)), dtype=np.bool_)
    if t_len == 0:
        return out_features, out_present

    ptr_slice = np.asarray(csr.indptr[start_i : stop_i + 1], dtype=np.int64)
    lo = int(ptr_slice[0])
    hi = int(ptr_slice[-1])
    if hi > lo:
        counts = np.diff(ptr_slice)
        local_t = np.repeat(np.arange(t_len, dtype=np.int64), counts)
        roles = np.asarray(csr.role_idx[lo:hi], dtype=np.uint8)
        acts = np.asarray(csr.act_id[lo:hi], dtype=np.uint8)
        if int(roles.max()) >= int(num_roles):
            raise ValueError(
                f"CSR role_idx {int(roles.max())} exceeds num_roles={num_roles}"
            )
        if int(acts.max()) >= int(num_activities):
            raise ValueError(
                f"CSR act_id {int(acts.max())} exceeds num_activities={num_activities}"
            )
        out_present[local_t, roles, acts] = True
        if int(out_present.sum(dtype=np.int64)) != (hi - lo):
            raise ValueError("duplicate (step, role, activity) entry in CSR activities")
        out_features[local_t, roles, acts] = csr.features[lo:hi]
    return out_features, out_present


# ---------------------------------------------------------------------------
# Shard Validation, Writer, and Mmap Reader
# ---------------------------------------------------------------------------


def _validate_episodes(episodes: Any) -> int:
    arr = _refuse_object_array(episodes, "episodes")
    if arr.dtype != EPISODE_INDEX_DTYPE:
        raise ProvenanceError(
            f"episodes must have exact EPISODE_INDEX_DTYPE, got {arr.dtype!r}"
        )
    if arr.ndim != 1 or len(arr) == 0:
        raise ProvenanceError("episodes must be a non-empty 1D structured array")

    ep_starts = np.asarray(arr["ep_start"], dtype=np.int64)
    ep_lens = np.asarray(arr["ep_len"], dtype=np.int64)
    if bool(np.any(ep_lens <= 0)):
        raise ProvenanceError("all episodes must have strictly positive ep_len")
    if int(ep_starts[0]) != 0:
        raise ProvenanceError(f"first episode must start at 0, got {int(ep_starts[0])}")
    if len(arr) > 1 and not np.array_equal(ep_starts[1:], ep_starts[:-1] + ep_lens[:-1]):
        raise ProvenanceError(
            "episodes must contiguously cover [0, N) with ep_start[i+1] == ep_start[i] + ep_len[i]"
        )

    source_types = np.asarray(arr["source_type"], dtype=np.int64)
    if bool(np.any((source_types < SOURCE_TEACHER) | (source_types > SOURCE_WPB))):
        raise ProvenanceError("episode source_type must be in 0..5")

    return int(ep_lens.sum(dtype=np.int64))


def _validate_step_arrays(
    step_arrays: Mapping[str, NDArray[Any]],
    episodes: NDArray[Any],
    total_steps: int,
) -> None:
    if not isinstance(step_arrays, Mapping):
        raise ProvenanceError("step_arrays must be a mapping")
    missing = [col for col in MANDATORY_STEP_COLUMNS if col not in step_arrays]
    if missing:
        raise ProvenanceError(f"missing mandatory step columns: {missing}")

    for col, raw_arr in step_arrays.items():
        _validate_array_name(col, "step")
        arr = _refuse_object_array(raw_arr, f"step_arrays[{col!r}]")
        if arr.ndim < 1 or int(arr.shape[0]) != total_steps:
            raise ProvenanceError(
                f"step column {col!r} length mismatch: expected leading dim {total_steps}, "
                f"got shape {arr.shape}"
            )
        if col in MANDATORY_STEP_COLUMNS and arr.ndim != 1:
            raise ProvenanceError(
                f"mandatory step column {col!r} must be 1D ({total_steps},), got {arr.shape}"
            )
        if col in _MANDATORY_BOOL_COLUMNS and arr.dtype != np.dtype(np.bool_):
            raise ProvenanceError(
                f"mandatory step column {col!r} must have bool dtype, got {arr.dtype}"
            )
        if col in _MANDATORY_INT_COLUMNS and (
            arr.dtype == np.dtype(np.bool_) or not np.issubdtype(arr.dtype, np.integer)
        ):
            raise ProvenanceError(
                f"mandatory step column {col!r} must have integer dtype, got {arr.dtype}"
            )
        if col in _MANDATORY_FLOAT_COLUMNS:
            if arr.dtype == np.dtype(np.bool_) or not np.issubdtype(arr.dtype, np.number):
                raise ProvenanceError(
                    f"mandatory step column {col!r} must have numeric dtype, got {arr.dtype}"
                )
            if not bool(np.all(np.isfinite(arr))):
                raise ProvenanceError(f"mandatory step column {col!r} contains non-finite values")

    dt_prev = step_arrays["dt_prev_years"]
    dt_next = step_arrays["dt_next_years"]
    if bool(np.any(dt_prev < 0)):
        raise ProvenanceError("dt_prev_years must be non-negative")
    if bool(np.any(dt_next < 0)):
        raise ProvenanceError("dt_next_years must be non-negative")

    ep_starts = np.asarray(episodes["ep_start"], dtype=np.int64)
    episode_start = np.asarray(step_arrays["episode_start"], dtype=np.bool_)
    if not bool(np.all(episode_start[ep_starts])):
        raise ProvenanceError("episode_start must be True at every ep_start index")
    if int(episode_start.sum(dtype=np.int64)) != len(ep_starts):
        raise ProvenanceError(
            "episode_start must be False for all interior steps ep_start+1..ep_start+ep_len-1 "
            "(spliced episodes are forbidden)"
        )

    if total_steps > 1:
        decision_idx = np.asarray(step_arrays["decision_idx"])
        same_episode = ~episode_start[1:]
        if bool(np.any(same_episode & (decision_idx[1:] < decision_idx[:-1]))):
            raise ProvenanceError("decision_idx must be non-decreasing within every episode")


def _validate_payload_arrays(
    payload_arrays: Mapping[str, NDArray[Any]],
    total_steps: int,
) -> None:
    if not isinstance(payload_arrays, Mapping):
        raise ProvenanceError("payload_arrays must be a mapping")
    for name, raw_arr in payload_arrays.items():
        _validate_array_name(name, "payload")
        arr = _refuse_object_array(raw_arr, f"payload_arrays[{name!r}]")
        if arr.ndim < 1 or int(arr.shape[0]) != total_steps:
            raise ProvenanceError(
                f"payload array {name!r} length mismatch: expected leading dim {total_steps}, "
                f"got shape {arr.shape}"
            )


def _extract_meta_world_ids(meta: Mapping[str, Any]) -> list[int]:
    worlds: list[int] = []

    def visit(record: Mapping[str, Any]) -> None:
        for key in _META_WORLD_SINGLE_KEYS:
            value = record.get(key)
            if value is not None:
                if not _is_int_like(value):
                    raise ProvenanceError(f"invalid world id in meta[{key!r}]: {value!r}")
                worlds.append(int(value))
        for key in _META_WORLD_LIST_KEYS:
            items = record.get(key)
            if items is not None:
                if not isinstance(items, (list, tuple)):
                    raise ProvenanceError(f"invalid world list in meta[{key!r}]: {items!r}")
                for item in items:
                    if not _is_int_like(item):
                        raise ProvenanceError(f"invalid world id in meta[{key!r}]: {item!r}")
                    worlds.append(int(item))
        for nested_key in _META_NESTED_KEYS:
            nested = record.get(nested_key)
            if isinstance(nested, Mapping):
                visit(nested)

    visit(meta)
    return worlds


def _scan_episode_worlds(episodes: NDArray[Any], context: str) -> None:
    world_seeds = [int(x) for x in np.unique(episodes["world_seed"]).tolist()]
    split_worlds = [int(x) for x in np.unique(episodes["split_world_id"]).tolist()]
    _scan({"world_seeds": world_seeds, "split_world_seeds": split_worlds}, context)


def write_trajectory_shard(
    directory: Path | str,
    *,
    episodes: NDArray[Any],
    step_arrays: Mapping[str, NDArray[Any]],
    payload_arrays: Mapping[str, NDArray[Any]] | None = None,
    csr_activities: CsrActivityArrays | None = None,
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Write an immutable ``model9-r6-trajectory-shard-v1`` shard directory (``meta.json`` last)."""
    shard_dir = Path(directory)
    if shard_dir.exists():
        raise ProvenanceError(f"r6 trajectory shard already exists (no overwrite): {shard_dir}")
    if not isinstance(meta, Mapping):
        raise ProvenanceError("meta must be a mapping")
    if "schema" in meta and meta["schema"] != TRAJECTORY_SHARD_SCHEMA:
        raise ProvenanceError(
            f"meta schema {meta['schema']!r} != expected {TRAJECTORY_SHARD_SCHEMA!r}"
        )

    meta_copy: dict[str, Any] = dict(meta)
    _scan(meta_copy, f"r6 trajectory shard meta ({shard_dir})")
    try:
        json.dumps(meta_copy, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ProvenanceError(f"meta is not strict JSON-serializable: {error}") from error

    total_steps = _validate_episodes(episodes)
    _scan_episode_worlds(episodes, f"r6 trajectory shard episodes ({shard_dir})")
    _validate_step_arrays(step_arrays, episodes, total_steps)
    if payload_arrays is not None:
        _validate_payload_arrays(payload_arrays, total_steps)
    if csr_activities is not None:
        if not isinstance(csr_activities, CsrActivityArrays):
            raise ProvenanceError(
                f"csr_activities must be CsrActivityArrays, got {type(csr_activities).__name__}"
            )
        try:
            csr_activities.validate(expected_steps=total_steps)
        except ValueError as error:
            raise ProvenanceError(str(error)) from error

    shard_dir.mkdir(parents=True)
    np.save(shard_dir / _EPISODES_FILENAME, episodes, allow_pickle=False)
    for col, arr in sorted(step_arrays.items()):
        np.save(shard_dir / f"{_STEP_PREFIX}{col}.npy", arr, allow_pickle=False)
    if payload_arrays is not None:
        for name, arr in sorted(payload_arrays.items()):
            np.save(shard_dir / f"{_PAYLOAD_PREFIX}{name}.npy", arr, allow_pickle=False)
    if csr_activities is not None:
        np.save(shard_dir / _CSR_INDPTR_FILENAME, csr_activities.indptr, allow_pickle=False)
        np.save(shard_dir / _CSR_ROLE_IDX_FILENAME, csr_activities.role_idx, allow_pickle=False)
        np.save(shard_dir / _CSR_ACT_ID_FILENAME, csr_activities.act_id, allow_pickle=False)
        np.save(shard_dir / _CSR_FEATURES_FILENAME, csr_activities.features, allow_pickle=False)

    payload = _payload_manifest(shard_dir)
    record: dict[str, Any] = dict(meta_copy)
    record["schema"] = TRAJECTORY_SHARD_SCHEMA
    record["num_episodes"] = len(episodes)
    record["num_steps"] = total_steps
    record["has_csr_activities"] = csr_activities is not None
    record["payload"] = payload
    record["data_digest"] = digest(payload)

    tmp_meta = shard_dir / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(record, sort_keys=True, allow_nan=False))
    os.replace(tmp_meta, shard_dir / "meta.json")
    return record


def verify_trajectory_shard(directory: Path | str) -> dict[str, Any]:
    """Verify schema, SHA-256 payload manifest, dtypes, and contiguous episode invariants."""
    shard_dir = Path(directory)
    meta_path = shard_dir / "meta.json"
    if not meta_path.is_file():
        raise ProvenanceError(f"r6 trajectory shard not published (missing meta.json): {shard_dir}")
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, ValueError) as error:
        raise ProvenanceError(f"invalid meta.json in {shard_dir}: {error}") from error
    if not isinstance(meta, dict):
        raise ProvenanceError(f"meta.json in {shard_dir} must be a JSON object")

    _scan(meta, f"r6 trajectory shard meta ({shard_dir})")
    if meta.get("schema") != TRAJECTORY_SHARD_SCHEMA:
        raise ProvenanceError(
            f"unsupported r6 trajectory shard schema {meta.get('schema')!r} "
            f"(expected {TRAJECTORY_SHARD_SCHEMA!r})"
        )

    actual = _payload_manifest(shard_dir)
    if (
        not actual
        or actual != meta.get("payload")
        or digest(actual) != meta.get("data_digest")
    ):
        raise ProvenanceError(
            f"r6 trajectory shard payload hash/dtype/shape mismatch in {shard_dir}"
        )

    if _EPISODES_FILENAME not in actual:
        raise ProvenanceError(f"r6 trajectory shard missing {_EPISODES_FILENAME}: {shard_dir}")

    step_names: list[str] = []
    payload_names: list[str] = []
    csr_present: set[str] = set()
    for filename in actual:
        if filename == _EPISODES_FILENAME:
            continue
        if filename in _CSR_FILENAMES:
            csr_present.add(filename)
            continue
        if filename.startswith(_STEP_PREFIX):
            col = filename.removeprefix(_STEP_PREFIX).removesuffix(".npy")
            _validate_array_name(col, "step")
            step_names.append(col)
            continue
        if filename.startswith(_PAYLOAD_PREFIX):
            name = filename.removeprefix(_PAYLOAD_PREFIX).removesuffix(".npy")
            _validate_array_name(name, "payload")
            payload_names.append(name)
            continue
        raise ProvenanceError(f"unexpected file in r6 trajectory shard {shard_dir}: {filename}")

    if csr_present and csr_present != _CSR_FILENAMES:
        raise ProvenanceError(
            f"incomplete CSR activity files in {shard_dir}: {sorted(_CSR_FILENAMES - csr_present)}"
        )
    has_csr = bool(csr_present)
    if bool(meta.get("has_csr_activities", False)) != has_csr:
        raise ProvenanceError(f"has_csr_activities flag mismatch in {shard_dir}")

    episodes = _safe_load_shard_array(shard_dir / _EPISODES_FILENAME)
    total_steps = _validate_episodes(episodes)
    _scan_episode_worlds(episodes, f"r6 trajectory shard episodes ({shard_dir})")
    if meta.get("num_episodes") != len(episodes) or meta.get("num_steps") != total_steps:
        raise ProvenanceError(
            f"r6 trajectory shard episode/step count mismatch with meta.json in {shard_dir}"
        )

    step_arrays = {
        col: _safe_load_shard_array(shard_dir / f"{_STEP_PREFIX}{col}.npy") for col in step_names
    }
    _validate_step_arrays(step_arrays, episodes, total_steps)

    payload_arrays = {
        name: _safe_load_shard_array(shard_dir / f"{_PAYLOAD_PREFIX}{name}.npy")
        for name in payload_names
    }
    _validate_payload_arrays(payload_arrays, total_steps)

    if has_csr:
        try:
            csr = CsrActivityArrays(
                indptr=_safe_load_shard_array(shard_dir / _CSR_INDPTR_FILENAME),
                role_idx=_safe_load_shard_array(shard_dir / _CSR_ROLE_IDX_FILENAME),
                act_id=_safe_load_shard_array(shard_dir / _CSR_ACT_ID_FILENAME),
                features=_safe_load_shard_array(shard_dir / _CSR_FEATURES_FILENAME),
            )
            csr.validate(expected_steps=total_steps)
        except ValueError as error:
            raise ProvenanceError(f"corrupt CSR activities in {shard_dir}: {error}") from error

    return meta


@dataclass(frozen=True)
class TrajectoryShard:
    """Memory-mapped copy-on-write handle for one verified ``model9-r6-trajectory-shard-v1``."""

    directory: Path
    meta: Mapping[str, Any]
    episodes: NDArray[Any]
    step_arrays: Mapping[str, NDArray[Any]]
    payload_arrays: Mapping[str, NDArray[Any]]
    csr_activities: CsrActivityArrays | None = None

    @classmethod
    def open(
        cls,
        directory: Path | str,
        *,
        for_training: bool = True,
        verify: bool = True,
    ) -> TrajectoryShard:
        """Open a trajectory shard with copy-on-write mmap arrays and training-split guards."""
        raise_open_file_limit()
        shard_dir = Path(directory)
        if verify:
            meta = verify_trajectory_shard(shard_dir)
        else:
            meta_path = shard_dir / "meta.json"
            if not meta_path.is_file():
                raise ProvenanceError(f"r6 trajectory shard missing meta.json: {shard_dir}")
            try:
                meta = json.loads(meta_path.read_text())
            except (OSError, ValueError) as error:
                raise ProvenanceError(f"invalid meta.json in {shard_dir}: {error}") from error
            if not isinstance(meta, dict):
                raise ProvenanceError(f"meta.json in {shard_dir} must be a JSON object")
            _scan(meta, f"r6 trajectory shard meta ({shard_dir})")
            if meta.get("schema") != TRAJECTORY_SHARD_SCHEMA:
                raise ProvenanceError(
                    f"unsupported r6 trajectory shard schema {meta.get('schema')!r} "
                    f"(expected {TRAJECTORY_SHARD_SCHEMA!r})"
                )

        episodes = _safe_load_shard_array(shard_dir / _EPISODES_FILENAME)
        total_steps = _validate_episodes(episodes)
        _scan_episode_worlds(episodes, f"r6 trajectory shard episodes ({shard_dir})")

        if for_training:
            context = f"r6 trajectory training loader ({shard_dir})"
            require_training_record(meta, context)
            refuse_diagnostic_posture(meta, context)
            for nested_key in _META_NESTED_KEYS:
                nested = meta.get(nested_key)
                if isinstance(nested, Mapping):
                    require_training_record(nested, context)
                    refuse_diagnostic_posture(nested, context)
            meta_worlds = _extract_meta_world_ids(meta)
            ep_split_worlds = [int(w) for w in np.unique(episodes["split_world_id"]).tolist()]
            ep_world_seeds = [int(w) for w in np.unique(episodes["world_seed"]).tolist()]
            require_training_worlds([*meta_worlds, *ep_split_worlds, *ep_world_seeds], context)

        payload_meta = meta.get("payload")
        if not isinstance(payload_meta, Mapping):
            raise ProvenanceError(f"meta.json missing payload manifest in {shard_dir}")

        step_arrays: dict[str, NDArray[Any]] = {}
        payload_arrays: dict[str, NDArray[Any]] = {}
        csr_present: set[str] = set()
        for filename in sorted(payload_meta):
            if filename == _EPISODES_FILENAME:
                continue
            if filename in _CSR_FILENAMES:
                csr_present.add(filename)
                continue
            if filename.startswith(_STEP_PREFIX):
                col = filename.removeprefix(_STEP_PREFIX).removesuffix(".npy")
                _validate_array_name(col, "step")
                step_arrays[col] = _safe_load_shard_array(shard_dir / filename)
                continue
            if filename.startswith(_PAYLOAD_PREFIX):
                name = filename.removeprefix(_PAYLOAD_PREFIX).removesuffix(".npy")
                _validate_array_name(name, "payload")
                payload_arrays[name] = _safe_load_shard_array(shard_dir / filename)
                continue
            raise ProvenanceError(f"unexpected payload entry {filename!r} in {shard_dir}")

        if not verify:
            _validate_step_arrays(step_arrays, episodes, total_steps)
            _validate_payload_arrays(payload_arrays, total_steps)

        csr_activities: CsrActivityArrays | None = None
        if csr_present:
            if csr_present != _CSR_FILENAMES:
                raise ProvenanceError(f"incomplete CSR files in {shard_dir}")
            try:
                csr_activities = CsrActivityArrays(
                    indptr=_safe_load_shard_array(shard_dir / _CSR_INDPTR_FILENAME),
                    role_idx=_safe_load_shard_array(shard_dir / _CSR_ROLE_IDX_FILENAME),
                    act_id=_safe_load_shard_array(shard_dir / _CSR_ACT_ID_FILENAME),
                    features=_safe_load_shard_array(shard_dir / _CSR_FEATURES_FILENAME),
                )
                csr_activities.validate(expected_steps=total_steps)
            except ValueError as error:
                raise ProvenanceError(f"corrupt CSR activities in {shard_dir}: {error}") from error

        return cls(
            directory=shard_dir,
            meta=meta,
            episodes=episodes,
            step_arrays=step_arrays,
            payload_arrays=payload_arrays,
            csr_activities=csr_activities,
        )

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def num_steps(self) -> int:
        return int(self.episodes["ep_len"].sum(dtype=np.int64))

    @property
    def split_world_ids(self) -> frozenset[int]:
        return frozenset(int(w) for w in np.unique(self.episodes["split_world_id"]).tolist())

    @property
    def world_seeds(self) -> frozenset[int]:
        return frozenset(int(w) for w in np.unique(self.episodes["world_seed"]).tolist())

    @property
    def has_csr_activities(self) -> bool:
        return self.csr_activities is not None

    def episode_slice(self, episode_idx: int) -> tuple[int, int]:
        row = self.episodes[episode_idx]
        start = int(row["ep_start"])
        length = int(row["ep_len"])
        return start, start + length


class TrajectoryShardDataset:
    """Multi-shard trajectory dataset with mmap backing and strict split isolation checks."""

    def __init__(self, shards: Sequence[TrajectoryShard], *, for_training: bool = True) -> None:
        if not shards:
            raise ValueError("TrajectoryShardDataset requires at least one shard")
        self._shards: tuple[TrajectoryShard, ...] = tuple(shards)
        self._for_training: bool = bool(for_training)
        self._validate_shard_compatibility()
        self._episode_index: tuple[tuple[int, int], ...] = tuple(
            (shard_idx, ep_idx)
            for shard_idx, shard in enumerate(self._shards)
            for ep_idx in range(shard.num_episodes)
        )

    def _validate_shard_compatibility(self) -> None:
        ref = self._shards[0]
        ref_steps = {k: (v.dtype, v.shape[1:]) for k, v in ref.step_arrays.items()}
        ref_payloads = {k: (v.dtype, v.shape[1:]) for k, v in ref.payload_arrays.items()}
        ref_csr_dim = ref.csr_activities.feature_dim if ref.csr_activities is not None else None
        for shard in self._shards[1:]:
            steps = {k: (v.dtype, v.shape[1:]) for k, v in shard.step_arrays.items()}
            if steps != ref_steps:
                raise ProvenanceError(
                    f"incompatible step_arrays between {ref.directory} and {shard.directory}"
                )
            payloads = {k: (v.dtype, v.shape[1:]) for k, v in shard.payload_arrays.items()}
            if payloads != ref_payloads:
                raise ProvenanceError(
                    f"incompatible payload_arrays between {ref.directory} and {shard.directory}"
                )
            csr_dim = (
                shard.csr_activities.feature_dim if shard.csr_activities is not None else None
            )
            if csr_dim != ref_csr_dim:
                raise ProvenanceError(
                    f"incompatible CSR activities between {ref.directory} and {shard.directory}"
                )

    @classmethod
    def open(
        cls,
        directories: Sequence[Path | str] | Path | str,
        *,
        for_training: bool = True,
        verify: bool = True,
    ) -> TrajectoryShardDataset:
        """Open one or more trajectory shards with schema, integrity, and split guards."""
        raise_open_file_limit()
        paths = (
            [Path(directories)]
            if isinstance(directories, (str, Path))
            else [Path(d) for d in directories]
        )
        if not paths:
            raise ValueError("at least one trajectory shard directory is required")
        seen: set[Path] = set()
        for path in paths:
            resolved = path.resolve()
            if resolved in seen:
                raise ProvenanceError(f"duplicate trajectory shard directory: {path}")
            seen.add(resolved)
        shards = [
            TrajectoryShard.open(path, for_training=for_training, verify=verify)
            for path in paths
        ]
        return cls(shards, for_training=for_training)

    @property
    def shards(self) -> tuple[TrajectoryShard, ...]:
        return self._shards

    @property
    def for_training(self) -> bool:
        return self._for_training

    @property
    def num_shards(self) -> int:
        return len(self._shards)

    @property
    def num_episodes(self) -> int:
        return len(self._episode_index)

    @property
    def num_steps(self) -> int:
        return sum(shard.num_steps for shard in self._shards)

    @property
    def split_world_ids(self) -> frozenset[int]:
        return frozenset().union(*(shard.split_world_ids for shard in self._shards))

    @property
    def world_seeds(self) -> frozenset[int]:
        return frozenset().union(*(shard.world_seeds for shard in self._shards))

    @property
    def step_columns(self) -> frozenset[str]:
        return frozenset(self._shards[0].step_arrays.keys())

    @property
    def payload_keys(self) -> frozenset[str]:
        return frozenset(self._shards[0].payload_arrays.keys())

    @property
    def has_csr_activities(self) -> bool:
        return self._shards[0].has_csr_activities

    def episode_location(self, global_episode_idx: int) -> tuple[int, int]:
        return self._episode_index[global_episode_idx]

    def assert_disjoint_splits(self, other: TrajectoryShardDataset) -> None:
        """Assert zero ``split_world_id`` overlap between two dataset splits."""
        overlap = sorted(self.split_world_ids & other.split_world_ids)
        if overlap:
            raise ProvenanceError(
                f"trajectory dataset splits share overlapping split_world_id values: {overlap}"
            )


# ---------------------------------------------------------------------------
# Sequence Chunk Specs, Batches, and R2D2 Burn-In Sampler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SequenceChunkSpec:
    """Contiguous episode slice for full-episode or R2D2 burn-in chunk training."""

    shard_idx: int
    episode_idx: int
    global_episode_idx: int
    chunk_idx: int
    ep_offset: int
    start: int
    burn_len: int
    train_len: int

    def __post_init__(self) -> None:
        if self.shard_idx < 0 or self.episode_idx < 0 or self.global_episode_idx < 0:
            raise ValueError("chunk shard/episode indices must be non-negative")
        if self.chunk_idx < 0 or self.ep_offset < 0 or self.start < 0:
            raise ValueError("chunk offsets must be non-negative")
        if self.burn_len < 0:
            raise ValueError("burn_len must be non-negative")
        if self.train_len <= 0:
            raise ValueError("train_len must be strictly positive")

    @property
    def total_len(self) -> int:
        return self.burn_len + self.train_len

    @property
    def stop(self) -> int:
        return self.start + self.burn_len + self.train_len

    @property
    def train_start(self) -> int:
        return self.start + self.burn_len

    @property
    def train_stop(self) -> int:
        return self.stop

    @property
    def train_ep_start(self) -> int:
        return self.ep_offset + self.burn_len

    @property
    def train_ep_stop(self) -> int:
        return self.ep_offset + self.burn_len + self.train_len


@dataclass(frozen=True)
class SequenceChunkBatch:
    """Batch of contiguous chunks padded cleanly to batch-local ``T_max``."""

    chunks: tuple[SequenceChunkSpec, ...]
    episodes: NDArray[Any]
    lengths: NDArray[np.int32]
    burn_lengths: NDArray[np.int32]
    train_lengths: NDArray[np.int32]
    valid_mask: NDArray[np.bool_]
    burn_in_mask: NDArray[np.bool_]
    loss_valid_actor: NDArray[np.bool_]
    loss_valid_critic: NDArray[np.bool_]
    step_arrays: Mapping[str, NDArray[Any]]
    payload_arrays: Mapping[str, NDArray[Any]]
    csr_activities_features: NDArray[np.float32] | None = None
    csr_activities_present: NDArray[np.bool_] | None = None

    @property
    def batch_size(self) -> int:
        return len(self.chunks)

    @property
    def max_len(self) -> int:
        return int(self.valid_mask.shape[1])


class SequenceChunkSampler:
    """Contiguous episode and R2D2 burn-in chunk sampler shuffling strictly across chunks."""

    def __init__(
        self,
        dataset: TrajectoryShardDataset,
        *,
        batch_size: int,
        max_full_episode_len: int = DEFAULT_MAX_FULL_EPISODE_LEN,
        train_len: int = DEFAULT_TRAIN_LEN,
        burn_in_len: int = DEFAULT_BURN_IN_LEN,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        if not _is_int_like(batch_size) or int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive int, got {batch_size!r}")
        if not _is_int_like(max_full_episode_len) or int(max_full_episode_len) <= 0:
            raise ValueError(
                f"max_full_episode_len must be positive int, got {max_full_episode_len!r}"
            )
        if not _is_int_like(train_len) or int(train_len) <= 0:
            raise ValueError(f"train_len must be positive int, got {train_len!r}")
        if not _is_int_like(burn_in_len) or int(burn_in_len) < 0:
            raise ValueError(f"burn_in_len must be non-negative int, got {burn_in_len!r}")
        if not _is_int_like(seed) or int(seed) < 0:
            raise ValueError(f"seed must be non-negative int, got {seed!r}")

        self._dataset = dataset
        self._batch_size = int(batch_size)
        self._max_full_episode_len = int(max_full_episode_len)
        self._train_len = int(train_len)
        self._burn_in_len = int(burn_in_len)
        self._seed = int(seed)
        self._drop_last = bool(drop_last)
        self._chunks = self._build_chunks()

    def _build_chunks(self) -> tuple[SequenceChunkSpec, ...]:
        specs: list[SequenceChunkSpec] = []
        global_ep_idx = 0
        for shard_idx, shard in enumerate(self._dataset.shards):
            ep_starts = shard.episodes["ep_start"]
            ep_lens = shard.episodes["ep_len"]
            for ep_idx in range(shard.num_episodes):
                ep_start = int(ep_starts[ep_idx])
                ep_len = int(ep_lens[ep_idx])
                if ep_len <= self._max_full_episode_len:
                    specs.append(
                        SequenceChunkSpec(
                            shard_idx=shard_idx,
                            episode_idx=ep_idx,
                            global_episode_idx=global_ep_idx,
                            chunk_idx=0,
                            ep_offset=0,
                            start=ep_start,
                            burn_len=0,
                            train_len=ep_len,
                        )
                    )
                else:
                    chunk_idx = 0
                    t_start = 0
                    while t_start < ep_len:
                        t_end = min(t_start + self._train_len, ep_len)
                        actual_burn = min(self._burn_in_len, t_start)
                        ep_offset = t_start - actual_burn
                        specs.append(
                            SequenceChunkSpec(
                                shard_idx=shard_idx,
                                episode_idx=ep_idx,
                                global_episode_idx=global_ep_idx,
                                chunk_idx=chunk_idx,
                                ep_offset=ep_offset,
                                start=ep_start + ep_offset,
                                burn_len=actual_burn,
                                train_len=t_end - t_start,
                            )
                        )
                        t_start = t_end
                        chunk_idx += 1
                global_ep_idx += 1
        return tuple(specs)

    @property
    def dataset(self) -> TrajectoryShardDataset:
        return self._dataset

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def max_full_episode_len(self) -> int:
        return self._max_full_episode_len

    @property
    def train_len(self) -> int:
        return self._train_len

    @property
    def burn_in_len(self) -> int:
        return self._burn_in_len

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def drop_last(self) -> bool:
        return self._drop_last

    @property
    def chunks(self) -> tuple[SequenceChunkSpec, ...]:
        return self._chunks

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def __len__(self) -> int:
        n = len(self._chunks)
        if self._drop_last:
            return n // self._batch_size
        return (n + self._batch_size - 1) // self._batch_size

    def chunk_order(self, epoch: int) -> NDArray[np.int64]:
        """Deterministic per-epoch chunk permutation via ``np.random.default_rng(seed + epoch)``."""
        if not _is_int_like(epoch) or int(epoch) < 0:
            raise ValueError(f"epoch must be a non-negative integer, got {epoch!r}")
        rng = np.random.default_rng(self._seed + int(epoch))
        return np.asarray(rng.permutation(len(self._chunks)), dtype=np.int64)

    def iter_batches(
        self,
        epoch: int = 0,
        *,
        unpack_csr: bool = False,
        num_roles: int = DEFAULT_NUM_ROLES,
        num_activities: int = DEFAULT_NUM_ACTIVITIES,
    ) -> Iterator[SequenceChunkBatch]:
        """Yield shuffled, tightly padded chunk batches without ever permuting timesteps."""
        if unpack_csr:
            if not self._dataset.has_csr_activities:
                raise ValueError(
                    "unpack_csr=True requested, but dataset has no CSR activity arrays"
                )
            if not _is_int_like(num_roles) or int(num_roles) <= 0 or int(num_roles) > 255:
                raise ValueError(f"num_roles must be in 1..255, got {num_roles}")
            if (
                not _is_int_like(num_activities)
                or int(num_activities) <= 0
                or int(num_activities) > 255
            ):
                raise ValueError(f"num_activities must be in 1..255, got {num_activities}")

        order = self.chunk_order(epoch)
        for batch_start in range(0, len(order), self._batch_size):
            batch_indices = order[batch_start : batch_start + self._batch_size]
            if self._drop_last and len(batch_indices) < self._batch_size:
                break
            batch_specs = tuple(self._chunks[int(idx)] for idx in batch_indices)
            yield self._collate_chunks(
                batch_specs,
                unpack_csr=unpack_csr,
                num_roles=int(num_roles),
                num_activities=int(num_activities),
            )

    def _collate_chunks(
        self,
        batch_specs: tuple[SequenceChunkSpec, ...],
        *,
        unpack_csr: bool,
        num_roles: int,
        num_activities: int,
    ) -> SequenceChunkBatch:
        b_size = len(batch_specs)
        t_max = max(spec.total_len for spec in batch_specs)
        ref_shard = self._dataset.shards[0]

        episodes = np.empty(b_size, dtype=EPISODE_INDEX_DTYPE)
        lengths = np.empty(b_size, dtype=np.int32)
        burn_lengths = np.empty(b_size, dtype=np.int32)
        train_lengths = np.empty(b_size, dtype=np.int32)
        valid_mask = np.zeros((b_size, t_max), dtype=np.bool_)
        burn_in_mask = np.zeros((b_size, t_max), dtype=np.bool_)
        loss_valid_actor = np.zeros((b_size, t_max), dtype=np.bool_)
        loss_valid_critic = np.zeros((b_size, t_max), dtype=np.bool_)

        step_arrays: dict[str, NDArray[Any]] = {
            col: np.zeros((b_size, t_max, *arr.shape[1:]), dtype=arr.dtype)
            for col, arr in ref_shard.step_arrays.items()
        }
        payload_arrays: dict[str, NDArray[Any]] = {
            name: np.zeros((b_size, t_max, *arr.shape[1:]), dtype=arr.dtype)
            for name, arr in ref_shard.payload_arrays.items()
        }

        csr_features: NDArray[np.float32] | None = None
        csr_present: NDArray[np.bool_] | None = None
        if unpack_csr:
            assert ref_shard.csr_activities is not None
            feat_dim = ref_shard.csr_activities.feature_dim
            csr_features = np.zeros(
                (b_size, t_max, num_roles, num_activities, feat_dim), dtype=np.float32
            )
            csr_present = np.zeros(
                (b_size, t_max, num_roles, num_activities), dtype=np.bool_
            )

        for b_idx, spec in enumerate(batch_specs):
            shard = self._dataset.shards[spec.shard_idx]
            t_len = spec.total_len
            episodes[b_idx] = shard.episodes[spec.episode_idx]
            lengths[b_idx] = t_len
            burn_lengths[b_idx] = spec.burn_len
            train_lengths[b_idx] = spec.train_len
            valid_mask[b_idx, :t_len] = True
            if spec.burn_len > 0:
                burn_in_mask[b_idx, : spec.burn_len] = True

            for col, buf in step_arrays.items():
                buf[b_idx, :t_len] = shard.step_arrays[col][spec.start : spec.stop]

            # Burn-in prefix and padded suffix must never contribute to actor or critic loss;
            # mid-episode dormant / quarantined rows remain intact with their stored mask values.
            loss_valid_actor[b_idx, spec.burn_len : t_len] = shard.step_arrays[
                "loss_valid_actor"
            ][spec.train_start : spec.train_stop]
            loss_valid_critic[b_idx, spec.burn_len : t_len] = shard.step_arrays[
                "loss_valid_critic"
            ][spec.train_start : spec.train_stop]
            step_arrays["loss_valid_actor"][b_idx, :] = loss_valid_actor[b_idx, :]
            step_arrays["loss_valid_critic"][b_idx, :] = loss_valid_critic[b_idx, :]

            for name, buf in payload_arrays.items():
                buf[b_idx, :t_len] = shard.payload_arrays[name][spec.start : spec.stop]

            if unpack_csr:
                assert shard.csr_activities is not None
                assert csr_features is not None and csr_present is not None
                f_slice, p_slice = unpack_activities_csr(
                    shard.csr_activities,
                    spec.start,
                    spec.stop,
                    num_roles=num_roles,
                    num_activities=num_activities,
                )
                csr_features[b_idx, :t_len] = f_slice
                csr_present[b_idx, :t_len] = p_slice

        return SequenceChunkBatch(
            chunks=batch_specs,
            episodes=episodes,
            lengths=lengths,
            burn_lengths=burn_lengths,
            train_lengths=train_lengths,
            valid_mask=valid_mask,
            burn_in_mask=burn_in_mask,
            loss_valid_actor=loss_valid_actor,
            loss_valid_critic=loss_valid_critic,
            step_arrays=step_arrays,
            payload_arrays=payload_arrays,
            csr_activities_features=csr_features,
            csr_activities_present=csr_present,
        )
