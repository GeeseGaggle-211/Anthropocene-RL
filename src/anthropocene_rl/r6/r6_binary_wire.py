"""Binary-v1 IPC wire framing and canonical camelCase envelope validators for Round 6.

Implements the ``transport: "binary-v1"`` framing contract shared with
``integration/Model9BridgeProgram.cs`` (``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md``
§2.1, §2.2, §6.4, ``IF-1``, ``IF-2``):

- Each bridge response consists of a UTF-8 JSON-lines header terminated by ``\\n``.
- When ``header.get("binarySlab")`` is present, the JSON header is followed immediately
  by an 8-byte little-endian prefix ``struct.pack("<II", 0x414E5436, payload_bytes)``
  and ``payload_bytes`` of contiguous little-endian ``float32``/``uint8``/``int32``/``int64``
  tensor data described by ``header["binarySlab"]["entries"]``.
- Decoding validates magic, exact payload length, entry bounds/alignment, and
  non-overlap before exposing zero-copy read-only ``np.frombuffer`` views (or
  contiguous writable copies when ``copy=True``).
- ``validate_r6_step_envelope`` and ``validate_r6_village_envelope`` enforce the
  canonical camelCase ``IF-2`` step and village wire schemas.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any, BinaryIO, Final

import numpy as np
from numpy.typing import NDArray

BINARY_TRANSPORT_NAME: Final[str] = "binary-v1"
BINARY_SLAB_MAGIC: Final[int] = 0x414E5436
SLAB_HEADER_FORMAT: Final[str] = "<II"
SLAB_HEADER_NBYTES: Final[int] = struct.calcsize(SLAB_HEADER_FORMAT)
MAX_SLAB_PAYLOAD_BYTES: Final[int] = 1 << 30  # 1 GiB safety cap

SUPPORTED_SLAB_DTYPES: Final[Mapping[str, np.dtype[Any]]] = {
    "float32": np.dtype("<f4"),
    "uint8": np.dtype("|u1"),
    "int32": np.dtype("<i4"),
    "int64": np.dtype("<i8"),
}

_NP_TO_WIRE_DTYPE: Final[Mapping[np.dtype[Any], str]] = {
    np.dtype(np.float32): "float32",
    np.dtype(np.uint8): "uint8",
    np.dtype(np.int32): "int32",
    np.dtype(np.int64): "int64",
}

REQUIRED_STEP_ENVELOPE_KEYS: Final[tuple[str, ...]] = (
    "worldDays",
    "nextIntervalYears",
    "season",
    "seasonPhase",
    "smoothCalendarActive",
    "cumulativeEpisodeYears",
    "horizonTruncated",
)

REQUIRED_VILLAGE_ENVELOPE_KEYS: Final[tuple[str, ...]] = (
    "campId",
    "parentCampId",
    "isDormant",
    "episodeStart",
    "dtPrevYears",
    "dtNextYears",
    "isZeroTimeRetry",
    "executedAction",
)


class BinaryWireError(ValueError):
    """Malformed ``binary-v1`` slab framing, manifest entry, or camelCase wire envelope."""


def _require_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise BinaryWireError(f"{name} must be an int, got {type(value).__name__}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise BinaryWireError(f"{name} must be >= {min_value}, got {out}")
    return out


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise BinaryWireError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_exclusive: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise BinaryWireError(f"{name} must be a finite number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise BinaryWireError(f"{name} must be finite, got {out!r}")
    if min_value is not None and out < min_value:
        raise BinaryWireError(f"{name} must be >= {min_value}, got {out!r}")
    if max_exclusive is not None and out >= max_exclusive:
        raise BinaryWireError(f"{name} must be < {max_exclusive}, got {out!r}")
    return out


def _wire_dtype_for_array(array: NDArray[Any], name: str) -> tuple[str, np.dtype[Any]]:
    if not isinstance(array, np.ndarray):
        raise BinaryWireError(f"tensor {name!r} must be a numpy ndarray")
    if array.dtype.hasobject:
        raise BinaryWireError(f"tensor {name!r} uses forbidden object dtype")
    native_dtype = np.dtype(array.dtype.type)
    wire_name = _NP_TO_WIRE_DTYPE.get(native_dtype)
    if wire_name is None:
        raise BinaryWireError(
            f"tensor {name!r} has unsupported binary-v1 dtype {array.dtype!r}; "
            f"supported: {sorted(SUPPORTED_SLAB_DTYPES)}"
        )
    return wire_name, SUPPORTED_SLAB_DTYPES[wire_name]


def build_binary_slab_manifest(
    tensors: Sequence[tuple[str, NDArray[Any]]],
    *,
    align: int = 1,
) -> tuple[dict[str, Any], bytes]:
    """Pack ``tensors`` into a ``binary-v1`` slab and its matching JSON ``binarySlab`` dict."""
    align_i = _require_int(align, "align", min_value=1)
    if align_i & (align_i - 1) != 0:
        raise BinaryWireError(f"align must be a power of two, got {align_i}")

    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    seen_names: set[str] = set()
    offset = 0

    for item in tensors:
        if not isinstance(item, tuple) or len(item) != 2:
            raise BinaryWireError("each tensor item must be a (name, ndarray) pair")
        name, array = item
        if not isinstance(name, str) or not name:
            raise BinaryWireError(f"tensor name must be a non-empty str, got {name!r}")
        if name in seen_names:
            raise BinaryWireError(f"duplicate tensor name in binary slab: {name!r}")
        seen_names.add(name)

        wire_dtype_name, wire_dtype = _wire_dtype_for_array(array, name)
        contiguous = np.ascontiguousarray(array, dtype=wire_dtype)
        raw = contiguous.tobytes(order="C")
        nbytes = len(raw)

        if align_i > 1 and nbytes > 0:
            rem = offset % align_i
            if rem != 0:
                pad = align_i - rem
                chunks.append(b"\x00" * pad)
                offset += pad

        entries.append(
            {
                "name": name,
                "dtype": wire_dtype_name,
                "shape": [int(dim) for dim in contiguous.shape],
                "offset": offset,
                "nbytes": nbytes,
            }
        )
        chunks.append(raw)
        offset += nbytes

    if offset > MAX_SLAB_PAYLOAD_BYTES:
        raise BinaryWireError(
            f"binary slab payload ({offset} B) exceeds limit ({MAX_SLAB_PAYLOAD_BYTES} B)"
        )

    header = struct.pack(SLAB_HEADER_FORMAT, BINARY_SLAB_MAGIC, offset)
    slab_bytes = header + b"".join(chunks)
    manifest: dict[str, Any] = {
        "transport": BINARY_TRANSPORT_NAME,
        "magic": BINARY_SLAB_MAGIC,
        "payloadBytes": offset,
        "entries": entries,
    }
    return manifest, slab_bytes


def encode_binary_slab(
    tensors: Sequence[tuple[str, NDArray[Any]]],
    *,
    align: int = 1,
) -> bytes:
    """Encode ``tensors`` as ``<II(magic, payloadBytes)`` followed by contiguous LE buffers."""
    _, slab_bytes = build_binary_slab_manifest(tensors, align=align)
    return slab_bytes


def encode_bridge_frame(
    header: Mapping[str, Any],
    tensors: Sequence[tuple[str, NDArray[Any]]] | None = None,
    *,
    align: int = 1,
) -> bytes:
    """Encode a JSON-lines header plus optional ``binary-v1`` slab into wire bytes."""
    envelope: dict[str, Any] = dict(header)
    if tensors is None:
        envelope.pop("binarySlab", None)
        line = json.dumps(envelope, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return (line + "\n").encode("utf-8")

    slab_manifest, slab_bytes = build_binary_slab_manifest(tensors, align=align)
    envelope["binarySlab"] = slab_manifest
    line = json.dumps(envelope, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (line + "\n").encode("utf-8") + slab_bytes


def _read_exact(stream: BinaryIO, num_bytes: int) -> bytes:
    if num_bytes == 0:
        return b""
    buf = bytearray()
    while len(buf) < num_bytes:
        chunk = stream.read(num_bytes - len(buf))
        if not chunk:
            raise BinaryWireError(
                f"truncated binary-v1 stream: expected {num_bytes} bytes, got {len(buf)}"
            )
        buf.extend(chunk)
    return bytes(buf)


def decode_binary_slab(
    stream: BinaryIO,
    manifest: Sequence[Mapping[str, Any]],
    *,
    expected_payload_bytes: int | None = None,
    copy: bool = False,
    require_alignment: bool = False,
) -> dict[str, NDArray[Any]]:
    """Read and validate a length-prefixed ``0x414E5436`` binary slab from ``stream``."""
    raw_header = _read_exact(stream, SLAB_HEADER_NBYTES)
    magic, payload_bytes = struct.unpack(SLAB_HEADER_FORMAT, raw_header)
    if magic != BINARY_SLAB_MAGIC:
        raise BinaryWireError(
            f"invalid binary-v1 slab magic 0x{magic:08X} (expected 0x{BINARY_SLAB_MAGIC:08X})"
        )
    if payload_bytes > MAX_SLAB_PAYLOAD_BYTES:
        raise BinaryWireError(
            f"binary-v1 payloadBytes {payload_bytes} exceeds limit {MAX_SLAB_PAYLOAD_BYTES}"
        )
    if expected_payload_bytes is not None:
        exp_bytes = _require_int(expected_payload_bytes, "expected_payload_bytes", min_value=0)
        if payload_bytes != exp_bytes:
            raise BinaryWireError(
                f"binary-v1 payloadBytes mismatch: header={payload_bytes}, manifest={exp_bytes}"
            )

    payload = _read_exact(stream, payload_bytes)

    parsed: list[tuple[str, np.dtype[Any], tuple[int, ...], int, int]] = []
    seen_names: set[str] = set()
    for idx, entry in enumerate(manifest):
        if not isinstance(entry, Mapping):
            raise BinaryWireError(f"manifest[{idx}] must be a Mapping")
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise BinaryWireError(f"manifest[{idx}].name must be a non-empty str")
        if name in seen_names:
            raise BinaryWireError(f"duplicate binary slab entry name: {name!r}")
        seen_names.add(name)

        dtype_name = entry.get("dtype")
        if not isinstance(dtype_name, str) or dtype_name not in SUPPORTED_SLAB_DTYPES:
            raise BinaryWireError(
                f"manifest[{idx}] ({name!r}) has unsupported dtype {dtype_name!r}"
            )
        np_dtype = SUPPORTED_SLAB_DTYPES[dtype_name]

        raw_shape = entry.get("shape")
        if not isinstance(raw_shape, (list, tuple)):
            raise BinaryWireError(f"manifest[{idx}] ({name!r}) shape must be a list/tuple")
        shape = tuple(_require_int(dim, f"manifest[{idx}].shape", min_value=0) for dim in raw_shape)

        offset = _require_int(entry.get("offset"), f"manifest[{idx}].offset", min_value=0)
        nbytes = _require_int(entry.get("nbytes"), f"manifest[{idx}].nbytes", min_value=0)

        expected_nbytes = math.prod(shape) * np_dtype.itemsize
        if nbytes != expected_nbytes:
            raise BinaryWireError(
                f"manifest[{idx}] ({name!r}) nbytes={nbytes} != shape {shape} * "
                f"{np_dtype.itemsize} ({expected_nbytes})"
            )
        if require_alignment and nbytes > 0 and (offset % np_dtype.itemsize) != 0:
            raise BinaryWireError(
                f"manifest[{idx}] ({name!r}) offset={offset} is not {np_dtype.itemsize}-byte "
                f"aligned for {dtype_name}"
            )
        if offset + nbytes > payload_bytes:
            raise BinaryWireError(
                f"manifest[{idx}] ({name!r}) slice [{offset}, {offset + nbytes}) exceeds "
                f"payloadBytes={payload_bytes}"
            )
        parsed.append((name, np_dtype, shape, offset, nbytes))

    # Reject overlapping slices across all entries with non-zero byte span.
    spans = sorted(
        (offset, offset + nbytes, name) for name, _, _, offset, nbytes in parsed if nbytes > 0
    )
    for idx in range(1, len(spans)):
        prev_start, prev_end, prev_name = spans[idx - 1]
        curr_start, _, curr_name = spans[idx]
        if curr_start < prev_end:
            raise BinaryWireError(
                f"overlapping binary slab entries {prev_name!r} [{prev_start}, {prev_end}) "
                f"and {curr_name!r} starting at {curr_start}"
            )

    view = memoryview(payload)
    out: dict[str, NDArray[Any]] = {}
    for name, np_dtype, shape, offset, nbytes in parsed:
        arr: NDArray[Any] = np.frombuffer(view[offset : offset + nbytes], dtype=np_dtype).reshape(
            shape
        )
        if copy:
            arr = np.array(arr, copy=True, order="C")
        out[name] = arr
    return out


def read_bridge_frame(
    stream: BinaryIO,
    *,
    copy: bool = False,
    require_alignment: bool = False,
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Read one JSON-lines bridge header and decode any attached ``binary-v1`` slab."""
    raw_line = stream.readline()
    if not raw_line:
        raise EOFError("unexpected EOF reading bridge frame header")
    if not raw_line.endswith(b"\n"):
        raise BinaryWireError("truncated JSON-lines bridge header (missing trailing newline)")
    try:
        header = json.loads(raw_line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise BinaryWireError(f"invalid JSON bridge header: {error}") from error
    if not isinstance(header, dict):
        raise BinaryWireError("bridge frame header must decode to a JSON object")

    slab_meta = header.get("binarySlab")
    if slab_meta is None:
        return header, {}
    if not isinstance(slab_meta, Mapping):
        raise BinaryWireError("header['binarySlab'] must be a JSON object")
    if "magic" in slab_meta:
        declared_magic = _require_int(slab_meta["magic"], "binarySlab.magic", min_value=0)
        if declared_magic != BINARY_SLAB_MAGIC:
            raise BinaryWireError(
                f"header binarySlab.magic 0x{declared_magic:08X} != 0x{BINARY_SLAB_MAGIC:08X}"
            )
    entries = slab_meta.get("entries")
    if not isinstance(entries, list):
        raise BinaryWireError("header['binarySlab']['entries'] must be a list")

    expected_bytes = slab_meta.get("payloadBytes")
    tensors = decode_binary_slab(
        stream,
        entries,
        expected_payload_bytes=expected_bytes,
        copy=copy,
        require_alignment=require_alignment,
    )
    return header, tensors


def validate_r6_step_envelope(step: Mapping[str, Any]) -> dict[str, Any]:
    """Validate canonical ``IF-2`` camelCase step envelope fields and ranges."""
    if not isinstance(step, Mapping):
        raise BinaryWireError(f"step envelope must be a Mapping, got {type(step).__name__}")
    missing = [key for key in REQUIRED_STEP_ENVELOPE_KEYS if key not in step]
    if missing:
        raise BinaryWireError(f"step envelope missing required camelCase keys: {missing}")

    world_days = _require_finite_float(step["worldDays"], "worldDays", min_value=0.0)
    next_interval_years = _require_finite_float(
        step["nextIntervalYears"], "nextIntervalYears", min_value=0.0
    )
    season = _require_int(step["season"], "season", min_value=0)
    if season > 3:
        raise BinaryWireError(f"season must be in 0..3, got {season}")
    season_phase = _require_finite_float(
        step["seasonPhase"], "seasonPhase", min_value=0.0, max_exclusive=1.0
    )
    smooth_active = _require_bool(step["smoothCalendarActive"], "smoothCalendarActive")
    cum_years = _require_finite_float(
        step["cumulativeEpisodeYears"], "cumulativeEpisodeYears", min_value=0.0
    )
    horizon_truncated = _require_bool(step["horizonTruncated"], "horizonTruncated")

    out: dict[str, Any] = dict(step)
    out["worldDays"] = world_days
    out["nextIntervalYears"] = next_interval_years
    out["season"] = season
    out["seasonPhase"] = season_phase
    out["smoothCalendarActive"] = smooth_active
    out["cumulativeEpisodeYears"] = cum_years
    out["horizonTruncated"] = horizon_truncated

    if "turn" in step and step["turn"] is not None:
        out["turn"] = _require_int(step["turn"], "turn", min_value=0)
    for id_list_key in ("activeCampIds", "dormantCampIds"):
        if id_list_key in step and step[id_list_key] is not None:
            raw_ids = step[id_list_key]
            if not isinstance(raw_ids, (list, tuple)):
                raise BinaryWireError(f"{id_list_key} must be a list of camp IDs")
            out[id_list_key] = [_require_int(cid, id_list_key, min_value=0) for cid in raw_ids]
    return out


def validate_r6_village_envelope(village: Mapping[str, Any]) -> dict[str, Any]:
    """Validate canonical ``IF-2`` camelCase village envelope fields and invariants."""
    if not isinstance(village, Mapping):
        raise BinaryWireError(f"village envelope must be a Mapping, got {type(village).__name__}")
    missing = [key for key in REQUIRED_VILLAGE_ENVELOPE_KEYS if key not in village]
    if missing:
        raise BinaryWireError(f"village envelope missing required camelCase keys: {missing}")

    camp_id = _require_int(village["campId"], "campId", min_value=0)
    parent_camp_id = _require_int(village["parentCampId"], "parentCampId", min_value=-1)
    is_dormant = _require_bool(village["isDormant"], "isDormant")
    episode_start = _require_bool(village["episodeStart"], "episodeStart")
    dt_prev_years = _require_finite_float(village["dtPrevYears"], "dtPrevYears", min_value=0.0)
    dt_next_years = _require_finite_float(village["dtNextYears"], "dtNextYears", min_value=0.0)
    is_zero_time_retry = _require_bool(village["isZeroTimeRetry"], "isZeroTimeRetry")
    executed_action = village["executedAction"]
    if executed_action is not None and not isinstance(executed_action, Mapping):
        raise BinaryWireError(
            f"executedAction must be a Mapping or None, got {type(executed_action).__name__}"
        )
    if is_zero_time_retry and dt_prev_years != 0.0:
        raise BinaryWireError(
            f"isZeroTimeRetry=True requires dtPrevYears == 0.0, got {dt_prev_years!r}"
        )

    terminated = village.get("terminated")
    if terminated is not None:
        term_bool = _require_bool(terminated, "terminated")
        if term_bool and is_dormant:
            raise BinaryWireError("village cannot be simultaneously terminated and isDormant")

    out: dict[str, Any] = dict(village)
    out["campId"] = camp_id
    out["parentCampId"] = parent_camp_id
    out["isDormant"] = is_dormant
    out["episodeStart"] = episode_start
    out["dtPrevYears"] = dt_prev_years
    out["dtNextYears"] = dt_next_years
    out["isZeroTimeRetry"] = is_zero_time_retry
    out["executedAction"] = None if executed_action is None else dict(executed_action)
    return out
