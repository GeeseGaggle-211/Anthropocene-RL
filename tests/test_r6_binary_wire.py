"""Tests for Round 6 binary-v1 (0x414E5436) wire framing and camelCase envelope validators."""

from __future__ import annotations

import io
import json
import struct
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from anthropocene_rl.r6.r6_binary_wire import (
    BINARY_SLAB_MAGIC,
    BINARY_TRANSPORT_NAME,
    BinaryWireError,
    build_binary_slab_manifest,
    decode_binary_slab,
    encode_binary_slab,
    encode_bridge_frame,
    read_bridge_frame,
    validate_r6_step_envelope,
    validate_r6_village_envelope,
)


class _ChunkedReader(io.RawIOBase):
    """Stream returning at most ``max_chunk`` bytes per read() to stress short pipe reads."""

    def __init__(self, data: bytes, max_chunk: int = 3) -> None:
        self._data = data
        self._pos = 0
        self._max_chunk = max_chunk

    def readable(self) -> bool:
        return True

    def readinto(self, b: Any) -> int:
        if self._pos >= len(self._data):
            return 0
        n = min(len(b), self._max_chunk, len(self._data) - self._pos)
        b[:n] = self._data[self._pos : self._pos + n]
        self._pos += n
        return n


# ---------------------------------------------------------------------------
# 1. Binary-v1 Slab Encode / Decode & Zero-Copy Fidelity
# ---------------------------------------------------------------------------


def test_binary_slab_roundtrip_all_dtypes_and_zero_copy() -> None:
    assert BINARY_TRANSPORT_NAME == "binary-v1"
    assert BINARY_SLAB_MAGIC == 0x414E5436

    rng = np.random.default_rng(17)
    core = rng.standard_normal((1, 138)).astype(np.float32)
    mask = (rng.random((14, 32)) > 0.7).astype(np.uint8)
    ids = np.array([10, -1, 42, 7], dtype=np.int32)
    # Include a non-contiguous slice and a big-endian int64 input to verify LE normalization
    big_i64 = np.array([90100, 90101, 2**40 + 7], dtype=">i8")
    empty_f32 = np.zeros((0, 84), dtype=np.float32)
    non_contig = core[:, ::2]

    tensors: list[tuple[str, NDArray[Any]]] = [
        ("obs_core", core),
        ("act_present", mask),
        ("camp_ids", ids),
        ("world_seeds", big_i64),
        ("empty_acts", empty_f32),
        ("strided_core", non_contig),
    ]

    manifest, slab = build_binary_slab_manifest(tensors)
    assert slab == encode_binary_slab(tensors)
    magic, payload_bytes = struct.unpack("<II", slab[:8])
    assert magic == BINARY_SLAB_MAGIC
    expected_total = sum(arr.nbytes for _, arr in tensors)
    assert payload_bytes == expected_total
    assert manifest["payloadBytes"] == expected_total
    assert len(slab) == 8 + expected_total

    # Zero-copy read-only views by default
    decoded = decode_binary_slab(
        io.BytesIO(slab),
        manifest["entries"],
        expected_payload_bytes=manifest["payloadBytes"],
    )
    assert list(decoded.keys()) == [name for name, _ in tensors]
    for name, expected in tensors:
        arr = decoded[name]
        assert np.array_equal(arr, expected)
        assert arr.dtype.byteorder in ("<", "|", "=")
        assert not arr.flags.writeable

    # Copy=True returns contiguous writable arrays
    copied = decode_binary_slab(io.BytesIO(slab), manifest["entries"], copy=True)
    for name, expected in tensors:
        arr = copied[name]
        assert np.array_equal(arr, expected)
        assert arr.flags.writeable
        assert arr.flags.c_contiguous

    # Short-read pipe simulation decodes identically
    buffered = io.BufferedReader(_ChunkedReader(slab, max_chunk=5), buffer_size=4)
    decoded_pipe = decode_binary_slab(buffered, manifest["entries"])
    for name, expected in tensors:
        assert np.array_equal(decoded_pipe[name], expected)


def test_binary_slab_alignment_and_corruption_rejection() -> None:
    u8 = np.array([1, 2, 3], dtype=np.uint8)
    f32 = np.array([1.5, -2.25, 0.0, 4.0], dtype=np.float32)
    i64 = np.array([11, 22], dtype=np.int64)

    # Natural 8-byte aligned packing passes require_alignment=True
    aligned_manifest, aligned_slab = build_binary_slab_manifest(
        [("u8", u8), ("f32", f32), ("i64", i64)], align=8
    )
    assert aligned_manifest["entries"][1]["offset"] % 8 == 0
    assert aligned_manifest["entries"][2]["offset"] % 8 == 0
    dec_aligned = decode_binary_slab(
        io.BytesIO(aligned_slab), aligned_manifest["entries"], require_alignment=True
    )
    assert np.array_equal(dec_aligned["f32"], f32)
    assert np.array_equal(dec_aligned["i64"], i64)

    # Tightly packed (offset=3 for float32) fails when require_alignment=True
    tight_manifest, tight_slab = build_binary_slab_manifest([("u8", u8), ("f32", f32)], align=1)
    assert tight_manifest["entries"][1]["offset"] == 3
    with pytest.raises(BinaryWireError, match="aligned"):
        decode_binary_slab(
            io.BytesIO(tight_slab), tight_manifest["entries"], require_alignment=True
        )

    # Wrong magic rejected
    bad_magic = struct.pack("<II", 0xDEADBEEF, tight_manifest["payloadBytes"]) + tight_slab[8:]
    with pytest.raises(BinaryWireError, match="magic"):
        decode_binary_slab(io.BytesIO(bad_magic), tight_manifest["entries"])

    # Truncated header & truncated payload rejected
    with pytest.raises(BinaryWireError, match="truncated"):
        decode_binary_slab(io.BytesIO(tight_slab[:4]), tight_manifest["entries"])
    with pytest.raises(BinaryWireError, match="truncated"):
        decode_binary_slab(io.BytesIO(tight_slab[:-2]), tight_manifest["entries"])

    # Payload length mismatch vs declared manifest rejected
    with pytest.raises(BinaryWireError, match="payloadBytes mismatch"):
        decode_binary_slab(
            io.BytesIO(tight_slab),
            tight_manifest["entries"],
            expected_payload_bytes=tight_manifest["payloadBytes"] + 4,
        )

    # Overlapping entries rejected
    overlap_entries = [
        {"name": "a", "dtype": "float32", "shape": [4], "offset": 0, "nbytes": 16},
        {"name": "b", "dtype": "float32", "shape": [2], "offset": 8, "nbytes": 8},
    ]
    with pytest.raises(BinaryWireError, match="overlapping"):
        decode_binary_slab(io.BytesIO(tight_slab), overlap_entries)

    # Out-of-bounds entry rejected
    oob_entries = [
        {"name": "a", "dtype": "float32", "shape": [10], "offset": 0, "nbytes": 40},
    ]
    with pytest.raises(BinaryWireError, match="exceeds payloadBytes"):
        decode_binary_slab(io.BytesIO(tight_slab), oob_entries)

    # nbytes != prod(shape) * itemsize rejected
    bad_size_entries = [
        {"name": "a", "dtype": "float32", "shape": [4], "offset": 0, "nbytes": 12},
    ]
    with pytest.raises(BinaryWireError, match="nbytes=12"):
        decode_binary_slab(io.BytesIO(tight_slab), bad_size_entries)

    # Unsupported dtypes (float64, object) rejected at encode
    with pytest.raises(BinaryWireError, match="unsupported binary-v1 dtype"):
        encode_binary_slab([("bad_f64", np.zeros(4, dtype=np.float64))])
    with pytest.raises(BinaryWireError, match="object"):
        encode_binary_slab([("bad_obj", np.array(["x"], dtype=object))])


# ---------------------------------------------------------------------------
# 2. Multi-Frame Bridge Stream (JSON-lines fallback + binary-v1 parity)
# ---------------------------------------------------------------------------


def test_read_bridge_frame_mixed_json_and_binary_v1_stream() -> None:
    obs_core = np.linspace(-3.5, 4.25, 138, dtype=np.float32)
    priv_unlocks = np.arange(108, dtype=np.float32).reshape(2, 54)
    present_flags = np.array([1, 0, 1, 1, 0, 1, 0], dtype=np.uint8)

    frame_json_only = encode_bridge_frame({"op": "schema", "nativeContractVersion": 14})
    frame_bin_1 = encode_bridge_frame(
        {"op": "step", "turn": 1, "worldDays": 365.0, "obsCoreJson": obs_core.tolist()},
        [("obs_core", obs_core), ("present_flags", present_flags)],
    )
    frame_bin_2 = encode_bridge_frame(
        {"op": "step", "turn": 2, "worldDays": 730.0},
        [("priv_unlocks", priv_unlocks)],
    )
    frame_json_end = encode_bridge_frame({"op": "close", "ok": True})

    stream = io.BytesIO(frame_json_only + frame_bin_1 + frame_bin_2 + frame_json_end)

    h0, t0 = read_bridge_frame(stream)
    assert h0 == {"op": "schema", "nativeContractVersion": 14}
    assert t0 == {}

    h1, t1 = read_bridge_frame(stream)
    assert h1["turn"] == 1
    # Byte-exact float32 parity between binary-v1 slab and JSON fallback array!
    json_f32 = np.asarray(h1["obsCoreJson"], dtype=np.float32)
    assert np.array_equal(t1["obs_core"], json_f32)
    assert np.array_equal(t1["present_flags"], present_flags)

    h2, t2 = read_bridge_frame(stream)
    assert h2["turn"] == 2
    assert np.array_equal(t2["priv_unlocks"], priv_unlocks)

    h3, t3 = read_bridge_frame(stream)
    assert h3 == {"op": "close", "ok": True}
    assert t3 == {}

    with pytest.raises(EOFError):
        read_bridge_frame(stream)

    # Missing trailing newline or bad header magic refused
    with pytest.raises(BinaryWireError, match="missing trailing newline"):
        read_bridge_frame(io.BytesIO(b'{"op":"step"}'))

    bad_hdr = (
        json.dumps({"op": "step", "binarySlab": {"magic": 0x12345678, "entries": []}}) + "\n"
    ).encode("utf-8")
    with pytest.raises(BinaryWireError, match="magic"):
        read_bridge_frame(io.BytesIO(bad_hdr))


# ---------------------------------------------------------------------------
# 3. Canonical camelCase Step & Village Envelope Validators
# ---------------------------------------------------------------------------


def test_validate_r6_step_and_village_envelopes() -> None:
    valid_step = {
        "turn": 12,
        "worldDays": 4380.0,
        "nextIntervalYears": 1.0,
        "season": 2,
        "seasonPhase": 0.5,
        "smoothCalendarActive": True,
        "cumulativeEpisodeYears": 12.0,
        "horizonTruncated": False,
        "activeCampIds": [0, 3],
        "dormantCampIds": [2],
    }
    checked_step = validate_r6_step_envelope(valid_step)
    assert checked_step["season"] == 2
    assert checked_step["smoothCalendarActive"] is True
    assert checked_step["activeCampIds"] == [0, 3]

    # Missing key, bad season, out-of-range seasonPhase, non-bool flag rejected
    for mutated, pattern in [
        ({k: v for k, v in valid_step.items() if k != "worldDays"}, "missing required"),
        ({**valid_step, "season": 4}, "season must be in 0..3"),
        ({**valid_step, "seasonPhase": 1.0}, "seasonPhase must be < 1.0"),
        ({**valid_step, "smoothCalendarActive": 1}, "smoothCalendarActive must be a bool"),
        ({**valid_step, "cumulativeEpisodeYears": -0.5}, "cumulativeEpisodeYears"),
        ({**valid_step, "worldDays": float("nan")}, "worldDays must be finite"),
    ]:
        with pytest.raises(BinaryWireError, match=pattern):
            validate_r6_step_envelope(mutated)

    valid_active_village = {
        "campId": 3,
        "parentCampId": 0,
        "isDormant": False,
        "episodeStart": True,
        "dtPrevYears": 0.0,
        "dtNextYears": 1.0,
        "isZeroTimeRetry": False,
        "executedAction": {"movementMode": 0, "allowScouting": True},
        "terminated": False,
    }
    checked_v = validate_r6_village_envelope(valid_active_village)
    assert checked_v["campId"] == 3
    assert checked_v["parentCampId"] == 0
    assert checked_v["executedAction"] == {"movementMode": 0, "allowScouting": True}

    # Dormant village with executedAction=None and zero-time retry with dtPrevYears=0.0 are valid
    dormant_v = {
        **valid_active_village,
        "isDormant": True,
        "episodeStart": False,
        "dtPrevYears": 1.0,
        "executedAction": None,
    }
    assert validate_r6_village_envelope(dormant_v)["isDormant"] is True

    retry_v = {
        **valid_active_village,
        "episodeStart": False,
        "isZeroTimeRetry": True,
        "dtPrevYears": 0.0,
        "executedAction": None,
    }
    assert validate_r6_village_envelope(retry_v)["isZeroTimeRetry"] is True

    # Invalid village envelopes rejected
    for mutated, pattern in [
        ({k: v for k, v in valid_active_village.items() if k != "executedAction"}, "missing"),
        ({**valid_active_village, "campId": -1}, "campId"),
        ({**valid_active_village, "parentCampId": -2}, "parentCampId"),
        ({**valid_active_village, "isZeroTimeRetry": True, "dtPrevYears": 0.25}, "dtPrevYears"),
        ({**valid_active_village, "terminated": True, "isDormant": True}, "simultaneously"),
        ({**valid_active_village, "executedAction": "bad"}, "Mapping or None"),
    ]:
        with pytest.raises(BinaryWireError, match=pattern):
            validate_r6_village_envelope(mutated)
