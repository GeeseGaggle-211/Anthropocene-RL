"""Tests for Round 6 contiguous trajectory shards, CSR packing, and R2D2 chunk sampling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from anthropocene_rl.autonomous_v7.labor_worlds import (
    CALIBRATION_PARTITION,
    DIAGNOSTIC_POSTURE_SCOPE,
    HELD_OUT_TEST_PARTITION,
)
from anthropocene_rl.autonomous_v7.provenance import ProvenanceError, checkpoint_hash
from anthropocene_rl.r6.r6_trajectory_data import (
    EPISODE_INDEX_DTYPE,
    MANDATORY_STEP_COLUMNS,
    SOURCE_CONTINUATION,
    SOURCE_DAGGER,
    SOURCE_PPO,
    SOURCE_SEARCH,
    SOURCE_TEACHER,
    SOURCE_WPB,
    TRAJECTORY_SHARD_SCHEMA,
    CsrActivityArrays,
    SequenceChunkBatch,
    SequenceChunkSampler,
    SequenceChunkSpec,
    TrajectoryShard,
    TrajectoryShardDataset,
    pack_activities_csr,
    unpack_activities_csr,
    verify_trajectory_shard,
    write_trajectory_shard,
)


def _build_synthetic_shard_inputs(
    ep_lengths: list[int],
    *,
    world_seeds: list[int] | None = None,
    split_world_ids: list[int] | None = None,
    source_types: list[int] | None = None,
    with_payloads: bool = True,
    with_csr: bool = True,
    num_roles: int = 14,
    num_activities: int = 32,
    csr_feat_dim: int = 8,
    dormant_steps_by_ep: dict[int, set[int]] | None = None,
    actor_invalid_by_ep: dict[int, set[int]] | None = None,
    retry_steps_by_ep: dict[int, set[int]] | None = None,
    rng_seed: int = 123,
) -> tuple[
    NDArray[Any],
    dict[str, NDArray[Any]],
    dict[str, NDArray[Any]] | None,
    CsrActivityArrays | None,
    tuple[NDArray[np.float32], NDArray[np.bool_]] | None,
]:
    """Construct consistent episodes, step arrays, payloads, and optional CSR activities."""
    num_eps = len(ep_lengths)
    total_steps = sum(ep_lengths)
    rng = np.random.default_rng(rng_seed)

    if world_seeds is None:
        world_seeds = [90100 + i for i in range(num_eps)]
    if split_world_ids is None:
        split_world_ids = list(world_seeds)
    if source_types is None:
        source_types = [SOURCE_TEACHER] * num_eps
    dormant_map = dormant_steps_by_ep or {}
    actor_invalid_map = actor_invalid_by_ep or {}
    retry_map = retry_steps_by_ep or {}

    episodes = np.zeros(num_eps, dtype=EPISODE_INDEX_DTYPE)
    cursor = 0
    for ep_i, ep_len in enumerate(ep_lengths):
        episodes[ep_i] = (
            cursor,
            ep_len,
            world_seeds[ep_i],
            ep_i + 1,
            -1 if ep_i == 0 else 1,
            np.uint64(1000 + ep_i),
            np.uint64(0 if ep_i == 0 else 1000),
            -1 if ep_i == 0 else 3,
            source_types[ep_i],
            0,
            1,
            split_world_ids[ep_i],
        )
        cursor += ep_len

    turn_idx = np.zeros(total_steps, dtype=np.int32)
    decision_idx = np.zeros(total_steps, dtype=np.int32)
    dt_prev_years = np.zeros(total_steps, dtype=np.float32)
    dt_next_years = np.full(total_steps, 1.0, dtype=np.float32)
    season = np.zeros(total_steps, dtype=np.int8)
    season_phase = np.zeros(total_steps, dtype=np.float32)
    world_days = np.zeros(total_steps, dtype=np.float64)
    cumulative_years = np.zeros(total_steps, dtype=np.float64)
    episode_start = np.zeros(total_steps, dtype=np.bool_)
    terminated = np.zeros(total_steps, dtype=np.bool_)
    horizon_truncated = np.zeros(total_steps, dtype=np.bool_)
    is_retry = np.zeros(total_steps, dtype=np.bool_)
    is_dormant = np.zeros(total_steps, dtype=np.bool_)
    loss_valid_actor = np.ones(total_steps, dtype=np.bool_)
    loss_valid_critic = np.ones(total_steps, dtype=np.bool_)

    # Unique monotonic step tag per (ep, t) stored in payload for order checks.
    step_global_tag = np.zeros((total_steps, 2), dtype=np.int64)

    for ep_i, ep_len in enumerate(ep_lengths):
        start = int(episodes[ep_i]["ep_start"])
        ep_dormant = dormant_map.get(ep_i, set())
        ep_actor_invalid = actor_invalid_map.get(ep_i, set())
        ep_retry = retry_map.get(ep_i, set())
        dec = 0
        cum_y = 0.0
        for t in range(ep_len):
            idx = start + t
            step_global_tag[idx, 0] = ep_i
            step_global_tag[idx, 1] = t
            turn_idx[idx] = t
            if t == 0:
                episode_start[idx] = True
                dt_prev = 0.0
            elif t in ep_retry:
                is_retry[idx] = True
                dt_prev = 0.0
            else:
                dec += 1
                dt_prev = 0.25 if (t % 2 == 0) else 1.0
            decision_idx[idx] = dec
            dt_prev_years[idx] = dt_prev
            dt_next_years[idx] = 0.25 if ((t + 1) % 2 == 0) else 1.0
            cum_y += dt_prev
            cumulative_years[idx] = cum_y
            world_days[idx] = cum_y * 365.0
            season[idx] = t % 4
            season_phase[idx] = float((t % 4) * 0.25)
            if t == ep_len - 1:
                horizon_truncated[idx] = True
            if t in ep_dormant:
                is_dormant[idx] = True
                loss_valid_actor[idx] = False
                loss_valid_critic[idx] = False
            if t in ep_actor_invalid:
                loss_valid_actor[idx] = False

    step_arrays: dict[str, NDArray[Any]] = {
        "turn_idx": turn_idx,
        "decision_idx": decision_idx,
        "dt_prev_years": dt_prev_years,
        "dt_next_years": dt_next_years,
        "season": season,
        "season_phase": season_phase,
        "world_days": world_days,
        "cumulative_episode_years": cumulative_years,
        "episode_start": episode_start,
        "terminated": terminated,
        "horizon_truncated": horizon_truncated,
        "is_retry": is_retry,
        "is_dormant": is_dormant,
        "loss_valid_actor": loss_valid_actor,
        "loss_valid_critic": loss_valid_critic,
    }

    payload_arrays: dict[str, NDArray[Any]] | None = None
    if with_payloads:
        payload_arrays = {
            "obs_core": rng.standard_normal((total_steps, 6)).astype(np.float32),
            "step_tag": step_global_tag,
        }

    csr: CsrActivityArrays | None = None
    dense_ref: tuple[NDArray[np.float32], NDArray[np.bool_]] | None = None
    if with_csr:
        present = rng.random((total_steps, num_roles, num_activities)) < 0.08
        # Ensure dormant steps have zero active rows to exercise empty CSR rows.
        present[is_dormant] = False
        features = rng.standard_normal(
            (total_steps, num_roles, num_activities, csr_feat_dim)
        ).astype(np.float32)
        features[~present] = 0.0
        csr = pack_activities_csr(features, present)
        dense_ref = (features, present)

    return episodes, step_arrays, payload_arrays, csr, dense_ref


# ---------------------------------------------------------------------------
# 1. Constants & Structured Dtype
# ---------------------------------------------------------------------------


def test_constants_and_episode_index_dtype() -> None:
    assert TRAJECTORY_SHARD_SCHEMA == "model9-r6-trajectory-shard-v1"
    assert (
        SOURCE_TEACHER,
        SOURCE_DAGGER,
        SOURCE_SEARCH,
        SOURCE_CONTINUATION,
        SOURCE_PPO,
        SOURCE_WPB,
    ) == (0, 1, 2, 3, 4, 5)
    expected_dtype = np.dtype(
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
    assert expected_dtype == EPISODE_INDEX_DTYPE
    assert len(MANDATORY_STEP_COLUMNS) == 15
    assert MANDATORY_STEP_COLUMNS == (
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


# ---------------------------------------------------------------------------
# 2. CSR Activity Packing
# ---------------------------------------------------------------------------


def test_csr_lossless_roundtrip_and_compression() -> None:
    rng = np.random.default_rng(7)
    n_steps, num_roles, num_activities, feat_dim = 48, 14, 32, 84
    # ~30 active activities per step out of 448 (~6.7% density, typical r6 camp)
    present = rng.random((n_steps, num_roles, num_activities)) < (30.0 / 448.0)
    # Include an explicitly empty step (e.g., dormant camp)
    present[17] = False
    raw_features = rng.standard_normal((n_steps, num_roles, num_activities, feat_dim)).astype(
        np.float32
    )
    # Put sentinel garbage in absent entries to confirm they are discarded & zeroed on unpack
    noisy_features = raw_features.copy()
    noisy_features[~present] = 9999.0

    csr = pack_activities_csr(noisy_features, present)
    assert csr.indptr.dtype == np.int64
    assert csr.indptr.shape == (n_steps + 1,)
    assert csr.role_idx.dtype == np.uint8
    assert csr.act_id.dtype == np.uint8
    assert csr.features.dtype == np.float32
    assert csr.num_steps == n_steps
    assert csr.nnz == int(present.sum())
    assert csr.feature_dim == feat_dim

    dense_bytes = raw_features.nbytes + present.nbytes
    compression_ratio = dense_bytes / csr.nbytes
    assert compression_ratio > 10.0

    # Full round-trip
    out_feats, out_present = unpack_activities_csr(
        csr, 0, n_steps, num_roles=num_roles, num_activities=num_activities
    )
    assert out_feats.dtype == np.float32
    assert out_present.dtype == np.bool_
    assert np.array_equal(out_present, present)
    expected_clean = np.where(present[..., None], raw_features, np.float32(0.0))
    assert np.array_equal(out_feats, expected_clean)

    # Arbitrary slices including empty step & zero-length slice
    for start, stop in [(0, 1), (15, 22), (17, 18), (40, 48), (12, 12)]:
        sf, sp = unpack_activities_csr(
            csr, start, stop, num_roles=num_roles, num_activities=num_activities
        )
        assert np.array_equal(sp, present[start:stop])
        assert np.array_equal(sf, expected_clean[start:stop])


def test_csr_empty_and_validation_errors() -> None:
    # All-absent steps
    feats_empty = np.zeros((5, 14, 32, 4), dtype=np.float32)
    mask_empty = np.zeros((5, 14, 32), dtype=np.bool_)
    csr_empty = pack_activities_csr(feats_empty, mask_empty)
    assert csr_empty.nnz == 0
    assert csr_empty.features.shape == (0, 4)
    uf, up = unpack_activities_csr(csr_empty, 0, 5)
    assert np.array_equal(uf, feats_empty)
    assert np.array_equal(up, mask_empty)

    # Zero steps
    csr_zero = pack_activities_csr(
        np.zeros((0, 14, 32, 4), dtype=np.float32), np.zeros((0, 14, 32), dtype=np.bool_)
    )
    assert csr_zero.num_steps == 0
    uf0, up0 = unpack_activities_csr(csr_zero, 0, 0)
    assert uf0.shape == (0, 14, 32, 4)
    assert up0.shape == (0, 14, 32)

    # R > 255 or A > 255 refused
    with pytest.raises(ValueError, match="num_roles"):
        pack_activities_csr(
            np.zeros((1, 256, 2, 2), dtype=np.float32), np.zeros((1, 256, 2), dtype=np.bool_)
        )
    with pytest.raises(ValueError, match="num_activities"):
        pack_activities_csr(
            np.zeros((1, 2, 256, 2), dtype=np.float32), np.zeros((1, 2, 256), dtype=np.bool_)
        )

    # Object dtype & non-bool present refused
    with pytest.raises(ProvenanceError, match="object"):
        pack_activities_csr(np.empty((1, 2, 2, 2), dtype=object), np.zeros((1, 2, 2), dtype=bool))
    with pytest.raises(ValueError, match="bool"):
        pack_activities_csr(
            np.zeros((1, 2, 2, 2), dtype=np.float32),
            np.zeros((1, 2, 2), dtype=int),
        )

    # Unpack bounds, role/act overflow, duplicate entry, non-monotonic indptr
    present = np.zeros((2, 4, 5), dtype=np.bool_)
    present[0, 3, 4] = True
    csr = pack_activities_csr(np.ones((2, 4, 5, 3), dtype=np.float32), present)
    with pytest.raises(ValueError, match="out of bounds"):
        unpack_activities_csr(csr, 0, 3, num_roles=4, num_activities=5)
    with pytest.raises(ValueError, match="out of bounds"):
        unpack_activities_csr(csr, 2, 1, num_roles=4, num_activities=5)
    with pytest.raises(ValueError, match="role_idx"):
        unpack_activities_csr(csr, 0, 2, num_roles=3, num_activities=5)
    with pytest.raises(ValueError, match="act_id"):
        unpack_activities_csr(csr, 0, 2, num_roles=4, num_activities=4)

    with pytest.raises(ValueError, match="monotonically"):
        CsrActivityArrays(
            indptr=np.array([0, 2, 1], dtype=np.int64),
            role_idx=np.array([0], dtype=np.uint8),
            act_id=np.array([0], dtype=np.uint8),
            features=np.ones((1, 2), dtype=np.float32),
        )

    dup_csr = CsrActivityArrays(
        indptr=np.array([0, 2], dtype=np.int64),
        role_idx=np.array([1, 1], dtype=np.uint8),
        act_id=np.array([2, 2], dtype=np.uint8),
        features=np.ones((2, 3), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="duplicate"):
        unpack_activities_csr(dup_csr, 0, 1, num_roles=4, num_activities=5)


# ---------------------------------------------------------------------------
# 3. Shard Write, Mmap Read, Overwrite & Corruption Rejection
# ---------------------------------------------------------------------------


def test_shard_write_read_roundtrip_and_mmap(tmp_path: Path) -> None:
    episodes, step_arrays, payload_arrays, csr, dense_ref = _build_synthetic_shard_inputs(
        [10, 15],
        world_seeds=[90100, 90101],
        split_world_ids=[90100, 90101],
        source_types=[SOURCE_TEACHER, SOURCE_DAGGER],
        dormant_steps_by_ep={1: {4, 5}},
        retry_steps_by_ep={0: {3}},
    )
    assert payload_arrays is not None and csr is not None and dense_ref is not None

    shard_dir = tmp_path / "world-90100"
    record = write_trajectory_shard(
        shard_dir,
        episodes=episodes,
        step_arrays=step_arrays,
        payload_arrays=payload_arrays,
        csr_activities=csr,
        meta={"world_seed": 90100, "partition": "fitting", "tag": "unit-test"},
    )

    assert record["schema"] == TRAJECTORY_SHARD_SCHEMA
    assert record["num_episodes"] == 2
    assert record["num_steps"] == 25
    assert record["has_csr_activities"] is True
    assert (shard_dir / "meta.json").is_file()
    assert (shard_dir / "episodes.npy").is_file()
    for col in MANDATORY_STEP_COLUMNS:
        fname = f"step__{col}.npy"
        assert (shard_dir / fname).is_file()
        assert record["payload"][fname]["sha256"] == checkpoint_hash(shard_dir / fname)
    for name in payload_arrays:
        assert (shard_dir / f"payload__{name}.npy").is_file()
    for csr_file in (
        "csr__act_indptr.npy",
        "csr__act_role_idx.npy",
        "csr__act_act_id.npy",
        "csr__act_features.npy",
    ):
        assert (shard_dir / csr_file).is_file()

    # Open via TrajectoryShard and TrajectoryShardDataset
    shard = TrajectoryShard.open(shard_dir, for_training=True)
    assert shard.num_episodes == 2
    assert shard.num_steps == 25
    assert shard.split_world_ids == frozenset({90100, 90101})
    assert shard.world_seeds == frozenset({90100, 90101})
    assert shard.has_csr_activities
    assert isinstance(shard.episodes, np.memmap)
    assert isinstance(shard.payload_arrays["obs_core"], np.memmap)
    assert np.array_equal(shard.episodes, episodes)
    for col, expected in step_arrays.items():
        assert np.array_equal(shard.step_arrays[col], expected)
    for name, expected in payload_arrays.items():
        assert np.array_equal(shard.payload_arrays[name], expected)
    assert shard.csr_activities is not None
    uf, up = unpack_activities_csr(shard.csr_activities, 0, 25)
    assert np.array_equal(uf, dense_ref[0])
    assert np.array_equal(up, dense_ref[1])

    ds = TrajectoryShardDataset.open([shard_dir], for_training=True)
    assert ds.num_shards == 1
    assert ds.num_episodes == 2
    assert ds.num_steps == 25
    assert ds.has_csr_activities

    # Also test minimal shard without payload_arrays or csr_activities
    ep_min, steps_min, _, _, _ = _build_synthetic_shard_inputs(
        [6], with_payloads=False, with_csr=False
    )
    min_dir = tmp_path / "minimal"
    rec_min = write_trajectory_shard(
        min_dir, episodes=ep_min, step_arrays=steps_min, meta={"world_seed": 90102}
    )
    assert rec_min["has_csr_activities"] is False
    min_shard = TrajectoryShard.open(min_dir, for_training=True)
    assert min_shard.payload_arrays == {}
    assert min_shard.csr_activities is None


def test_write_refuses_overwrite_and_invalid_inputs(tmp_path: Path) -> None:
    episodes, step_arrays, payload_arrays, csr, _ = _build_synthetic_shard_inputs([8, 6])
    assert payload_arrays is not None and csr is not None

    shard_dir = tmp_path / "existing"
    write_trajectory_shard(
        shard_dir,
        episodes=episodes,
        step_arrays=step_arrays,
        payload_arrays=payload_arrays,
        csr_activities=csr,
        meta={"world_seed": 90100},
    )
    orig_meta_hash = checkpoint_hash(shard_dir / "meta.json")
    with pytest.raises(ProvenanceError, match="already exists"):
        write_trajectory_shard(
            shard_dir,
            episodes=episodes,
            step_arrays=step_arrays,
            meta={"world_seed": 90100},
        )
    assert checkpoint_hash(shard_dir / "meta.json") == orig_meta_hash

    # Bad array names & object dtype
    bad_dir = tmp_path / "bad-name"
    with pytest.raises(ProvenanceError, match="invalid r6 payload array name"):
        write_trajectory_shard(
            bad_dir,
            episodes=episodes,
            step_arrays=step_arrays,
            payload_arrays={"../escape": np.zeros(14, dtype=np.float32)},
            meta={"world_seed": 90100},
        )
    assert not bad_dir.exists()

    with pytest.raises(ProvenanceError, match="invalid r6 payload array name"):
        write_trajectory_shard(
            bad_dir,
            episodes=episodes,
            step_arrays=step_arrays,
            payload_arrays={"UpperCase": np.zeros(14, dtype=np.float32)},
            meta={"world_seed": 90100},
        )

    with pytest.raises(ProvenanceError, match="object"):
        write_trajectory_shard(
            bad_dir,
            episodes=episodes,
            step_arrays=step_arrays,
            payload_arrays={"bad_obj": np.array(["a"] * 14, dtype=object)},
            meta={"world_seed": 90100},
        )

    # Wrong episodes dtype
    wrong_ep = np.zeros(2, dtype=[("ep_start", "<i8"), ("ep_len", "<i4")])
    with pytest.raises(ProvenanceError, match="EPISODE_INDEX_DTYPE"):
        write_trajectory_shard(
            bad_dir, episodes=wrong_ep, step_arrays=step_arrays, meta={"world_seed": 90100}
        )

    # Non-contiguous episodes (gap / nonzero start / zero len)
    gap_ep = episodes.copy()
    gap_ep[1]["ep_start"] = 9
    with pytest.raises(ProvenanceError, match="contiguously"):
        write_trajectory_shard(
            bad_dir, episodes=gap_ep, step_arrays=step_arrays, meta={"world_seed": 90100}
        )

    nz_ep = episodes.copy()
    nz_ep[0]["ep_start"] = 1
    with pytest.raises(ProvenanceError, match="start at 0"):
        write_trajectory_shard(
            bad_dir, episodes=nz_ep, step_arrays=step_arrays, meta={"world_seed": 90100}
        )

    zero_len_ep = episodes.copy()
    zero_len_ep[0]["ep_len"] = 0
    with pytest.raises(ProvenanceError, match="positive ep_len"):
        write_trajectory_shard(
            bad_dir, episodes=zero_len_ep, step_arrays=step_arrays, meta={"world_seed": 90100}
        )

    # Missing mandatory step column
    missing_steps = {k: v for k, v in step_arrays.items() if k != "is_dormant"}
    with pytest.raises(ProvenanceError, match="missing mandatory step columns"):
        write_trajectory_shard(
            bad_dir, episodes=episodes, step_arrays=missing_steps, meta={"world_seed": 90100}
        )

    # Negative and NaN dt_prev_years / dt_next_years
    neg_dt = {k: v.copy() for k, v in step_arrays.items()}
    neg_dt["dt_prev_years"][2] = -0.1
    with pytest.raises(ProvenanceError, match="dt_prev_years must be non-negative"):
        write_trajectory_shard(
            bad_dir, episodes=episodes, step_arrays=neg_dt, meta={"world_seed": 90100}
        )

    nan_dt = {k: v.copy() for k, v in step_arrays.items()}
    nan_dt["dt_next_years"][1] = np.nan
    with pytest.raises(ProvenanceError, match="non-finite"):
        write_trajectory_shard(
            bad_dir, episodes=episodes, step_arrays=nan_dt, meta={"world_seed": 90100}
        )

    # Decreasing decision_idx inside an episode
    bad_dec = {k: v.copy() for k, v in step_arrays.items()}
    bad_dec["decision_idx"][3] = bad_dec["decision_idx"][2] - 1
    with pytest.raises(ProvenanceError, match="non-decreasing"):
        write_trajectory_shard(
            bad_dir, episodes=episodes, step_arrays=bad_dec, meta={"world_seed": 90100}
        )

    # Spliced episode: interior episode_start == True (e.g., parent/daughter splice)
    spliced = {k: v.copy() for k, v in step_arrays.items()}
    spliced["episode_start"][4] = True
    with pytest.raises(ProvenanceError, match="spliced"):
        write_trajectory_shard(
            bad_dir, episodes=episodes, step_arrays=spliced, meta={"world_seed": 90100}
        )

    # Missing episode_start == True at ep_start
    no_start = {k: v.copy() for k, v in step_arrays.items()}
    no_start["episode_start"][8] = False
    with pytest.raises(ProvenanceError, match="episode_start must be True"):
        write_trajectory_shard(
            bad_dir, episodes=episodes, step_arrays=no_start, meta={"world_seed": 90100}
        )

    # Sealed confirmation seed 3000-3059 in meta or episodes rejected via protocol.scan
    with pytest.raises(ProvenanceError, match="confirmation seed denied"):
        write_trajectory_shard(
            bad_dir, episodes=episodes, step_arrays=step_arrays, meta={"world_seed": 3005}
        )
    sealed_ep = episodes.copy()
    sealed_ep[0]["world_seed"] = 3010
    with pytest.raises(ProvenanceError, match="confirmation seed denied"):
        write_trajectory_shard(
            bad_dir, episodes=sealed_ep, step_arrays=step_arrays, meta={"world_seed": 90100}
        )


def test_open_rejects_corruption_pickle_and_schema_mismatch(tmp_path: Path) -> None:
    episodes, step_arrays, payload_arrays, csr, _ = _build_synthetic_shard_inputs([10])
    assert payload_arrays is not None and csr is not None

    def make_shard(name: str) -> Path:
        path = tmp_path / name
        write_trajectory_shard(
            path,
            episodes=episodes,
            step_arrays=step_arrays,
            payload_arrays=payload_arrays,
            csr_activities=csr,
            meta={"world_seed": 90100},
        )
        return path

    # 1. Byte flip corruption in a step array
    d1 = make_shard("corrupt-step")
    target = d1 / "step__dt_prev_years.npy"
    raw = bytearray(target.read_bytes())
    raw[-1] ^= 0xFF
    target.write_bytes(bytes(raw))
    with pytest.raises(ProvenanceError, match="hash/dtype/shape mismatch"):
        TrajectoryShardDataset.open([d1], for_training=True)

    # 2. Byte flip corruption in CSR array
    d2 = make_shard("corrupt-csr")
    csr_path = d2 / "csr__act_indptr.npy"
    raw_csr = bytearray(csr_path.read_bytes())
    raw_csr[-1] ^= 0x01
    csr_path.write_bytes(bytes(raw_csr))
    with pytest.raises(ProvenanceError, match="hash/dtype/shape mismatch"):
        verify_trajectory_shard(d2)

    # 3. Wrong schema in meta.json
    d3 = make_shard("wrong-schema")
    meta = json.loads((d3 / "meta.json").read_text())
    meta["schema"] = "model9-r5-legacy-v0"
    (d3 / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ProvenanceError, match="unsupported r6 trajectory shard schema"):
        TrajectoryShardDataset.open([d3], for_training=True)

    # 4. Rogue pickled object array dropped into directory
    d4 = make_shard("rogue-object")
    np.save(d4 / "payload__evil.npy", np.array([{"x": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ProvenanceError, match="failed to load"):
        TrajectoryShardDataset.open([d4], for_training=True)

    # 5. Missing meta.json
    d5 = make_shard("missing-meta")
    (d5 / "meta.json").unlink()
    with pytest.raises(ProvenanceError, match=r"missing meta\.json"):
        TrajectoryShardDataset.open([d5], for_training=True)

    # 6. Duplicate directory refused
    d6 = make_shard("valid-dup")
    with pytest.raises(ProvenanceError, match="duplicate trajectory shard"):
        TrajectoryShardDataset.open([d6, d6], for_training=True)

    # 7. Incompatible multi-shard datasets refused (payload/CSR mismatch)
    ep_nc, st_nc, _, _, _ = _build_synthetic_shard_inputs([6], with_payloads=False, with_csr=False)
    d7 = tmp_path / "no-payload-or-csr"
    write_trajectory_shard(d7, episodes=ep_nc, step_arrays=st_nc, meta={"world_seed": 90101})
    with pytest.raises(ProvenanceError, match="incompatible"):
        TrajectoryShardDataset.open([d6, d7], for_training=True)


# ---------------------------------------------------------------------------
# 4. World-Partition, Diagnostic-Posture & Disjoint-Split Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("meta_override", "ep_world_seeds", "ep_split_worlds", "expected_msg"),
    [
        ({"world_seed": 90154}, [90100], [90100], "reserved held-out worlds"),
        ({"world_seeds": [90100, 90158]}, [90100], [90100], "reserved held-out worlds"),
        ({"world_seed": 90100}, [90100], [90159], "reserved held-out worlds"),
        ({"world_seed": 90100}, [90156], [90100], "reserved held-out worlds"),
        (
            {"world_seed": 90100, "partition": HELD_OUT_TEST_PARTITION},
            [90100],
            [90100],
            "held-out-test",
        ),
        (
            {"world_seed": 90100, "partition": CALIBRATION_PARTITION},
            [90100],
            [90100],
            "calibration-set",
        ),
        (
            {"world_seed": 90100, "source_record": {"partition": CALIBRATION_PARTITION}},
            [90100],
            [90100],
            "calibration-set",
        ),
        (
            {"world_seed": 90100, "scope": DIAGNOSTIC_POSTURE_SCOPE},
            [90100],
            [90100],
            DIAGNOSTIC_POSTURE_SCOPE,
        ),
        (
            {"world_seed": 90100, "options": {"scope": DIAGNOSTIC_POSTURE_SCOPE}},
            [90100],
            [90100],
            DIAGNOSTIC_POSTURE_SCOPE,
        ),
    ],
)
def test_training_guards_refuse_protected_shards_but_eval_allows(
    tmp_path: Path,
    meta_override: dict[str, Any],
    ep_world_seeds: list[int],
    ep_split_worlds: list[int],
    expected_msg: str,
) -> None:
    episodes, step_arrays, payload_arrays, csr, _ = _build_synthetic_shard_inputs(
        [8], world_seeds=ep_world_seeds, split_world_ids=ep_split_worlds
    )
    shard_dir = tmp_path / "guarded-shard"
    write_trajectory_shard(
        shard_dir,
        episodes=episodes,
        step_arrays=step_arrays,
        payload_arrays=payload_arrays,
        csr_activities=csr,
        meta=meta_override,
    )

    with pytest.raises(ValueError, match=expected_msg):
        TrajectoryShardDataset.open([shard_dir], for_training=True)

    # Audit / evaluation mode (for_training=False) can still read the shard cleanly.
    eval_ds = TrajectoryShardDataset.open([shard_dir], for_training=False)
    assert eval_ds.num_episodes == 1
    assert eval_ds.num_steps == 8


def test_assert_disjoint_splits(tmp_path: Path) -> None:
    ep_a, steps_a, pay_a, csr_a, _ = _build_synthetic_shard_inputs(
        [6, 6], world_seeds=[90100, 90101], split_world_ids=[90100, 90101]
    )
    ep_b, steps_b, pay_b, csr_b, _ = _build_synthetic_shard_inputs(
        [6, 6], world_seeds=[90180, 90181], split_world_ids=[90180, 90181]
    )
    # Different world_seed (90201) but overlapping split_world_id (90101)
    ep_leak, steps_leak, pay_leak, csr_leak, _ = _build_synthetic_shard_inputs(
        [6], world_seeds=[90201], split_world_ids=[90101]
    )
    # Second training source shard (DAgger) for the same training world 90100
    ep_dag, steps_dag, pay_dag, csr_dag, _ = _build_synthetic_shard_inputs(
        [6],
        world_seeds=[90100],
        split_world_ids=[90100],
        source_types=[SOURCE_DAGGER],
    )

    dir_a = tmp_path / "train-a"
    dir_b = tmp_path / "cal-b"
    dir_leak = tmp_path / "cal-leak"
    dir_dag = tmp_path / "train-dagger"
    write_trajectory_shard(
        dir_a,
        episodes=ep_a,
        step_arrays=steps_a,
        payload_arrays=pay_a,
        csr_activities=csr_a,
        meta={"partition": "fitting"},
    )
    write_trajectory_shard(
        dir_b,
        episodes=ep_b,
        step_arrays=steps_b,
        payload_arrays=pay_b,
        csr_activities=csr_b,
        meta={"partition": CALIBRATION_PARTITION},
    )
    write_trajectory_shard(
        dir_leak,
        episodes=ep_leak,
        step_arrays=steps_leak,
        payload_arrays=pay_leak,
        csr_activities=csr_leak,
        meta={"partition": CALIBRATION_PARTITION},
    )
    write_trajectory_shard(
        dir_dag,
        episodes=ep_dag,
        step_arrays=steps_dag,
        payload_arrays=pay_dag,
        csr_activities=csr_dag,
        meta={"partition": "fitting"},
    )

    train_ds = TrajectoryShardDataset.open([dir_a, dir_dag], for_training=True)
    cal_clean = TrajectoryShardDataset.open([dir_b], for_training=False)
    cal_leak = TrajectoryShardDataset.open([dir_leak], for_training=False)

    train_ds.assert_disjoint_splits(cal_clean)
    cal_clean.assert_disjoint_splits(train_ds)

    with pytest.raises(ProvenanceError, match="90101"):
        train_ds.assert_disjoint_splits(cal_leak)


# ---------------------------------------------------------------------------
# 5. Full-Episode & R2D2 Burn-In Chunking (Exact Once-Per-Step Coverage)
# ---------------------------------------------------------------------------


def test_full_episode_mode_and_tight_batch_padding(tmp_path: Path) -> None:
    ep_lengths = [1, 12, 64]
    episodes, step_arrays, payload_arrays, csr, _ = _build_synthetic_shard_inputs(ep_lengths)
    shard_dir = tmp_path / "full-ep"
    write_trajectory_shard(
        shard_dir,
        episodes=episodes,
        step_arrays=step_arrays,
        payload_arrays=payload_arrays,
        csr_activities=csr,
        meta={"partition": "fitting"},
    )
    ds = TrajectoryShardDataset.open([shard_dir], for_training=True)
    sampler = SequenceChunkSampler(ds, batch_size=2, max_full_episode_len=64, seed=11)

    assert sampler.num_chunks == 3
    assert len(sampler) == 2
    for ep_i, spec in enumerate(sampler.chunks):
        assert isinstance(spec, SequenceChunkSpec)
        assert spec.burn_len == 0
        assert spec.train_len == ep_lengths[ep_i]
        assert spec.ep_offset == 0

    batches = list(sampler.iter_batches(epoch=0))
    assert len(batches) == 2
    for batch in batches:
        assert isinstance(batch, SequenceChunkBatch)
        expected_tmax = max(spec.total_len for spec in batch.chunks)
        assert batch.max_len == expected_tmax
        assert not np.any(batch.burn_in_mask)
        for b_i, spec in enumerate(batch.chunks):
            assert np.all(batch.valid_mask[b_i, : spec.total_len])
            assert not np.any(batch.valid_mask[b_i, spec.total_len :])
            assert not np.any(batch.loss_valid_actor[b_i, spec.total_len :])
            assert not np.any(batch.loss_valid_critic[b_i, spec.total_len :])
            # Padded payload tail must be exact zeros
            assert np.all(batch.payload_arrays["obs_core"][b_i, spec.total_len :] == 0.0)


@pytest.mark.parametrize(
    ("ep_lengths", "max_full", "train_len", "burn_in_len"),
    [
        ([20, 64, 65, 96, 100, 135], 64, 32, 8),
        ([5, 11, 20], 10, 4, 8),  # burn_in_len > train_len edge case
        ([70], 64, 32, 0),  # burn_in_len == 0 edge case
    ],
)
def test_r2d2_burn_in_exact_once_per_step_coverage(
    tmp_path: Path,
    ep_lengths: list[int],
    max_full: int,
    train_len: int,
    burn_in_len: int,
) -> None:
    episodes, step_arrays, payload_arrays, csr, _ = _build_synthetic_shard_inputs(
        ep_lengths,
        source_types=[
            [
                SOURCE_TEACHER,
                SOURCE_DAGGER,
                SOURCE_SEARCH,
                SOURCE_CONTINUATION,
                SOURCE_PPO,
                SOURCE_WPB,
            ][i % 6]
            for i in range(len(ep_lengths))
        ],
    )
    shard_dir = tmp_path / "r2d2"
    write_trajectory_shard(
        shard_dir,
        episodes=episodes,
        step_arrays=step_arrays,
        payload_arrays=payload_arrays,
        csr_activities=csr,
        meta={"partition": "fitting"},
    )
    ds = TrajectoryShardDataset.open([shard_dir], for_training=True)
    sampler = SequenceChunkSampler(
        ds,
        batch_size=3,
        max_full_episode_len=max_full,
        train_len=train_len,
        burn_in_len=burn_in_len,
        seed=42,
    )

    trained_counts: dict[tuple[int, int], int] = {}
    for batch in sampler.iter_batches(epoch=0):
        step_tags = batch.payload_arrays["step_tag"]
        for b_i, spec in enumerate(batch.chunks):
            t_len = spec.total_len
            b_len = spec.burn_len
            # Burn-in mask exact span and zero loss validity
            assert np.all(batch.burn_in_mask[b_i, :b_len])
            assert not np.any(batch.burn_in_mask[b_i, b_len:])
            assert not np.any(batch.loss_valid_actor[b_i, :b_len])
            assert not np.any(batch.loss_valid_critic[b_i, :b_len])
            assert not np.any(batch.step_arrays["loss_valid_actor"][b_i, :b_len])
            assert not np.any(batch.step_arrays["loss_valid_critic"][b_i, :b_len])
            # Valid timesteps strictly contiguous in original episode order
            valid_tags = step_tags[b_i, :t_len]
            assert np.all(valid_tags[:, 0] == spec.episode_idx)
            expected_ts = np.arange(spec.ep_offset, spec.ep_offset + t_len, dtype=np.int64)
            assert np.array_equal(valid_tags[:, 1], expected_ts)

            # Record trained positions (valid_mask & ~burn_in_mask)
            trained_pos = np.nonzero(batch.valid_mask[b_i] & ~batch.burn_in_mask[b_i])[0]
            assert np.array_equal(trained_pos, np.arange(b_len, t_len))
            for pos in trained_pos:
                key = (int(step_tags[b_i, pos, 0]), int(step_tags[b_i, pos, 1]))
                trained_counts[key] = trained_counts.get(key, 0) + 1

    expected_keys = {
        (ep_i, t) for ep_i, ep_len in enumerate(ep_lengths) for t in range(ep_len)
    }
    assert set(trained_counts.keys()) == expected_keys
    assert all(count == 1 for count in trained_counts.values())


# ---------------------------------------------------------------------------
# 6. Mid-Episode Dormant & loss_valid=False Preservation
# ---------------------------------------------------------------------------


def test_mid_episode_dormant_and_loss_valid_false_preserved(tmp_path: Path) -> None:
    # Ep 0 (len=20, full-episode): dormant at t={5,6,7}, actor-invalid at t={12}, retry at t={15}
    # Ep 1 (len=80, R2D2 burn-in): dormant spans chunk boundary t={30,31,32,33} and t={50},
    # actor-invalid-only at t={40, 70}
    dormant_map = {0: {5, 6, 7}, 1: {30, 31, 32, 33, 50}}
    actor_invalid_map = {0: {12}, 1: {40, 70}}
    retry_map = {0: {15}, 1: {10, 66}}

    episodes, step_arrays, payload_arrays, csr, _ = _build_synthetic_shard_inputs(
        [20, 80],
        dormant_steps_by_ep=dormant_map,
        actor_invalid_by_ep=actor_invalid_map,
        retry_steps_by_ep=retry_map,
    )
    shard_dir = tmp_path / "dormant-shard"
    write_trajectory_shard(
        shard_dir,
        episodes=episodes,
        step_arrays=step_arrays,
        payload_arrays=payload_arrays,
        csr_activities=csr,
        meta={"partition": "fitting"},
    )
    ds = TrajectoryShardDataset.open([shard_dir], for_training=True)
    sampler = SequenceChunkSampler(
        ds, batch_size=2, max_full_episode_len=64, train_len=32, burn_in_len=8, seed=3
    )

    seen_dormant_in_train: dict[int, set[int]] = {0: set(), 1: set()}
    seen_actor_invalid_only: dict[int, set[int]] = {0: set(), 1: set()}
    seen_retry: dict[int, set[int]] = {0: set(), 1: set()}
    seen_dormant_in_burnin: set[int] = set()

    for batch in sampler.iter_batches(epoch=0):
        tags = batch.payload_arrays["step_tag"]
        for b_i, spec in enumerate(batch.chunks):
            t_len = spec.total_len
            # Nothing ever dropped: chunk length matches exact spec
            assert int(batch.lengths[b_i]) == t_len
            assert int(batch.valid_mask[b_i].sum()) == t_len
            for pos in range(t_len):
                ep_i = int(tags[b_i, pos, 0])
                ep_t = int(tags[b_i, pos, 1])
                in_burn = bool(batch.burn_in_mask[b_i, pos])
                dorm = bool(batch.step_arrays["is_dormant"][b_i, pos])
                retry = bool(batch.step_arrays["is_retry"][b_i, pos])
                lva = bool(batch.loss_valid_actor[b_i, pos])
                lvc = bool(batch.loss_valid_critic[b_i, pos])
                assert lva == bool(batch.step_arrays["loss_valid_actor"][b_i, pos])
                assert lvc == bool(batch.step_arrays["loss_valid_critic"][b_i, pos])

                if in_burn:
                    assert not lva and not lvc
                    if ep_i == 1 and dorm:
                        seen_dormant_in_burnin.add(ep_t)
                else:
                    if dorm:
                        seen_dormant_in_train[ep_i].add(ep_t)
                        assert not lva and not lvc
                    elif ep_t in actor_invalid_map[ep_i]:
                        seen_actor_invalid_only[ep_i].add(ep_t)
                        assert not lva and lvc
                    else:
                        assert lva and lvc
                    if retry:
                        seen_retry[ep_i].add(ep_t)
                        assert float(batch.step_arrays["dt_prev_years"][b_i, pos]) == 0.0

    assert seen_dormant_in_train == dormant_map
    assert seen_actor_invalid_only == actor_invalid_map
    assert seen_retry == retry_map
    # Chunk 1 of ep 1 burns in [24, 32), which includes dormant steps {30, 31}!
    assert seen_dormant_in_burnin == {30, 31}


# ---------------------------------------------------------------------------
# 7. Deterministic Epoch Shuffling & On-Demand CSR Unpacking
# ---------------------------------------------------------------------------


def test_deterministic_epoch_shuffling_and_csr_unpacking(tmp_path: Path) -> None:
    ep_lengths_0 = [12, 72, 18, 90]
    ep_lengths_1 = [25, 68, 15]
    ep0, st0, pay0, csr0, ref0 = _build_synthetic_shard_inputs(
        ep_lengths_0, world_seeds=[90100, 90101, 90102, 90103], rng_seed=10
    )
    ep1, st1, pay1, csr1, ref1 = _build_synthetic_shard_inputs(
        ep_lengths_1, world_seeds=[90104, 90105, 90106], rng_seed=20
    )
    assert ref0 is not None and ref1 is not None

    dir0 = tmp_path / "shard-0"
    dir1 = tmp_path / "shard-1"
    write_trajectory_shard(
        dir0,
        episodes=ep0,
        step_arrays=st0,
        payload_arrays=pay0,
        csr_activities=csr0,
        meta={"partition": "fitting"},
    )
    write_trajectory_shard(
        dir1,
        episodes=ep1,
        step_arrays=st1,
        payload_arrays=pay1,
        csr_activities=csr1,
        meta={"partition": "fitting"},
    )

    ds = TrajectoryShardDataset.open([dir0, dir1], for_training=True)
    sampler_a = SequenceChunkSampler(ds, batch_size=3, seed=100)
    sampler_b = SequenceChunkSampler(ds, batch_size=3, seed=100)
    sampler_c = SequenceChunkSampler(ds, batch_size=3, seed=200)

    # Exact deterministic match with np.random.default_rng(seed + epoch)
    for epoch in (0, 1, 2):
        expected = np.random.default_rng(100 + epoch).permutation(sampler_a.num_chunks)
        assert np.array_equal(sampler_a.chunk_order(epoch), expected)
        assert np.array_equal(sampler_a.chunk_order(epoch), sampler_b.chunk_order(epoch))

    assert not np.array_equal(sampler_a.chunk_order(0), sampler_a.chunk_order(1))
    assert not np.array_equal(sampler_a.chunk_order(0), sampler_c.chunk_order(0))

    # Same epoch yields bit-identical batches; unpack_csr=False skips unpacking
    batches_a0 = list(sampler_a.iter_batches(epoch=0, unpack_csr=False))
    batches_b0 = list(sampler_b.iter_batches(epoch=0, unpack_csr=False))
    assert len(batches_a0) == len(batches_b0) == len(sampler_a)
    for ba, bb in zip(batches_a0, batches_b0, strict=True):
        assert ba.chunks == bb.chunks
        assert ba.csr_activities_features is None
        assert ba.csr_activities_present is None
        assert np.array_equal(ba.payload_arrays["obs_core"], bb.payload_arrays["obs_core"])

    # On-demand CSR unpacking matches exact dense reference on valid span & zeros on padding,
    # and covers every (shard_idx, ep_idx, t) across both shards exactly once.
    dense_by_shard = [ref0, ref1]
    multi_shard_counts: dict[tuple[int, int, int], int] = {}
    for batch in sampler_a.iter_batches(epoch=1, unpack_csr=True, num_roles=14, num_activities=32):
        assert not isinstance(batch.payload_arrays["obs_core"], np.memmap)
        assert batch.csr_activities_features is not None
        assert batch.csr_activities_present is not None
        assert batch.csr_activities_features.shape == (
            batch.batch_size,
            batch.max_len,
            14,
            32,
            8,
        )
        assert batch.csr_activities_present.shape == (batch.batch_size, batch.max_len, 14, 32)
        for b_i, spec in enumerate(batch.chunks):
            shard = ds.shards[spec.shard_idx]
            assert batch.episodes[b_i] == shard.episodes[spec.episode_idx]
            ref_f, ref_p = dense_by_shard[spec.shard_idx]
            t_len = spec.total_len
            assert np.array_equal(
                batch.csr_activities_features[b_i, :t_len], ref_f[spec.start : spec.stop]
            )
            assert np.array_equal(
                batch.csr_activities_present[b_i, :t_len], ref_p[spec.start : spec.stop]
            )
            assert np.all(batch.csr_activities_features[b_i, t_len:] == 0.0)
            assert not np.any(batch.csr_activities_present[b_i, t_len:])
            for t_local in range(spec.train_ep_start, spec.train_ep_stop):
                key = (spec.shard_idx, spec.episode_idx, t_local)
                multi_shard_counts[key] = multi_shard_counts.get(key, 0) + 1

    expected_multi = {
        (0, ep_i, t) for ep_i, ep_len in enumerate(ep_lengths_0) for t in range(ep_len)
    } | {(1, ep_i, t) for ep_i, ep_len in enumerate(ep_lengths_1) for t in range(ep_len)}
    assert set(multi_shard_counts.keys()) == expected_multi
    assert all(c == 1 for c in multi_shard_counts.values())

    # drop_last behavior
    drop_sampler = SequenceChunkSampler(ds, batch_size=3, seed=100, drop_last=True)
    drop_batches = list(drop_sampler.iter_batches(epoch=0))
    assert len(drop_batches) == len(drop_sampler) == sampler_a.num_chunks // 3
    assert all(b.batch_size == 3 for b in drop_batches)

    # Requesting unpack_csr=True on a shard without CSR raises ValueError
    ep_nc, st_nc, _, _, _ = _build_synthetic_shard_inputs([5], with_payloads=False, with_csr=False)
    dir_nc = tmp_path / "no-csr"
    write_trajectory_shard(dir_nc, episodes=ep_nc, step_arrays=st_nc, meta={"partition": "fitting"})
    ds_nc = TrajectoryShardDataset.open([dir_nc], for_training=True)
    sampler_nc = SequenceChunkSampler(ds_nc, batch_size=1)
    with pytest.raises(ValueError, match="no CSR activity arrays"):
        list(sampler_nc.iter_batches(epoch=0, unpack_csr=True))
