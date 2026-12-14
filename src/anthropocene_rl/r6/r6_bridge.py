"""Round 6 Contract-14 / Schema-33 simulator bridge client (JSON-lines & ``binary-v1``).

Implements the Python subprocess bridge client for ``Model9BridgeProgram.cs``
(``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md`` §2.1, §2.2, §6.4, §7.3,
``IF-1``, ``IF-2``, ``IF-7``):

- Fail-closed Contract ``14`` / Schema ``33`` handshake via
  :func:`anthropocene_rl.r6.r6_contracts.validate_r6_schema_handshake`.
- Transparent ``transport="binary-v1"`` (``0x414E5436`` length-prefixed slab)
  and ``transport="json"`` parsing producing identical ``R6StepResponse`` views
  and byte-exact ``float32``/``uint8``/``int32``/``int64`` tensors.
- First-class dormant camp handling: ``isDormant=True`` with ``observation=None``
  and ``terminated=False`` is separated cleanly into ``dormant_villages`` without
  ever raising ``ValueError`` (fixing ``labor_bridge.py:1924, 2069``).
- Strict actor/critic observation isolation via
  :func:`anthropocene_rl.r6.r6_privileged.assert_actor_batch_isolated`.
- Zero-time retry validation (``validate_labor`` verifying ``isZeroTimeRetry=True``)
  and 1-to-1 ``fork_with_memory`` / ``restore_with_memory`` pairing with
  :class:`RecurrentStateTable` and :class:`RecurrentBranchRunner`
  (:class:`BranchSimBackend` compliant).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import select
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Final, Literal, cast, overload

import numpy as np
from numpy.typing import NDArray

from anthropocene_rl.r6.r6_binary_wire import (
    SUPPORTED_SLAB_DTYPES,
    read_bridge_frame,
    validate_r6_step_envelope,
    validate_r6_village_envelope,
)
from anthropocene_rl.r6.r6_branches import BranchSimStep, RecurrentBranchFork
from anthropocene_rl.r6.r6_contracts import (
    BINARY_TRANSPORT_NAME,
    JSON_TRANSPORT_NAME,
    R6SchemaHandshake,
    validate_r6_schema_handshake,
)
from anthropocene_rl.r6.r6_memory import RecurrentStateTable
from anthropocene_rl.r6.r6_privileged import assert_actor_batch_isolated

TransportMode = Literal["binary-v1", "json"]

DEFAULT_OPENING_PROFILE: Final[str] = "AnnualLandFoodOpeningConfig"
DEFAULT_EPISODE_HORIZON_YEARS: Final[float] = 1000.0
DEFAULT_MAX_DECISIONS: Final[int] = 256
DEFAULT_TIMEOUT_S: Final[float] = 120.0


class BridgeProtocolError(ValueError):
    """Raised on malformed bridge responses, protocol errors, or camp-set mismatches."""


@dataclass(frozen=True)
class R6BridgeConfig:
    """Configuration for launching and communicating with an ``r6`` bridge process."""

    command: Sequence[str]
    transport: TransportMode = "binary-v1"
    opening_profile: str = DEFAULT_OPENING_PROFILE
    sim_rules: str = ""
    episode_horizon_years: float = DEFAULT_EPISODE_HORIZON_YEARS
    max_decisions: int = DEFAULT_MAX_DECISIONS
    include_privileged: bool = True
    cwd: Path | None = None
    timeout_s: float = DEFAULT_TIMEOUT_S

    def __post_init__(self) -> None:
        if isinstance(self.command, (str, bytes)) or not self.command:
            raise ValueError("command must be a non-empty sequence of strings")
        cmd_tuple = tuple(str(arg) for arg in self.command)
        object.__setattr__(self, "command", cmd_tuple)
        if self.transport not in (BINARY_TRANSPORT_NAME, JSON_TRANSPORT_NAME):
            raise ValueError(
                f"transport must be {BINARY_TRANSPORT_NAME!r} or {JSON_TRANSPORT_NAME!r}, "
                f"got {self.transport!r}"
            )
        if not isinstance(self.opening_profile, str) or not self.opening_profile:
            raise ValueError("opening_profile must be a non-empty string")
        if not isinstance(self.sim_rules, str):
            raise ValueError("sim_rules must be a string")
        if not math.isfinite(self.episode_horizon_years) or self.episode_horizon_years <= 0.0:
            raise ValueError(
                f"episode_horizon_years must be finite > 0, got {self.episode_horizon_years!r}"
            )
        if (
            isinstance(self.max_decisions, bool)
            or not isinstance(self.max_decisions, int)
            or self.max_decisions <= 0
        ):
            raise ValueError(f"max_decisions must be positive int, got {self.max_decisions!r}")
        if not isinstance(self.include_privileged, bool):
            raise ValueError("include_privileged must be bool")
        if self.cwd is not None and not isinstance(self.cwd, Path):
            object.__setattr__(self, "cwd", Path(self.cwd))
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be finite > 0, got {self.timeout_s!r}")


@dataclass(frozen=True)
class R6ResetOptions:
    """Per-episode reset parameters sent on ``{"op": "reset", ...}``."""

    world_seed: int
    opening_profile: str | None = None
    episode_horizon_years: float | None = None
    max_decisions: int | None = None
    snapshot_b64: str | None = None
    extra_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.world_seed, bool) or not isinstance(self.world_seed, int):
            raise ValueError(f"world_seed must be int, got {self.world_seed!r}")
        if self.opening_profile is not None and (
            not isinstance(self.opening_profile, str) or not self.opening_profile
        ):
            raise ValueError("opening_profile must be a non-empty string or None")
        if self.episode_horizon_years is not None and (
            not math.isfinite(self.episode_horizon_years) or self.episode_horizon_years <= 0.0
        ):
            raise ValueError("episode_horizon_years must be finite > 0 or None")
        if self.max_decisions is not None and (
            isinstance(self.max_decisions, bool)
            or not isinstance(self.max_decisions, int)
            or self.max_decisions <= 0
        ):
            raise ValueError("max_decisions must be positive int or None")
        if self.snapshot_b64 is not None and not isinstance(self.snapshot_b64, str):
            raise ValueError("snapshot_b64 must be str or None")
        if not isinstance(self.extra_options, Mapping):
            raise ValueError("extra_options must be a Mapping")

    def to_wire_payload(self, config: R6BridgeConfig) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "op": "reset",
            "seed": self.world_seed,
            "transport": config.transport,
            "openingProfile": (
                config.opening_profile if self.opening_profile is None else self.opening_profile
            ),
            "episodeHorizonYears": (
                config.episode_horizon_years
                if self.episode_horizon_years is None
                else self.episode_horizon_years
            ),
            "maxDecisions": (
                config.max_decisions if self.max_decisions is None else self.max_decisions
            ),
            "includePrivileged": config.include_privileged,
        }
        if self.snapshot_b64 is not None:
            payload["snapshotB64"] = self.snapshot_b64
        for key, value in self.extra_options.items():
            if key in payload:
                raise ValueError(f"extra_options key {key!r} collides with canonical reset field")
            payload[key] = value
        return payload


@dataclass(frozen=True)
class R6VillageStepView:
    """Validated per-village observation, lifecycle, and critic-only privileged view."""

    camp_id: int
    parent_camp_id: int
    is_dormant: bool
    episode_start: bool
    terminated: bool
    founded: bool
    dt_prev_years: float
    dt_next_years: float
    is_zero_time_retry: bool
    executed_action: Mapping[str, Any] | None
    observation: Mapping[str, NDArray[Any]] | None
    privileged: Mapping[str, NDArray[Any]] | None = None
    reward: float = 0.0
    raw: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class R6StepResponse:
    """Validated step/reset/validate_labor response separating active, dormant, and extinct."""

    turn: int
    world_days: float
    next_interval_years: float
    season: int
    season_phase: float
    smooth_calendar_active: bool
    cumulative_episode_years: float
    horizon_truncated: bool
    fingerprint: str
    villages: tuple[R6VillageStepView, ...]
    active_villages: Mapping[int, R6VillageStepView]
    dormant_villages: Mapping[int, R6VillageStepView]
    terminated_villages: Mapping[int, R6VillageStepView]
    privileged: Mapping[int, Mapping[str, NDArray[Any]]]
    binary_tensors: Mapping[str, NDArray[Any]]
    raw_header: Mapping[str, Any] = field(default_factory=dict)

    @property
    def active_camp_ids(self) -> frozenset[int]:
        return frozenset(self.active_villages.keys())

    @property
    def dormant_camp_ids(self) -> frozenset[int]:
        return frozenset(self.dormant_villages.keys())

    @property
    def terminated_camp_ids(self) -> frozenset[int]:
        return frozenset(self.terminated_villages.keys())

    def to_branch_sim_step(self) -> BranchSimStep:
        """Project this bridge response into a :class:`BranchSimStep` for branch runners."""
        dt_prev = 0.0
        for view in self.villages:
            if not view.is_zero_time_retry and view.dt_prev_years > 0.0:
                dt_prev = view.dt_prev_years
                break
        return BranchSimStep(
            world_days=self.world_days,
            villages=tuple(v.raw for v in self.villages),
            observations={
                cid: view.observation
                for cid, view in self.active_villages.items()
                if view.observation is not None
            },
            rewards={view.camp_id: view.reward for view in self.villages},
            active_camp_ids=self.active_camp_ids,
            dormant_camp_ids=self.dormant_camp_ids,
            dt_prev_years=dt_prev,
            step_digest=self.fingerprint,
        )


def _contains_bool(obj: Any) -> bool:
    if isinstance(obj, bool):
        return True
    if isinstance(obj, list):
        return any(_contains_bool(item) for item in obj)
    return False


def _coerce_wire_tensor(
    key: str,
    value: Any,
    binary_tensors: Mapping[str, NDArray[Any]],
) -> NDArray[Any]:
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, Mapping):
        if "$slab" in value:
            slab_key = value["$slab"]
            if not isinstance(slab_key, str) or slab_key not in binary_tensors:
                raise BridgeProtocolError(
                    f"missing binary-v1 slab tensor {slab_key!r} referenced by {key!r}"
                )
            return binary_tensors[slab_key]
        if "dtype" in value and "data" in value:
            dtype_name = value["dtype"]
            if not isinstance(dtype_name, str) or dtype_name not in SUPPORTED_SLAB_DTYPES:
                raise BridgeProtocolError(f"unsupported inline tensor dtype {dtype_name!r}")
            arr = np.asarray(value["data"], dtype=SUPPORTED_SLAB_DTYPES[dtype_name])
            if "shape" in value:
                arr = arr.reshape(tuple(int(d) for d in value["shape"]))
            return arr
        raise BridgeProtocolError(f"malformed tensor descriptor for {key!r}")

    if _contains_bool(value) or key.endswith(("_present", "_mask")):
        return np.asarray(value, dtype=SUPPORTED_SLAB_DTYPES["uint8"])
    if key.endswith(("_ids", "_idx", "_indices")):
        return np.asarray(value, dtype=SUPPORTED_SLAB_DTYPES["int32"])
    return np.asarray(value, dtype=SUPPORTED_SLAB_DTYPES["float32"])


def _extract_prefixed_slab_tensors(
    binary_tensors: Mapping[str, NDArray[Any]],
    prefixes: tuple[str, ...],
) -> dict[str, NDArray[Any]]:
    out: dict[str, NDArray[Any]] = {}
    for slab_key, arr in binary_tensors.items():
        for prefix in prefixes:
            if slab_key.startswith(prefix):
                tensor_key = slab_key.removeprefix(prefix)
                if not tensor_key:
                    raise BridgeProtocolError(f"empty tensor key in binary slab entry {slab_key!r}")
                out[tensor_key] = arr
                break
    return out


def parse_r6_step_response(
    header: Mapping[str, Any],
    binary_tensors: Mapping[str, NDArray[Any]] | None = None,
    *,
    expect_retry: bool | None = None,
) -> R6StepResponse:
    """Validate and parse a bridge step/reset/validate_labor frame into ``R6StepResponse``."""
    tensors = {} if binary_tensors is None else dict(binary_tensors)
    validated_step = validate_r6_step_envelope(header)

    raw_villages = header.get("villages")
    if not isinstance(raw_villages, Sequence) or isinstance(raw_villages, (str, bytes)):
        raise BridgeProtocolError("step response must include a 'villages' sequence")

    turn_raw = validated_step.get("turn", 0)
    turn = int(turn_raw) if turn_raw is not None else 0
    fingerprint = str(validated_step.get("fingerprint", ""))

    views: list[R6VillageStepView] = []
    active_map: dict[int, R6VillageStepView] = {}
    dormant_map: dict[int, R6VillageStepView] = {}
    terminated_map: dict[int, R6VillageStepView] = {}
    privileged_map: dict[int, Mapping[str, NDArray[Any]]] = {}
    seen_camps: set[int] = set()

    for idx, raw_village in enumerate(raw_villages):
        validated_v = validate_r6_village_envelope(raw_village)
        camp_id = int(validated_v["campId"])
        if camp_id in seen_camps:
            raise BridgeProtocolError(f"duplicate campId {camp_id} in villages[{idx}]")
        seen_camps.add(camp_id)

        is_dormant = bool(validated_v["isDormant"])
        terminated = bool(validated_v.get("terminated", False))
        founded = bool(validated_v.get("founded", False))
        is_retry = bool(validated_v["isZeroTimeRetry"])

        if expect_retry is True and not is_retry:
            raise BridgeProtocolError(
                f"validate_labor expected isZeroTimeRetry=True for camp {camp_id}"
            )
        if expect_retry is False and is_retry:
            raise BridgeProtocolError(
                f"committed step_labor refused unexpected isZeroTimeRetry=True for camp {camp_id}"
            )

        # Decode critic-only privileged tensors (never mixed into actor observation dict).
        priv_dict = _extract_prefixed_slab_tensors(
            tensors, (f"camp_{camp_id}/priv/", f"camp_{camp_id}/privileged/")
        )
        raw_priv = raw_village.get("privileged")
        if raw_priv is not None:
            if not isinstance(raw_priv, Mapping):
                raise BridgeProtocolError(f"villages[{idx}].privileged must be a Mapping or None")
            for p_key, p_val in raw_priv.items():
                priv_dict[str(p_key)] = _coerce_wire_tensor(str(p_key), p_val, tensors)
        camp_priv: Mapping[str, NDArray[Any]] | None = priv_dict if priv_dict else None
        if camp_priv is not None:
            privileged_map[camp_id] = camp_priv

        # Decode actor observation tensors:
        # Dormant (isDormant=True, observation=None, !terminated) and terminated camps
        # cleanly receive observation=None without raising ValueError.
        obs_dict: dict[str, NDArray[Any]] | None = None
        if not terminated and not is_dormant:
            parsed_obs = _extract_prefixed_slab_tensors(tensors, (f"camp_{camp_id}/obs/",))
            raw_obs = raw_village.get("observation")
            if raw_obs is not None:
                if not isinstance(raw_obs, Mapping):
                    raise BridgeProtocolError(
                        f"active camp {camp_id} observation must be a Mapping"
                    )
                for o_key, o_val in raw_obs.items():
                    parsed_obs[str(o_key)] = _coerce_wire_tensor(str(o_key), o_val, tensors)
            if not parsed_obs:
                raise BridgeProtocolError(
                    f"active non-dormant camp {camp_id} is missing observation tensors"
                )
            # Enforce strict asymmetric actor/critic isolation on every active observation dict.
            assert_actor_batch_isolated(parsed_obs)
            obs_dict = parsed_obs
        else:
            raw_obs = raw_village.get("observation")
            if is_dormant and raw_obs is not None:
                raise BridgeProtocolError(
                    f"dormant camp {camp_id} must carry observation=None per IF-2/IF-3"
                )

        reward_raw = raw_village.get("reward", 0.0)
        if isinstance(reward_raw, bool) or not isinstance(reward_raw, (int, float)):
            raise BridgeProtocolError(f"villages[{idx}].reward must be numeric")
        reward_val = float(reward_raw)
        if not math.isfinite(reward_val):
            raise BridgeProtocolError(f"villages[{idx}].reward must be finite")

        view = R6VillageStepView(
            camp_id=camp_id,
            parent_camp_id=int(validated_v["parentCampId"]),
            is_dormant=is_dormant,
            episode_start=bool(validated_v["episodeStart"]),
            terminated=terminated,
            founded=founded,
            dt_prev_years=float(validated_v["dtPrevYears"]),
            dt_next_years=float(validated_v["dtNextYears"]),
            is_zero_time_retry=is_retry,
            executed_action=validated_v["executedAction"],
            observation=obs_dict,
            privileged=camp_priv,
            reward=reward_val,
            raw=validated_v,
        )
        views.append(view)
        if terminated:
            terminated_map[camp_id] = view
        elif is_dormant:
            dormant_map[camp_id] = view
        else:
            active_map[camp_id] = view

    return R6StepResponse(
        turn=turn,
        world_days=float(validated_step["worldDays"]),
        next_interval_years=float(validated_step["nextIntervalYears"]),
        season=int(validated_step["season"]),
        season_phase=float(validated_step["seasonPhase"]),
        smooth_calendar_active=bool(validated_step["smoothCalendarActive"]),
        cumulative_episode_years=float(validated_step["cumulativeEpisodeYears"]),
        horizon_truncated=bool(validated_step["horizonTruncated"]),
        fingerprint=fingerprint,
        villages=tuple(views),
        active_villages=active_map,
        dormant_villages=dormant_map,
        terminated_villages=terminated_map,
        privileged=privileged_map,
        binary_tensors=tensors,
        raw_header=validated_step,
    )


def _parse_camp_id_set(header: Mapping[str, Any], key: str) -> frozenset[int]:
    raw = header.get(key)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise BridgeProtocolError(f"bridge response missing camp ID list {key!r}")
    out: set[int] = set()
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise BridgeProtocolError(f"invalid camp ID in {key!r}: {item!r}")
        out.add(int(item))
    return frozenset(out)


class R6SimBridge:
    """Subprocess IPC client for the Contract-14 / Schema-33 simulator bridge.

    Supports both ``transport="binary-v1"`` (``0x414E5436`` slab) and
    ``transport="json"``, pairs ``fork``/``restore`` 1-to-1 with
    :class:`RecurrentStateTable`, and satisfies :class:`BranchSimBackend` so
    :class:`RecurrentBranchRunner` plugs directly into ``R6SimBridge``.
    """

    def __init__(self, config: R6BridgeConfig) -> None:
        if not isinstance(config, R6BridgeConfig):
            raise ValueError(f"config must be R6BridgeConfig, got {type(config).__name__}")
        self._config = config
        self._proc: subprocess.Popen[bytes] | None = None
        self._handshake: R6SchemaHandshake | None = None
        self._last_response: R6StepResponse | None = None

    @property
    def config(self) -> R6BridgeConfig:
        return self._config

    @property
    def handshake(self) -> R6SchemaHandshake | None:
        return self._handshake

    @property
    def last_response(self) -> R6StepResponse | None:
        return self._last_response

    def start(self) -> None:
        """Spawn the underlying bridge subprocess if not already running."""
        if self._proc is not None and self._proc.poll() is None:
            return
        env = dict(os.environ)
        if self._config.sim_rules:
            env["ANTHROPOCENE_SIM_RULES"] = self._config.sim_rules
        self._proc = subprocess.Popen(
            list(self._config.command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=None if self._config.cwd is None else str(self._config.cwd),
            env=env,
        )

    def close(self) -> None:
        """Shut down the bridge subprocess cleanly without leaking file descriptors."""
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                with contextlib.suppress(OSError):
                    proc.stdin.write(b'{"op":"close"}\n')
                    proc.stdin.flush()
                with contextlib.suppress(OSError):
                    proc.stdin.close()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
        finally:
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    with contextlib.suppress(OSError):
                        pipe.close()

    def __enter__(self) -> R6SimBridge:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _request(
        self, payload: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._proc is not None
        assert self._proc.stdin is not None and self._proc.stdout is not None

        encoded = (
            json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        ).encode("utf-8")
        try:
            self._proc.stdin.write(encoded)
            self._proc.stdin.flush()
        except OSError as error:
            raise BridgeProtocolError(f"failed writing request to bridge: {error}") from error

        ready, _, _ = select.select([self._proc.stdout], [], [], self._config.timeout_s)
        if not ready:
            raise TimeoutError(
                f"r6 bridge timed out after {self._config.timeout_s}s waiting for "
                f"{payload.get('op')!r}"
            )

        try:
            header, binary_tensors = read_bridge_frame(
                cast(BinaryIO, self._proc.stdout), copy=True
            )
        except EOFError as error:
            stderr_text = ""
            if self._proc.stderr is not None and self._proc.poll() is not None:
                stderr_text = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
            raise BridgeProtocolError(
                f"r6 bridge terminated unexpectedly on {payload.get('op')!r}: {stderr_text}"
            ) from error

        if header.get("error"):
            raise BridgeProtocolError(f"r6 bridge returned error: {header['error']}")
        return header, binary_tensors

    def schema(self) -> R6SchemaHandshake:
        """Perform fail-closed Contract-14 / Schema-33 handshake with the bridge."""
        header, _ = self._request({"op": "schema", "transport": self._config.transport})
        handshake = validate_r6_schema_handshake(header)
        if handshake.transport != self._config.transport:
            raise BridgeProtocolError(
                f"bridge negotiated transport {handshake.transport!r}, "
                f"requested {self._config.transport!r}"
            )
        self._handshake = handshake
        return handshake

    def reset(self, options: R6ResetOptions) -> R6StepResponse:
        """Reset the simulator episode and return the validated initial ``R6StepResponse``."""
        if not isinstance(options, R6ResetOptions):
            raise ValueError(f"options must be R6ResetOptions, got {type(options).__name__}")
        header, binary_tensors = self._request(options.to_wire_payload(self._config))
        response = parse_r6_step_response(header, binary_tensors, expect_retry=False)
        self._last_response = response
        return response

    def step_labor(
        self,
        directives: Mapping[int, Mapping[str, Any]],
        *,
        decision_idx: int | None = None,
        stream_idx: int | None = None,
    ) -> R6StepResponse:
        """Commit one physical ActorLabor turn across all active camps."""
        payload: dict[str, Any] = {
            "op": "step_labor",
            "directives": {str(int(cid)): dict(d) for cid, d in directives.items()},
        }
        if decision_idx is not None:
            payload["decisionIdx"] = int(decision_idx)
        if stream_idx is not None:
            payload["streamIdx"] = int(stream_idx)
        header, binary_tensors = self._request(payload)
        response = parse_r6_step_response(header, binary_tensors, expect_retry=False)
        self._last_response = response
        return response

    def validate_labor(
        self,
        directives: Mapping[int, Mapping[str, Any]],
    ) -> R6StepResponse:
        """Run Attempt-0 legality validation returning zero-time retry rows."""
        payload = {
            "op": "validate_labor",
            "directives": {str(int(cid)): dict(d) for cid, d in directives.items()},
        }
        header, binary_tensors = self._request(payload)
        return parse_r6_step_response(header, binary_tensors, expect_retry=True)

    def fork(self) -> tuple[str, str, frozenset[int], frozenset[int]]:
        """Fork simulator state; return ``(fork_id, fork_digest, active_ids, dormant_ids)``."""
        header, _ = self._request({"op": "fork"})
        fork_id = header.get("forkId")
        fork_digest = header.get("forkDigest")
        if not isinstance(fork_id, str) or not fork_id:
            raise BridgeProtocolError(f"fork response missing valid 'forkId': {fork_id!r}")
        if not isinstance(fork_digest, str) or not fork_digest:
            raise BridgeProtocolError(f"fork response missing valid 'forkDigest': {fork_digest!r}")
        active_ids = _parse_camp_id_set(header, "activeCampIds")
        dormant_ids = _parse_camp_id_set(header, "dormantCampIds")
        if active_ids & dormant_ids:
            raise BridgeProtocolError(
                f"fork response has overlapping active and dormant camps: "
                f"{sorted(active_ids & dormant_ids)}"
            )
        return fork_id, fork_digest, active_ids, dormant_ids

    def _restore_raw(
        self,
        fork_id: str,
        *,
        stream_idx: int | None = None,
    ) -> tuple[str, frozenset[int], frozenset[int], R6StepResponse | None]:
        if not isinstance(fork_id, str) or not fork_id:
            raise ValueError(f"fork_id must be a non-empty str, got {fork_id!r}")
        payload: dict[str, Any] = {"op": "restore", "forkId": fork_id}
        if stream_idx is not None:
            payload["streamIdx"] = int(stream_idx)
        header, binary_tensors = self._request(payload)
        fork_digest = header.get("forkDigest")
        if not isinstance(fork_digest, str) or not fork_digest:
            raise BridgeProtocolError(
                f"restore response missing valid 'forkDigest': {fork_digest!r}"
            )
        active_ids = _parse_camp_id_set(header, "activeCampIds")
        dormant_ids = _parse_camp_id_set(header, "dormantCampIds")
        if active_ids & dormant_ids:
            raise BridgeProtocolError(
                f"restore response has overlapping active and dormant camps: "
                f"{sorted(active_ids & dormant_ids)}"
            )
        step_resp: R6StepResponse | None = None
        if "villages" in header and "worldDays" in header:
            step_resp = parse_r6_step_response(header, binary_tensors, expect_retry=False)
            self._last_response = step_resp
        return fork_digest, active_ids, dormant_ids, step_resp

    @overload
    def restore(self, sim_fork_handle: str) -> tuple[str, frozenset[int], frozenset[int]]: ...

    @overload
    def restore(self, sim_fork_handle: Any, *, stream_idx: int) -> BranchSimStep: ...

    def restore(
        self,
        sim_fork_handle: Any,
        *,
        stream_idx: int | None = None,
    ) -> tuple[str, frozenset[int], frozenset[int]] | BranchSimStep:
        """Restore a simulator fork.

        - Direct bridge call ``restore(fork_id)`` returns
          ``(fork_digest, active_camp_ids, dormant_camp_ids)``.
        - ``BranchSimBackend`` call ``restore(sim_fork_handle, stream_idx=s)`` returns
          :class:`BranchSimStep` so :class:`RecurrentBranchRunner` plugs directly in.
        """
        fork_digest, active_ids, dormant_ids, step_resp = self._restore_raw(
            str(sim_fork_handle), stream_idx=stream_idx
        )
        if stream_idx is None:
            return fork_digest, active_ids, dormant_ids
        if step_resp is not None:
            return step_resp.to_branch_sim_step()
        if self._last_response is None:
            raise BridgeProtocolError(
                "restore(..., stream_idx=...) requires step state in restore response or prior step"
            )
        return self._last_response.to_branch_sim_step()

    def step(
        self,
        actions: Mapping[int, Any],
        *,
        decision_idx: int,
        stream_idx: int,
    ) -> BranchSimStep:
        """``BranchSimBackend.step`` implementation delegating to :meth:`step_labor`."""
        directives: dict[int, Mapping[str, Any]] = {}
        for cid, action in actions.items():
            if not isinstance(action, Mapping):
                raise BridgeProtocolError(
                    "R6SimBridge.step expects Mapping directive per camp, "
                    f"got {type(action).__name__}"
                )
            directives[int(cid)] = cast(Mapping[str, Any], action)
        resp = self.step_labor(directives, decision_idx=decision_idx, stream_idx=stream_idx)
        return resp.to_branch_sim_step()

    def fork_with_memory(
        self,
        table: RecurrentStateTable,
        world_seed: int,
        branch_id: str,
    ) -> RecurrentBranchFork:
        """Fork simulator state and snapshot ``table`` asserting exact camp-set parity."""
        fork_id, fork_digest, active_ids, dormant_ids = self.fork()
        mem_snapshot = table.snapshot(
            world_seed,
            branch_id,
            expected_active_camps=active_ids,
            expected_dormant_camps=dormant_ids,
        )
        return RecurrentBranchFork(
            fork_id=fork_id,
            sim_fork_handle=fork_id,
            mem_snapshot=mem_snapshot,
            fork_digest=fork_digest,
        )

    def restore_with_memory(
        self,
        table: RecurrentStateTable,
        fork: RecurrentBranchFork,
        *,
        branch_id: str | None = None,
    ) -> None:
        """Restore simulator fork and ``table`` enforcing exact digest and camp-set parity."""
        if not isinstance(fork, RecurrentBranchFork):
            raise ValueError(f"fork must be RecurrentBranchFork, got {type(fork).__name__}")
        fork_digest, active_ids, dormant_ids = self.restore(str(fork.sim_fork_handle))
        if fork_digest != fork.fork_digest:
            raise BridgeProtocolError(
                f"restore digest mismatch for fork {fork.fork_id!r}: "
                f"bridge={fork_digest!r}, expected={fork.fork_digest!r}"
            )
        fork.verify_camp_sets(active_ids, dormant_ids)
        table.restore(
            fork.mem_snapshot,
            branch_id=branch_id,
            expected_active_camps=active_ids,
            expected_dormant_camps=dormant_ids,
        )
