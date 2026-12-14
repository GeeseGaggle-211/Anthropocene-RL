"""Synchronous, single-coordinator client for the native DecisionHost reference process."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Self

from .observation import Observation, Outlook, _int, _list, _number, _text

Payload = dict[str, Any]


class DecisionError(RuntimeError):
    """Rejected host command. This is never a realized economic outcome."""


def encode(payload: Payload) -> bytes:
    return json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


@dataclass(frozen=True, slots=True)
class Memory:
    """Opaque immutable application state. Use separate instances per model/stream."""

    owner: int
    stream: str
    model: str
    state: bytes

    def __post_init__(self) -> None:
        _int(self.owner)
        _text(self.stream)
        _text(self.model)
        if not isinstance(self.state, bytes):
            raise ValueError("memory must be immutable bytes")


@dataclass(frozen=True, slots=True)
class Boundary:
    frame: str
    turn: int
    days: float
    turn_days: float
    days_per_year: float
    players: tuple[int, ...]
    memory: tuple[Memory, ...]

    @classmethod
    def _decode(cls, result: Payload, memory: tuple[Memory, ...] = ()) -> Boundary:
        players = tuple(_int(p) for p in _list(result["players"]))
        if len(set(players)) != len(players):
            raise ValueError("duplicate owner")
        return cls(
            _text(result["frame"]),
            _int(result["turn"]),
            _number(result["days"]),
            _number(result["turnDays"]),
            _number(result["daysPerYear"]),
            players,
            tuple(m for m in memory if m.owner in players),
        )


@dataclass(frozen=True, slots=True)
class Transition:
    after: Boundary
    duration: float
    receipts: Mapping[int, Any]
    order_receipts: Mapping[int, Any]
    hunt_receipts: Mapping[int, Any]
    fishing_receipts: Mapping[int, Any]
    submitted: bytes


@dataclass(frozen=True, slots=True)
class Snapshot:
    handle: str
    memory: tuple[Memory, ...]
    session: object


@dataclass(frozen=True, slots=True)
class Checkpoint:
    build: str
    native: str
    memory: tuple[Memory, ...]


class DecisionClient:
    """A trusted WEGO coordinator. Pass observations, never this object, to actors."""

    def __init__(self, command: Sequence[str], *, privileged: bool = False) -> None:
        self._session = object()
        self._last: tuple[str, str, tuple[Memory, ...]] | None = None
        self._process = subprocess.Popen(
            [*command, *(["--privileged"] if privileged else [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            hello = self._request({"op": "hello"})
            if _int(hello["version"]) != 1 or hello["privileged"] is not privileged:
                raise DecisionError("incompatible version or privilege")
            self.privileged = privileged
            self.build = _text(hello["build"])
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        with self._process as proc:
            assert proc.stdin is not None
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _request(self, payload: Payload | bytes) -> Payload:
        message = payload if isinstance(payload, bytes) else encode(payload)
        proc = self._process
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(message + b"\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise DecisionError("DecisionHost closed stdout")
        reply = json.loads(line)
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            raise DecisionError(reply.get("error") if isinstance(reply, dict) else "bad reply")
        return reply

    def reset(self, seed: int, profile: str = "opening", players: int | None = None) -> Boundary:
        if 3000 <= _int(seed) <= 3059:
            raise ValueError("sealed confirmation seed")
        request: Payload = {"op": "reset", "seed": seed, "profile": _text(profile)}
        if players is not None:
            request["players"] = _int(players)
        return Boundary._decode(self._request(request))

    def observe(self, root: Boundary, player: int) -> Observation:
        result = self._request({"op": "observe", "frame": root.frame, "player": _int(player)})
        view = Observation.decode(result["observation"])
        if (view.turn, view.start_days, view.scheduled_days, view.days_per_year) != (
            root.turn,
            root.days,
            root.turn_days,
            root.days_per_year,
        ):
            raise DecisionError("observation does not match boundary")
        return view

    def project(self, root: Boundary, player: int, plan: Payload) -> Mapping[str, Outlook]:
        result = self._request(
            {"op": "project", "frame": root.frame, "player": _int(player), "plan": plan}
        )["outlook"]
        return Outlook.decode(result)

    def critic(self, root: Boundary) -> Payload:
        self._require_privilege()
        result: Payload = self._request({"op": "critic", "frame": root.frame})["critic"]
        if (result["Turn"], result["Days"]) != (root.turn, root.days):
            raise DecisionError("critic does not match boundary")
        return result

    def history(self, root: Boundary, turn: int) -> Payload:
        self._require_privilege()
        result: Payload = self._request({"op": "history", "frame": root.frame, "turn": _int(turn)})[
            "record"
        ]
        if result["Turn"] != turn:
            raise DecisionError("mismatched historical record")
        return result

    def _require_privilege(self) -> None:
        if not self.privileged:
            raise PermissionError("analysis grant required")

    def step(
        self,
        root: Boundary,
        nonce: str,
        *,
        orders: Mapping[int, Sequence[Payload]] | None = None,
        plans: Mapping[int, Sequence[Payload]] | None = None,
        hunts: Mapping[int, str] | None = None,
        native: Sequence[int] = (),
        updates: Sequence[Memory] = (),
    ) -> Transition:
        """One joint commit. Missing owners never silently default to automation."""
        explicit = set(orders or {}) | set(plans or {})
        if (
            len(native) != len(set(native))
            or explicit.intersection(native)
            or explicit.union(native) != set(root.players)
        ):
            raise ValueError("each owner requires one controller")
        changes = {(m.owner, m.stream): m for m in updates}
        if len(changes) != len(updates) or any(m.owner not in root.players for m in updates):
            raise ValueError("duplicate or foreign memory update")
        memory = {(m.owner, m.stream): m for m in root.memory}
        memory.update(changes)

        submitted = encode(
            {
                "op": "step",
                "frame": root.frame,
                "nonce": _text(nonce),
                "orders": {str(_int(p)): rows for p, rows in (orders or {}).items()},
                "plans": {str(_int(p)): rows for p, rows in (plans or {}).items()},
                "hunts": {str(_int(p)): mode for p, mode in (hunts or {}).items()},
                "native": [_int(p) for p in native],
            }
        )
        committed = tuple(memory[k] for k in sorted(memory))
        if self._last and self._last[:2] == (root.frame, nonce) and self._last[2] != committed:
            raise ValueError("conflicting memory update for same nonce")
        result = self._request(submitted)
        self._last = root.frame, nonce, committed
        after = Boundary._decode(result, committed)
        duration = _number(result["duration"])
        if after.turn != root.turn + 1 or duration <= 0 or after.days != root.days + duration:
            raise DecisionError("invalid step interval")

        def by_owner(field: str) -> Mapping[int, Any]:
            records = {int(p): value for p, value in result[field].items()}
            if set(records) != explicit:
                raise DecisionError("receipt coverage mismatch")
            return MappingProxyType(records)

        return Transition(
            after,
            duration,
            by_owner("receipts"),
            by_owner("orderReceipts"),
            by_owner("huntReceipts"),
            by_owner("fishingReceipts"),
            submitted,
        )

    def capture(self, root: Boundary) -> Snapshot:
        result = self._request({"op": "capture", "frame": root.frame})
        return Snapshot(_text(result["snapshot"]), root.memory, self._session)

    def _snapshot(self, op: str, snapshot: Snapshot) -> Payload:
        if snapshot.session is not self._session:
            raise ValueError("foreign snapshot")
        return self._request({"op": op, "snapshot": snapshot.handle})

    def restore(self, snapshot: Snapshot) -> Boundary:
        """Start a new branch. The handle remains available until dropped."""
        return Boundary._decode(self._snapshot("restore", snapshot), snapshot.memory)

    def drop(self, snapshot: Snapshot) -> None:
        self._snapshot("drop", snapshot)

    def save(self, root: Boundary) -> Checkpoint:
        self._require_privilege()
        result = self._request({"op": "save", "frame": root.frame})
        return Checkpoint(self.build, _text(result["checkpoint"]), root.memory)

    def load(self, checkpoint: Checkpoint) -> Boundary:
        self._require_privilege()
        if checkpoint.build != self.build:
            raise ValueError("checkpoint build mismatch")
        result = self._request({"op": "load", "checkpoint": checkpoint.native})
        return Boundary._decode(result, checkpoint.memory)
