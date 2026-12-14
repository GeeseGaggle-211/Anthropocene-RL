"""Recurrent fork-paired WP-B branching with isolated ``RecurrentStateTable`` clones.

Lifts ``autonomous_v7/labor_branches.py:31-35``'s stateless-continuation restriction
for Round 6 (``docs/ELDER_R6_ARCHITECTURE_AND_PLUMBING.md`` §7.3, ``IF-7``):

- Pairs each simulator fork handle with a deep-cloned detached
  :class:`RecurrentStateSnapshot` inside :class:`RecurrentBranchFork`.
- Every branch ``(branch_name, stream_idx)`` runs against its own branch-local
  :class:`RecurrentStateTable` cloned from ``pre_mem``, invoking a pure
  :class:`RecurrentContinuationFn` ``(decision, camp_id, obs, state) -> (action, next_state)``
  while keeping ``pre_mem`` strictly immutable across all counterfactual branches.
- Preserves the WP-B ``shared_a`` optimization: runs ONE shared ``a`` branch per
  stream advancing a single cloned ``branch_mem`` across all live camps for
  decisions ``0..k-1``, and runs each focal camp's counterfactual ``b`` branch from
  a fresh clone of ``pre_mem``.
- Verifies ``aFirstMatchesRollout`` hidden-state parity via
  :func:`assert_a_first_matches_rollout` (``atol=0.0`` on CPU, ``atol=1e-6`` on CUDA)
  and emits structured :class:`PairedBranchRecord` items ready for WP-C Stage-2 A refit.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

import torch

from anthropocene_rl.r6.r6_memory import (
    DormantDecayRates,
    ElderMemorySpec,
    ElderMemoryState,
    RecurrentStateSnapshot,
    RecurrentStateTable,
)

DEFAULT_HORIZON_YEARS: Final[float] = 400.0
CPU_PARITY_ATOL: Final[float] = 0.0
CUDA_PARITY_ATOL: Final[float] = 1e-6


class RecurrentContinuationFn(Protocol):
    """Pure recurrent continuation policy protocol lifting r5's stateless restriction."""

    def __call__(
        self,
        decision: int,
        camp_id: int,
        obs: Any,
        state: ElderMemoryState,
    ) -> tuple[Any, ElderMemoryState]: ...


@dataclass(frozen=True)
class BranchSimStep:
    """Canonical simulator boundary state returned by ``restore()`` or ``step()``."""

    world_days: float
    villages: Sequence[Mapping[str, Any]]
    observations: Mapping[int, Any]
    rewards: Mapping[int, float]
    active_camp_ids: frozenset[int]
    dormant_camp_ids: frozenset[int] = frozenset()
    dt_prev_years: float = 0.0
    step_digest: str = ""


class BranchSimBackend(Protocol):
    """Minimal fork-restore / step simulator protocol for recurrent branch runners."""

    def restore(
        self,
        sim_fork_handle: Any,
        *,
        stream_idx: int,
    ) -> BranchSimStep: ...

    def step(
        self,
        actions: Mapping[int, Any],
        *,
        decision_idx: int,
        stream_idx: int,
    ) -> BranchSimStep: ...


@dataclass(frozen=True)
class RecurrentBranchFork:
    """Paired simulator fork handle + immutable detached recurrent memory snapshot."""

    fork_id: str
    sim_fork_handle: Any
    mem_snapshot: RecurrentStateSnapshot
    fork_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.fork_id, str) or not self.fork_id:
            raise ValueError(f"fork_id must be a non-empty str, got {self.fork_id!r}")
        if not isinstance(self.mem_snapshot, RecurrentStateSnapshot):
            raise ValueError(
                "mem_snapshot must be a RecurrentStateSnapshot, "
                f"got {type(self.mem_snapshot).__name__}"
            )
        if not isinstance(self.fork_digest, str) or not self.fork_digest:
            raise ValueError(f"fork_digest must be a non-empty str, got {self.fork_digest!r}")

    def verify_camp_sets(
        self,
        active_camp_ids: Iterable[int],
        dormant_camp_ids: Iterable[int] = (),
    ) -> None:
        """Assert ``mem_snapshot`` matches the simulator fork's live and dormant camps."""
        exp_active = frozenset(int(c) for c in active_camp_ids)
        exp_dormant = frozenset(int(c) for c in dormant_camp_ids)
        if self.mem_snapshot.active_camp_ids != exp_active:
            raise ValueError(
                f"fork {self.fork_id!r} active camp mismatch: "
                f"sim={sorted(exp_active)}, mem={sorted(self.mem_snapshot.active_camp_ids)}"
            )
        if self.mem_snapshot.dormant_camp_ids != exp_dormant:
            raise ValueError(
                f"fork {self.fork_id!r} dormant camp mismatch: "
                f"sim={sorted(exp_dormant)}, mem={sorted(self.mem_snapshot.dormant_camp_ids)}"
            )


@dataclass(frozen=True)
class BranchRolloutResult:
    """Result of rolling out one isolated branch for ``k`` decisions."""

    branch_id: str
    stream_idx: int
    returns_by_camp: Mapping[int, float]
    first_step_snapshot: RecurrentStateSnapshot | None
    final_snapshot: RecurrentStateSnapshot
    steps_executed: int


@dataclass(frozen=True)
class PairedBranchRecord:
    """Structured paired ``(a, b)`` branch record ready for WP-C online Stage-2 A refit."""

    root_mem_snapshot: RecurrentStateSnapshot
    a_return: float
    b_return: float
    branch_prob: float
    inv_var_weight: float
    focal_camp_id: int
    decision_idx: int
    stream_idx: int
    a_first_matches_rollout: bool
    a_first_max_abs_diff: float = 0.0
    fork_digest: str = ""
    horizon_decisions: int = 1
    a_final_state: ElderMemoryState | None = None
    b_final_state: ElderMemoryState | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.root_mem_snapshot, RecurrentStateSnapshot):
            raise ValueError("root_mem_snapshot must be a RecurrentStateSnapshot")
        if not (math.isfinite(self.a_return) and math.isfinite(self.b_return)):
            raise ValueError("a_return and b_return must be finite")
        if not math.isfinite(self.branch_prob) or not (0.0 < self.branch_prob <= 1.0):
            raise ValueError(f"branch_prob must be in (0, 1], got {self.branch_prob!r}")
        if not math.isfinite(self.inv_var_weight) or self.inv_var_weight <= 0.0:
            raise ValueError(f"inv_var_weight must be finite and > 0, got {self.inv_var_weight!r}")
        if isinstance(self.focal_camp_id, bool) or self.focal_camp_id < 0:
            raise ValueError(f"focal_camp_id must be int >= 0, got {self.focal_camp_id!r}")
        if isinstance(self.decision_idx, bool) or self.decision_idx < 0:
            raise ValueError(f"decision_idx must be int >= 0, got {self.decision_idx!r}")
        if isinstance(self.stream_idx, bool) or self.stream_idx < 0:
            raise ValueError(f"stream_idx must be int >= 0, got {self.stream_idx!r}")
        if not isinstance(self.a_first_matches_rollout, bool):
            raise ValueError("a_first_matches_rollout must be bool")
        if not math.isfinite(self.a_first_max_abs_diff) or self.a_first_max_abs_diff < 0.0:
            raise ValueError("a_first_max_abs_diff must be finite and >= 0")

    @property
    def return_difference(self) -> float:
        """Return ``a_return - b_return``."""
        return self.a_return - self.b_return


def assert_a_first_matches_rollout(
    a_state: ElderMemoryState,
    rollout_state: ElderMemoryState,
    *,
    device_type: Literal["cpu", "cuda"] = "cpu",
) -> dict[str, float]:
    """Assert hidden-state parity between ``a``-branch step-0 state and rollout state.

    Enforces ``atol = 0.0`` on ``"cpu"`` and ``atol = 1e-6`` on ``"cuda"`` across
    ``actor_h``, ``task_critic_h``, ``cost_feas_h``, ``cost_guard_h``, and optional
    ``task_critic_pop_h`` (plus optional ``episodic_buf`` when present).
    """
    if device_type not in ("cpu", "cuda"):
        raise ValueError(f"device_type must be 'cpu' or 'cuda', got {device_type!r}")
    atol = CPU_PARITY_ATOL if device_type == "cpu" else CUDA_PARITY_ATOL

    if a_state.camp_id != rollout_state.camp_id:
        raise AssertionError(
            f"aFirstMatchesRollout camp_id mismatch: a={a_state.camp_id}, "
            f"rollout={rollout_state.camp_id}"
        )
    if a_state.parent_camp_id != rollout_state.parent_camp_id:
        raise AssertionError(
            f"aFirstMatchesRollout parent_camp_id mismatch for camp {a_state.camp_id}: "
            f"a={a_state.parent_camp_id}, rollout={rollout_state.parent_camp_id}"
        )
    if a_state.is_dormant != rollout_state.is_dormant:
        raise AssertionError(
            f"aFirstMatchesRollout is_dormant mismatch for camp {a_state.camp_id}: "
            f"a={a_state.is_dormant}, rollout={rollout_state.is_dormant}"
        )

    pairs: list[tuple[str, torch.Tensor | None, torch.Tensor | None]] = [
        ("actor_h", a_state.actor_h, rollout_state.actor_h),
        ("task_critic_h", a_state.task_critic_h, rollout_state.task_critic_h),
        ("cost_feas_h", a_state.cost_feas_h, rollout_state.cost_feas_h),
        ("cost_guard_h", a_state.cost_guard_h, rollout_state.cost_guard_h),
        ("task_critic_pop_h", a_state.task_critic_pop_h, rollout_state.task_critic_pop_h),
        ("episodic_buf", a_state.episodic_buf, rollout_state.episodic_buf),
        ("episodic_valid", a_state.episodic_valid, rollout_state.episodic_valid),
        (
            "task_critic_episodic_buf",
            a_state.task_critic_episodic_buf,
            rollout_state.task_critic_episodic_buf,
        ),
        (
            "task_critic_episodic_valid",
            a_state.task_critic_episodic_valid,
            rollout_state.task_critic_episodic_valid,
        ),
    ]

    diffs: dict[str, float] = {}
    for name, a_tensor, r_tensor in pairs:
        if a_tensor is None and r_tensor is None:
            continue
        if a_tensor is None or r_tensor is None:
            raise AssertionError(
                f"aFirstMatchesRollout presence mismatch on {name} for camp {a_state.camp_id}"
            )
        if a_tensor.dtype != r_tensor.dtype:
            raise AssertionError(
                f"aFirstMatchesRollout dtype mismatch on {name}: "
                f"a={a_tensor.dtype}, rollout={r_tensor.dtype}"
            )
        if tuple(a_tensor.shape) != tuple(r_tensor.shape):
            raise AssertionError(
                f"aFirstMatchesRollout shape mismatch on {name}: "
                f"a={tuple(a_tensor.shape)}, rollout={tuple(r_tensor.shape)}"
            )
        diff = (
            a_tensor.detach().to(device="cpu", dtype=torch.float64)
            - r_tensor.detach().to(device="cpu", dtype=torch.float64)
        ).abs()
        max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
        if not math.isfinite(max_abs) or max_abs > atol:
            raise AssertionError(
                f"aFirstMatchesRollout failed on {name} (camp {a_state.camp_id}, "
                f"device_type={device_type!r}): max_abs={max_abs:.3e} > atol={atol:.3e}"
            )
        diffs[name] = max_abs
    return diffs


def _resolve_camp_scalar(
    value: float | Mapping[int, float],
    camp_id: int,
    name: str,
) -> float:
    if isinstance(value, Mapping):
        if camp_id not in value:
            raise ValueError(f"{name} mapping missing focal camp {camp_id}")
        return float(value[camp_id])
    return float(value)


class RecurrentBranchRunner:
    """Runs isolated recurrent branches and WP-B ``shared_a`` paired branch collections."""

    def __init__(
        self,
        backend: BranchSimBackend,
        spec: ElderMemorySpec | None = None,
        *,
        decay_rates: DormantDecayRates | None = None,
        horizon_years: float = DEFAULT_HORIZON_YEARS,
        device_type: Literal["cpu", "cuda"] = "cpu",
    ) -> None:
        if spec is not None and not isinstance(spec, ElderMemorySpec):
            raise ValueError(f"spec must be ElderMemorySpec or None, got {type(spec).__name__}")
        if not math.isfinite(horizon_years) or horizon_years <= 0.0:
            raise ValueError(f"horizon_years must be finite and > 0, got {horizon_years!r}")
        if device_type not in ("cpu", "cuda"):
            raise ValueError(f"device_type must be 'cpu' or 'cuda', got {device_type!r}")
        self._backend = backend
        self._spec = ElderMemorySpec() if spec is None else spec
        if decay_rates is not None:
            decay_rates.validate(self._spec)
        self._decay_rates = decay_rates
        self._horizon_years = float(horizon_years)
        self._device_type: Literal["cpu", "cuda"] = device_type
        self._a_branches_executed = 0
        self._b_branches_executed = 0

    @property
    def spec(self) -> ElderMemorySpec:
        return self._spec

    @property
    def a_branches_executed(self) -> int:
        return self._a_branches_executed

    @property
    def b_branches_executed(self) -> int:
        return self._b_branches_executed

    def run_branch(
        self,
        fork: RecurrentBranchFork,
        *,
        branch_id: str,
        stream_idx: int,
        k: int,
        continuation_fn: RecurrentContinuationFn,
        first_decision_overrides: Mapping[int, RecurrentContinuationFn] | None = None,
    ) -> BranchRolloutResult:
        """Roll out one branch for ``k`` decisions using an isolated cloned memory table."""
        if not isinstance(fork, RecurrentBranchFork):
            raise ValueError(f"fork must be a RecurrentBranchFork, got {type(fork).__name__}")
        if fork.mem_snapshot.spec != self._spec:
            raise ValueError(
                f"fork snapshot spec {fork.mem_snapshot.spec} != runner spec {self._spec}"
            )
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"k must be a positive int, got {k!r}")
        if isinstance(stream_idx, bool) or not isinstance(stream_idx, int) or stream_idx < 0:
            raise ValueError(f"stream_idx must be a non-negative int, got {stream_idx!r}")

        world_seed = fork.mem_snapshot.world_seed
        root_step = self._backend.restore(fork.sim_fork_handle, stream_idx=stream_idx)
        fork.verify_camp_sets(root_step.active_camp_ids, root_step.dormant_camp_ids)

        branch_table = RecurrentStateTable(self._spec)
        branch_table.restore(
            fork.mem_snapshot,
            branch_id=branch_id,
            expected_active_camps=root_step.active_camp_ids,
            expected_dormant_camps=root_step.dormant_camp_ids,
        )

        returns_by_camp: dict[int, float] = {cid: 0.0 for cid in fork.mem_snapshot.all_camp_ids}
        current_step = root_step
        discount = 1.0
        first_step_snapshot: RecurrentStateSnapshot | None = None
        steps_executed = 0

        for step_i in range(k):
            if not current_step.active_camp_ids and not current_step.dormant_camp_ids:
                break

            actions: dict[int, Any] = {}
            pending_commits: list[tuple[int, ElderMemoryState]] = []
            for camp_id in sorted(current_step.active_camp_ids):
                cur_state = branch_table.get(world_seed, branch_id, camp_id)
                obs = current_step.observations.get(camp_id)
                policy_fn = (
                    first_decision_overrides[camp_id]
                    if (
                        step_i == 0
                        and first_decision_overrides is not None
                        and camp_id in first_decision_overrides
                    )
                    else continuation_fn
                )
                action, next_state = policy_fn(step_i, camp_id, obs, cur_state.clone_detached())
                next_state.validate(self._spec)
                if next_state.camp_id != camp_id:
                    raise ValueError(
                        f"continuation_fn returned state with camp_id={next_state.camp_id}, "
                        f"expected {camp_id}"
                    )
                actions[camp_id] = action
                pending_commits.append((camp_id, next_state))

            next_step = self._backend.step(actions, decision_idx=step_i, stream_idx=stream_idx)

            for camp_id, next_state in pending_commits:
                branch_table.commit_step(
                    world_seed,
                    branch_id,
                    camp_id,
                    actor_h=next_state.actor_h,
                    task_critic_h=next_state.task_critic_h,
                    cost_feas_h=next_state.cost_feas_h,
                    cost_guard_h=next_state.cost_guard_h,
                    executed_action=next_state.prev_executed_action,
                    feedback=next_state.prev_feedback,
                    world_days=next_step.world_days,
                    is_zero_time_retry=False,
                    task_critic_pop_h=next_state.task_critic_pop_h,
                    episodic_buf=next_state.episodic_buf,
                    episodic_valid=next_state.episodic_valid,
                    task_critic_episodic_buf=next_state.task_critic_episodic_buf,
                    task_critic_episodic_valid=next_state.task_critic_episodic_valid,
                    parent_camp_id=next_state.parent_camp_id,
                )

            if next_step.villages:
                branch_table.on_step_villages(
                    world_seed,
                    branch_id,
                    next_step.villages,
                    world_days=next_step.world_days,
                    decay_rates=self._decay_rates,
                )

            for camp_id, reward in next_step.rewards.items():
                r_val = float(reward)
                if not math.isfinite(r_val):
                    raise ValueError(f"non-finite branch reward for camp {camp_id}: {r_val!r}")
                returns_by_camp[camp_id] = returns_by_camp.get(camp_id, 0.0) + discount * r_val

            if next_step.dt_prev_years < 0.0 or not math.isfinite(next_step.dt_prev_years):
                raise ValueError(f"invalid dt_prev_years: {next_step.dt_prev_years!r}")
            if next_step.dt_prev_years > 0.0:
                discount *= math.exp(-next_step.dt_prev_years / self._horizon_years)

            steps_executed += 1
            if step_i == 0:
                first_step_snapshot = branch_table.snapshot(
                    world_seed,
                    branch_id,
                    expected_active_camps=next_step.active_camp_ids,
                    expected_dormant_camps=next_step.dormant_camp_ids,
                )
            current_step = next_step

        final_snapshot = branch_table.snapshot(
            world_seed,
            branch_id,
            expected_active_camps=current_step.active_camp_ids,
            expected_dormant_camps=current_step.dormant_camp_ids,
        )
        return BranchRolloutResult(
            branch_id=branch_id,
            stream_idx=stream_idx,
            returns_by_camp=returns_by_camp,
            first_step_snapshot=first_step_snapshot,
            final_snapshot=final_snapshot,
            steps_executed=steps_executed,
        )

    def run_paired_recurrent_branches(
        self,
        fork: RecurrentBranchFork,
        *,
        focal_camp_ids: Sequence[int],
        continuation_fn: RecurrentContinuationFn,
        b_first_fns: Mapping[int, RecurrentContinuationFn],
        a_first_fns: Mapping[int, RecurrentContinuationFn] | None = None,
        rollout_post_first_states: Mapping[int, ElderMemoryState] | None = None,
        k: int = 3,
        streams: Sequence[int] = (0,),
        root_decision_idx: int = 0,
        branch_prob: float | Mapping[int, float] = 1.0,
        inv_var_weight: float | Mapping[int, float] = 1.0,
    ) -> list[PairedBranchRecord]:
        """Execute WP-B ``shared_a`` paired branching for all ``focal_camp_ids`` across ``streams``.

        For each stream, executes ONE shared ``a`` branch advancing a single cloned
        ``branch_mem`` across all live camps for ``k`` decisions, then runs each focal
        camp's counterfactual ``b`` branch from a fresh clone of ``fork.mem_snapshot``.
        ``fork.mem_snapshot`` is never mutated.
        """
        if not focal_camp_ids:
            raise ValueError("focal_camp_ids must be non-empty")
        if not streams:
            raise ValueError("streams must be non-empty")
        focal_list = [int(c) for c in focal_camp_ids]
        if len(set(focal_list)) != len(focal_list):
            raise ValueError(f"duplicate camp IDs in focal_camp_ids: {focal_list}")
        for cid in focal_list:
            if cid not in fork.mem_snapshot.active_camp_ids:
                raise ValueError(
                    f"focal camp {cid} is not active in fork {fork.fork_id!r} "
                    f"(active={sorted(fork.mem_snapshot.active_camp_ids)})"
                )
            if cid not in b_first_fns:
                raise ValueError(f"b_first_fns missing counterfactual policy for focal camp {cid}")

        records: list[PairedBranchRecord] = []
        for stream_idx in streams:
            # Shared-a optimization: run ONE shared `a` branch per stream for all live camps.
            a_result = self.run_branch(
                fork,
                branch_id=f"{fork.fork_id}:a:s{stream_idx}",
                stream_idx=int(stream_idx),
                k=k,
                continuation_fn=continuation_fn,
                first_decision_overrides=a_first_fns,
            )
            self._a_branches_executed += 1

            for focal_camp_id in focal_list:
                matches_rollout = False
                max_abs_diff = 0.0
                if (
                    rollout_post_first_states is not None
                    and focal_camp_id in rollout_post_first_states
                ):
                    if (
                        a_result.first_step_snapshot is None
                        or focal_camp_id not in a_result.first_step_snapshot.entries
                    ):
                        raise AssertionError(
                            f"aFirstMatchesRollout missing post-step-0 state for camp "
                            f"{focal_camp_id} on stream {stream_idx}"
                        )
                    diffs = assert_a_first_matches_rollout(
                        a_result.first_step_snapshot.entries[focal_camp_id],
                        rollout_post_first_states[focal_camp_id],
                        device_type=self._device_type,
                    )
                    matches_rollout = True
                    max_abs_diff = max(diffs.values()) if diffs else 0.0

                b_overrides: dict[int, RecurrentContinuationFn] = (
                    dict(a_first_fns) if a_first_fns is not None else {}
                )
                b_overrides[focal_camp_id] = b_first_fns[focal_camp_id]

                b_result = self.run_branch(
                    fork,
                    branch_id=f"{fork.fork_id}:b:c{focal_camp_id}:s{stream_idx}",
                    stream_idx=int(stream_idx),
                    k=k,
                    continuation_fn=continuation_fn,
                    first_decision_overrides=b_overrides,
                )
                self._b_branches_executed += 1

                records.append(
                    PairedBranchRecord(
                        root_mem_snapshot=fork.mem_snapshot,
                        a_return=float(a_result.returns_by_camp.get(focal_camp_id, 0.0)),
                        b_return=float(b_result.returns_by_camp.get(focal_camp_id, 0.0)),
                        branch_prob=_resolve_camp_scalar(
                            branch_prob, focal_camp_id, "branch_prob"
                        ),
                        inv_var_weight=_resolve_camp_scalar(
                            inv_var_weight, focal_camp_id, "inv_var_weight"
                        ),
                        focal_camp_id=focal_camp_id,
                        decision_idx=root_decision_idx,
                        stream_idx=int(stream_idx),
                        a_first_matches_rollout=matches_rollout,
                        a_first_max_abs_diff=max_abs_diff,
                        fork_digest=fork.fork_digest,
                        horizon_decisions=k,
                        a_final_state=a_result.final_snapshot.entries.get(focal_camp_id),
                        b_final_state=b_result.final_snapshot.entries.get(focal_camp_id),
                    )
                )

        return records


def run_paired_recurrent_branches(
    runner: RecurrentBranchRunner,
    fork: RecurrentBranchFork,
    *,
    focal_camp_ids: Sequence[int],
    continuation_fn: RecurrentContinuationFn,
    b_first_fns: Mapping[int, RecurrentContinuationFn],
    a_first_fns: Mapping[int, RecurrentContinuationFn] | None = None,
    rollout_post_first_states: Mapping[int, ElderMemoryState] | None = None,
    k: int = 3,
    streams: Sequence[int] = (0,),
    root_decision_idx: int = 0,
    branch_prob: float | Mapping[int, float] = 1.0,
    inv_var_weight: float | Mapping[int, float] = 1.0,
) -> list[PairedBranchRecord]:
    """Module-level wrapper invoking :meth:`RecurrentBranchRunner.run_paired_recurrent_branches`."""
    return runner.run_paired_recurrent_branches(
        fork,
        focal_camp_ids=focal_camp_ids,
        continuation_fn=continuation_fn,
        b_first_fns=b_first_fns,
        a_first_fns=a_first_fns,
        rollout_post_first_states=rollout_post_first_states,
        k=k,
        streams=streams,
        root_decision_idx=root_decision_idx,
        branch_prob=branch_prob,
        inv_var_weight=inv_var_weight,
    )
