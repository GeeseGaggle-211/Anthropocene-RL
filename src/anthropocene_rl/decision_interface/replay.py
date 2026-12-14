"""Serial counterfactual windows over complete WEGO turns, without training objectives."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, TypedDict

from .client import Boundary, DecisionClient, Memory, Payload, Transition
from .observation import Observation, _int, _number


class JointRequest(TypedDict, total=False):
    orders: Mapping[int, Sequence[Payload]]
    plans: Mapping[int, Sequence[Payload]]
    hunts: Mapping[int, str]
    native: Sequence[int]
    updates: Sequence[Memory]


Coordinator = Callable[[int, Boundary, Mapping[int, Observation]], JointRequest]
Sink = Callable[[str, int, Boundary, Transition], None]


@dataclass(frozen=True, slots=True)
class Window:
    steps: int
    elapsed_years: float
    stop: Literal["terminal", "horizon", "step_limit"]
    overrun_years: float

    @property
    def truncated(self) -> bool:
        return self.stop != "terminal"


class ReplayError(RuntimeError):
    """An intervention failed. Resume only from the newly restored parent."""

    def __init__(self, parent: Boundary):
        super().__init__("comparison aborted, parent restored")
        self.parent = parent


def compare_years(
    client: DecisionClient,
    root: Boundary,
    alternatives: Mapping[str, Coordinator],
    *,
    years: float,
    max_steps: int,
    focus: int | None = None,
    sink: Sink | None = None,
) -> tuple[Boundary, Mapping[str, Window]]:
    """Fork once per intervention. Return a fresh parent handle and small branch summaries.

    Each coordinator owns all policies for its branch. Supply independent application state
    or use immutable boundary memory. The sink sees one transition before its frame expires.
    """
    if len(alternatives) < 2 or _number(years) <= 0 or not _int(max_steps):
        raise ValueError("need two or more interventions and positive budgets")
    if focus is not None and _int(focus) not in root.players:
        raise ValueError("unknown focal owner")
    anchor = client.capture(root)

    def run(name: str, decide: Coordinator) -> Window:
        before = client.restore(anchor)
        elapsed = 0.0
        for i in range(max_steps + 1):
            if not before.players or (focus is not None and focus not in before.players):
                stop: Literal["terminal", "horizon", "step_limit"] = "terminal"
            elif elapsed >= years:
                stop = "horizon"
            elif i == max_steps:
                stop = "step_limit"
            else:
                views = {p: client.observe(before, p) for p in before.players}
                request = decide(i, before, MappingProxyType(views))
                result = client.step(before, f"comparison-{i}", **request)
                if result.after.days_per_year != root.days_per_year:
                    raise ValueError("calendar unit changed inside branch")
                elapsed = (result.after.days - root.days) / root.days_per_year
                if sink is not None:
                    sink(name, i, before, result)
                before = result.after
                continue
            return Window(i, elapsed, stop, max(0.0, elapsed - years))
        raise AssertionError("unreachable")

    try:
        windows = {name: run(name, policy) for name, policy in alternatives.items()}
    except Exception as exc:
        raise ReplayError(client.restore(anchor)) from exc
    else:
        return client.restore(anchor), MappingProxyType(windows)
    finally:
        client.drop(anchor)
