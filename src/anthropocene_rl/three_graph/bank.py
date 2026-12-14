"""Small paired native interventions for the CPU diagnostic. No teacher action labels."""

from collections.abc import Iterator
from dataclasses import dataclass

from anthropocene_rl.decision_interface import (
    DecisionClient,
    EntityKind,
    Observation,
    Relation,
    production_plan,
)


@dataclass(frozen=True)
class Root:
    world: int
    owner: int
    observation: Observation
    home: str
    population: int
    idle: tuple[int, ...]
    production: tuple[float, ...]


def produced(view: Observation, home: str) -> float:
    receipts = [
        view.entities[e.target]
        for e in view.edges
        if e.source == home
        and e.kind == Relation.REALIZES
        and view.entities[e.target].concept == "demography"
    ]
    if len(receipts) != 1:
        raise ValueError("missing public demographic receipt")
    value, present = receipts[0].feature("produced", "food")
    if not present:
        raise ValueError("missing production label")
    return value


def collect(client: DecisionClient, seed: int, limit: int = 16) -> Iterator[Root]:
    """All branches share the same world, native peer policy and frozen opening.

    Use only one-camp owners, no manual hunter harvesting and no previous proposal state.
    Censor a whole root if any successor has no observable outcome. No zero imputation.
    """
    boundary = client.reset(seed, "opening", 4)
    count = 0
    for turn in range(16):
        if not boundary.players:
            break
        for player in boundary.players:
            view = client.observe(boundary, player)
            homes = [
                k
                for k, n in view.entities.items()
                if n.kind == EntityKind.SETTLEMENT and n.provenance == "owned"
            ]
            if len(homes) != 1 or not any(c.family == "Economy" for c in view.candidates):
                continue
            home = homes[0]
            population = int(view.entities[home].feature("population", "people")[0])
            if population < 2:
                continue
            levels = (0, population // 2, population)
            values = []
            parent = client.capture(boundary)
            try:
                for idle in levels:
                    root = client.restore(parent)
                    plan = production_plan(view, home, {"Gatherer": population}, [], idle=idle)
                    step = client.step(
                        root,
                        f"branch-{turn}-{player}-{idle}",
                        plans={player: [plan]},
                        native=[p for p in root.players if p != player],
                    )
                    if player not in step.after.players:
                        break
                    after = client.observe(step.after, player)
                    if home not in after.entities:
                        break
                    values.append(produced(after, home))
            finally:
                boundary = client.restore(parent)
                client.drop(parent)
            if len(values) == len(levels):
                yield Root(seed, player, view, home, population, levels, tuple(values))
                count += 1
            if count >= limit:
                return
        boundary = client.step(boundary, f"native-{turn}", native=boundary.players).after
