"""Cross-check the public order catalog, proposals and physical outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import opportunity_data as d
from . import opportunity_report as r

ALIAS = "value/AnimalFabric"
ACTIVITIES = ("administer", "cultivate", "expand", "fish", "gather", "herd")
BASE = ("AnimalHusbandry", "Cultivation", "Watercraft")


def labels():
    return sorted(
        [
            "CivicFocus",
            "Dispatch",
            "Economy",
            "FissionPolicy",
            "ImmigrationPolicy",
            "Move",
            "NoOp",
            "fish",
            "pasture",
            *("activity/" + k for k in ACTIVITIES),
            *("assign/" + k for k in d.ROLES),
            *("craft/" + k for k in d.OUTPUTS),
            *(p + "/" + k for p in ("expedition", "extract") for k in ("Clay", "Wood", "Stone")),
            *("livestock/" + k for k in ("goat", "horse", "antelope", "camel", "bison", "cattle")),
            *("party/" + k for k in ("NoOp", "Move", "Prospect", "Hunt", "Fish", "Reintegrate")),
            *("value/" + k for k in d.GOODS),
        ]
    )


def assemble(path: Path):
    def read(key):
        return json.loads((path / f"{key}.json").read_text())

    generated = read("world")
    towns = read("manifest")
    fresh = read("proposals")["execution"]
    a, b, c = generated["fit"], generated["test"], towns["train"]
    seen = {
        k.removeprefix("offered/") for row in (a, b, c) for k in row if k.startswith("offered/")
    }
    seen.discard("activity")
    expected = labels()
    if set(expected) != seen or len(set(expected)) != len(expected):
        raise ValueError(f"review catalog {seen.symmetric_difference(expected)}")

    def counts(row, k, requested="used"):
        return [row.get("offered/" + k, 0), row.get(requested + "/" + k, 0)]

    actions = {
        k: dict(
            fit=counts(a, k),
            inspect=counts(b, k),
            towns=None if k.startswith("activity/") else counts(c, k, "requested"),
        )
        for k in expected
    }
    unused = [k for k, v in actions.items() if not any(x[1] for x in v.values() if x)]
    if unused != [ALIAS] or not actions["value/Cloth"]["inspect"][1]:
        raise ValueError("review shared prices and unexercised controls")
    work = {}
    for k in d.OUTPUTS:
        status = {q: fresh.get(f"work/{k}/{q}", 0) for q in ("Filled", "Partial", "Unfilled")}
        requested = fresh.get(f"requested/{k}", 0)
        made = fresh.get(f"made/{k}", 0)
        if sum(status.values()) != requested or status["Unfilled"] + made != requested:
            raise ValueError("incomplete order accounting")
        work[k] = dict(
            requested=requested, positive=made, status=status, towns_two_turns=c["positive/" + k]
        )
    skills = {}
    for k in (*BASE, *d.TECHS, "Sailing"):
        skills[k] = dict(
            fit=a.get("mastered/" + k, 0),
            inspect=b.get("mastered/" + k, 0),
            gained_first=fresh.get("learned1/" + k, 0),
            gained_second=fresh.get("learned2/" + k, 0),
            towns_two_turns=c.get("positive/" + k),
        )
    return dict(
        labels=len(actions),
        shared=[ALIAS, "value/Cloth"],
        actions=actions,
        work=work,
        skills=skills,
        hunts={
            k: [a["hunt/" + k], b["hunt/" + k]] for k in ("Abstain", "NamedOnly", "Opportunistic")
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    r.write(args.path / "coverage.json", assemble(args.path))
