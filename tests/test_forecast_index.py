"""Check the headline tables against the underlying physical reports, with no training required."""

import json
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/three-graph-elder/opportunity"
PAGE = ROOT / "docs/THREE_GRAPH_FORECAST_RESULTS.md"
ARMS = ("graph", "flat", "combined")


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def columns(first):
    matches = [line for line in PAGE.read_text().splitlines() if line.startswith("| " + first)]
    assert len(matches) == 1
    return [v.strip() for v in matches[0].split("|")[2:-1]]


def printed(text, actual):
    decimals = len(text.rstrip("%").split(".")[-1])
    assert float(text.rstrip("%")) == pytest.approx(actual, abs=0.5 * 10**-decimals + 1e-7)


def test_visibility_table_matches_archived_decisions():
    jobs = read("job-outlook")["levels"]["all"]
    terrain = read("field-forecast")["field"]
    services = read("return-audit")["services"]["groups"]["person"]
    households = read("fresh-households")
    stock = households["groups"]["low"]
    assert jobs["n"] == 2052 and stock["draws"] == 624
    assert services["weight"] == 224797
    assert households["questions"][1] == 0.25
    for j, arm in enumerate(ARMS):
        cases = {
            "[Farm or herd]": [
                terrain["mean"][f"{arm}_{v}_paired_cost"]["gap"] for v in ("summary", "ledger")
            ],
            "[Which job goes first]": [
                1000 * jobs["mean"][f"job_{arm}_{v}_cost"]["gap"] for v in ("base", "bands")
            ],
            "[Stewardship and upkeep]": [
                100 * services["mean"][f"{arm}_{v}_cost"]["gap"] for v in ("services", "both")
            ],
            "[Herd target under scarcity]": [
                stock["selected"][f"{arm}_{v}_cost"][1][households["fields"].index("loss")]
                for v in ("conditional", "residual")
            ],
        }
        for title, changes in cases.items():
            for shown, measured in zip(columns(title)[j].split(" → "), changes, strict=True):
                printed(shown, measured)


def test_direct_choice_table_uses_separate_init_and_opening_averages():
    original = read("redraw")
    clipped = read("shortfall-four")
    for actor in (*ARMS, "trees"):
        family = actor + "_joint" if actor in ARMS else actor
        scorer = actor + "_cost" if actor in ARMS else actor
        draws = original["catalogs"][family + "/4"]["all"]["first_people"]
        score = draws["scored"][original["rankers"].index(scorer)]
        actual = draws["best"] - score[original["columns"].index("regret")]
        results = [
            clipped["records"][f"{family}/{scorer}/{s}"]["all"][
                clipped["fields"].index("first_people")
            ]
            for s in (73, 79)
        ]
        coverage = [mean(c) for c in zip(*results, strict=True)]
        fraction = (
            coverage[clipped["columns"].index("floor")]
            / coverage[clipped["columns"].index("deficit")]
        )
        headline = [draws["first"], actual, draws["best"], 100 * fraction]
        for shown, measured in zip(columns(actor.title() + " |"), headline, strict=True):
            printed(shown, measured)
