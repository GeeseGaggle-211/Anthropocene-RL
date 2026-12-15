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


def test_capacity_prediction_and_the_two_different_decisions():
    raw = read("service-returns")
    people = raw["panels"]["all"]["people"]
    withdrawal = raw["pairs"]["withdraw_stewards"]
    assert withdrawal["n"] == 86 and (withdrawal["positive"], withdrawal["negative"]) == (0, 74)
    wins = [0, 0, 0]
    for i, arm in enumerate((*ARMS, "trees")):
        idx = [
            [
                raw["methods"].index(f"{arm}_{view}{suffix}")
                for suffix in (("_cost_73", "_cost_79") if arm in ARMS else ("",))
            ]
            for view in ("shuffled", "projected")
        ]
        for k, (title, measure) in enumerate(
            [
                ("Withdrawal effect", withdrawal["mae"]),
                ("Staff and maintenance", raw["restricted"]["people"]),
                ("Whole program", [row[0] for row in people["regret"]]),
            ]
        ):
            for shown, indices in zip(columns(title)[i].split(" → "), idx, strict=True):
                printed(shown, 100 * mean(measure[j] for j in indices))
            if arm in ARMS:
                wins[k] += sum(measure[b] < measure[a] for a, b in zip(*idx, strict=True))
    assert wins == [6, 4, 3]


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


def test_switches_and_hidden_signals():
    terrain = read("uneven-fields")["field"]
    delivery = read("delivery")
    exchange = read("supplier-evidence")
    bids = exchange["contrasts"]["receipts"]["exchange"]["all"]
    assert terrain["reversals"] == 84 and bids["must_change"] == 1089
    assert exchange["contrasts"]["receipts"]["exchange"]["identical_public"]["must_change"] == 354
    for j, arm in enumerate(ARMS):
        printed(
            columns("[Farming versus a distant herd]")[j],
            100 * terrain["mean"][arm + "_ledger_paired_cost"]["both"],
        )
        for key, title, n in (
            ("priority", "[Crew with the same", 85),
            ("substitution", "[Crew with different", 117),
        ):
            z = delivery["comparisons"][key]["all"]["equivalent"]
            assert z["reversals"] == n
            printed(columns(title)[j], 100 * z["hit"][delivery["rankers"].index(arm + "_local")])
        loss = mean(bids["policies"][f"{arm}_carry_{s}_cost"]["loss"] for s in (73, 79))
        printed(columns("[Recurrent supplier forecast]")[j], loss)


def test_log_likelihood_and_native_outcomes():
    raw = read("likelihood")
    public = raw["choices"]["all"]["scores"]
    totals = raw["groups"]["all"]
    for arm in ARMS:
        row = columns(arm.title() + " orders")
        for j, kind in enumerate(("base", "constant", "separate")):
            key = arm + "_" + kind
            printed(row[0].split(" / ")[j], public[key]["mean"][0])
            who = key if j else f"pooled_{arm}_joint"
            stats = totals["scores"][who]
            for col, k in enumerate(("trades", "shortfall", "people"), 1):
                scale = 100 if k == "shortfall" else 1
                index = raw["fields"].index(k)
                printed(row[col].split(" / ")[j], scale * stats["mean"][index])
                if j:
                    for old, new in zip(
                        totals["scores"][f"pooled_{arm}_joint"]["per_start"],
                        stats["per_start"],
                        strict=True,
                    ):
                        assert new[index] < old[index] if k == "people" else new[index] > old[index]
    for name, stats in (
        ("Tree orders", totals["scores"]["pooled_trees"]["mean"]),
        ("Native orders", totals["native"]),
    ):
        for text, measure in zip(columns(name)[1:], ("trades", "shortfall", "people"), strict=True):
            printed(
                text, (100 if measure == "shortfall" else 1) * stats[raw["fields"].index(measure)]
            )


def test_trajectories_keep_the_controller_and_population_denominators_separate():
    play = read("economic-play")
    menu = read("continuity")
    assert play["replayed_controls"] == 36 and len(play["complete"]) == len(menu["complete"]) == 9
    assert menu["activity"]["ranked"] == 1600440
    for i, arm in enumerate((*ARMS, "trees")):
        direct = arm + "_joint" if arm in ARMS else arm
        outcome = arm + "_cost" if arm in ARMS else arm
        printed(
            columns("[Direct sampler, pooled]")[i],
            100 * play["labor_and_returns"][direct]["relative_population"],
        )
        for target in ("food", "people"):
            tag = "first_" + target + "_services_" + outcome
            k = "[Menu, first food]" if target == "food" else "[Menu, first population]"
            printed(columns(k)[i], 100 * menu["mean"][tag]["relative_population"])
        printed(
            columns("[Menu, first population at turn 51]")[i],
            100 * menu["age"]["51"][tag]["relative_population"],
        )
    runs = menu["individual"]
    ids = [k for k in runs if k.startswith("first_people_") and "_cost-" in k]
    assert len(ids) == 12
    for source, other, count in (
        ("first_people_", "first_food_", 12),
        ("_cost-", "_absolute-", 11),
    ):
        assert (
            sum(
                runs[k]["relative_population"]
                > runs[k.replace(source, other)]["relative_population"]
                for k in ids
            )
            == count
        )


def test_cloth_levels_and_effects_use_the_fraction_scale():
    doc = read("textile")
    z = doc["panels"]["all"]["calibration"]
    assert (z["response"], z["gain"], z["loss"]) == (206, 26, 180)
    methods = doc["absolute"]
    errors = z["effect_fraction_error"]
    neural = [q for k, row in zip(methods, errors, strict=True) if k.startswith(ARMS) for q in row]
    assert len(neural) == 36 and min(neural) > z["zero_fraction_error"] > errors[0][0]
    for i, a in enumerate((*ARMS, "trees")):
        for j, view in enumerate(("request", "bands")):
            keys = [k for k, n in enumerate(methods) if n.startswith(a + "_" + view)]
            for h, name in enumerate(
                ("With tools requested", "With tool request removed", "Effect of removal")
            ):
                target = mean(z["fraction_error"][k][h][0] if h < 2 else errors[k][0] for k in keys)
                printed(columns(name)[i].split(" → ")[j], 100 * target)


def test_job_connection_reaches_the_sampled_distribution_and_matched_outcomes():
    data = read("crew-direct")["groups"]["all"]
    assert data["n"] == 384
    deltas = list(data["link"].values())
    assert [sum(d[k] for d in deltas) for k in ("active", "changed", "additional_order")] == [
        592,
        567,
        351,
    ]
    assert [sum(d["people"][j] for d in deltas) for j in (0, 1)] == [74, 26]
    assert all(v["delta"][k] > 0 for v in deltas for k in ("first_people", "people", "first_food"))
    for arm in ARMS:
        shown = columns(arm.title() + " workforce")
        rows = [v for k, v in data["link"].items() if k.startswith(arm + "_")]
        assert len(rows) == 2
        for k, field in enumerate(("active", "changed")):
            assert int(shown[k]) == sum(v[field] for v in rows)
        for k, field in enumerate(("first_food", "people")):
            printed(shown[2 + k], 100 * mean(v["delta"][field] for v in rows))
        printed(shown[4], data["direct"][arm + "_linked"]["people"])


def test_transfer_over_the_same_field_scores():
    raw = read("field-neighbors")
    values = raw["coverage"]["near"]
    assert (values["identical"], values["pairs"]) == (828, 1536)
    assert (values["hidden"][0], values["switches"][0]) == (18, 62)
    page = raw["nearby"]
    assert (page["field"]["reversals"], page["menu"]["states"]) == (114, 576)
    for j, k in enumerate((*ARMS, "trees")):
        name = k + "_ledger" + ("_far" if k in ARMS else "")
        for key, panel in (("Two jobs", "field"), ("Sixteen programs", "menu")):
            printed(columns(key)[j], page[panel]["mean"][name]["gap"])
        if k in ARMS:
            for src, improves in (("uneven", False), ("nearby", True)):
                menu = raw[src]["menu"]["mean"]
                assert (menu[k + "_both_far"]["gap"] < menu[name]["gap"]) == improves
