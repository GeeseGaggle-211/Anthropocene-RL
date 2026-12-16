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


def test_what_the_link_changes_relative_to_each_control():
    data = read("forecast-decisions")
    for menu in ("pooled", "common", "wide"):
        gains = data["menus"][menu]["all"]["gain"]
        assert len(gains) == 6
        assert all(len(t) == 4 and min(t) > 0 for t in gains)

    def loss(arm, mode, seed):
        idx = data["modes"].index(f"{arm}_{mode}_policy_{seed}")
        return data["menus"]["wide"]["all"]["sampled"][idx][0]

    for mode, title in (
        ("muted", "Mute the connection"),
        ("preview", "Train without it"),
        ("plain", "Train on the original"),
    ):
        delta = [
            100 * mean(loss(arm, mode, s) - loss(arm, "linked", s) for s in (73, 79))
            for arm in ARMS
        ]
        for text, value in zip(columns(title), [*delta, mean(delta)], strict=True):
            printed(text, value)


def test_the_best_submitted_population_still_falls_short():
    data = read("shortfall-nested")
    idx = data["fields"].index("first_people")
    records = data["records"]
    controls = records["wide/trees_preview"]["all"][idx]
    assert controls[data["columns"].index("deficit")] == pytest.approx(0.0541, abs=0.00005)
    floor = controls[data["columns"].index("floor")]
    assert floor == pytest.approx(0.0311, abs=0.00005)
    for arm, expected in zip(ARMS, (7.11, 7.25, 6.61), strict=True):
        selected = [records[f"wide/{arm}_linked_policy_{s}"]["all"][idx] for s in (73, 79)]
        assert all(row[data["columns"].index("floor")] == floor for row in selected)
        deficit = mean(row[data["columns"].index("deficit")] for row in selected)
        assert 100 * deficit == pytest.approx(expected, abs=0.005)
        assert 43 <= round(100 * floor / deficit) <= 47


def test_changed_lists_and_forecasts_on_the_same_occupation_comparisons():
    page = read("work-outlook")
    panel = page["comparisons"]["priority"]["all"]["equivalent"]
    assert panel["reversals"] == 85
    for i, arm in enumerate((*ARMS, "trees")):
        for title, regime, mode in (
            ("Requested quantities", "fit", "request"),
            ("Add public estimates", "fit", "bands"),
            ("Predict a correction", "fit", "correction"),
            ("Add practice", "expanded", "correction"),
        ):
            pos = page["rankers"].index(f"{regime}_{arm}_{mode}")
            printed(columns(title)[i], panel["loss"][pos])
        pos = page["rankers"].index(f"expanded_{arm}_correction")
        printed(columns("Correct on both sides")[i], 100 * panel["hit"][pos])
    for task in ("priority", "substitution"):
        rows = page["per_fit"][task]
        for arm in ARMS:
            for s in (73, 79):
                for view in ("none", "request", "bands", "correction"):
                    suffix = f"{arm}_{view}_{s}"
                    assert rows[f"expanded_{suffix}"] < rows[f"fit_{suffix}"]


def test_destination_forecasts_and_conditional_examples():
    movement = read("movement-returns")
    fish = movement["groups"]["fish"]["all"]
    q = movement["questions"].index("first_food")

    def missed(name):
        return 100 * (fish["best"][q] - fish["achieved"][movement["names"].index(name)][q])

    for arm, pair in zip(ARMS, columns("[Fish order]")[:3], strict=True):
        for view, amount in zip(("same/prior", "extra/projected"), pair.split(" → "), strict=True):
            printed(amount, mean(missed(f"{view}/{arm}_policy_{s}") for s in (73, 79)))
    printed("1.71", missed("extra/projected/trees"))
    printed("2.28", missed("rule"))
    source = read("fishing-outcomes")
    for panel, field, printed_value in [
        ("joint", "first_food", "2.57"),
        ("joint", "first_fishing", "0.03"),
        ("joint", "forage", "2.01"),
        ("fixed_destination", "first_fishing", "0.66"),
    ]:
        j = source["fields"].index(field)
        printed(printed_value, 100 * mean(row[j] for row in source["groups"][panel]["by_opening"]))
    cond = read("conditional-returns")
    task = cond["groups"]["dispatch"]["all"]
    q = cond["fields"].index("people")
    for mode, amount in (("pooled", "13.25"), ("subject", "6.36")):
        probs = [
            task["sample"][i][q] for i, k in enumerate(cond["policies"]) if k.startswith(mode + "/")
        ]
        assert len(probs) == 6
        printed(amount, 100 * (task["best"][q] - mean(probs)))


def test_population_errors_shared_at_the_same_opening():
    a = read("shared-errors")
    linked = a["visibility"]["wide/all"]["linked"]
    assert linked["no_best"][0] == 98 and linked["changing"][0] == 211
    assert a["visibility"]["wide/maps"]["linked"]["no_best"][0] == 96
    greedy, native = linked["top"], linked["native"]
    for key, n in [
        ("architecture", "2.51"),
        ("initialization", "2.48"),
        ("mean", "4.93"),
        ("common", "2.54"),
        ("with_tree", "1.48"),
    ]:
        printed(n, 100 * greedy[key][0])
    printed("6.99", 100 * native["mean"][0])
    printed("3.11", 100 * native["unavailable"][0])
    printed("1.67", 100 * (native["common"][0] - native["unavailable"][0]))
    printed("2.21", 100 * (native["mean"][0] - native["common"][0]))
    paired = a["movement"]["wide/all"]["changes"]["same/prior to extra/projected"]
    assert [paired[k][0] for k in ("both", "recovered", "introduced")] == [81, 18, 6]


def test_nine_start_forecasts_match_native_opponents_and_orders():
    single = read("forecast-unilateral")
    transfer = read("movement-transfer")
    assert len(single["continuation"]) == 9
    assert sum(k["handback"] != k["native"] for k in single["continuation"]) == 6
    one, both = "forecast-play", "forecast-anchored"
    union = sum(single["panels"][name]["all"]["count"] for name in (one, both)) - single["count"]
    assert union == 2937
    for s, late in zip((one, both), (10, 9), strict=True):
        p = single["panels"][s]
        assert [(p[k]["below"][0], p[k]["owners"]) for k in ("6", "21", "51")] == [
            (6, 48),
            (43, 70),
            (late, 75),
        ]
        assert p["unserved"]["changing"] == [13, 33, 25]
        assert p["unserved"]["below"][0] == 0 and p["early_enabled"]["below"][0] == 6
        for tag, z in p.items():
            alt = transfer["panels"][s][tag]
            for j, q in enumerate(z["best"]):
                assert q == alt["best"][j]
                assert q == pytest.approx(
                    1 - z["unavailable"][j] + z["surplus"][j], abs=2e-9, rel=0
                )
    cohort = single["panels"][both]["all"]

    def choice(mode):
        return [
            cohort["expected"][single["methods"].index(f"sample_{arm}_{mode}-{seed}")][0]
            for arm in ARMS
            for seed in (73, 79)
        ]

    for name, level in (("linked", "96.79"), ("preview", "96.51"), ("muted", "93.65")):
        printed(level, 100 * mean(choice(name)))
    assert all(x > y for x, y in zip(choice("linked"), choice("preview"), strict=True))

    def shifts(task, policy, effect):
        for arm in ARMS:
            for seed in (73, 79):

                def ask(v, arm=arm, seed=seed):
                    query = transfer["policies"].index(f"{v}/{arm}_policy_{seed}")
                    return transfer["panels"][both][task]["expected"][query][policy][effect]

                yield ask("extra/projected") - ask("same/prior")

    for args, expected, improved in [
        (("all", 1, 1), "2.22", 6),
        (("all", 1, 2), "0.35", 6),
        (("all", 0, 2), "-0.13", 2),
        (("unserved", 0, 0), "0.56", 6),
        (("early_enabled", 0, 2), "-1.10", 1),
    ]:
        values = list(shifts(*args))
        printed(expected, 100 * mean(values))
        assert sum(v > 1e-7 for v in values) == improved


def test_repeated_objectives_use_identical_worlds_and_compare_every_encoder():
    report = read("early-play")
    assert (report["deployments"], report["replayed"], report["unavailable"]) == (408, 411, 0)
    metric = "relative_population"
    for tag, name in (
        ("first_people", "first population"),
        ("first_food", "first food"),
        ("people", "second population"),
        ("first_missing", "minimum unmet demand"),
    ):
        row = columns("Early · " + name)
        for field, arch in zip(row, (*ARMS, "trees"), strict=True):
            key = f"sample_subject_{tag}_{arch}" if arch in ARMS else f"conditional_{tag}_trees"
            printed(field, 100 * report["mean"][key][metric])
    for variant, shown in (("same_prior", "50.23"), ("extra_projected", "51.38")):
        printed(
            shown,
            100
            * mean(report["mean"][f"sample_{variant}_first_people_{arm}"][metric] for arm in ARMS),
        )
    printed("31.54", 100 * report["mean"]["uniform"][metric])

    def outcomes(field, tag):
        return [
            x[f"sample_{lesson}_{tag}_{b}-{s}"][field]
            for x in report["starts"].values()
            for b in ARMS
            for s in (73, 79)
            for lesson in ("pooled", "subject")
        ]

    for k, q, higher in (
        (metric, "first_food", 35),
        ("welfare", "first_food", 12),
        ("coverage", "first_missing", 32),
        ("food_covered", "first_missing", 0),
        ("relative_person_years", "first_missing", 0),
        (metric, "first_missing", 0),
    ):
        pairs = list(zip(outcomes(k, q), outcomes(k, "first_people"), strict=True))
        assert (
            len(pairs) == 36
            and sum(a > b for a, b in pairs) == higher
            and all(a != b for a, b in pairs)
        )


def test_repeated_forecasts_are_compared_on_all_nine_starts():
    results = read("forecast-play")
    assert results["replayed"] == 1512 and len(results["matched"]) == 9
    for proposals, source in (("Original", "forecast-play"), ("Pretraining", "forecast-anchored")):
        report = results["paired"][source]["results"]
        for rule, label in (("sample", "Sample"), ("max", "Top"), ("cost", "Advantage")):
            versions = ["linked"]
            if rule == "sample":
                versions.append("preview")
                if proposals == "Pretraining":
                    versions.extend(["plain", "outlook", "ledger", "muted"])
            for version in versions:
                values = [report[f"{rule}_{arm}_{version}"] for arm in ARMS]
                closing = [v["relative_population"] for v in values]
                target = [*closing, mean(closing), mean(v["first_relative"] for v in values)]
                row = columns(f"{proposals} · {label} · {version} |")
                for shown, actual in zip(row, target, strict=True):
                    printed(shown, 100 * actual)
        assert all(v["extinct"] == 0 for v in report.values())
        changes = results["paired"][source]["changes"]
        for control, expected in (("muted", (53, 52)), ("preview", (39, 33))):
            differences = [
                x
                for b in ARMS
                for seed in changes[f"sample_{b}_linked minus sample_{b}_{control}"]["population"]
                for x in seed
            ]
            assert len(differences) == 54
            assert sum(x > 0 for x in differences) == expected[int(proposals == "Pretraining")]


def test_two_continuations_use_only_starts_shared_across_both_generators_and_every_fit():
    results = read("one-order")
    panels = [results["panels"][k] for k in ("forecast-play", "forecast-anchored")]
    columns_used = [
        panels[0]["methods"].index(f"sample_{b}_linked-{s}") for b in ARMS for s in (73, 79)
    ]
    assert (
        panels[0]["starts"] == panels[1]["starts"] and panels[0]["methods"] == panels[1]["methods"]
    )
    indices = [
        i
        for i in range(9)
        if all(panel["available"][i][j] for panel in panels for j in columns_used)
    ]
    assert [panels[0]["starts"][i] for i in indices] == [
        ["Continents", 6],
        ["Continents", 21],
        ["Pangaea", 21],
        ["Pangaea", 51],
        ["Archipelagos", 51],
    ]
    assert len(results["complete_general"]) == 4
    for label, panel, increases in zip(["original", "pretraining"], panels, [30, 29], strict=True):
        pairs = [
            (panel["handback"][i][j], panel["repeated"][i][j])
            for i in indices
            for j in columns_used
        ]
        assert len(pairs) == 30 and all(r[0] == p[0] for r, p in pairs)
        assert sum(r[5] > p[5] for r, p in pairs) == increases
        first = mean(r[0] for r, _ in pairs)
        after = mean(r[5] for r, _ in pairs)
        kept = mean(p[5] for _, p in pairs)
        for shown, actual in zip(
            columns("Five starts · " + label), [first, after, kept, after - kept], strict=True
        ):
            printed(shown, 100 * actual)
    for panel, higher, lower, unknown in zip(panels, [44, 38], [0, 1], [10, 15], strict=True):
        attempted = [
            (panel["handback"][i][j][5], panel["repeated"][i][j][5])
            for i in range(9)
            for j in columns_used
        ]
        assert len(attempted) == 54
        assert sum(r is not None and r > p for r, p in attempted) == higher
        assert sum(r is not None and r < p for r, p in attempted) == lower
        assert sum(r is None for r, p in attempted) == unknown
        if panel is panels[1]:
            printed("55.76", 100 * mean(p for r, p in attempted if r is None))
            printed("65.67", 100 * mean(p for r, p in attempted if r is not None))
    work = read("forecast-work-receipts")["panels"]["forecast-anchored"]["outcomes"]["6"]
    assert [work[f"HandTools/{k}"] for k in ("requests", "predicted", "actual")] == [179, 0, 23]
