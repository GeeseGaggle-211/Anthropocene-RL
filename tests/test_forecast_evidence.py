"""Replay archived public choices and their matched native outcomes without model fitting."""

import json
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import conditional_report as conditional
from anthropocene_rl.three_graph import dispatch_outcomes as dispatch
from anthropocene_rl.three_graph import early_report as early
from anthropocene_rl.three_graph import fishing_outcomes as fish
from anthropocene_rl.three_graph import forecast_decomposition as parts
from anthropocene_rl.three_graph import forecast_work as deliveries
from anthropocene_rl.three_graph import movement_transfer_report as transfer
from anthropocene_rl.three_graph import one_order_report as handoff

move = conditional.prior
play, solo = parts.play, parts.gap
OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def stored(module):
    return json.loads((OUT / (module.KEY + ".json")).read_text())


@pytest.mark.parametrize(
    "module",
    [move, conditional, fish, dispatch, solo, transfer, play, parts, early, handoff, deliveries],
    ids=lambda m: m.KEY,
)
def test_reconstructs_each_report_without_native_queries_or_checkpoint_files(module):
    assert json.loads(json.dumps(module.replay(OUT), allow_nan=False)) == stored(module)


def test_held_treatment_and_changes_are_in_the_same_units_on_the_same_owners():
    main = stored(move)
    other = stored(conditional)
    fit, held = (main["coverage"][k] for k in ("fit", "held"))
    assert (fit["total"] - fit["original"], held["total"] - held["original"]) == (9636, 5495)
    assert (fit["wire"] - fit["submitted"], held["wire"] - held["submitted"]) == (2, 4)
    assert (fit["reordered"], held["reordered"]) == (18, 16)
    assert len(main["policies"]) == 36 and len(other["policies"]) == 12
    for family, menus in main["groups"].items():
        for side in set(menus).intersection(other["groups"][family]):
            a, b = menus[side], other["groups"][family][side]
            assert (a["openings"], a["decisions"]) == (b["openings"], b["decisions"])
            for field in ("best", "native", "changing"):
                assert [a[field][j] for j in (0, 1, 2, 3, 5)] == [
                    b[field][j] for j in (0, 1, 2, 3, 5)
                ]
            for base in ("rule", "uniform"):
                x = a["achieved"][main["names"].index(base)]
                y = b["achieved"][other["methods"].index(base)]
                assert all(x[j] == y[j] for j in (0, 1, 2, 3, 5))
        section = other["groups"][family]["all"]
        np.testing.assert_allclose(
            np.diagonal(section["utility"], axis1=1, axis2=2),
            section["achieved"],
            rtol=0,
            atol=1e-8,
        )


def test_active_choices_and_frozen_training_contrasts_are_counted_separately():
    results = stored(conditional)
    for tag, expected in {"move": (88, 0, 35, 12), "fish": (59, 0, 22, 3)}.items():
        counts = results["fitting"][tag + "/unserved"]
        assert (
            tuple(counts[k] for k in ("decisions", "first_people", "first_food", "people"))
            == expected
        )
    for tag, expected in {"move": (69, 3, 14, 6), "fish": (56, 2, 37, 11)}.items():
        group = results["groups"][tag]["unserved"]
        assert (group["decisions"], *(group["changing"][j] for j in (0, 1, 4))) == expected


def test_forecast_movement_errors_and_invalid_ties_are_detected():
    raw = move.p.data.read(OUT, move.KEY)
    tests = move.x.cases(raw)
    masks = conditional.m.data.read(OUT, conditional.KEY)
    invalid = masks["top"].copy()
    invalid[0, 0, 0] = 0
    with pytest.raises(ValueError, match="tie"):
        conditional.check(dict(masks, top=invalid), list(tests), raw)
    broken = raw["classes"].copy()
    broken[0, 0] = 1
    with pytest.raises(ValueError, match="equality"):
        move.check(dict(raw, classes=broken))
    exchanges = masks["expected"].copy()
    exchanges[0, 0, 0] = 1e10
    with pytest.raises(ValueError, match="outside"):
        conditional.terms(dict(masks, expected=exchanges), raw, list(move.x.cases(raw)))


def test_site_and_water_are_separate_factors_and_harvest_balances():
    z = stored(fish)
    assert z["choices"] == 1160
    for key, n, catch, forage in (
        ("joint", 79, 56, 10),
        ("fixed_destination", 297, 204, 0),
        ("fixed_water", 371, 11, 13),
    ):
        v = z["groups"][key]
        assert (v["menus"], v["changing"][1], v["changing"][7]) == (n, catch, forage)
        for field in ("attained", "sample"):
            y = np.asarray(v[field])
            np.testing.assert_allclose(y[:, 0], y[:, 1:9].sum(1), rtol=0, atol=1e-8)
    assert z["groups"]["joint"]["changing"][8] == 0
    with pytest.raises(ValueError, match="duplicate fishing"):
        list(fish.menus(np.arange(2), np.ones(2, int), np.ones(2, int)))


def test_rounding_cannot_improve_the_best_equal_input_class():
    original = stored(move)
    assert sum(x["original_above_bound"] for x in original["precision"]["tasks"].values()) == 120
    assert original["precision"]["max_adjustment"] < 1e-6
    for analysis in (original, stored(conditional)):
        assert max(z["max_expected"] for z in analysis["precision"]["tasks"].values()) < 3e-8
    for group in original["groups"].values():
        summary = group["all"]
        top = np.array(summary["achieved"])[move.x.POLICY, :4]
        upper = np.array(summary["ceiling"])[:, :4]
        assert np.all(top <= upper + 1e-7)
        assert np.all(np.array(summary["sample"]) <= upper + 1e-7)


def test_amounts_and_targets_with_no_duplicate_current_tile():
    results = stored(fish)
    assert (results["same_tile_pairs"], results["paired_parties"]) == (254, 67)
    for prefix in ("omit_", "explicit_"):
        groups = results["groups"]
        assert groups[prefix + "joint"]["alternatives"] == 906
        assert groups[prefix + "fixed_destination"]["menus"] == 237
        assert groups[prefix + "fixed_water"]["menus"] == 259
        assert groups[prefix + "fixed_destination"]["changing"][1] == 166
        assert groups[prefix + "fixed_water"]["changing"][0] == 13
        assert np.asarray(groups[prefix + "joint"]["by_opening"]).mean(0)[0] > 0.024
    outcomes = np.asarray(results["groups"]["joint"]["attained"])

    def fitted(method):
        indices = [
            results["names"].index(f"{method}/{model}_policy_{seed}")
            for model in ("graph", "flat", "combined")
            for seed in (73, 79)
        ]
        return outcomes[indices]

    gains = fitted("extra/projected") - fitted("same/prior")
    np.testing.assert_allclose(
        gains.mean(0),
        np.asarray(results["groups"]["joint"]["by_opening"]).mean(0),
        atol=1e-8,
        rtol=0,
    )
    assert np.all(gains[:, 0] > 0) and np.count_nonzero(gains[:, 1] > 0) == 2
    practice = fitted("extra/projected") - fitted("same/projected")
    assert np.all(practice[:, [0, 1]] > 0)
    assert 100 * practice[:, 1].mean() == pytest.approx(1.891, abs=0.0005)
    assert 100 * gains[:, 7].mean() == pytest.approx(2.013, abs=0.0005)


def test_changes_in_required_food_do_not_measure_coverage_or_growth():
    case = stored(dispatch)
    i = case["fields"].index
    sample = np.array(case["attained"])
    assert case["openings"] == 90
    assert case["larger_down"][i("first_missing")] == 68
    assert case["larger_up"][i("covered")] == 0
    assert case["larger_down"][i("first_food")] == 90
    assert case["larger_down"][i("people")] == 55
    np.testing.assert_allclose(
        sample[..., i("requirement")],
        sample[..., i("covered")] + sample[..., i("first_missing")],
        atol=2e-8,
        rtol=0,
    )
    np.testing.assert_allclose(
        sample[..., i("first_people")],
        1 + sample[..., i("births")] - sample[..., i("deaths")],
        atol=2e-8,
        rtol=0,
    )
    actors = [
        j
        for j, name in enumerate(case["methods"])
        if name.startswith("subject/") and "_policy_" in name
    ]
    assert len(actors) == 6
    first = sample[actors, case["questions"].index("first_people")]
    gap = sample[actors, case["questions"].index("first_missing")]
    assert np.all(first[:, i("first_missing")] > gap[:, i("first_missing")])
    assert np.all(first[:, i("covered")] > gap[:, i("covered")])
    assert np.all(first[:, i("people")] > gap[:, i("people")])
    assert 100 * gap[:, i("people")].mean() == pytest.approx(103.55, abs=0.005)


def test_matched_solo_average_and_signed_joint_gap_use_the_same_first_question():
    single, response, paired = stored(solo), stored(transfer), stored(parts)
    assert (single["owners"], single["count"]) == (193, 6057)
    assert paired["selected_for"] == "firstPeople" and paired["methods"] == single["methods"]
    assert paired["outcomes"] == single["fields"][:2] == response["questions"]
    for source in solo.SOURCES:
        for side, rows in paired["panels"][source].items():
            summary = single["panels"][source][side]
            alt = response["panels"][source][side]
            assert (summary["owners"], summary["best"]) == (alt["owners"], alt["best"])
            data = np.array(rows)
            assert data.shape == (84, 2, 10)
            assert np.min(data[..., 1]) >= -1e-8
            np.testing.assert_allclose(data[..., :3].sum(-1), data[..., 3], rtol=0, atol=2.1e-8)
            np.testing.assert_allclose(
                data[..., 5], np.array(summary["actual"])[:, :2], rtol=0, atol=1e-8
            )
            np.testing.assert_allclose(
                data[..., 7], np.array(summary["expected"])[:, :2], rtol=0, atol=1e-8
            )
        idx = response["names"].index("uniform")
        panel = response["panels"][source]["all"]
        np.testing.assert_allclose(panel["top"][idx], [panel["uniform"]] * 2, atol=1e-8, rtol=0)


def test_every_joint_start_used_one_controller_and_agrees_with_its_public_draw():
    original = stored(play)
    newer = stored(early)
    assert len(original["matched"]) == 9 and original["replayed"] == 1512
    assert len(newer["complete"]) == 3 and newer["deployments"] == 408 and newer["replayed"] == 411
    assert original["unavailable"] == newer["unavailable"] == 0
    assert newer["scored"] == 729 * 136
    for source in solo.SOURCES:
        values = original["paired"][source]["results"]
        for entry in values.values():
            assert entry["first_relative"] == entry["step_1"]
            assert entry["relative_population"] == entry["step_6"]


def test_reused_uniform_play_and_stratified_means_preserve_identical_worlds():
    old = {
        play.production.origin(row): row
        for row in play.wr.load(OUT / (play.f.ANCHORED + ".json.gz"))
        if row["name"] == "uniform"
    }
    rows = play.wr.load(OUT / (early.KEY + ".json.gz"))
    index = {(play.production.origin(r), r["name"]): r for r in rows}
    for key in early.e.ORIGINS:
        assert old[key] == index[key, "uniform"]
        for regime in ("same", "extra"):
            group = [
                index[key, f"{regime}_{v}_first_people_mean"]
                for v in ("prior", "local", "projected")
            ]
            for k in ("origin", "log", "intervals", "closing", "terminal", "build"):
                assert group[0][k] == group[1][k] == group[2][k]


def test_turn_six_identity_and_the_same_frozen_requests_are_reconstructable():
    evidence = stored(handoff)
    assert evidence["comparisons"] == 1512 + 408
    assert evidence["distinct"] <= evidence["comparisons"]
    repeated = stored(play)
    newer = stored(early)
    failures = set()
    for source, spec in evidence["panels"].items():
        r, p, loss = (np.array(spec[k], dtype=float) for k in ("handback", "repeated", "gaps"))
        manual = source == early.KEY
        assert (
            r.shape
            == p.shape
            == ((3, 136, len(handoff.FIELDS)) if manual else (9, 84, len(handoff.FIELDS)))
        )
        ok = np.array(spec["available"], dtype=bool)
        assert np.isfinite(p).all()
        np.testing.assert_array_equal(ok.all(axis=1), spec["complete_starts"])
        assert np.isfinite(r[ok]).all() and np.isfinite(loss[ok]).all()
        for i, j in zip(*np.where(~ok), strict=True):
            assert spec["handback"][i][j] == [None] * len(handoff.FIELDS)
            assert spec["gaps"][i][j] == [None] * 3
            failures.add((source, tuple(spec["starts"][i]), spec["methods"][j]))
        np.testing.assert_array_equal(r[ok, 0], p[ok, 0])
        np.testing.assert_allclose(1 - p[ok, 5], loss[ok, 0] + loss[ok, 1], rtol=0, atol=2e-9)
        np.testing.assert_allclose(1 - r[ok, 5], loss[ok, 0], rtol=0, atol=2e-9)
        for j, method in enumerate(spec["methods"]):
            prev = newer["individual"][method] if manual else repeated[source]["individual"][method]
            assert p[:, j, 5].mean() == pytest.approx(prev["relative_population"], abs=1e-7, rel=0)
            if manual:
                assert p[:, j, 6].mean() == pytest.approx(
                    prev["relative_person_years"], abs=1e-7, rel=0
                )

    assert len(evidence["failures"]) == len(failures)
    assert failures == {(v["source"], tuple(v["start"]), v["method"]) for v in evidence["failures"]}
    assert all(v["reason"] == "rejected" and 1 < v["decision"] <= 6 for v in evidence["failures"])
    assert evidence["distinct_failed"] == len(
        {(tuple(v["start"]), v["requests"]) for v in evidence["failures"]}
    )
    first, other = [evidence["panels"][k] for k in solo.SOURCES]
    assert first["starts"] == other["starts"]
    assert evidence["complete_general"] == [
        start
        for start, x, y in zip(first["starts"], first["available"], other["available"], strict=True)
        if all(x) and all(y)
    ]


def test_coverage_and_missing_food_reconcile_in_physical_units_on_every_early_start():
    data = stored(early)
    records = play.wr.load(OUT / (early.KEY + ".json.gz"))
    records.extend(
        row
        for row in play.wr.load(OUT / "wego.json.gz")
        if row["name"] == "native" and play.production.origin(row) in early.e.ORIGINS
    )
    for row in records:
        entry = data["starts"][row["origin"]["shape"]][row["name"]]
        for prefix, steps in [("first_", row["intervals"][:1]), ("", row["intervals"])]:
            req, met, miss = (
                entry[prefix + "food_" + name] for name in ["required", "covered", "missing"]
            )
            assert req == pytest.approx(sum(k["required"] for k in steps), rel=1e-11)
            assert miss == pytest.approx(sum(k["missing"] for k in steps), rel=1e-11)
            assert met + miss == pytest.approx(req, rel=1e-11)
        assert entry["coverage"] == pytest.approx(met / req, rel=1e-11)


def test_native_refusals_are_reproduced_for_each_unique_branch():
    data = stored(handoff)
    trace = data["diagnostics"]
    assert len(trace) == data["distinct_failed"]
    assert {(tuple(x["start"]), x["requests"], x["decision"]) for x in trace} == {
        (tuple(x["start"]), x["requests"], x["decision"]) for x in data["failures"]
    }
    assert all(x["error"] and x["message"] for x in trace)
    assert sum(v["decision"] for v in trace) == len(play.wr.load(OUT / handoff.TRACE))


def test_shortfall_reduction_in_repeated_play_uses_the_same_initial_populations():
    result = stored(early)
    observed = []
    for world in result["starts"].values():
        for lesson in ("pooled", "subject"):
            for model in ("graph", "flat", "combined"):
                for seed in (73, 79):
                    people, shortage, food = [
                        world[f"sample_{lesson}_{choice}_{model}-{seed}"]
                        for choice in ("first_people", "first_missing", "first_food")
                    ]
                    for field in ("food_missing", "food_required", "food_covered", "people"):
                        assert shortage[field] < people[field]
                    observed.append(
                        (
                            shortage["coverage"] > people["coverage"],
                            food["people"] > people["people"],
                        )
                    )
    assert len(observed) == 36
    assert tuple(np.sum(observed, axis=0)) == (32, 35)


def test_receipt_counts_match_the_deployments_and_bound_how_often_forecasts_and_output_agree():
    receipt = stored(deliveries)["panels"]
    d = receipt[early.KEY]["outcomes"]["all"]
    assert (d["work"], d["filled"], d["work/Housing"], d["filled/Housing"]) == (
        40788,
        2667,
        6566,
        13,
    )
    assert d["Housing/requests"] == 282 and d["Housing/predicted"] == d["Housing/actual"] == 0
    assert d["HandTools/requests"] == 335 and d["HandTools/predicted"] == 3
    assert (d["HandTools/actual"], d["HandTools/minimum"], d["HandTools/maximum"]) == (29, 2, 3)
    first, other = solo.SOURCES
    assert receipt[early.KEY]["opportunities"]["6"] == receipt[other]["opportunities"]["6"]
    for name in (first, other, early.KEY):
        section = receipt[name]
        for x in section["outcomes"].values():
            assert x.get("filled", 0) <= x.get("work", 0)
            for g in deliveries.GOODS:
                n, p, y, lo, hi, alt = [
                    x.get(g + "/" + tag, 0)
                    for tag in ("requests", "predicted", "actual", "minimum", "maximum", "other")
                ]
                assert 0 <= max(0, p + y - n) <= lo <= hi <= min(p, y) <= n
                assert p + alt <= n
        if name != early.KEY:
            for k, v in section["outcomes"]["all"].items():
                assert v == sum(section["outcomes"][age].get(k, 0) for age in ("6", "21", "51"))


def test_public_shortfall_rule_has_little_resolution_on_the_early_programs():
    rows = play.wr.load(OUT / (early.KEY + ".json.gz"))
    trace = early.data.read(OUT, early.KEY)
    index = trace["names"].tolist().index("rule_first_missing")
    assert np.count_nonzero(trace["scores"][:, index] == 0) == 629

    def ties(name, steps):
        owners = [
            entry
            for row in rows
            if row["name"] == name
            for item in row["log"][:steps]
            for entry in item["metadata"].values()
        ]
        return (
            len(owners),
            sum(k["tied"] > 1 for k in owners),
            sum(k["choices"] == k["tied"] for k in owners),
        )

    assert ties("rule_first_missing", 1) == (48, 48, 28)
    assert ties("rule_first_missing", 6) == (320, 306, 104)
    assert ties("conditional_first_missing_trees", 6) == (301, 5, 0)
    assert ties("rule_first_food", 6) == (311, 38, 0)


def test_each_rejection_matches_a_destination_submitted_at_the_opening():
    from collections import Counter

    report = stored(handoff)
    orders, _ = handoff.trial.catalogue(OUT, True)
    log = {row["Nonce"]: row for row in play.wr.load(OUT / handoff.TRACE)}
    initial = {}
    for start, group in orders.items():
        for digest, players in group.items():
            initial[start, digest] = {
                plan["Camp"]: policy["Destination"]
                for request in players.values()
                for plan in request["plans"]
                if (policy := plan["Intent"].get("Pasture")) and policy.get("Mode") == "Destination"
            }
    assert len(initial) == 1753 and sum(map(bool, initial.values())) == 1147
    failures = Counter()
    for branch in play.wr.load(OUT / (handoff.KEY + ".json.gz")):
        if not branch.get("failure"):
            continue
        start = play.production.origin(branch)
        digest = branch["log"][0]["requests"]
        count = branch["failure"]["decision"]
        prefix = f"{branch['origin']['sha']}/{digest}/"
        steps = [log.pop(prefix + str(i)) for i in range(count)]
        assert steps[-1]["Message"] == (
            "Invalid automatic economic plan: Pasture destination must be known reachable "
            "land within the local travel range."
        )
        route = [{q["Camp"]: q for q in entry["Destinations"]} for entry in steps]
        (bad,) = [
            q for q in route[-1].values() if not q["Husbandry"] or not 0 < q["Steps"] <= q["Range"]
        ]
        camp = bad["Camp"]
        assert camp not in route[0] and bad["Destination"] == initial[start, digest][camp]
        for frame in route[1:]:
            assert frame[camp]["Destination"] == bad["Destination"] and frame[camp]["Husbandry"]
        for frame in route[1:-1]:
            assert 0 < frame[camp]["Steps"] <= frame[camp]["Range"]
        if bad["Steps"] == 0:
            assert bad["Destination"] == bad["Home"] != route[-2][camp]["Home"]
        failures[bad["Seen"], bad["Steps"]] += 1
    assert not log
    assert failures == {(False, -1): 215, (True, -1): 61, (True, 0): 133}
    assert sum(failures.values()) == report["distinct_failed"]
    assert (len(report["failures"]), report["comparisons"]) == (460, 1920)
