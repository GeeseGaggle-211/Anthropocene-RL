"""Replay archived public choices and their matched native outcomes without model fitting."""

import json
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import conditional_report as conditional
from anthropocene_rl.three_graph import dispatch_outcomes as dispatch
from anthropocene_rl.three_graph import fishing_outcomes as fish

move = conditional.prior
OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def stored(module):
    return json.loads((OUT / (module.KEY + ".json")).read_text())


@pytest.mark.parametrize("module", [move, conditional, fish, dispatch], ids=lambda m: m.KEY)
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
