"""Check signed comparisons, exactly matched draws and controlled opponent state."""

import numpy as np
import pytest

from anthropocene_rl.three_graph import forecast_decomposition as decomp
from anthropocene_rl.three_graph import movement_transfer_report as moved

g = decomp.gap


def test_two_menus_match_on_whole_orders_and_never_use_unmatched_owner():
    a = dict(orders=[dict(Entity=2, Kind="NoOp")], plans=[], hunts={"2": "Abstain"})
    b = dict(a, hunts={"2": "Opportunistic"})
    c = dict(a, orders=[dict(Entity=2, Kind="Move", Destination=4)])
    first = dict(owner=8, orders=[a, b])
    other = dict(owner=8, orders=[c, a])
    q, ids = g.one.request(first, other, "same")
    assert q == dict(owner=8, menu=[a, b, c], rivals=None, fingerprint="same")
    assert ids == [[0, 1], [2, 0]]
    with pytest.raises(ValueError, match="focal"):
        g.one.request(first, dict(other, owner=7), "same")
    with pytest.raises(ValueError, match="duplicate"):
        g.one.request(first, dict(other, orders=[b, b]), "same")


def test_sampling_is_computed_before_rewards_and_maximum_ties_are_averaged():
    z = np.tile(np.log([1.0, 3.0, 3.0])[:, None], (1, len(g.f.POLICIES)))
    z[:, 0] = 0
    prob = g.probabilities(z)
    np.testing.assert_allclose(prob[:, 0], 1 / 3)
    np.testing.assert_allclose(prob[:, g.f.POLICIES.index("trees")], [0, 0.5, 0.5])
    np.testing.assert_allclose(
        prob[:, g.f.POLICIES.index("sample_graph_linked-79")], [1 / 7, 3 / 7, 3 / 7]
    )
    np.testing.assert_allclose(prob.sum(0), 1.0)


def test_missing_offers_and_rival_effects_are_signed_and_weighted_by_native_outcome():
    outcomes = [np.array([[7, 2, 6], [8, 6, 7]]), np.array([[1, 1, 3], [1, 4, 2]])]
    native = [np.array([9, 4, 9]), np.array([1, 3, 1])]
    group = []
    for y, control in zip(outcomes, native, strict=True):
        group.append(
            dict(**g.effects(y, control), actual=y, expected=y, initial=4, count=2, eligible=True)
        )
    result = g.group(group)
    assert result["unavailable"][0] == pytest.approx(0.1)
    assert result["best"][0] == pytest.approx(0.9)
    assert result["surplus"][1] == pytest.approx(3 / 7)
    assert result["actual"][0, 0] == pytest.approx(0.8)
    split = decomp.decompose(2, result, np.array([[0.85, 0.25], [0.70, 1.0]]))
    np.testing.assert_allclose(split[0, 0, :4], [0.10, 0.10, -0.05, 0.15])
    np.testing.assert_allclose(split[1, 0, :4], [0.10, 0, 0.20, 0.30])
    broken = dict(result, unavailable=np.ones(3))
    with pytest.raises(ValueError, match="opportunity"):
        decomp.decompose(2, broken, np.ones((2, 2)))


def test_receipt_and_population_change_invalidate_focal_result():
    trial = dict(owner=5, menu=[{}])
    first = dict(StartDays=97, Duration=365, births=5, localTrades=0)
    answer = dict(first=first, y=dict(initial=4, firstPeople=8, people=10, firstYears=1))
    result = dict(owner=5, key=g.one.pc.signature(trial), native=answer, alternatives=[answer])
    reference = dict(
        origin=dict(DaysPerYear=365), intervals=[dict(StartDays=97, Duration=365, births=5)]
    )
    g.one.verify(result, trial, reference, 4)
    with pytest.raises(ValueError, match="constituency"):
        g.one.verify(result, trial, reference, 5)
    with pytest.raises(ValueError, match="opening"):
        g.one.verify(
            dict(result, native=dict(answer, first=dict(first, births=6))), trial, reference, 4
        )
    with pytest.raises(ValueError, match="different"):
        g.one.verify(dict(result, alternatives=[]), trial, reference, 4)


def test_population_and_food_guidance_choose_different_actual_programs():
    y = np.array([[9.0, 1.0, 5.0], [2.0, 4.0, 7.0]])
    z = np.zeros((len(moved.x.NAMES), 2, 2))
    z[:, 0, 0] = 1.0
    z[:, 1, 1] = 1.0
    val = moved.forecast(z, y)
    np.testing.assert_allclose(val["actual"][1], y)
    assert val["expected"][0, 0, 0] < 9.0
    assert val["expected"][0, 1, 2] < 7.0
    with pytest.raises(ValueError, match="movement score"):
        moved.forecast(z[:, :1, :], y)
