"""Check what can actually be recovered from public forecasts and aggregated receipts."""

import itertools

import pytest

from anthropocene_rl.three_graph import forecast_work as w


def test_bounds_are_tight_for_every_small_counts_table():
    for n in range(6):
        for p, a in itertools.product(range(n + 1), repeat=2):
            matches = [sum(x < p for x in group) for group in itertools.combinations(range(n), a)]
            assert w.overlap(n, p, a) == (min(matches), max(matches))
        with pytest.raises(ValueError, match="receipt"):
            w.overlap(n, 0, n + 1)


def camp(k, staffed=True):
    staff = [{"Role": "Craftsperson" if staffed else "Farmer", "Population": 3}]
    return dict(
        Camp=k,
        Intent=dict(Assignments=staff),
        Work=[dict(Good="Housing"), dict(Good="HousingMaterial")],
    )


def outlook(k, high):
    return dict(Camp=k, items=dict(Housing=[high / 2, high], HousingMaterial=[0, 0]))


def fixture():
    order = dict(plans=[camp(5), camp(8, False), camp(9)])
    alternative = dict(plans=[camp(5), camp(8), camp(9)])
    forecasts = [
        [outlook(5, 2), outlook(8, 0), outlook(9, 0)],
        [outlook(5, 2), outlook(8, 4), outlook(9, 0)],
    ]
    cell = dict(owner=7, orders=[order, alternative], forecasts=forecasts)
    step = dict(
        owners=[7],
        metadata={"7": {"index": 0}},
        requests=w.op.w.pc.signature({7: order}),
        audit={"work/Housing": 3, "filled/Housing": 1, "work/HousingMaterial": 3},
    )
    later = dict(audit={"work/Housing": 1, "filled/Housing": 1})
    return cell, dict(log=[step, later], failure=None)


def test_alternative_belongs_to_the_same_camp_and_only_the_first_forecast_is_scored():
    cell, row = fixture()
    table, total = w.capabilities(dict(cells=[cell]))
    assert total["Housing/camps"] == 3 and total["Housing/possible"] == 2
    d = w.counts(row, table)
    assert (d["Housing/requests"], d["Housing/predicted"], d["Housing/other"]) == (3, 1, 1)
    assert (d["staffed"], d["materials"], d["both"]) == (2, 3, 2)
    assert (d["Housing/actual"], d["Housing/minimum"], d["Housing/maximum"]) == (1, 0, 1)
    assert (d["work/Housing"], d["filled/Housing"], d["work"], d["filled"]) == (4, 2, 7, 2)


def test_work_counts_reject_unmatched_camps_programs_and_requests():
    cell, row = fixture()
    table, _ = w.capabilities(dict(cells=[cell]))
    step = row["log"][0]
    step["audit"]["work/Housing"] = 4
    with pytest.raises(ValueError, match="requested work"):
        w.counts(row, table)
    step["metadata"]["7"]["index"] = 1
    with pytest.raises(ValueError, match="selection"):
        w.counts(row, table)
    cell["forecasts"][0][0]["Camp"] = 4
    with pytest.raises(ValueError, match="settlement"):
        w.offers(cell)
