"""Cattle exposure and the timing of price, delivery and draft decisions."""

import numpy as np
import pytest

from anthropocene_rl.three_graph import dagger_market_fit as study

market, d = study.market, study.d


def test_town_examples_differ_only_in_the_six_interventions():
    a, b = [study.training(d.DEFAULT_OUT, style) for style in market.STYLES]
    assert a.rows == b.rows == 504
    assert a.town.sum() == b.town.sum() == 360
    assert a.origin != b.origin and all(d.partition(k) == "fit" for k in b.b["key"])
    for k in ("key", "state", "opening", "scheduled"):
        np.testing.assert_equal(a.b[k], b.b[k])
    for k in ("request", "y", "hashes"):
        np.testing.assert_equal(a.b[k][:, :7], b.b[k][:, :7])
        np.testing.assert_equal(a.b[k][~a.town], b.b[k][~b.town])
    assert (a.b["hashes"][a.town, 7:] != b.b["hashes"][b.town, 7:]).any(axis=1).all()
    np.testing.assert_equal(np.unique(b.b["key"][b.town], return_counts=True)[1], 6)
    # The only repeated first dates serve the date-balancing weights.
    q = market.load(d.DEFAULT_OUT, "fit")
    np.testing.assert_equal(b.b["state"][b.town][::6], q.b["state"][::5])
    np.testing.assert_equal(b.b["state"][b.town][1::6], q.b["state"][::5])


def test_price_history_is_indistinguishable_before_repricing():
    q = market.load(d.DEFAULT_OUT, "dev")
    assert q.rows == 60
    fake = np.zeros((q.rows, q.arms, 2))
    fake[4, 1, 0] = 1
    market.paired(q, fake)
    fake[3, 1, 0] = 1
    with pytest.raises(AssertionError):
        market.paired(q, fake)
    q.edges[3].endpoints[0, 0] += 1
    with pytest.raises(AssertionError):
        market.paired(q)
    with pytest.raises(ValueError):
        q.check("fit")


def test_receipt_effects_keep_the_actual_delivery_lag_and_native_support():
    q = market.load(d.DEFAULT_OUT, "fit")
    truth = study.differences(q, q.b["y"])
    tests = list(study.metrics(q, np.nan_to_num(truth)))
    assert all(row["error"] in (None, 0) for row in tests)
    assert [
        row["active"] > 0
        for row in tests
        if row["stage"] == "all" and row["target"] == "animalsTraded" and row["major"] == "bid-high"
    ] == [False, True]
    assert any(
        row["active"]
        for row in tests
        if row["target"] == "traction" and row["major"] == "draft-high" and row["stage"] == "switch"
    )
    with pytest.raises(ValueError, match="forecast"):
        study.metrics(q, truth[:4])


def test_contrast_differences_keep_the_two_counterparties_paired():
    panel = market.load(d.DEFAULT_OUT, "dev")
    z = np.zeros_like(study.differences(panel, panel.b["y"]))
    z[4::5, 1, 1, 0] = 3
    stats = study.metrics(panel, z)
    rows = [
        row
        for row in stats
        if row["major"] == "bid-mid"
        and row["horizon"] == 2
        and row["target"] == "animalsTraded"
        and row["stage"].startswith("repriced-minus")
    ]
    assert [(row["n"], row["predicted"]) for row in rows] == [(12, 0), (12, 3)]


def test_unselected_refusal_does_not_change_the_committed_prefix():
    refused = [dict(state="a", events=[dict(reason="rejected")]), dict(state="b", events=[])]
    other = [dict(state="a", events=[]), dict(state="b", events=[])]
    assert market.committed(refused) == market.committed(other)
    assert refused[0]["events"]
    other[1]["state"] = "changed"
    assert market.committed(refused) != market.committed(other)


def test_orientation_keeps_both_directions_and_preserves_hidden_error_floor():
    panel = market.load(d.DEFAULT_OUT, "dev")
    z = np.zeros_like(study.differences(panel, panel.b["y"]))
    z[4::5, 1, 1, 0] = np.where(panel.b["ask"][4::5] > panel.b["ask"][2::5], 3, -3)
    values = {
        x["stage"]: x
        for x in study.metrics(panel, z)
        if x["target"] == "animalsTraded" and x["major"] == "bid-mid" and x["horizon"] == 2
    }
    assert values["repriced-minus-fixed-4"]["predicted"] == 0
    assert values["higher-minus-lower-4"]["predicted"] == 3
    assert values["repriced-minus-fixed-3"]["zero"] == values["higher-minus-lower-3"]["zero"]
    assert values["switch"]["error"] >= values["higher-minus-lower-3"]["zero"] / 2


def test_changed_development_inputs_cannot_trigger_retention(tmp_path, monkeypatch):
    monkeypatch.setattr(study.g, "references", lambda out: ({}, None, {"cross": "different"}))
    with pytest.raises(ValueError, match="market development inputs"):
        study.guard(tmp_path, d.DEFAULT_OUT, False)
