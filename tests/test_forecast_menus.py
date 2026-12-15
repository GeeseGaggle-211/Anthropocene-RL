"""The public reference is a feature, never an implicit extra action."""

import json
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import forecast_report as f

c = f.c
OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_realized_external_proposals_replay_same_native_openings():
    new = f.p.r.arrays(OUT / "forecast-fresh.npz")
    old = f.p.r.arrays(OUT / "preview.npz")
    doc = json.loads((OUT / "forecast-fresh.json").read_text())
    assert doc["sha256"]["preview.npz"] == f.checksum(OUT / "preview.npz")
    for name in ("owner", "panel", "population", "names"):
        np.testing.assert_array_equal(new[name], old[name])
    np.testing.assert_array_equal(new["t"], old["time"])
    np.testing.assert_array_equal(new["native"], old["native"][:, f.d.TARGET])
    for k, v in f.report(new).items():
        assert json.loads(json.dumps(v)) == doc[k]
    altered = new["ids"].copy()
    altered[0, 0] = new["limits"][0, -1]
    with pytest.raises(ValueError, match="non-nested"):
        f.validate(dict(new, ids=altered))


def test_generated_hunt_compares_by_request():
    fresh = {"orders": [], "plans": [], "hunts": {2: 0, 10: 1}}
    stored = json.loads(json.dumps(fresh))
    assert f.reference_match(fresh, stored)
    stored["hunts"]["2"] = 1
    assert not f.reference_match(fresh, stored)


def fixture():
    n = len(c.METHODS)
    ids = np.zeros(n, dtype=int)
    for i, end in enumerate(c.ENDS):
        ids[end - 1] = i + 1
    k = len(f.d.GOALS)
    return dict(
        fields=np.array(f.d.GOALS),
        methods=np.array(c.METHODS),
        limits=np.array([[2, 3, 4]]),
        ids=ids[None, :],
        native=np.ones((1, k)),
        reference=np.array([4]),
        owner=np.array([2]),
        t=np.array([8]),
        panel=np.array(["Archipelagos"]),
        population=np.array([5]),
        receipt_disagreements=np.array([1]),
        truth=np.repeat(np.array([[2.0], [3.0], [5.0], [1.0]]), k, axis=1),
        score=np.repeat(np.array([[[0.0], [2.0], [2.0], [3.0]]]), k, axis=2),
        names=np.array(["selector"]),
        physical=np.array([False]),
    )


def test_additional_opportunity_can_coexist_with_worse_decisions():
    raw = fixture()
    assert len(set(c.METHODS)) == len(c.METHODS)
    doc = f.report(raw)
    assert doc["receipt_disagreements"] == 1
    prior, extended, wide = [doc["levels"][v]["all"] for v in c.LEVELS]
    np.testing.assert_allclose(prior["achieved"], 3)
    np.testing.assert_allclose(extended["achieved"], 4)
    np.testing.assert_allclose(extended["ceiling_gain"], 2)
    np.testing.assert_allclose(wide["ceiling_gain"], 0)
    np.testing.assert_allclose(wide["gain"], -3)
    np.testing.assert_allclose(wide["hurts"], 1)
    raw["ids"][0, 0] = 3
    with pytest.raises(ValueError, match="non-nested"):
        f.report(raw)


def test_choices_report_all_flows_of_same_order_under_ties_or_sampling():
    from anthropocene_rl.three_graph import forecast_food as study

    y = np.array([[3.0, 0.0], [6.0, 8.0], [1.0, 1.0]])
    z = np.array([[0.0, np.log(3), -50.0], [5.0, 5.0, 2.0]])
    widths = np.array([2, 1])
    top = study.choose(y, z, widths, "top")
    draw = study.choose(y, z, widths, "draw")
    np.testing.assert_allclose(top, [[[6.0, 8.0], [1.0, 1.0]], [[4.5, 4.0], [1.0, 1.0]]])
    np.testing.assert_allclose(draw, [[[5.25, 6.0], [1.0, 1.0]], [[4.5, 4.0], [1.0, 1.0]]])
    with pytest.raises(ValueError):
        study.choose(y, z, widths[::-1] + 1, "draw")
    prior = study.choose(y[:, :1], z, widths, "draw")
    np.testing.assert_allclose(prior[:, :, 0], draw[:, :, 0])


def test_replayed_food_accounts_have_the_same_order_scores_and_native_receipts():
    from anthropocene_rl.three_graph import forecast_food as study

    inputs = [OUT / item for item in study.SOURCES]
    primary, fresh = [study.r.arrays(name) for name in inputs[:2]]
    prior = json.loads(inputs[-1].read_text())
    extra = study.r.arrays(OUT / (study.KEY + ".npz"))
    result = json.loads((OUT / (study.KEY + ".json")).read_text())
    assert result.pop("sha256") == {name.name: f.checksum(name) for name in inputs}
    assert result == study.report(primary, fresh, extra, prior)
    flows = study.accounts(extra["truth"])
    maxima = study.choose(flows, flows[:, 0][None, :], extra["sizes"], "top")[0]
    large = maxima[:, 0] > 10
    np.testing.assert_allclose(
        result["wide"]["panels"]["weighted"]["large"],
        np.average(maxima[large], axis=0, weights=extra["population"][large]),
    )
    for menu in ("edits", "wide"):
        for panel in result[menu]["panels"].values():
            for key in ("first_people", "first_food"):
                food, other, meat, overflow, *_ = np.array(panel[key]).T
                np.testing.assert_allclose(food, other + meat - overflow, atol=2.1e-9)
    altered = extra["truth"].copy()
    altered[0, study.d.FIELDS.index("first_gross")] = -10
    with pytest.raises(ValueError, match="flow"):
        study.accounts(altered)
    with pytest.raises(AssertionError):
        study.report(primary, fresh, dict(extra, t=extra["t"] + 1), prior)


def test_frozen_food_questions_only_change_readout_and_use_the_same_native_proposals():
    from anthropocene_rl.three_graph import food_queries as study

    data = study.r.arrays(OUT / (study.KEY + ".npz"))
    raw = [study.r.arrays(OUT / k) for k in study.INPUTS[:3]]
    saved = json.loads((OUT / (study.KEY + ".json")).read_text())
    assert saved.pop("sha256") == {k: f.checksum(OUT / k) for k in study.INPUTS}
    assert saved == study.report(data, *raw)
    for menu in ("edits", "wide"):
        for goal in study.GOALS:
            for panel in saved[menu][goal].values():
                assert np.min(panel["loss"][1:]) >= -1e-9
                assert panel["loss"][2] == 0
                assert panel["active"] <= panel["n"]
                amounts = np.array(panel["amounts"])
                food, other, meat, overflow, *_ = amounts.T
                np.testing.assert_allclose(food, other + meat - overflow, atol=2.1e-10)
                if goal == "first_missing":
                    np.testing.assert_allclose(amounts[2, 4], amounts[1:, 4].min())
    with pytest.raises(ValueError, match="questions"):
        study.report(dict(data, goals=data["goals"][::-1]), *raw)
    scores = data["wide"].copy()
    scores[-1, 0, 0] += 1
    with pytest.raises(AssertionError):
        study.report(dict(data, wide=scores), *raw)
