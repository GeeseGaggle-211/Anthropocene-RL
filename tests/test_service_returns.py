"""Check civic service hints, deliberate misalignment and demographic identity."""

import json
from pathlib import Path
from types import SimpleNamespace as Row

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import service_return_report as report
from anthropocene_rl.three_graph import service_returns as s


def state():
    def entity(**items):
        return Row(fields=[Row(name=k, value=v) for k, v in items.items()])

    return Row(
        entities={
            "settlement:7": entity(population=1000, crowding=0.01, disease=0.003),
            "settlement:7/civic": entity(
                complexity=1,
                stratification=0,
                coverage=1,
                sanitationCoverage=0.5,
                sanitationWater=0.5,
            ),
            "settlement:7/account/Civic": entity(balance=180),
            "settlement:7/account/Sanitation": entity(balance=160),
        },
        scheduled_days=7200,
        days_per_year=360,
    )


def question():
    plan = dict(
        Camp=7,
        Intent=dict(Assignments=[dict(Role="Steward", Population=150)]),
        Work=[dict(Good=k, Quantity=100.0) for k in s.CREDIT if k.endswith("Maintenance")],
    )
    bands = dict(Camp=7, items={k: [0.0] * 8 for k in s.p.PROJECT})
    return plan, bands


def data(x):
    return dict(zip((*s.HEADER, *s.COLUMNS), x, strict=True))


def test_requested_is_distinct_from_service_after_unfunded_repairs():
    v = state()
    plan, bands = question()
    requested, capped = map(data, s.one(v, plan, bands))
    assert requested["civic"] == 1 and requested["sanitation"] == 0.5
    assert 0 < capped["civic"] < 1 and 0 < capped["sanitation"] < 0.5
    assert requested["saved"] == 0 and capped["saved"] < 0
    assert capped["crowding_risk"] > requested["crowding_risk"]
    assert s.standing(100, 5, 0.01, 9999, 0) == 100
    for k in s.CREDIT:
        bands["items"][k][:2] = [128, 256]
    assert s.one(v, plan, bands)[0] == s.one(v, plan, bands)[1]
    plan["Intent"]["Assignments"] = []
    cut = data(s.one(v, plan, bands)[0])
    assert cut["civic"] == 0 and cut["crowding_saved"] < 0
    assert cut["sanitation"] == 0.5
    with pytest.raises(ValueError, match="different settlement"):
        s.one(v, plan, dict(bands, Camp=6))


def test_forecasts_are_coarse_and_missing_history_is_explicit():
    v = state()
    v.entities["settlement:7"].fields = v.entities["settlement:7"].fields[:1]
    del v.entities["settlement:7/account/Sanitation"]
    q, b = question()
    a = data(s.one(v, q, b)[0])
    assert not a["sanitary_capital"] and not a["crowding_history"] and not a["disease_history"]
    assert not a["saved"]
    assert s.rough(1e-6) == 0 and s.rough(-0.25) == s.rough(-0.49)
    with pytest.raises(ValueError, match="nonfinite"):
        s.rough(float("nan"))


def test_keep_original_inputs_and_do_not_shuffle_plan_counts():
    v = state()
    q, b = question()
    proposals = [dict(plans=[q]), dict(plans=[])]
    outlook = [[b], []]
    old, original, qty = s.p.features(v, proposals, outlook)
    current, all_inputs, flow = s.features(v, proposals, outlook, torch.Generator().manual_seed(73))
    assert old == current and qty == flow
    x = torch.tensor(all_inputs)
    assert torch.equal(s.select(x, "both"), torch.tensor(original))
    assert s.select(x, "projected")[1].count_nonzero() == 0
    assert torch.equal(s.select(x, "projected"), s.select(x, "shuffled"))
    assert not torch.equal(s.select(x, "requested"), s.select(x, "projected"))
    rows = [(i % 3, i) for i in range(19)]
    y = s.scramble(rows, torch.Generator().manual_seed(79))
    assert y != rows and set(y) == set(rows) and [z[0] for z in rows] == [z[0] for z in y]
    with pytest.raises(ValueError, match="width"):
        s.select(x[:, :-1], "projected")


def test_signed_forecasts_and_effect_of_splitting_accounting():
    z = np.array([[1.1, 0.4, 0.21, 0.1, 0.02, 0.01], [1.2, 0.5, 0.13, 0.1, 0.02, 0.05]])
    np.testing.assert_allclose(report.changes(z), [[1.1, 1.2], [0.12, 0.0], [0.4, 0.5]], atol=1e-10)
    actual = np.array([0.07, -0.09, 0, 0.003])
    predicted = np.stack([actual, -actual, np.zeros_like(actual)])
    result = report.evaluate(actual, predicted)
    assert (result["positive"], result["negative"], result["neutral"]) == (1, 1, 2)
    assert result["material_ties"] == [0, 0, 2]
    np.testing.assert_array_equal(result["accuracy"], [1, 0, 0.5])
    np.testing.assert_allclose(
        result["regret"], [0, np.abs(actual).mean(), np.abs(actual).mean() / 2]
    )
    assert report.evaluate(actual * 0, predicted)["accuracy"] is None


def test_separate_weights_on_the_same_decisions():
    selected = np.array([[[[1.1, 0.5], [1.2, 0.9], [1.0, 1.0]]]])
    table = report.panel_summary(
        np.array([[1.2, 0.8], [1.3, 0.9], [1.04, 1.0]]),
        selected,
        selected[0, 0],
        np.array([1, 2, 3]),
        {},
        np.array([True, True, False]),
    )
    np.testing.assert_allclose(table["equal"]["selected"], [[[1.15, 0.7]]])
    np.testing.assert_allclose(table["people"]["selected"], [[[3.5 / 3, 2.3 / 3]]])
    np.testing.assert_allclose(table["people"]["regret"], 0.1)
    np.testing.assert_allclose(table["people"]["food_regret"], 0.1)
    chosen, ties = report.tied_selection(
        np.array([[[1.0, 1.0, 0.0]]]), selected[0, 0], np.array([0, 2]), np.array([2, 1])
    )
    np.testing.assert_allclose(chosen, [[[[1.15, 0.7], [1.0, 1.0]]]])
    np.testing.assert_array_equal(ties, [[[True, False]]])


def test_saved_service_forecasts():
    out = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"
    path = out / "services.npz"
    previous = report.r.r.arrays(path)
    raw = report.r.r.arrays(out / (report.e.TAG + ".npz"))
    doc = json.loads((out / (report.e.TAG + ".json")).read_text())
    assert doc.pop("reference") == report.r.lr.checksum(path)
    assert doc == report.summary(raw, previous)
    assert len(doc["methods"]) == 81
    assert len(raw["history"]) == len(raw["runs"]) == 30
    assert doc["panels"]["all"]["residents"] == previous["n"].sum()
    assert doc["panels"]["all"]["openings"] == 240
    assert doc["panels"]["late"]["openings"] == 60
    assert doc["pairs"]["withdraw_stewards"]["n"] == 86
    audit = json.loads((out / "return-audit.json").read_text())["services"]["groups"]
    assert doc["restricted"]["distinct"] == 1411
    for k, item in (("all", "equal"), ("person", "people")):
        for z, method in enumerate(doc["methods"][:33]):
            assert doc["restricted"][item][z] == pytest.approx(
                audit[k]["individual"][method]["gap"], abs=1e-8
            )
        assert len(doc["restricted"][item]) == len(doc["edits"]) - 2
    assert (np.asarray(doc["panels"]["all"]["people"]["regret"]) >= -1e-8).all()
    changed = dict(raw, predictions=raw["predictions"].copy())
    changed["predictions"][0, 0, 0] += 1
    with pytest.raises(AssertionError):
        report.check(changed, previous)
    altered = dict(raw, capacity=raw["capacity"].copy())
    altered["capacity"][-1, 0, -1] += 1
    with pytest.raises(ValueError):
        report.check(altered, previous)
