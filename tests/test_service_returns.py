"""Check civic service hints, deliberate misalignment and demographic identity."""

from types import SimpleNamespace as Row

import pytest
import torch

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
