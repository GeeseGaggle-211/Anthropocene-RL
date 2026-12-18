"""Action support, public forecasts and held hand-tool substitutions."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import textile_probe as p
from anthropocene_rl.three_graph import textile_report as report

x = p.x
f, t = x.f, x.t


def request(role):
    work = [dict(Good=k, Quantity=8.0) for k in ("Housing", "Tools", "Cloth", "HandTools")]
    return dict(
        orders=["NoOp"],
        plans=[
            dict(
                Camp=7,
                Work=work,
                Intent=dict(
                    Assignments=[dict(Role=role, Population=7)], Labor={"TradeValues": [1.5]}
                ),
            )
        ],
    )


def test_drop_one_input_only():
    names = ["Builder", "Toolmaker", "Weaver", "Craftsperson", "Gatherer"]
    base = dict(
        shift=3,
        plan=0,
        source=1,
        camp=7,
        donor="Gatherer",
        roles=names,
        index=[list(range(len(names)))],
        requests=[request(role) for role in names],
    )
    before = copy.deepcopy(base)
    trial = t.trial(base)
    assert base == before
    assert trial["roles"] == ["Gatherer", "Weaver", "Toolmaker", "Craftsperson"]
    assert len(trial["requests"]) == 6
    for r, j in zip(trial["roles"], trial["requests"][1:-1], strict=True):
        assert j["plans"][0]["Intent"] == request(r)["plans"][0]["Intent"]
        assert [v["Good"] for v in j["plans"][0]["Work"]] == ["Housing", "Tools", "Cloth"]
        assert j["orders"] == ["NoOp"]
    assert [j["Good"] for j in trial["requests"][-1]["plans"][0]["Work"]] == [
        "Housing",
        "Tools",
        "HandTools",
    ]
    # A donor already producing a focal input must appear just once.
    assert t.trial(dict(base, donor="Toolmaker"))["roles"] == [
        "Toolmaker",
        "Weaver",
        "Craftsperson",
    ]
    with pytest.raises(ValueError, match="one active item"):
        t.cut(trial["requests"][-1], 0, "Cloth")
    with pytest.raises(ValueError, match="inspection"):
        t.menu(None, None, None, 73, "Towns")


def test_public_capacity_can_be_limited_by_each_input():
    opening = dict(zip(f.SCHEMA, [0.0] * len(f.SCHEMA), strict=True))
    opening.update({"workers/Weaver": 4, "weaver_enabled": 1, "stock/Tools": 1, "days": 91.25})
    terms = {"PlantFood": [2.0, 4.0], "ToolService": [0.0, 0.0]}
    answer = f.upper_limit(opening, {"Cloth": 5.0}, terms)
    assert answer == [5, 4, 4, 3, 3]
    opening["stock/Tools"] = 0
    assert f.upper_limit(opening, {"Cloth": 5.0}, terms)[-1] == 0
    terms["ToolService"] = [4.0, 8.0]
    opening["workers/Weaver"] = 0
    opening["workers/Craftsperson"] = 8
    assert f.upper_limit(opening, {"Cloth": 5.0}, terms)[-1] == 2
    assert f.upper_limit(opening, {"Cloth": 1.0}, terms)[-1] == 1
    assert f.upper_limit(opening, {}, terms)[-1] == 0


@pytest.mark.parametrize("enabled", [0, 1])
def test_registry_presence_is_not_role_eligibility(enabled):
    def record(**fields):
        return SimpleNamespace(fields=[SimpleNamespace(name=k, value=v) for k, v in fields.items()])

    camp = "settlement:7"
    entities = {camp: record(population=7), camp + "/role/Weaver": record(enabled=enabled)}
    entities.update({camp + "/account/" + k: record(balance=32.0) for k in f.STOCK})
    v = SimpleNamespace(entities=entities, scheduled_days=91.25)
    preview = [dict(Camp=7, items={k: [0.0] * 8 for k in f.BANDS})]
    data = f.summarize(v, request("Weaver"), 0, preview)
    assert data["opening"][f.SCHEMA.index("weaver_enabled")] == enabled
    assert data["capacity"][-1] == 7 * enabled
    y = torch.tensor([[0.1, 1.0], [0.9, 7.0]])
    unit, mu, dev = p.standardized(y)
    torch.testing.assert_close(unit.std(0, correction=0), torch.ones(2))
    torch.testing.assert_close(unit * dev + mu, y)


def test_feature_masks_and_objective_are_outcome_independent():
    case = dict(
        request=np.ones((3, 1, 3)),
        rank=np.ones((3, 1, 3)),
        opening=np.zeros((3, 1, 5)),
        bands=np.zeros((3, 1, 7, 8)),
        capacity=np.zeros((3, 1, 5)),
        people=np.zeros((3, 5)),
        local=np.zeros((3, 4)),
        state_frozen=np.zeros((3, 3)),
    )
    first = {k: p.inputs(case, k, "frozen") for k in p.VIEWS}
    case["details"] = np.array([float("nan")])
    case["limits"] = np.array([float("nan")])
    assert all(torch.equal(p.inputs(case, k, "frozen"), a) for k, a in first.items())
    case["capacity"][0, 0] = 1
    assert torch.equal(p.inputs(case, "bands", "frozen"), first["bands"])
    assert not torch.equal(p.inputs(case, "capacity", "frozen"), first["capacity"])
    case["bands"][0, 0] = 2
    assert torch.equal(p.inputs(case, "request", "frozen"), first["request"])
    assert not torch.equal(p.inputs(case, "bands", "frozen"), first["bands"])
    with pytest.raises(ValueError, match="unregistered"):
        p.fit(case, case, 83, "graph", "bands")
    a = first["capacity"][:, 0]
    sizes = torch.tensor([2, 1])
    owner = torch.tensor([0, 0, 1])
    model = p.Predictor(a.size(-1))
    y = torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.5, 2.0]])
    loss = p.objective(model, a, y, owner, sizes)
    assert loss.shape == (3,) and torch.isfinite(loss).all()
    assert torch.allclose(loss[1:], torch.tensor([0.125, 0.125]))
    assert torch.allclose(p.center(y + 1, owner, 2), p.center(y, owner, 2))


def test_public_linear_interactions_are_per_proposal():
    a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    flags = torch.eye(2)
    both = p.crossed(a, flags)
    by_variant = p.crossed(torch.stack([a, a], 1), flags[:, None, :])
    assert torch.equal(both, by_variant[:, 0]) and torch.equal(both, by_variant[:, 1])
    assert torch.allclose(p.weights(torch.tensor([1, 2])), torch.tensor([1.0, 0.5, 0.5]))


def test_ranking_and_holding_labor_fixed_answer_different_questions():
    y = np.array([[2.0, 8.0], [4.0, 2.0], [6.0, 6.0]])
    qty = np.full_like(y, 10.0)
    z = y[None, :, :, None]
    pred = np.concatenate((z, 0 * z), axis=0)
    rank = report.ranking(y, pred, qty, np.array([2, 1]))
    assert rank["switches"] == 1
    np.testing.assert_array_equal(rank["different"], [1, 1])
    np.testing.assert_allclose(rank["uniform"], [0.05, 0.15])
    np.testing.assert_allclose(np.array(rank["loss"])[:, :, 0], [[0, 0], [0.05, 0.15]])
    gap = report.paired(y, pred, qty, np.array([2, 1]))
    assert (gap["response"], gap["gain"], gap["loss"]) == (2, 1, 1)
    np.testing.assert_allclose(gap["effect_error"], [[0], [2]])
    np.testing.assert_allclose(gap["sign"], [[1], [0.5]])
    assert gap["zero_fraction_error"] == pytest.approx(0.2)


def test_substitution_trial_exact_replay():
    out = x.r.OUTPUT
    z = x.r.arrays(out / (report.TAG + ".npz"))
    doc = json.loads((out / (report.TAG + ".json")).read_text())
    fit = doc.pop("fit")
    assert (fit["seen"], fit["transferable"], fit["openings"]) == (640, 552, 491)
    assert doc == report.summary(z)
    assert len(doc["methods"]) == 51 and len(doc["absolute"]) == 33
    assert len(z["roles"]) == 986
    cloth = z["details"][:, :, x.TEXTILE, x.OUTPUT]
    change = cloth[:, 1] - cloth[:, 0]
    midpoint = z["bands"][:, :, f.BANDS.index("Cloth"), :2].mean(-1)
    changed = np.abs(change) > report.TOL
    assert (np.sum(change < -report.TOL), np.sum(change > report.TOL)) == (180, 26)
    assert np.sum(changed & (midpoint[:, 0] == midpoint[:, 1])) == 127
    np.testing.assert_array_equal((z["capacity"][..., -1] + report.TOL < cloth).sum(0), [65, 36])
    enabled = z["opening"][:, 0, f.SCHEMA.index("weaver_enabled")]
    assert set(enabled) == {0, 1}
    assert np.all(enabled[z["roles"] == "Weaver"] == 1)
    assert (doc["seen"], doc["transferable"], doc["panels"]["all"]["physical"]["openings"]) == (
        384,
        315,
        275,
    )
    ix = np.flatnonzero((z["panel"] == "Continents") & (z["time"] == 18) & (z["owner"] == 10))
    assert len(ix) == 1
    first = (z["sizes"].cumsum() - z["sizes"])[ix[0]]
    slice_ = slice(first, first + 4)
    assert list(z["roles"][slice_]) == ["Gatherer", "Weaver", "Toolmaker", "Craftsperson"]
    q = z["details"][slice_, :, x.TEXTILE, x.OUTPUT]
    np.testing.assert_allclose(q[:, 0], [33.838, 33.838, 56.228, 56.228], atol=0.0005)
    # Deleting the order preserves the tiny opening balance of ordinary tools.
    remaining = z["opening"][slice_, 1, f.SCHEMA.index("stock/Tools")]
    assert np.all((remaining > 0) & (remaining < 1e-9))
    np.testing.assert_allclose(q[:, 1], 4 * remaining, rtol=1e-7, atol=1e-16)
    np.testing.assert_array_equal(z["bands"][slice_, :, f.BANDS.index("Cloth"), :2], 0)
    np.testing.assert_allclose(
        266 * z["outcomes"][slice_, :, 2], [[330, 321], [330, 321], [336, 321], [336, 321]]
    )
    with pytest.raises(ValueError, match="forecasts"):
        report.summary(dict(z, methods=z["methods"][::-1]))
    modified = z["request"].copy()
    modified[first, 1, x.TEXTILE] += 1
    with pytest.raises(AssertionError):
        x.validate(dict(z, request=modified), True)
