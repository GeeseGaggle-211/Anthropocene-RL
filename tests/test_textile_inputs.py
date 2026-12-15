"""Action support, public forecasts and held hand-tool substitutions."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import textile_probe as p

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
    opening.update({"workers/Weaver": 4, "established_weaving": 1, "stock/Tools": 1, "days": 91.25})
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
