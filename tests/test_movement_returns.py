"""Movement proposals and public arithmetic have no dependency on simulated outcomes."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from anthropocene_rl.decision_interface.observation import (
    Candidate,
    Edge,
    Entity,
    Field,
    Observation,
)
from anthropocene_rl.three_graph import movement_probe as probe

data = probe.data
geo = data.mf
m = data.m
K = geo.K
R = geo.R


def fields(**values):
    return tuple(Field(k, "test", value) for k, value in values.items())


def fixture():
    def tile(domain, band, visibility="visible"):
        return Entity(
            K.TILE,
            "Plain",
            visibility,
            fields(
                level=2,
                waterBody=domain,
                aquatic=int(domain > 0),
                cultivable=int(domain == 0),
                river=0,
                **dict.fromkeys(geo.TERRAIN, band),
            ),
        )

    entities = {
        "society:3": Entity(K.SOCIETY, "own", "owned", fields(consumption=5)),
        "settlement:8": Entity(K.SETTLEMENT, "home", "owned", fields(population=8, linked=10)),
        "party:4": Entity(K.PARTY, "party", "owned", fields(population=2, carried=2, connected=1)),
        "tile:1": tile(0, 0),
        "tile:2": tile(1, 3),
        "tile:3": tile(2, 4),
        "tile:5": tile(0, 4, "unknown"),
        "account:1": Entity(K.ACCOUNT, "PlantFood", "owned", fields(balance=7)),
    }
    edges = [
        Edge(R.AT, "settlement:8", "tile:1", ()),
        Edge(R.RESIDES, "party:4", "settlement:8", ()),
        Edge(R.AT, "party:4", "tile:2", ()),
        Edge(R.OWNS, "settlement:8", "account:1", ()),
    ]
    for i, j in ((1, 2), (2, 1), (2, 3), (3, 2), (1, 5), (5, 1)):
        edges.append(Edge(R.NEIGHBORS, f"tile:{i}", f"tile:{j}", fields(hunterCost=1)))
    candidates = [
        Candidate("settlement:8", "NoOp", "", (), ()),
        Candidate("settlement:8", "Move", "tile:2", (), ()),
        Candidate("settlement:8", "Dispatch", "", (), fields(min=1, max=5)),
        Candidate("party:4", "NoOp", "", (), ()),
        Candidate("party:4", "Move", "tile:1", (), ()),
        Candidate("party:4", "Fish", "tile:3", ("tile:2",), ()),
        Candidate("party:4", "Reintegrate", "settlement:8", (), ()),
    ]
    return Observation(1, 0, 91.25, 365, 91.25, None, entities, tuple(edges), tuple(candidates))


def test_estimating_local_terrestrial_lake_and_marine_supply():
    public = geo.Public(fixture())
    assert public.need == 50 and public.stock == 7
    assert public.distance("tile:1", "tile:3") == 2
    assert public.distance("tile:5", "tile:1") is None
    assert public.point("tile:5").sum() == 0 and public.point("tile:1")[0] == 1
    np.testing.assert_allclose(public.reach("tile:1")[1], [1.5, 65, 0])
    np.testing.assert_allclose(public.reach("tile:2")[1], [1.5, 65, 90])
    assert geo.channel({"level": 1}, "Ocean") == -1
    assert geo.channel({"level": 11}, "Mountain") == -1
    for n in (-1, 0.5, 5):
        with pytest.raises(ValueError, match="band"):
            geo.midpoint(n)
    assert geo.gathering([1000, 2000, 1000], 10, 2).sum() == pytest.approx(36)
    assert not geo.gathering([1, 2, 3], 0, 1).any()


def test_only_public_destinations_and_known_parties_contribute():
    view = fixture()
    sent = {
        "orders": [
            dict(Entity=8, Kind="NoOp"),
            dict(Entity=4, Kind="Fish", Target=3, Destination=2),
        ],
        "plans": [],
        "hunts": {},
    }
    public = geo.Public(view)
    x, b, y = public.describe(sent, [])
    assert (x.shape, b.shape, y.shape) == ((192,), (15,), (4,))
    assert y[1] == y[2] == pytest.approx((66.5 * 0.22 / 3 + 2.6 * 2) / 50)
    assert y[3] == pytest.approx(1 - (7 + 2) / 50 - y[1])
    new = dict(view.entities)
    new["tile:5"] = new["tile:5"]._replace(fields=())
    permutation = replace(
        view, entities=dict(reversed(list(new.items()))), edges=tuple(reversed(view.edges))
    )
    again = geo.Public(permutation).describe(dict(sent, orders=list(reversed(sent["orders"]))), [])
    for v, w in zip((x, b, y), again, strict=True):
        np.testing.assert_array_equal(v, w)
    with pytest.raises(ValueError, match="subject"):
        public.describe(dict(sent, orders=sent["orders"] * 2), [])
    changed = dict(sent, orders=[dict(Entity=8, Kind="Dispatch", Population=11)])
    with pytest.raises(ValueError, match="residents"):
        public.describe(changed, [])
    with pytest.raises(ValueError, match="two decisions"):
        public.describe(dict(sent, plans=[dict(Camp=8)]), [])
    # A managed camp uses the given public forecast once, without also gathering.
    x, b, y = public.describe(
        dict(sent, orders=sent["orders"][1:], plans=[dict(Camp=8)]), [dict(items=dict(Food=[2, 8]))]
    )
    assert y[1] == pytest.approx((5 + 5.2) / 50)
    assert np.isfinite(x).all() and np.isfinite(b).all()


def test_comparison_alters_one_subject_with_an_exact_stationary_control(monkeypatch):
    view = fixture()
    civic = dict(Entity=8, Kind="CivicFocus", Target=0)

    def menus(view, *_args):
        plans = [dict(Camp=8)] if any(c.family == "Economy" for c in view.candidates) else []
        return [dict(plans=plans, orders=[civic])], {m.q.REFERENCE: 0}

    monkeypatch.setattr(m.q, "choices", menus)
    for enabled in [False, True]:
        if enabled:
            view = replace(
                view,
                candidates=(*view.candidates, Candidate("settlement:8", "Economy", "", (), ())),
            )
        result = m.public(view, 73, "Continents", 0, 8)
        home, party = result["groups"]
        assert result["economy"] == enabled
        assert len(home["rows"]) == 5 and len(party["rows"]) == 6
        baseline = result["slots"]["stay"]
        proposals = result["requests"]
        assert len(proposals) == 10
        assert [
            x["Population"] for z in proposals for x in z["orders"] if x["Kind"] == "Dispatch"
        ] == [1, 3, 5]
        assert all(z["orders"][0] == civic for z in proposals)
        public = geo.Public(view)
        for group, other in ((home, "party:4"), (party, "settlement:8")):
            for branch in group["rows"]:
                q = proposals[branch["index"]]
                assert public.order(q)[other] == public.order(proposals[baseline])[other]
                if group is party:
                    assert bool(q["plans"]) == enabled
        assert set(x["mode"] for x in party["rows"]) == {"Abstain", "Opportunistic", None}
        assert [x for r in proposals for x in r["orders"] if x["Kind"] == "Fish"] == [
            dict(Entity=4, Kind="Fish", Target=3, Destination=2)
        ]
    with pytest.raises(ValueError, match="dispatch interval"):
        list(m.variants(Candidate("settlement:8", "Dispatch", "", (), fields(min=4, max=2))))


def test_deduplication_keeps_old_program_indices_and_binds_the_control():
    order, new = data.row_map(["a", "b", "d"], ["d", "a", "e", "c"], 1)
    assert order == [2, 0, 3, 4] and new.tolist() == [2, 3]
    # The separately submitted control may already be a stationary option.
    same, added = data.row_map(["a", "d"], ["a", "a"], 1)
    assert same == [0, 0] and not len(added)
    for edits, control in [(["d", "e"], 0), (["a", "b", "b"], 0), (["a", "b"], 1)]:
        with pytest.raises(ValueError, match="replay"):
            data.row_map(["a", "d"], edits, control)


def test_simultaneous_orders_permute_but_work_and_observed_results_must_match():
    original = dict(
        orders=[dict(Kind="Fish", Entity=6, Target=9), dict(Kind="NoOp", Entity=1)],
        plans=[dict(Camp=7, Work=["Kiln", "Housing"])],
        hunts={},
    )
    changed = dict(original, orders=list(reversed(original["orders"])))
    assert data.unordered(original) == data.unordered(changed)
    assert data.unordered(original) != data.unordered(
        dict(changed, plans=[dict(Camp=7, Work=["Housing", "Kiln"])])
    )
    answers = dict(
        execution=[1],
        labels=[2],
        observations=[3],
        comparison=[4],
        outlook=[5],
        sources=[0, 6],
        ledgers=[0, 7],
    )
    trial = dict(requests=[changed], control=0, **answers)
    before = dict(requests=[original], **answers)
    assert data.aliases(before, trial) == {0: data.signature(original)}
    for k in answers:
        with pytest.raises(ValueError, match="ordering"):
            data.aliases(before, dict(trial, **{k: [0, 0]}))


def test_reintegration_intent_is_visible_without_spending_next_turns_labor():
    public = geo.Public(fixture())
    home = dict(Kind="NoOp", Entity=8)

    def assess(party):
        return public.describe(dict(orders=[home, party], plans=[], hunts={}), [])

    stay = assess(dict(Kind="NoOp", Entity=4))
    join = assess(dict(Kind="Reintegrate", Entity=4, Target=8))
    assert stay[0][4] == 0 and join[0][4] > 0
    assert stay[2][1] == join[2][1]
    np.testing.assert_array_equal(stay[1][:3], join[1][:3])


def test_visibility_uses_equal_width_and_keeps_receipts_out():
    actor = probe.d.ACTORS[0]
    example = dict(
        sizes=np.array([2]),
        slots=np.array([[0]]),
        ledger=np.ones((2, 3)),
        preview=np.zeros((2, 2)),
        near=np.full((2, 4), 7.0),
        budget=np.full((2, 1), 4.0),
        truth=object(),
        native=object(),
        groups=object(),
        rule=object(),
        digest=object(),
    )
    example[actor] = np.ones((2, 128))
    for view in data.VIEWS:
        shown = data.inputs(example, view)
        x, _, _ = probe.p.representations(shown, actor, "linked")
        assert x.shape == (2, 212)
        assert torch.all(x[:, 131:135] == (7 if view != "prior" else 0))
        assert torch.all(x[:, 135] == (4 if view == "projected" else 0))
    with pytest.raises(ValueError, match="visibility"):
        data.inputs(example, "receipt")
    with pytest.raises(ValueError, match="inspection"):
        probe.train(None, "extra", 83, data.VIEWS)
