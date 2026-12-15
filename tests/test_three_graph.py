"""Unit checks run without .NET. Set ANTHROPOCENE_DECISION_HOST for integration."""

import os
from dataclasses import replace

import pytest
import torch

from anthropocene_rl.decision_interface import (
    Candidate,
    DecisionClient,
    Edge,
    Entity,
    Field,
    Observation,
)
from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Relation as R
from anthropocene_rl.three_graph.bank import collect
from anthropocene_rl.three_graph.critic import (
    Critics,
    matched_loss,
    private_features,
    requested_view,
)
from anthropocene_rl.three_graph.decode import decode
from anthropocene_rl.three_graph.graph import Registry, pack
from anthropocene_rl.three_graph.model import Elder
from anthropocene_rl.three_graph.returns import Lineage, clipped_loss, components, gae, inherit
from anthropocene_rl.three_graph.runtime import commit, freeze


@pytest.fixture
def view():
    home = "settlement:1"
    nodes = {
        home: Entity(K.SETTLEMENT, "village", "owned", (Field("population", "people", 100.0),)),
        "role:a": Entity(K.PROFESSION, "Gatherer", "owned", ()),
        "role:b": Entity(K.PROFESSION, "Builder", "owned", ()),
        "tile:1": Entity(K.TILE, "valley", "visible", (Field("food", "band.food", 0.0),)),
        "tile:2": Entity(K.TILE, "lake", "visible", ()),
        "contact:4": Entity(K.CONTACT, "neighbor", "visible", ()),
    }
    edges = (
        Edge(R.AT, home, "tile:1", ()),
        Edge(R.NEIGHBORS, "tile:1", "tile:2", ()),
        Edge(R.AT, "contact:4", "tile:2", ()),
        Edge(R.KNOWS, home, "contact:4", ()),
    )
    actions = tuple(
        Candidate(home, f, k, (), ())
        for f, k in [("assign", "role:a"), ("assign", "role:b"), ("Economy", home)]
    )
    return Observation(3, 30.0, 10.0, 1.0, 20.0, (20.0, 10.0), nodes, edges, actions)


def build(view):
    torch.manual_seed(11)
    reg = Registry.fit([view])
    actor = Elder(reg, 16, 32)
    g = pack([view], reg)
    return actor, g, actor.observe(g)


def test_sparse_permutation_batch_and_isolation(view):
    actor, g, context = build(view)
    other = replace(
        view,
        entities=dict(reversed(list(view.entities.items()))),
        edges=view.edges[::-1],
        candidates=view.candidates[::-1],
    )
    isolated = replace(view, entities={"tile:1": view.entities["tile:1"]}, edges=(), candidates=())
    many = pack([isolated, other], actor.registry)
    packed = actor.observe(many)
    assert len(g.bridges.source) == 6 and len(g.local[1].source) == 2
    assert many.market.tolist() == [False, True]
    torch.testing.assert_close(packed.memory[1], context.memory[0])
    torch.testing.assert_close(
        actor.scores(many, packed, torch.ones(2, 2) / 2).flip(0),
        actor.scores(g, context, torch.ones(1, 2) / 2),
    )
    bad = Registry(tuple(reversed(actor.registry.names)))
    with pytest.raises(ValueError, match="registry"):
        actor.observe(pack([view], bad))
    with pytest.raises(ValueError, match="context"):
        actor.scores(pack([view], actor.registry), context, torch.ones(1, 2) / 2)
    with pytest.raises(ValueError):
        pack([{"WorldFingerprint": 3}], actor.registry)
    with pytest.raises(ValueError):
        actor.scores(g, context, torch.ones(1, 2))


def test_actor_replay_no_private_stream(view):
    actor, g, context = build(view)
    scores = actor.scores(g, context, torch.tensor([[0.1, 0.9]]))
    saved = context.memory.clone()
    a = decode(view, g, 0, scores, b"first")
    b = decode(view, g, 0, scores, b"different", a.draws)
    assert a.plans == b.plans and a.log_prob.item() == pytest.approx(b.log_prob.item())
    assert sum(r["Population"] for r in a.plans[0]["Intent"]["Assignments"]) == 100
    assert a.log_prob.item() == pytest.approx(sum(d.log_prob for d in a.draws))
    with pytest.raises(ValueError):
        decode(view, g, 0, scores, b"k", a.draws[:-1])
    restored = Elder.restore(actor.export())
    torch.testing.assert_close(restored.observe(g).memory, saved)
    assert not torch.equal(scores, actor.scores(g, context, torch.tensor([[0.9, 0.1]])))
    assert torch.equal(context.memory, saved)
    loss = clipped_loss(b.log_prob, a.log_prob, torch.tensor(1.0))
    assert float(loss.detach()) == pytest.approx(-1.0)
    loss.backward()
    assert torch.isfinite(actor.gru.weight_ih.grad).all()


def test_critic_and_factual_request(view):
    actor, g, context = build(view)
    scores = actor.scores(g, context, torch.ones(1, 2) / 2)
    request = decode(view, g, 0, scores, b"one")
    overlay = requested_view(view, request)
    assert len(overlay.entities) > len(view.entities)
    assert all(n.provenance != "requested" for n in view.entities.values())
    private = {"Turn": 3, "Days": 30.0, "Settlements": [], "WorldFingerprint": "x"}
    critic = Critics(hidden=32)
    inputs = private_features(private, g, (0,))
    assert torch.equal(inputs, private_features(dict(private, WorldFingerprint="y"), g, (0,)))
    with pytest.raises(ValueError):
        private_features(dict(private, Turn=4), g, (0,))
    state = critic.observe(inputs, g.calendar, torch.ones(1, 2) / 2)
    assert state.memory.shape == (4, 1, 32)
    encoder = Elder(Registry.fit([view, overlay]), 16, 32)
    cached = state.memory.clone()
    a, b = (
        critic.query(state, encoder.observe(pack([v], encoder.registry)).memory)
        for v in (view, overlay)
    )
    assert not torch.equal(a, b)
    paired = torch.stack([a, b], dim=1)
    matched_loss(paired, torch.zeros_like(paired)).backward()
    assert torch.equal(cached, state.memory)
    assert all(p.grad is None for p in actor.parameters())


def test_fission_neutrality():
    assert components([(1, 1000, 0.6)], 1) == components([(1, 600, 0.6), (2, 400, 0.6)], 1)
    with pytest.raises(ValueError):
        components([(1, 500, 0.6), (1, 500, 0.6)], 1)
    frame = {"Turn": 2, "Days": 20, "Settlements": [{"Society": 3, "Camp": 1, "Player": 0}]}
    record = {
        "Turn": 2,
        "StartDays": 20,
        "Duration": 10,
        "Demographics": [{"Camp": 1, "PersonYears": 1000, "QoL": 0.6}],
        "Fissions": [{"ParentSociety": 3, "DaughterSociety": 9}],
    }
    parent = Lineage.start(frame, 0, (0.3, 0.7))
    daughter, rewards = parent.close(record, frame, 10, inherit(11))
    assert rewards == (0.6, 1000)
    assert daughter.personalities[9] != parent.personalities[3]
    assert daughter == parent.close(record, frame, 10, inherit(11))[0]
    assert 9 not in parent.personalities
    next_frame = {
        "Turn": 3,
        "Days": 30,
        "Settlements": [*frame["Settlements"], {"Society": 9, "Camp": 2, "Player": 1}],
    }
    second = dict(
        record,
        Turn=3,
        StartDays=30,
        Fissions=[],
        Demographics=[
            {"Camp": 1, "PersonYears": 600, "QoL": 0.5},
            {"Camp": 2, "PersonYears": 400, "QoL": 0.75},
        ],
    )
    assert daughter.close(second, next_frame, 10, inherit(11))[1] == (0.6, 1000)


def test_calendar_and_terminal():
    years = torch.tensor([5.0, 400.0])
    v = torch.tensor([0.0, 0.0, 7.0])
    rewards = torch.tensor([1.0, 2.0])
    a = gae(rewards, v, years, torch.tensor([False, True]))
    assert a[1] == 2
    assert a[0].item() == pytest.approx(
        1 + 2 * 0.95**0.25 * torch.exp(torch.tensor(-5 / 400)).item()
    )
    assert gae(rewards, v, years, torch.tensor([False, False]))[1] > 2


@pytest.fixture
def host():
    path = os.environ.get("ANTHROPOCENE_DECISION_HOST")
    if not path:
        pytest.skip("set ANTHROPOCENE_DECISION_HOST")
    with DecisionClient(
        [os.environ.get("ANTHROPOCENE_DOTNET", "dotnet"), path], privileged=True
    ) as client:
        yield client


def test_real_restore(host):
    b = host.reset(11, "fixture")
    v = host.observe(b, 0)
    actor, _, _ = build(v)
    anchor = host.capture(b)
    inputs = {0: (0.25, 0.75)}
    f = freeze(host, b, actor, "initial", inputs)
    original = host.critic(b)
    a, requests = commit(host, b, f, b"first", "a")
    after = host.critic(a.after)
    record = host.history(a.after, b.turn)
    result = Lineage.start(original, 0, inputs[0]).close(
        record, original, b.days_per_year, inherit(11)
    )
    assert result[1][1] > 0
    successor = freeze(host, a.after, actor, "initial", inputs)
    assert not torch.equal(successor.context.memory, f.context.memory)
    parent = host.restore(anchor)
    with pytest.raises(ValueError):
        commit(host, parent, f, b"first", "stale")
    second = freeze(host, parent, actor, "initial", inputs)
    replay, again = commit(host, parent, second, b"first", "b")
    assert again[0].draws == requests[0].draws
    assert a.receipts == replay.receipts and replay.after.memory == a.after.memory
    assert host.critic(replay.after) == after
    host.drop(anchor)


def test_real_workforce_effect(host):
    sample = next(collect(host, 11, limit=1))
    assert sample.production[0] > sample.production[-1]
    assert sample.idle == (0, sample.population // 2, sample.population)


def test_canal_policy_changes_paid_ledger(host):
    """Inject logits to check routing and causal authority, independent of learned skill."""
    from anthropocene_rl.three_graph.model import CONTROLS

    b = host.reset(11, "fixture")
    v = host.observe(b, 0)
    site = next(e.target for e in v.edges if e.source == "settlement:1" and e.kind == R.AT)
    target = min(
        (c for c in v.candidates if c.family == "CanalConstruction" and c.target == site),
        key=lambda c: len(c.route),
    )
    actor, g, ctx = build(v)
    anchor = host.capture(b)
    results = []
    held = None
    for invest in [False, True]:
        scores = torch.zeros_like(actor.scores(g, ctx, torch.ones(1, 2) / 2))
        scores[:, 0] = -100
        scores[:, 2] = -5
        for i, (_, c) in enumerate(g.candidates):
            if c.family == "Economy":
                scores[i, 0] = 100
                for name in ("keep-staff", "idle", "extract", "work"):
                    scores[i, 3 * (1 + CONTROLS.index(name))] = -200
            if c.family == "assign":
                role = v.entities[c.target].concept
                scores[i, 1] = {"Farmer": 7.5, "Builder": 5.3}.get(role, -10.0)
            if c.family == "craft":
                scores[i, 0] = -500
            if c == target:
                scores[i, 0] = 500
        # The fixed test stream picks continue then stop for zero work logits.
        if invest:
            scores[:, 3 * (1 + CONTROLS.index("work"))] = -100
        request = decode(v, g, 0, scores, b"example")
        plan = request.plans[0]
        if invest:
            assert [job["Good"] for job in plan["Work"]] == ["CanalConstruction"]
            assert plan["Intent"]["Assignments"] == held
        else:
            held = plan["Intent"]["Assignments"]
            assert not plan["Work"]
        t = host.step(host.restore(anchor), "test", plans={0: [plan]})
        receipt = t.receipts[0][0]
        assert receipt["Accepted"]["Assignments"] == plan["Intent"]["Assignments"]
        results.append(
            sum(x["Output"] for x in receipt["Work"] if x["Good"] == "CanalConstruction")
        )
    assert results[0] == 0 and results[1] > 0
    host.drop(anchor)


def test_ground_limit_precedes_sampling_and_keeps_full_support(view):
    from anthropocene_rl.three_graph.model import CONTROLS

    home = "settlement:1"
    nodes = {**view.entities, "fisher": Entity(K.PROFESSION, "Fisher", "owned", ())}
    edges = list(view.edges)
    choices = [*view.candidates, Candidate(home, "assign", "fisher", (), ())]
    for k in range(5, 11):
        ground, tile = f"ground:{k}", f"tile:{k}"
        nodes[ground] = Entity(K.GROUND, "Lake", "visible", ())
        nodes[tile] = Entity(K.TILE, "Lake", "visible", ())
        edges.append(Edge(R.AT, ground, tile, ()))
        choices.append(Candidate(home, "fish", ground, (), ()))
    view = replace(view, entities=nodes, edges=tuple(edges), candidates=tuple(choices))
    g = pack([view], Registry.fit([view]))
    scores = torch.zeros((len(choices), 3 * (1 + len(CONTROLS))))
    scores[:, 2] = -5
    for i, c in enumerate(choices):
        if c.family == "Economy":
            scores[i, 3 * (1 + CONTROLS.index("keep-staff"))] = -100
            scores[i, 3 * (1 + CONTROLS.index("fish"))] = 100
        if c.target == "fisher":
            scores[i, 1] = 6
        if c.target == "ground:10":
            scores[i, 0] = 100
    request = decode(view, g, 0, scores, b"full")
    grounds = request.plans[0]["Grounds"]
    assert len(grounds) == len({a["Tile"] for a in grounds}) == 3
    assert grounds[0]["Tile"] == 10
    assert 0 < sum(a["Effort"] for a in grounds) <= 1
    targets = [
        len(d.support) for d in request.draws if "/fish/" in d.slot and d.slot.endswith("/target")
    ]
    assert targets == [6, 5, 4]
    assert not any("/fish/3/" in d.slot for d in request.draws)
    replay = decode(view, g, 0, scores, b"different", request.draws)
    assert replay.plans == request.plans
    torch.testing.assert_close(replay.log_prob, request.log_prob)
