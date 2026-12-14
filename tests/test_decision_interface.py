"""Public adapter invariants and optional cross-repo reference host checks."""

import math
import os

import pytest

from anthropocene_rl.decision_interface import (
    Attempt,
    Boundary,
    DecisionClient,
    DecisionError,
    Draw,
    EntityKind,
    Memory,
    Observation,
    Outlook,
    Relation,
    ReplayError,
    apportion,
    compare_years,
    encode,
    path_log_ratio,
    production_plan,
)


@pytest.fixture
def payload():
    return {
        "Major": 1,
        "Minor": 0,
        "Turn": 7,
        "StartDays": 465,
        "ScheduledDays": 100,
        "BaseDays": 7300,
        "DaysPerYear": 365,
        "PreviousStartDays": 100,
        "PreviousDays": 365,
        "HasPrevious": True,
        "Entities": [
            {
                "Key": "settlement:1",
                "Concept": "village",
                "Kind": 2,
                "Provenance": "owned",
                "Fields": [
                    {"Name": "population", "Unit": "people", "Value": 7},
                    {"Name": "water", "Unit": "ratio", "Value": 0},
                ],
            },
            {
                "Key": "builder",
                "Concept": "Builder",
                "Kind": 4,
                "Provenance": "owned",
                "Fields": [],
            },
            *[
                {
                    "Key": f"tile:{i}",
                    "Concept": "land",
                    "Kind": 7,
                    "Provenance": "visible",
                    "Fields": [],
                }
                for i in (3, 4)
            ],
        ],
        "Edges": [
            {"From": "settlement:1", "Kind": 9, "To": "tile:4", "Fields": []},
            {
                "From": "tile:3",
                "Kind": 17,
                "To": "tile:4",
                "Fields": [{"Name": "distance", "Value": 1, "Unit": "hex"}],
            },
        ],
        "Candidates": [
            {
                "Subject": "settlement:1",
                "Family": "CanalConstruction",
                "Target": "tile:4",
                "Route": ["tile:3", "tile:4"],
                "Fields": [],
            },
            {
                "Subject": "settlement:1",
                "Family": "Economy",
                "Target": "settlement:1",
                "Route": [],
                "Fields": [],
            },
            {
                "Subject": "settlement:1",
                "Family": "assign",
                "Target": "builder",
                "Route": [],
                "Fields": [],
            },
            *[
                {
                    "Subject": "settlement:1",
                    "Family": "FissionPolicy",
                    "Target": "settlement:1",
                    "Route": [],
                    "Fields": [{"Name": "choice", "Value": i, "Unit": "ordinal"}],
                }
                for i in (0, 1)
            ],
        ],
    }


def test_graph_token_roundtrip_and_permutation(payload):
    view = Observation.decode(payload)
    for key in ("Entities", "Edges", "Candidates"):
        payload[key].reverse()
    assert view == Observation.decode(payload)
    tokens, graph = view.tokens(), view.graph()
    assert view.previous == (100, 365)
    assert graph.nodes[EntityKind.SETTLEMENT]["settlement:1"].feature("water", "ratio") == (0, True)
    assert view.entities["settlement:1"].feature("missing", "ratio") == (0, False)
    with pytest.raises(ValueError, match="unit"):
        view.entities["settlement:1"].feature("water", "kg")
    keys = tokens.routing_keys
    assert dict(zip(keys, tokens.nodes, strict=True)) == view.entities
    for kind, src, dst, fields in tokens.relations:
        group = graph.edges[tokens.nodes[src].kind, kind, tokens.nodes[dst].kind]
        assert (kind, keys[src], keys[dst], fields) in group
    assert graph.edges[EntityKind.TILE, Relation.NEIGHBORS, EntityKind.TILE][0].fields[0].value == 1
    assert (
        tuple(
            (keys[s], family, keys[t], tuple(keys[i] for i in route), fields)
            for family, s, t, route, fields in tokens.candidates
        )
        == graph.candidates
    )


@pytest.mark.parametrize(
    "fault",
    [
        lambda p: p.update(Minor=2),
        lambda p: p.update(PreviousDays=10),
        lambda p: p.update(WorldFingerprint="secret"),
        lambda p: p["Edges"][0].update(To="unseen"),
        lambda p: p["Candidates"][0].update(Route=["builder"]),
        lambda p: p["Candidates"].append(p["Candidates"][0]),
        lambda p: p["Entities"].append(p["Entities"][0]),
        lambda p: p["Entities"][0].update(Kind=True),
        lambda p: p["Entities"][0]["Fields"][0].update(Value=math.inf),
    ],
)
def test_reject_bad_public_schema(payload, fault):
    fault(payload)
    with pytest.raises(ValueError):
        Observation.decode(payload)


def test_project_from_candidates(payload):
    view = Observation.decode(payload)
    canal = next(c for c in view.candidates if c.family == "CanalConstruction")
    result = production_plan(view, "settlement:1", {"Builder": 3}, [(canal, 1)], idle=2)
    assert result["Work"] == [
        {"Good": "CanalConstruction", "Source": 3, "Route": [4], "Target": 4, "Quantity": 1}
    ]
    with pytest.raises(ValueError, match="ineligible"):
        production_plan(view, "settlement:1", {"Steward": 1}, [])
    with pytest.raises(ValueError, match="idle"):
        production_plan(view, "settlement:1", {"Builder": 7}, [], idle=1)
    with pytest.raises(ValueError, match="duplicate"):
        production_plan(view, "settlement:1", {}, [(canal, 1), (canal, 2)])


def test_exact_apportionment_is_order_independent():
    simplex = {4: 0.25, 2: 0.25, 1: 0.5}
    assert apportion(2, simplex) == {1: 1, 2: 1, 4: 0}
    assert apportion(7, simplex) == {1: 3, 2: 2, 4: 2}
    assert apportion(7, simplex, minimum={1: 3}, maximum={1: 3}) == {1: 3, 2: 2, 4: 2}
    assert apportion(7, {0: 0, 1: 1}, maximum={1: 2}, free=0) == {0: 5, 1: 2}
    assert apportion(1, {1: 0.5, 2: math.nextafter(0.5, 1)}) == {1: 0, 2: 1}
    with pytest.raises(ValueError, match="capacity"):
        apportion(7, {0: 0, 1: 1}, maximum={1: 2})
    with pytest.raises(ValueError, match="bounds"):
        apportion(7, simplex, minimum={4: 8})
    for bad in ({}, {0: 0}, {1: math.nan}, {0: -0.2, 1: 1.2}, {0: True}, {1: 0.99}):
        with pytest.raises(ValueError):
            apportion(10, bad)


def test_joint_ratio_scores_failed_attempt_once():
    draws = [Draw("labor", ("free", "Builder"), (0.25,), math.log(p)) for p in (0.2, 0.3)]
    attempts = [
        Attempt(encode({"workers": 4}), (draws[0],), "too many"),
        Attempt(encode({"workers": 3}), (draws[1],)),
    ]
    scores = [{"labor": math.log(0.25)}, {"labor": math.log(0.24)}]
    assert path_log_ratio(attempts, scores) == pytest.approx(0)
    with pytest.raises(ValueError, match="accepted"):
        path_log_ratio(attempts[:1], scores[:1])
    assert path_log_ratio(
        [attempts[0], Attempt(b"fallback", ())], [scores[0], {}]
    ) == pytest.approx(math.log(0.25 / 0.2))
    with pytest.raises(ValueError, match="rescore"):
        path_log_ratio(attempts, [scores[0], {}])
    with pytest.raises(ValueError, match="retry"):
        path_log_ratio(attempts[::-1], scores)
    with pytest.raises(ValueError):
        encode({"effort": math.inf})


def test_projection_bounds():
    band = {"Low": 1, "High": 2}
    row = {
        "Item": "Food",
        "Unit": "food",
        "Opening": 0,
        "Produced": band,
        "Demand": band,
        "Shortfall": band,
        "Closing": band,
        "Hints": ["Gatherer"],
    }
    assert Outlook.decode([row])["Food"].closing == (1, 2)
    with pytest.raises(ValueError):
        Outlook.decode([dict(row, Produced={"Low": 2, "High": 1})])


@pytest.fixture
def host():
    path = os.environ.get("ANTHROPOCENE_DECISION_HOST")
    if not path:
        pytest.skip("set ANTHROPOCENE_DECISION_HOST to the DecisionHost.dll path")
    return [os.environ.get("ANTHROPOCENE_DOTNET", "dotnet"), path]


def test_native_public_privilege_and_wego(host):
    with DecisionClient(host) as client:
        with pytest.raises(ValueError, match="sealed"):
            client.reset(3000)
        root = client.reset(11, "smooth", 2)
        with pytest.raises(PermissionError):
            client.critic(root)
        with pytest.raises(PermissionError):
            client.save(root)
        with pytest.raises(ValueError, match="controller"):
            client.step(root, "missing", native=[0])
        assert len(root.players) == 2
        views = [client.observe(root, p) for p in root.players]
        result = client.step(root, "native", native=root.players)
        assert result.duration == views[0].scheduled_days == views[1].scheduled_days
        assert client.observe(result.after, 0).previous == (root.days, result.duration)


def test_native_explicit_fork_and_replay(host):
    with DecisionClient(host, privileged=True) as client:
        root = client.reset(11, "fixture")
        before = client.observe(root, 0)
        home = next(iter(before.graph().nodes[EntityKind.SETTLEMENT]))
        population = int(before.entities[home].feature("population", "people")[0])
        plan = production_plan(before, home, {"Gatherer": population}, [])
        private = client.critic(root)
        assert "WorldFingerprint" in private
        assert client.project(root, 0, plan)["Food"].opening > 0
        assert client.critic(root) == private
        assert client.observe(root, 0) == before

        checkpoint = client.save(root)
        handle = client.capture(root)
        memory = (Memory(0, "actor", "a1", b"a"), Memory(0, "critic", "v1", b"c"))
        with pytest.raises(DecisionError):
            client.step(root, "bad", plans={0: [dict(plan, Idle=population + 1)]}, updates=memory)
        assert client.observe(root, 0) == before
        result = client.step(root, "same", plans={0: [plan]}, updates=memory)
        assert client.step(root, "same", plans={0: [plan]}, updates=memory) == result
        assert result.after.memory == memory and root.memory == ()
        assert result.receipts[0][0]["Camp"] == plan["Camp"]
        assert client.history(result.after, root.turn)["Duration"] == result.duration
        with pytest.raises(DecisionError):
            client.observe(root, 0)
        with pytest.raises(ValueError, match="memory"):
            client.step(root, "same", plans={0: [plan]})
        successor = client.critic(result.after)
        post = client.capture(result.after)
        start = client.restore(handle)
        assert client.observe(start, 0) == before
        replay = client.step(start, "branch", plans={0: [plan]})
        assert replay.receipts == result.receipts and not replay.after.memory
        assert client.critic(replay.after) == successor
        assert client.restore(post).memory == memory
        assert client.observe(client.load(checkpoint), 0) == before
        client.drop(post)
        client.drop(handle)
        with pytest.raises(DecisionError):
            client.restore(handle)


def test_native_proactive_irrigation(host):
    with DecisionClient(host) as client:
        root = client.reset(11, "fixture")
        before = client.observe(root, 0)
        home = next(iter(before.graph().nodes[EntityKind.SETTLEMENT]))
        site = next(e.target for e in before.edges if e.source == home and e.kind == Relation.AT)
        canal = min(
            (c for c in before.candidates if c.family == "CanalConstruction" and c.target == site),
            key=lambda c: len(c.route),
        )
        counts = apportion(100, {1: 0.9, 2: 0.1})
        workers = {"Builder": counts[2], "Farmer": counts[1]}
        plan = production_plan(before, canal.subject, workers, [(canal, 1)])
        estimate = client.project(root, 0, plan)
        assert estimate["Food"].shortfall.high == 0
        parent = client.capture(root)
        result = client.step(root, "build", plans={0: [plan]})
        work = result.receipts[0][0]["Work"][0]
        assert work["Good"] == "CanalConstruction"
        assert work["Requested"] == work["Ceiling"] == work["Output"] == 1
        assert work["WorkerIntervals"] > 0
        funded = client.observe(result.after, 0)
        assert funded.graph().nodes[EntityKind.SEGMENT]
        control = client.restore(parent)
        hold = production_plan(before, canal.subject, workers, [])
        unbuilt = client.step(control, "hold", plans={0: [hold]})
        assert EntityKind.SEGMENT not in client.observe(unbuilt.after, 0).graph().nodes
        client.drop(parent)


def test_counterfactual_uses_actual_time_and_stops_on_extinction():
    from dataclasses import replace
    from types import SimpleNamespace

    class Sim:
        def capture(self, root):
            return root

        def drop(self, anchor):
            self.dropped = True

        def restore(self, anchor):
            return replace(anchor, frame="restored")

        def observe(self, root, player):
            return root.turn

        def step(self, root, nonce, **request):
            days = [150, 50, 100][root.turn]
            return SimpleNamespace(
                after=replace(
                    root,
                    turn=root.turn + 1,
                    days=root.days + days,
                    players=() if request["orders"] else (0,),
                    memory=request["updates"],
                ),
                duration=days,
            )

    sim = Sim()
    start = Boundary("initial", 0, 500, 100, 100, (0,), ())

    def controller(i, root, views):
        assert views[0] == i and (i > 0 or not root.memory)
        return {"orders": {}, "updates": (Memory(0, "actor", "a", b"x"),)}

    def terminal(i, root, views):
        return {**controller(i, root, views), "orders": {0: []}}

    policies = {"live": controller, "exit": terminal}
    parent, windows = compare_years(sim, start, policies, years=1.75, max_steps=3)
    assert parent.frame == "restored" and sim.dropped
    assert windows["live"].truncated and windows["live"].stop == "horizon"
    assert windows["live"].elapsed_years == 2 and windows["live"].overrun_years == 0.25
    assert not windows["exit"].truncated and windows["exit"].elapsed_years == 1.5
    _, limited = compare_years(sim, start, policies, years=10, max_steps=1)
    assert limited["live"].stop == "step_limit" and limited["exit"].stop == "terminal"

    def fail(*args):
        raise RuntimeError("invalid proposal")

    with pytest.raises(ReplayError) as error:
        compare_years(sim, start, {"a": controller, "b": fail}, years=1, max_steps=1)
    assert error.value.parent == parent


def test_native_paired_replay_preserves_parent(host):
    with DecisionClient(host, privileged=True) as client:
        root = client.reset(11, "fixture")
        initial = client.critic(root)

        def native(i, boundary, views):
            return {"native": boundary.players}

        def manual(i, boundary, views):
            if i:
                return native(i, boundary, views)
            view = views[0]
            home = next(iter(view.graph().nodes[EntityKind.SETTLEMENT]))
            return {"plans": {0: [production_plan(view, home, {"Gatherer": 100}, [])]}}

        hashes = {}

        def collect(label, i, before, outcome):
            hashes[label, i] = client.critic(outcome.after)["WorldFingerprint"]

        restored, windows = compare_years(
            client,
            root,
            {"a": native, "b": manual, "a2": native},
            years=25,
            max_steps=4,
            sink=collect,
        )
        assert windows["a"] == windows["a2"]
        assert windows["a"].elapsed_years == 40 and windows["a"].steps == 2
        assert hashes["a", 1] == hashes["a2", 1]
        assert hashes["a", 0] != hashes["b", 0]
        assert initial == client.critic(restored)
