"""Regressions for the local roll-in diagnostic. No new fits or simulator needed."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import dagger_guard as g
from anthropocene_rl.three_graph import dagger_visits as v

b, d, a, c, m, f = g.b, g.d, g.b.a, g.c, g.metrics, g.fit


def test_stratified_root_partitions_and_no_confirmation_world():
    for seed in d.f.SEEDS:
        dev = [i for i in range(36) if d.partition(f"{seed}-Towns-{i}") == "dev"]
        assert sorted(i % 6 for i in dev) == list(range(6))
        assert sorted(i // 3 % 6 for i in dev) == list(range(6))
        for history in c.visits.HISTORIES:
            key = f"{seed}-Pangaea-51-{history}"
            assert d.partition(key) == ("dev" if seed == 79 else "fit")
    assert d.partition("83-Archipelagos-21-native") == "inspection"
    assert d.partition("83-Towns-0") == "inspection"
    for k in ("3000-Towns-10", "79-Archipelagos-6-native", "73-Continents-7-native", "79-Towns-43"):
        with pytest.raises(ValueError):
            d.partition(k)


def test_legacy_subsets_and_normalization_are_separate():
    origin = d.f.Panel(d.f.DEFAULT_OUT, False, False)
    old = d.old("fit", source=origin)
    dev = d.old("dev", source=origin)
    assert not set(old.b["key"]) & set(dev.b["key"])
    assert (old.rows, dev.rows, old.town.sum(), dev.town.sum()) == (1038, 245, 60, 12)
    assert old.arms == 7
    assert d.old("fit", "all", origin).arms == 13
    for check in (d.scale, lambda x: d.Library([x], np.ones((4, d.t.D)))):
        with pytest.raises(ValueError):
            check(dev)
    np.testing.assert_equal(d.scale(old), d.t.standardizer(old.deltas()))
    assert not old.unilateral and old.valid().all()


def test_yoked_samples_match_across_libraries_and_waves():
    lib = object.__new__(d.Library)
    rng = np.random.default_rng(73)
    sequences = []
    for count in (1, 2, 3):
        lib.ranges = [(np.arange(12), np.arange(12, 16))] * count
        rng = np.random.default_rng(73)
        draws = lib.draw(rng, 44, 8)
        assert (draws[:, :6] < 12).all() and (draws[:, 6:] >= 12).all()
        sequences.append(draws)
    np.testing.assert_equal(sequences[0], sequences[1])
    np.testing.assert_equal(sequences[0], sequences[2])


def test_only_primary_learners_generate_trajectories():
    for wave in d.WAVES:
        for run in f.runs(wave):
            assert run.parent.wave == wave - 1
            if wave == 2 and run.arm in ("own", "relabel"):
                assert run.parent.arm == {"own": "visited", "relabel": "dagger"}[run.arm]
            else:
                assert run.parent.arm == (run.arm if wave > 1 else "varied")
            if run.source:
                founder = f.generator(run.source, wave)
                if run.arm in ("own", "relabel"):
                    assert founder.arm == ("visited" if wave == 2 else "own")
                    assert founder.kind == run.kind and founder.seed == run.seed
                elif run.arm in ("visited", "dagger", *d.SHADOW):
                    assert founder.arm == ("varied" if wave == 1 else "dagger")
                    assert founder.kind == run.kind and founder.seed == run.seed
                else:
                    assert founder is None
        for run in f.runs(wave, True):
            assert run.parent == f.generator(run.source, wave)
    for seed in (83, 3000):
        with pytest.raises(ValueError):
            f.Run("flat", seed, "dagger", 1)
    for params in (
        ("graph-73", 1, "dev"),
        ("rotation", 0, "fit"),
        ("flat-83", 1, "fit"),
        ("rotation", 3, "inspection"),
    ):
        with pytest.raises(ValueError):
            b.validate(*params)


def test_aggregate_binding_and_generation_hash(tmp_path):
    file = tmp_path / "visits" / "fit" / "graph-73-1.npz"
    d.save_array(file, anything=np.zeros(1))
    entry = dict(
        source="graph-73",
        wave=1,
        split="fit",
        version=d.VERSION,
        weights="earlier",
        build=d.BUILD,
        sha256=d.f.data.digest(file),
    )
    c.dump(file.with_suffix(".json.gz"), entry)
    with pytest.raises(ValueError, match="generating policy"):
        d.visits(tmp_path, "graph-73", 1, weights="later")
    with pytest.raises(ValueError, match="generating policy"):
        d.visits(tmp_path, "graph-73", 1)
    with pytest.raises(ValueError, match="changed host"):
        v.describe("rotation", 2, "fit", None, "other")


def test_tied_optima_and_duplicates_have_correct_gradient():
    # Aliases 0 and 1 tie because they are literally the same request. 2 and 3
    # are different requests with tied top outcomes. 4 is a distinct loser.
    keys = np.array([["A", "A", "B", "C", "D"]])
    valid = d.unique(keys)
    win, complete = d.expert(np.array([[1.0, 1.0, 2.0, 2.0, 0.0]]), valid)
    np.testing.assert_equal(win, [[False, False, True, True, False]])
    z = torch.zeros((1, 5, 4, 45), requires_grad=True)
    loss = f.imitation(z, *map(torch.from_numpy, (valid, win, complete)))
    assert loss.item() == pytest.approx(np.log(2))
    loss.backward()
    np.testing.assert_allclose(z.grad[0, :, 0, 0].numpy(), [1, 0, -1, -1, 1])
    assert z.grad[:, :, 1:].count_nonzero() == 0 and z.grad[:, :, :, 1:].count_nonzero() == 0


@pytest.mark.parametrize("y", [[7.0, 7.0, 7.0], [1.0, np.nan, 5.0], [np.nan, np.nan, np.nan]])
def test_no_gradient_on_incomplete_or_indifferent_teacher(y):
    valid = np.ones((1, 3), bool)
    win, complete = d.expert(np.array([y]), valid)
    z = torch.randn(1, 3, 4, 45, requires_grad=True)
    loss = f.imitation(z, *map(torch.from_numpy, (valid, win, complete)))
    loss.backward()
    assert loss.item() == 0 and z.grad.count_nonzero() == 0
    assert torch.isfinite(z.grad).all()


def test_expert_only_depends_on_exact_first_physical_endpoint():
    values = np.array([[2**26, 2**26 + 1, 2**26 - 1]], float)
    assert np.unique(values.astype(np.float32)).size == 1
    wins, complete = d.expert(values, np.ones_like(values, dtype=bool))
    assert complete.item() and wins.tolist() == [[False, True, False]]


def test_public_workforce_floor_and_no_fallback_to_another_donor():
    v = SimpleNamespace(
        entities={"x": SimpleNamespace(concept="Steward")},
        candidates=[SimpleNamespace(family="assign", subject="settlement:1", target="x")],
    )
    ref = dict(
        plans=[
            dict(
                Camp=1,
                Idle=0,
                Grounds=[],
                Extraction=[],
                Work=[dict(Good="Housing", Quantity=3)],
                Intent=dict(
                    Assignments=[
                        dict(Role="Farmer", Population=13),
                        dict(Role="Gatherer", Population=4),
                    ],
                    Labor=dict(ExpansionFarmers=3.1),
                ),
            )
        ]
    )
    before = copy.deepcopy(ref)
    new = a.move(v, ref, "Farmer", ["Steward"], 1)
    assert ref == before and new["plans"][0]["Work"] == ref["plans"][0]["Work"]
    assert {s["Role"]: s["Population"] for s in new["plans"][0]["Intent"]["Assignments"]} == dict(
        Farmer=4, Steward=9, Gatherer=4
    )
    assert a.move(v, ref, "Herder", ["Steward"], 1) == ref
    assert a.move(v, ref, "Farmer", ["Herder"], 1) == ref


def test_history_roles_and_eligibility_do_not_use_scores():
    parents = {101: 1, 202: 2}
    new = b.lineage(parents, dict(children=[[101, 301, 3]]))
    assert new == {101: 1, 202: 2, 301: 1} and parents == {101: 1, 202: 2}
    assert b.active("key", 1, [1, 2, 3], None, 1) == []
    assert b.active("key", 2, [1, 2, 3], 2, 1) == [2]
    assert b.active("key", 4, [1, 3], 2, 1) == []
    roster = list(range(14))
    assert b.active("key", 2, roster, None, 1) == b.active("key", 2, roster[::-1], None, 1)
    for k in d.WAVES:
        assert set(a.block("key", k, j) for j in range(1, 7)) == set(a.BLOCKS[: 2 * k])
    assert a.block("key", 0, 4) == a.CROSS


def test_only_native_submission_can_be_censored(monkeypatch):
    def fail(*args):
        raise c.DecisionError("rejected")

    client = SimpleNamespace(step=fail)

    def dispatch(wrapper, *args):
        wrapper.step()

    monkeypatch.setattr(c, "step", dispatch)
    assert b.attempt(client, None, None, None, None, None) == (None, "rejected")
    monkeypatch.setattr(c, "step", fail)
    with pytest.raises(c.DecisionError):
        b.attempt(client, None, None, None, None, None)


def test_unilateral_we_go_restore_and_drop_on_mismatch(monkeypatch):
    drops = []
    client = SimpleNamespace(
        capture=lambda root: "snapshot", restore=lambda key: "restored", drop=drops.append
    )
    chosen = {1: {"q": 1}, 2: {"q": 2}}
    q = SimpleNamespace(programs=[chosen[1], chosen[1], dict(q=3)], selected=0)
    q.hashes = [b.SIGN(s) for s in q.programs]
    observed = []

    def branch(client, snap, state, parents, orders, *args):
        observed.append(copy.deepcopy(orders))
        return [dict(fingerprint=b.SIGN(orders))], None

    monkeypatch.setattr(b, "branch", branch)
    monkeypatch.setattr(b, "sample", lambda *args: None)
    monkeypatch.setattr(b, "attempt", lambda *args: ((dict(fingerprint="changed"),), ""))
    with pytest.raises(ValueError, match="replay mismatch"):
        b.query_all(client, None, {1: {}}, {}, chosen, "nonce", {}, (), {1: q}, ())
    assert drops == ["snapshot"]
    assert observed == [chosen, chosen | {1: dict(q=3)}]


def test_complete_menu_regret_keeps_real_losses_and_distinct_orders():
    valid = np.array([[True, True, False, True], [True] * 4])
    y = np.array([[100, 110, 110, 70], [100, 120, np.nan, 1]], float)
    z = np.array([[0, 1, 99, 4], [0, 1, 2, 3]], float)
    result = m.decisions(y, np.array([200, 100]), valid, z)
    assert result["n"] == 1 and result["total"] == 2
    assert result["regret100"] == 20 and result["hold100"] == 5
    assert result["uniform100"] == pytest.approx((110 - (100 + 110 + 70) / 3) / 2)
    assert result["worse"] == 1 and result["best"] == 0


def test_alarm_requires_both_changes_and_is_separate_by_domain():
    old = {
        k: {
            domain: {"1": dict(effect=0.1, regret100=3, n=8, stateN=100, effectN=80)}
            for domain in g.DOMAINS
        }
        for k in g.PANELS
    }
    now = copy.deepcopy(old)
    now["cross"]["towns"]["1"].update(effect=0.105, regret100=3.1)
    assert not g.alerts(now, old)
    now["cross"]["towns"]["1"].update(effect=0.106, regret100=3.16)
    assert {e["metric"] for e in g.alerts(now, old)} == {"effect", "regret100"}
    now["cross"]["maps"]["1"]["n"] -= 1
    with pytest.raises(ValueError, match="coverage"):
        g.alerts(now, old)


@pytest.mark.parametrize("split,size", [("fit", 5), ("dev", 1), ("inspection", 3)])
def test_town_schedules_are_balanced_before_native_attrition(split, size):
    from collections import Counter

    for wave in d.WAVES if split == "fit" else [0]:
        for turn in range(1, 5):
            jobs = a.town_slots(split, wave, turn)
            assert Counter(jobs.values()) == {j: size for j in range(1, 13)}
            assert all(d.partition(key) == split for key in jobs)
            assert all(a.script(None, [1] * 13, wave, key, turn) == j for key, j in jobs.items())
            assert all(
                v.balanced(key, "rotation") and not v.balanced(key, "graph-73") for key in jobs
            )


def test_delayed_questions_are_masked_independently():
    valid = np.ones((2, 3), bool)
    x = np.array([[1.0, 1.003, 0.0], [1.0, 1.0, np.nan]])
    win, observed = d.expert(x, valid, 0.005)
    assert win.tolist() == [[True, True, False], [False, False, False]]
    assert observed.tolist() == [True, False]
    z = torch.zeros(2, 3, 4, 45, requires_grad=True)
    ix = d.t.INDEX["coverage"]
    value = f.imitation(z, *map(torch.from_numpy, (valid, win, observed)), 1, ix)
    value.backward()
    assert z.grad[0, :, 1, ix].count_nonzero() == 3 and z.grad.count_nonzero() == 3
    assert f.questions("visited") == 0
    assert f.questions("mechanisms") == len(d.TASKS) == 8
    assert f.questions("dose") == f.questions("dagger") == 1


def test_library_never_creates_teacher_from_simultaneous_history():
    rng = np.random.default_rng(73)
    origin = d.old("fit")
    subset = list(np.flatnonzero(~origin.town)[:6]) + list(np.flatnonzero(origin.town)[:2])
    panel = d.Panel(
        {k: x[subset] for k, x in origin.b.items()},
        [origin.edges[j] for j in subset],
        "mock",
        False,
    )
    rms = d.scale(origin)
    old = d.Library([panel], rms)
    assert not old.complete.any() and not old.winner.any()
    panel.unilateral = True
    panel.b["y"][:, :, 2:] = np.nan
    fresh = d.Library([panel], rms)
    assert fresh.complete[:, 0].any() and torch.equal(fresh.complete, fresh.winner.any(2))
    rows = fresh.draw(rng, 1, 8)[0]
    x = fresh.x[rows]
    z = torch.zeros((8, x.shape[1], 4, d.t.D), requires_grad=True)

    class Predictor:
        graph = False

        def __call__(self, states, links):
            assert torch.equal(states, x) and links is None
            return z

    state, aux = f.objective(Predictor(), fresh, rows, 8)
    (state + aux).backward()
    assert torch.isfinite(z.grad).all() and torch.isfinite(aux)
    assert z.grad[:, :, 2:].count_nonzero() == 0


def test_gradient_sensitivities_describe_the_weighted_combination():
    from anthropocene_rl.three_graph import dagger_gradients as gradients

    # Forecast points along x, the first teacher along y, the others can oppose x.
    vectors = np.array([[1, 0], [3, 0], [0, 8], [-16, 0]], dtype=float)
    gram = vectors @ vectors.T
    result = gradients.measure(gram, gradients.MIX["dagger"])
    assert result["ratio"] == pytest.approx(0.2)
    assert result["cosine"] == 0
    for setup in gradients.MIX.values():
        expected = np.linalg.norm(np.array(setup) @ vectors)
        assert gradients.measure(gram, setup)["combined"] == pytest.approx(expected)
    assert gradients.measure(gram, gradients.MIX["visited"])["cosine"] is None
    assert gradients.measure(gram, gradients.MIX["mechanisms"])["cosine"] < 0
    meta = dict(weight="weight", parent="before", draw="draw")
    record = dict(
        draw="draw",
        parent="before",
        model="weight",
        draws=list(gradients.DRAWS),
        gram=[gram.tolist()] * len(gradients.DRAWS),
    )
    gradients.validate(record, "before", meta, result["combined"])
    with pytest.raises(ValueError):
        gradients.validate(record, "after", meta, result["combined"])
    with pytest.raises(AssertionError):
        gradients.validate(record, "before", meta, 0.0)
    record["gram"][0][1][1] = -2.0
    with pytest.raises(ValueError):
        gradients.validate(record, "before", meta)


def test_policy_and_data_forks_share_only_the_first_visits():
    assert len(b.sources(1)) == 9
    assert len(b.sources(2)) == len(b.sources(3)) == 17
    assert len(f.runs(1)) == 56 and len(f.runs(2)) == 72
    assert len(f.runs(1, True)) == 8 and len(f.runs(2, True)) == 16
    assert [f.questions(k) for k in ("own", "relabel", "own75")] == [0, 1, 0]
    with pytest.raises(ValueError):
        b.validate("own-flat-73", 1, "fit")
    with pytest.raises(ValueError):
        f.Run("graph", 79, "own", 1)
    with pytest.raises(ValueError):
        f.generator("own-graph-79", 1)
    for wave in (2, 3):
        learner = f.Run("graph", 79, "own", wave)
        paired = f.Run("graph", 79, "relabel", wave)
        assert learner.source == paired.source == "own-graph-79"
        assert f.generator(learner.source, wave) == learner.parent
        assert f.generator(learner.source, wave) != paired.parent
        assert f.Run("graph", 79, "own75", wave).parent == learner.parent
        assert [d.shared_origin(learner.source, k) for k in range(1, wave + 1)] == [
            "graph-79",
            *(["own-graph-79"] * (wave - 1)),
        ]
        for a, other in (("own", "visited"), ("relabel", "dagger")):
            same_parent = (
                f.Run("graph", 79, a, wave).parent == f.Run("graph", 79, other, wave).parent
            )
            assert same_parent == (wave == 2)


def test_collector_fork_detects_different_parents_and_aggregate_draws():
    def record(run):
        inputs = (
            [d.shared_origin(run.source, k) for k in range(1, run.wave + 1)] if run.source else []
        )
        return dict(stamp=dict(draw="a", old="old", new=inputs, parent=run.parent.name))

    group = {run.name: record(run) for run in f.runs(2)}
    check = {run.name: record(run) for run in f.runs(2, True)}
    g.paired(group, group, 2, False)
    g.paired(check, group, 2, True)
    changed = copy.deepcopy(group)
    changed["relabel-flat-73-2"]["stamp"]["parent"] = "x"
    with pytest.raises(ValueError, match="collector fork"):
        g.paired(changed, changed, 2, False)
    changed = copy.deepcopy(group)
    changed["own-flat-79-2"]["stamp"]["draw"] = "b"
    with pytest.raises(ValueError, match="replay batches"):
        g.paired(changed, changed, 2, False)
    check["own75-transformer-79-2"]["stamp"]["parent"] = "other"
    with pytest.raises(ValueError, match="retention"):
        g.paired(check, group, 2, True)
