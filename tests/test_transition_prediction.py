"""Contract tests for the public state-change diagnostic."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import transition_calendar as calendar
from anthropocene_rl.three_graph import transition_data as d
from anthropocene_rl.three_graph import transition_model as m
from anthropocene_rl.three_graph import transition_records as r
from anthropocene_rl.three_graph import transition_targets as t


@pytest.fixture(autouse=True)
def cpu():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        try:
            yield
        finally:
            torch.set_num_threads(n)


def sample(actors=2, n=5):
    rng = np.random.default_rng(73)
    x = rng.normal(size=(actors, n, r.N, r.INPUT)).astype(np.float32)
    edges = np.array([[i, (i + 1) % r.N, 1 + i % 2] for i in range(r.N)])
    return torch.from_numpy(m.assemble(x[:, 0, :, : r.STATIC], x[:, :, :, r.STATIC :])), edges


@pytest.mark.parametrize("kind", m.ARCHES)
def test_scores_follow_semantic_ids_across_permutations_and_disjoint_graphs(kind):
    net = m.Network(kind, 4).eval()
    x, links = sample()

    def predict(features, edges, semantic=None):
        with torch.no_grad():
            return net(
                features,
                m.batch_edges([m.local_edges(edges)] * len(features), features.shape[1]),
                semantic,
            )

    ref = predict(x, links)
    perm = torch.randperm(r.N)
    inverse = perm.argsort()
    alt = links.copy()
    alt[:, :2] = inverse[links[:, :2]].numpy()
    torch.testing.assert_close(predict(x[:, :, perm], alt[::-1], perm), ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        predict(x[:1, [0, 4, 1]], links), ref[:1, [0, 4, 1]], atol=1e-5, rtol=1e-5
    )
    changed = x.clone()
    changed[0, 2] = 1e3
    changed[1] = -1e3
    torch.testing.assert_close(predict(changed, links)[0, [0, 1, 3]], ref[0, [0, 1, 3]])
    with pytest.raises(ValueError, match="permutation"):
        predict(x, links, torch.zeros_like(perm))


def test_ablations_apply_before_differencing():
    raw = np.random.default_rng(79).normal(size=(2, 3, r.N, r.ORDER + r.BANDS))
    state = np.zeros((2, r.N, r.STATIC))
    no = m.assemble(state, raw, outlook=False)
    raw[..., r.ORDER :] = 999
    np.testing.assert_array_equal(no, m.assemble(state, raw, outlook=False))
    blind = m.assemble(state, raw, blind=True)
    assert np.count_nonzero(blind) == 0
    assert np.count_nonzero(no[:, 0, :, -r.ORDER - r.BANDS :]) == 0


def test_hidden_horizons_and_masked_receipts_cannot_train_the_forecaster():
    y = torch.ones((2, 3, 4, t.D))
    y[:, 1, :, 0] = float("nan")
    y[:, 2, 0, 2] = 2
    forecast = torch.zeros_like(y, requires_grad=True)
    next_loss = m.loss(forecast, y, "next")
    next_loss.backward()
    assert forecast.grad[:, 1, :, 0].count_nonzero() == 0
    assert forecast.grad[:, :, 1:].count_nonzero() == 0
    assert m.loss(forecast, y, "full") > m.loss(forecast, y, "state")
    assert m.loss(forecast, torch.full_like(y, torch.nan)) == 0


def test_irregular_calendar_and_terminal_receipts_preserve_earlier_observations():
    rows = []
    for start, length in [(71.0, 91.0), (162.0, 23.0), (185.0, 200.0), (385.0, 300.0)]:
        rows.append(
            dict(
                start=start,
                duration=length,
                state={
                    "17": dict(
                        people=12,
                        food=5,
                        yearsLived=100,
                        exposure=100,
                        demographics=1,
                        foodRecords=1,
                        produced=40,
                        trades=1,
                        welfare=0.7,
                    )
                },
            )
        )
    assert calendar.crossing(rows, 1, 100) == 2
    assert calendar.crossing(rows, 1, 300) == 3
    assert calendar.crossing(rows, 1, 600) == 4
    assert calendar.crossing(rows[:1], 1, 100) is None
    rows[2]["state"]["17"].update(exposure=0, foodRecords=0, people=0)
    y, years = t.future(rows, 17, 1, True)
    np.testing.assert_equal(years, [114, 314, 614])
    np.testing.assert_equal(y[:, t.INDEX["trades"]], [2, 3, 4])
    np.testing.assert_equal(y[:, t.INDEX["produced"]], [80, np.nan, np.nan])
    assert y[1, t.INDEX["people"]] == 0
    assert np.isnan(y[:, t.INDEX["welfare"]]).all()
    y, _ = t.future(rows[:2], 17, 1, False)
    assert np.isnan(y[2:]).all()


def test_inverse_is_physical_and_standardizer_uses_only_continuity():
    pops = np.array([[0.0, 1.0, 27.0, 1000.0], [1.0, 2.0, 30.0, 0.0]])
    opening = np.stack([t.previous(dict(people=23, food=200, stratification=-0.2))] * len(pops))
    y = np.broadcast_to(opening[:, None, None], (2, 4, 4, t.D)).copy()
    y[:, :, :, 0] = pops[:, None]
    scale = t.units(opening, np.array([0.1, 20]), (1, 2, 3, 6), False)
    delta = t.changes(y, opening, scale)
    rms = t.standardizer(delta)
    np.testing.assert_allclose(
        t.invert(delta / rms, opening, scale, rms), y, atol=1e-10, rtol=1e-10
    )
    delta[:, 1:] = 1e9
    np.testing.assert_array_equal(t.standardizer(delta), rms)


def test_trade_lag_is_two_stage_and_future_identity_is_checked():
    def trial():
        return dict(log=[{"trade": {}, "state": {"5": {"trades": j}}} for j in range(3)])

    a = {"cheap": trial(), "dear": trial()}
    b = copy.deepcopy(a)
    b["dear"]["log"][2]["state"]["5"]["trades"] = 77
    counts = d.timing(dict(focal=5), list(a), a, b)
    assert counts["supplier/3/changed"] == 1
    b["dear"]["log"][1]["state"]["5"]["trades"] = 78
    with pytest.raises(ValueError, match="publication"):
        d.timing(dict(focal=5), list(a), a, b)


@pytest.mark.skipif(
    "ANTHROPOCENE_TRANSITION_PROBE" not in os.environ,
    reason="build TransitionProbe and collect local roots",
)
def test_end_to_end_native_orders_match_rotated_forecasts_and_fissions():
    path = Path(os.environ["TX"])
    host = os.environ["ANTHROPOCENE_TRANSITION_PROBE"]
    jobs = list(d.c.starts(path))
    with d.w.DecisionClient(["dotnet", host], privileged=True) as client:
        for key in ("73-Continents-6-native", "83-Towns-0"):
            job = next(j for j in jobs if j[0] == key)
            folder = path / "matched" / key
            b = d.c.read(folder / "base.json.gz")
            initial, save, controller = job[1:]
            root, _ = d.c.load_save(client, initial, save, controller)
            menu = d.p.HELD if b["focal"] is not None else d.p.FIT
            public, views, orders, labels = d.c.opening(client, root, b["focal"], menu)
            assert json.loads(json.dumps(public)) == b["public"]
            assert json.loads(json.dumps(labels)) == b["labels"]
            new = d.c.rollout(client, root, views, orders, key, "capital", b["focal"], False)
            old = d.c.read(folder / d.c.file_name("capital"))
            assert new["error"] == old["error"] is None
            assert json.loads(json.dumps(new["log"])) == old["log"]
            audit, owners = d.collect(client, path, job, False)
            if b["focal"] is None:
                assert any(k != v for z in labels.values() for k, v in z.items())
                assert sum(v["children"] for v in audit["branches"].values()) > 0
                assert any(np.any(x["branch"] != np.arange(len(menu))) for x in owners)
            else:
                assert len(owners) == 2
                np.testing.assert_array_equal(owners[0]["request"], owners[1]["request"])
                assert (
                    len(
                        {
                            d.w.pc.signature(x)
                            for i, z in orders.items()
                            if i != b["focal"]
                            for x in z.values()
                        }
                    )
                    == 1
                )


def test_fit_never_samples_the_inspection_panel_and_pairs_draws():
    from anthropocene_rl.three_graph import transition_fit as f

    panel = f.Panel.__new__(f.Panel)
    panel.physical = False
    panel.inspection = False
    panel.town = np.array([False] * 11 + [True] * 4)
    ix = panel.samples(73)
    np.testing.assert_array_equal(ix, panel.samples(73))
    assert (panel.town[ix].sum(1) == 4).all()
    assert len(list(f.neural(False))) == 28
    with pytest.raises(ValueError, match="outside diagnostic"):
        panel.samples(83)
    panel.inspection = True
    with pytest.raises(ValueError, match="outside diagnostic"):
        panel.samples(73)
    with pytest.raises(ValueError, match="inspection"):
        panel.supervision("narrow")


@pytest.mark.parametrize("name", ("blind", "mean", "ridge", "trees"))
def test_simple_control_masks_and_frozen_actions(name):
    from anthropocene_rl.three_graph import transition_controls as controls

    rng = np.random.default_rng(73)
    n = 12
    states = rng.normal(size=(n, 2, r.STATIC)).astype(np.float32)
    options = rng.normal(size=(n, 3, 2, 1)).astype(np.float32)
    raw = np.concatenate([np.broadcast_to(states[:, None], (n, 3, 2, r.STATIC)), options], axis=-1)
    y = np.concatenate([options, options * 0.5], axis=-1)
    y[:1, :, :, 1] = np.nan
    w = controls.weights(np.arange(n) < 4, 3)
    np.testing.assert_allclose(w[:12].sum() / w.sum(), 0.25)
    bundle, _ = controls.estimate(raw, y, w, name, 73)
    yhat = controls.predict(bundle, raw)
    assert yhat.shape == y.shape and np.isfinite(yhat).all()
    if name in ("mean", "blind"):
        np.testing.assert_allclose(yhat[:, 1], yhat[:, 0])
    else:
        assert not np.array_equal(yhat[:, 1], yhat[:, 0])


def test_three_cycle_joins_orders_to_realized_physical_branches():
    slots = ("hold", "farmer", "herder", "fisher")
    actual = dict(hold="hold", farmer="herder", herder="fisher", fisher="farmer")
    population = dict(hold=10, farmer=100, herder=200, fisher=300)
    assert [population[k] for k in d.source_order(actual, slots)] == [10, 300, 100, 200]
    with pytest.raises(ValueError, match="bijection"):
        d.source_order(dict(actual, farmer="fisher"), slots)


def test_untrained_output_cells_are_never_scored():
    from anthropocene_rl.three_graph import transition_predict as s

    run = s.f.Run("graph", "varied", 73, "next")
    z = np.zeros((6, 7, 4, t.D))
    blind = s.supported(run, z)
    z[:, :, 1:] = 1e10
    np.testing.assert_equal(blind, s.supported(run, z))
    assert np.isnan(blind[:, :, 1:]).all()
    assert np.isfinite(blind[:, :, :1]).all()
    assert np.isfinite(s.supported(s.f.Run("graph", "varied", 73), z)).all()


def test_effect_signs_count_ties_and_hide_incomplete_menu():
    from anthropocene_rl.three_graph import transition_score as score

    y = np.array([[12.0, 20.0, 21.0], [20.0, 19.0, 12.0], [50.0, np.nan, 37.0]])
    forecast = np.array([[8.0, 8.0, 8.0], [1.0, -1.0, -2.0], [12.0, 40.0, 10.0]])
    ranked = score.ranking(y, forecast)
    assert ranked["n"] == 2 and ranked["best"] == 1
    assert ranked["held"] == 2 and ranked["regret"] == 4.5
    stats = score.detailed_effect(score.diff(y), score.diff(forecast), 1.0)
    assert stats["n"] == stats["active"] == 5
    assert stats["correct"] == 3 and stats["tied"] == 2


def test_control_selection_ignores_unobserved_outcomes():
    from anthropocene_rl.three_graph import transition_score as score

    y = np.zeros((2, len(d.p.HELD), t.D))
    y[0, 1, 0] = 4.0
    y[1, 2, 0] = 1.0
    past = np.zeros_like(y)
    estimates = score.stats(y, past, y, past, detail=True)
    assert estimates["populationChoice"]["regret"] == 2.5
    assert estimates["peopleEffect"]["direction"] == 0.0
    assert estimates["peopleEffect"]["active"] == 2
    assert estimates["foodEffect"]["direction"] is None
    assert estimates["effect"] > 0
    hashes = np.zeros(y.shape[:2], dtype="S32")
    tables = score.menu_details(d.p.HELD, y, past, y, past, hashes)
    assert tables["alias"]["peopleAffected"] == 2


def test_expected_shuffle_keeps_the_same_opening_and_all_forecasts():
    from itertools import permutations

    from anthropocene_rl.three_graph import transition_alignment as x

    y = np.array([[[1.0], [3.0], [5.0]], [[np.nan], [7.0], [0.0]]])
    pred = np.array([[[1.0], [3.0], [5.0]], [[13.0], [7.0], [-1.0]]])
    expected = np.stack([np.abs(y - pred[:, ix]) for ix in permutations(range(3))]).mean(0)
    np.testing.assert_allclose(x.reassigned(y, pred), expected)
    assert x.reassigned(y, pred)[0, 0, 0] == 2


def test_retrieval_fractional_tie_credit_and_missing_fields():
    from anthropocene_rl.three_graph import transition_alignment as x

    y = np.array(
        [[[0.0, 1.0], [0.0, 5.0], [2.0, np.nan]], [[np.nan, np.nan], [1.0, 3.0], [1.0, 3.0]]]
    )
    pred = np.nan_to_num(y)
    credit = x.retrieval(y, pred)
    np.testing.assert_equal(credit, [[1, 1, 1], [np.nan, 0.5, 0.5]])
    ties = x.retrieval(y, np.zeros_like(y))
    np.testing.assert_allclose(ties[np.isfinite(ties)], 1 / 3)


def test_isolation_only_changes_named_village():
    from anthropocene_rl.three_graph import transition_isolate as x

    names = list(d.p.HELD)
    assignments = names.copy()
    assignments[1:4] = assignments[2:4] + assignments[1:2]
    base = {"labels": {"2": dict(zip(names, assignments, strict=True))}}
    programs = {i: {name: (i, n) for n, name in enumerate(names)} for i in (1, 2, 3)}
    gathered = x.local(programs, 2, base, names[1])
    assert [gathered[i]["single"] for i in (1, 2, 3)] == [(1, 0), (2, 3), (3, 0)]


def test_revisit_split_keeps_scenario_private():
    from anthropocene_rl.three_graph import transition_refresh as x

    panel = x.Rolling.__new__(x.Rolling)
    panel.inspection = True
    panel.town = np.ones(72, bool)
    panel.age = np.repeat(2, 72)
    panel.data = {
        "key": np.repeat(np.arange(36), 2),
        "switched": np.arange(72) % 2 == 1,
        "state": np.zeros((72, 1)),
        "request": np.zeros((72, 1)),
    }
    panel.edges = [m.local_edges(np.array([[0, 1, 1]]))] * 72
    panel.data["state"][3] = 1.0
    start, end, same = panel.pairs(2)
    np.testing.assert_equal(start + 1, end)
    assert same.sum() == 35 and not same[1]


def test_missing_partner_is_absent_from_direction_denominator():
    from anthropocene_rl.three_graph import transition_score as score

    results = score.detailed_effect(
        np.array([1.0, 50.0, np.nan]), np.array([2.0, np.nan, 6.0]), 1.0
    )
    assert results["n"] == results["correct"] == 1
    assert results["error"] == results["size"] == 1.0


def test_cattle_change_uses_an_ordered_counterparty():
    from anthropocene_rl.three_graph import transition_cattle as market

    y = np.zeros((4, 7, t.D))
    animal = t.INDEX["animalsTraded"]
    y[0, 2, animal] = 3.0
    y[1, 1, animal] = np.nan
    z = np.zeros_like(y)
    z[0, 2, animal] = 0.6
    z[0, 1, animal] = 0.6
    z[1, 1, animal] = 0.6
    rates = market.events(y, z, "animalsTraded")
    assert rates["valid"] == 27 and rates["active"] == rates["detected"] == rates["false"] == 1
    assert rates["detectedByAction"] == [0, 0, 1, 0, 0, 0, 0]
    assert rates["falseByAction"] == [0, 1, 0, 0, 0, 0, 0]


def test_hindsight_local_choices_are_only_proposals():
    from anthropocene_rl.three_graph import transition_support as s

    initial = {8: 100, 11: 20}
    observations = [
        dict(state={8: {"people": 120}, 11: {"people": 10}}),
        dict(state={8: {"people": 90}, 11: {"people": 30}}),
    ]
    assert s.sample(initial, observations) == {8: 0, 11: 1}
    assert max(s.population(row["state"]) for row in observations) == 130


def test_fixed_request_supplier_response_excludes_new_actions():
    from anthropocene_rl.three_graph import transition_refresh as x

    y = np.zeros((2, 2, t.D))
    y[1, :, 0] = [10, 200]
    z = y.copy()
    z[1, 1, 0] = -200
    paired = x.difference(y, z, np.array([0]), np.array([1]), "people", np.array([[True, False]]))
    assert paired["active"] == paired["correct"] == 1
    assert paired["size"] == 10


def test_public_fit_artifacts_are_paired_and_labels_stay_masked():
    from anthropocene_rl.three_graph import transition_fit as f

    panel = f.Panel(f.DEFAULT_OUT, False, False)
    original = panel.data
    assert set(k.split("-")[0] for k in original["key"]) == {"73", "79"}
    assert panel.n == 1283 and panel.town.sum() == 72
    assert not original["switched"].any()
    small, scale = panel.supervision("narrow")
    broad, same = panel.supervision("varied")
    assert small.shape == broad.shape == (1283, 7, 4, 45)
    np.testing.assert_equal(scale, same)
    np.testing.assert_equal(small[:, 0], broad[:, 0])
    assert not np.isnan(small[..., 0]).any()
    assert np.isnan(broad[..., t.INDEX["produced"]]).any()
    assert original["years"].min() > 0
    visits = d.c.read(f.DEFAULT_OUT / "histories.json.gz")
    inspection = [row for row in visits if row["checked"]]
    assert len(inspection) == 36
    assert sum(len(row["log"]) for row in inspection if row["name"] != "native") == 81


def test_positive_livestock_fixture_keeps_prepublication_state():
    from anthropocene_rl.three_graph import transition_cattle as market

    cattle, _ = market.load(market.f.DEFAULT_OUT, False)
    y = cattle["y"]
    assert y.shape == (72, 7, 4, t.D)
    animals = t.INDEX["animalsTraded"]
    np.testing.assert_array_equal(y[:, :, 0, animals], np.zeros((72, 7)))
    assert not y[:, market.OPTIONS.index("low"), 1, animals].any()
    assert (y[:, market.OPTIONS.index("buy"), 1, animals] > 0).all()
    assert (y[:, market.OPTIONS.index("sell"), 1, animals] > 0).any()


def test_payroll_contrasts_require_same_positive_budget_and_donor():
    from anthropocene_rl.three_graph import transition_reversals as rev

    people = np.zeros((5, 3, len(r.ROLES)), dtype=int)
    farmer, fisher, other, donor = [
        r.ROLES.index(k) for k in ("Farmer", "Fisher", "Herder", "Gatherer")
    ]
    people[:, :, donor] = people[:, :, other] = 5
    people[:4, 1, donor] -= 3
    people[:4, 1, farmer] += 3
    people[0, 2, donor] -= 3
    people[1, 2, other] -= 3
    people[:2, 2, fisher] += 3
    people[2, 2, donor] -= 2
    people[2, 2, fisher] += 2
    people[3, 2, donor] -= 3
    people[3, 2, other] += 3
    result = rev.comparable(people, (1, "Farmer"), (2, "Fisher"))
    np.testing.assert_equal(result, [True, False, False, False, False])


def test_constant_ranking_can_look_correct_while_missing_reversals():
    from anthropocene_rl.three_graph import transition_reversals as rev

    real = np.array([[4.0, -3], [-4.0, 2], [3.0, 2], [np.nan, 2], [0.9, np.nan]])
    a, b = rev.metrics(real, np.ones_like(real), 1)
    assert a["n"] == 4 and a["correct"] == 2
    assert a["auc"] == a["balanced"] == 0.5
    assert a["fixed"] == a["regret"] == 1.0
    assert b["reversal"] == {"n": 2, "both": 0}
    assert b["stable"] == {"n": 1, "both": 1}
    z, _ = rev.metrics(real, np.zeros_like(real), 1)
    assert z["ties"] == 3 and z["balanced"] == 0 and z["auc"] == 0.5
    assert z["regret"] == pytest.approx(11.9 / 8)
    correct, both = rev.metrics(real, np.nan_to_num(real), 1)
    assert correct["auc"] == correct["balanced"] == 1
    assert both["reversal"]["both"] == 2
    assert rev.metrics(real[:0], real[:0], 1)[0]["auc"] is None
    assert rev.auc(np.array([2, 3]), np.array([1, 2])) == 0.875


def test_prior_archive_is_losslessly_reindexed_around_the_old_reference():
    from anthropocene_rl.three_graph import transition_transfer as legacy

    with np.load(legacy.f.DEFAULT_OUT.parent / "preview.npz", allow_pickle=False) as archive:
        panel = {k: archive[k] for k in ("sizes", "slots", "menu")}
    with np.load(legacy.f.DEFAULT_OUT / "prior-inputs.npz", allow_pickle=False) as archive:
        raw = dict(archive)
    rows = []
    for x, links, ids in legacy.inputs(panel, raw):
        rows.extend(ids.ravel())
        assert len(links) == len(x)
        np.testing.assert_equal(x[:, 0, :, r.INPUT :], 0)
        np.testing.assert_equal(x[:, :, :, r.STATIC : r.INPUT], raw["request"][ids])
    assert sorted(rows) == list(range(10424))
    y = np.array([0.2, 0.5, 0.9])
    scores = np.array([1.0, -1.0, 1.0])
    assert legacy.rank(y, scores, 0.7) == pytest.approx([0.55, 0.35, -0.15, 2, 0.5])


def test_replay_preserves_own_and_peer_effects_and_native_comparison():
    from anthropocene_rl.three_graph import transition_drift as drift

    y = np.zeros((4, 3, t.D))
    y[:, :, 0] = [[40, 45, 50], [45, 40, 55], [40, 44, 43], [44, 44, 44]]
    b = dict(
        opening=y[:, 0],
        step=np.array([1, 2, 3, 4]),
        years=np.ones(len(y)),
        y=y,
        hashes=np.array([["a", "b"], ["a", "b"], ["a", "a"], ["b", "b"]]),
        policy=np.array(["fields"] * len(y)),
    )
    z = np.zeros((4, 2, t.D))
    z[:2, 1, 0] = 0.1
    result = drift.summarize(b, z, np.ones((1, t.D)))
    assert result["first"]["observedGain"] == 5
    assert result["laterChanged"]["predictedPositiveLost"] == 1
    assert result["laterChanged"]["versusNative"] == -15
    assert result["laterUnchanged"]["n"] == 2
    assert result["all"]["unchangedAffected"] == 1
    assert result["all"]["observedGain"] == 1
    assert result["all"]["direction"] == pytest.approx(1 / 3)
    assert result["5"]["state"] is None
    y[1, 2, :] = drift.replay.targets(None, 0, 365)
    loss = drift.summarize(b, z, np.ones((1, t.D)))["all"]
    assert loss["nativePairs"] == 3 and loss["totals"][-1] is None
    assert loss["observedGain"] == 1 and loss["versusNative"] == pytest.approx(-4 / 3)


def test_held_towns_have_identical_initial_public_states_under_both_futures():
    from anthropocene_rl.three_graph import transition_fit as fit
    from anthropocene_rl.three_graph import transition_reversals as rev

    panel = fit.Panel(fit.DEFAULT_OUT, False, True)
    b = panel.data
    later = b["switched"]
    early = panel.town & ~later
    assert panel.n == 893 and early.sum() == later.sum() == 36
    for name in ("state", "request", "hashes", "scheduled", "key", "owner", "opening"):
        np.testing.assert_equal(b[name][early], b[name][later])
    np.testing.assert_equal(b["y"][early, :, 0], b["y"][later, :, 0])
    imports = b["y"][:, :, :, t.INDEX["foodIn"]]
    np.testing.assert_equal(imports[early, :, :2], imports[later, :, :2])
    assert (imports[early, :, 2] != imports[later, :, 2]).any()
    _, _, allowed = dict(rev.masks(panel))["Farmer_Herder"]
    assert 0 < allowed[~panel.town].sum() < (~panel.town).sum()


def test_hidden_future_bound_is_a_common_prediction_and_a_common_choice():
    from anthropocene_rl.three_graph import transition_tables as table

    stable = np.array([[6.0, 0.0], [0.0, 6.0]])
    new = np.array([[2.0, 8.0], [0.0, 6.0]])
    floors = table.hidden(stable, new)
    assert floors == {
        "mae": 1.5,
        "changed": 2,
        "effectMAE": 3.0,
        "regret": 1.5,
        "distinctOptima": 1,
    }
    np.testing.assert_equal(table.hidden(stable, stable)["mae"], 0)
    with pytest.raises(ValueError):
        table.hidden(stable, new[:1])


def test_replay_metadata_matches_the_physical_outcome_axis():
    from anthropocene_rl.three_graph import transition_drift as drift

    note = drift.normalize_log(
        dict(log=[dict(ids=[1, 3, 2], joint=["a", "c", "b"], durations=[30, 90, 60])])
    )
    assert drift.OUTCOMES == ("hold", "selected", "native")
    assert note["log"] == [
        dict(ids=[1, 2, 3], joint=["a", "b", "c"], durations=[30, 60, 90], nativeFailure=None)
    ]


def test_refused_native_diagnostics_strip_private_identifiers():
    from anthropocene_rl.three_graph import transition_failures as failed

    item = dict(Home=1223, Destination=1224, Seen=True, Husbandry=True, Range=4, Steps=1)
    row = dict(
        Error="invalid",
        Message="unreachable",
        Destinations=[
            item,
            dict(item, Destination=1223),
            dict(item, Seen=False, Steps=-1),
            dict(item, Steps=7),
            dict(item, Husbandry=False),
        ],
    )
    assert failed.diagnose(row) == dict(
        standing=5,
        invalid={
            "home": 1,
            "unseen": 1,
            "unreachable": 1,
            "noHusbandry": 1,
        },
        error="invalid",
        message="unreachable",
    )


def test_size_weighting_does_not_turn_a_large_village_into_many_openings():
    from anthropocene_rl.three_graph import transition_tables as table

    size = np.array([10, 90, 50])
    y = np.array([[10, 7], [100, 91], [np.nan, 8]])
    z = np.array([[0, 1], [0, 1], [1, 0]])
    rows = list(table.by_size(np.array(["a", "b", "b"]), size, y, z))
    assert [r["n"] for r in rows] == [2, 1, 1]
    assert rows[0]["people_missed"] == 6
    assert rows[0]["per_100"] == 20
    assert rows[0]["per_100_pooled"] == 12
    assert rows[-1]["per_100"] == 10


@pytest.mark.parametrize("kind", m.ARCHES)
def test_diagnostic_final_layer_features_reproduce_the_fixed_score(kind):
    from anthropocene_rl.three_graph import transition_readout as inspect

    net = m.Network(kind, 4).eval()
    x, edge = sample(2, 7)
    edges = [m.local_edges(edge)] * 2
    with torch.no_grad():
        expected = net(x, m.batch_edges(edges, 7))[:, :, 1, t.INDEX["animalsTraded"]].numpy()
    z, actual = inspect.affine(net, x.numpy(), edges)
    assert z.shape == (2, 7, 128 if kind == "flat" else 160)
    np.testing.assert_allclose(expected, actual, atol=2e-6)
    assert not net.global_regions._forward_pre_hooks


def test_hidden_asks_permit_only_one_buyer_estimate_and_no_held_scaling():
    from anthropocene_rl.three_graph import transition_readout as inspect

    y = np.array([[[2, 2, 0], [0, 0, 4]]], dtype=float)
    r = inspect.bounds(y)
    assert r["groups"] == r["conflicts"] == 2
    assert r["floor"]["mae"] == 1
    assert r["floor"]["false"] == 1 and r["floor"]["detected"] == 2
    x = np.array([[[0.0, 1.0], [1.0, 1.0]]])
    future = np.concatenate((x, x + 50), axis=0)
    a, b = inspect.ridge(x, y[:, :, 0], future)
    np.testing.assert_allclose(a[0], b[0])
    constant = x[:, :, 1:]
    a, b = inspect.ridge(constant, y[:, :, 0], future[:, :, 1:])
    assert np.all(a == 1) and np.all(b == 1)


def test_schedule_rotation_is_a_grid_and_preserves_every_other_control():
    from anthropocene_rl.three_graph import transition_cross as crossed
    from anthropocene_rl.three_graph import transition_cross_report as report

    n = crossed.N
    for offset in range(n):
        rows = (np.arange(n) + offset) % n
        visits = [crossed.index(x, delta) for x in rows for delta in range(n)]
        np.testing.assert_equal(np.sort(visits), np.arange(n * n))
    source = {
        "plans": [
            dict(
                Camp=7,
                Intent=dict(Labor=dict(TradeValues=[1]), Livestock={"Buy": True}),
                Work=["Housing"],
            )
        ]
    }
    other = copy.deepcopy(source)
    other["plans"][0]["Intent"]["Labor"]["TradeValues"] = [2]
    other["plans"][0]["Work"] = []
    change = crossed.combine(source, other)
    assert change["plans"][0]["Work"] == ["Housing"]
    change["plans"][0]["Intent"]["Labor"]["TradeValues"].append(5)
    assert other["plans"][0]["Intent"]["Labor"]["TradeValues"] == [2]
    assert source["plans"][0]["Intent"]["Labor"]["TradeValues"] == [1]
    g = np.broadcast_to(np.arange(n)[None, :, None], (2, n, n))
    assert np.all(report.price_differences(g) == 0)
    assert np.all(report.price_differences(g.transpose(0, 2, 1)) != 0)
    assert report.price_differences(g).shape == (2, n * (n - 1))


def test_horizon_clocks_and_opening_prediction_do_not_depend_on_final_ledger():
    from anthropocene_rl.three_graph import transition_horizon as h

    assert h.elapsed(41, 142, 20, 1, 1, False)
    assert not h.elapsed(41, 142, 20, 1, 6, True)
    assert h.elapsed(41, 161, 20, 2, 6, True)
    assert not h.elapsed(41, 161, 20, 2, 6, False)
    assert [h.HORIZONS[False][i] for i in h.indices(False)] == [2, 3, 6]
    assert [h.HORIZONS[True][i] for i in h.indices(True)] == [100, 300, 600]


def test_import_and_export_channels_follow_the_party_and_units():
    from types import SimpleNamespace

    from anthropocene_rl.decision_interface.observation import Field
    from anthropocene_rl.three_graph import transition_supplier as trade

    def record(want, give, requester):
        return SimpleNamespace(
            kind=trade.p.K.FLOW,
            concept="trade",
            provenance="receipt",
            fields=(
                Field("requester", "bool", requester),
                Field("want", "trade." + want, 3.0),
                Field("give", "trade." + give, 9.0),
            ),
        )

    view = SimpleNamespace(entities={1: record("Food", "Wood", 1), 2: record("Food", "Clay", 0)})
    recent = trade.exposure(view)
    np.testing.assert_equal(recent[trade.ITEMS.index("Food")], [3, 3, 2])
    np.testing.assert_equal(recent[trade.ITEMS.index("Wood")], [0, 9, 1])
    np.testing.assert_equal(recent[trade.ITEMS.index("Clay")], [9, 0, 1])
    assert trade.fixed.previous_trade(view) == (3, 3, 2)
    x = np.zeros((r.N, r.STATIC))
    z = trade.typed(x, recent)
    assert not x.any()
    np.testing.assert_allclose(np.sinh(z[r.IX["Wood"], trade.CHANNELS]), [0, 9, 1])
    with pytest.raises(ValueError, match="occupied"):
        trade.typed(z, recent)
    view.entities[1].provenance = "private"
    with pytest.raises(ValueError, match="receipt"):
        trade.exposure(view)


def test_alternative_supplier_exposure_pairs_buyer_and_latest_terms():
    from anthropocene_rl.three_graph import transition_supplier_fit as study

    grid = np.tile(np.array(list(study.sup.schedules(False))), (3, 1))
    steady = study.pair_index(grid, False)
    mixed = study.pair_index(grid, True)
    np.testing.assert_equal(steady, mixed[::2])
    np.testing.assert_equal(grid[mixed, 2], np.repeat(grid[steady, 2], 2))
    np.testing.assert_equal(grid[steady, 1], grid[steady, 2])
    assert np.all(grid[mixed[1::2], 1] != grid[mixed[1::2], 2])
    assert not grid[mixed, 3].any()
    assert len(list(study.sup.schedules(True))) == 12


def test_crossed_quotes_preserve_blind_rows_and_the_entire_diagonal():
    from anthropocene_rl.three_graph import transition_cross_report as g

    x = np.zeros((2, g.N, r.N, r.ORDER + r.BANDS))
    x[:, :, r.IX["market"], 5] = g.Q
    x[0, :, r.IX["market"], :3] = g.Q[:, None]
    x[0, :, r.IX[g.r.ITEMS[0]], 6:12] = g.Q[:, None]
    z = g.mix(x).reshape(2, g.N, g.N, *x.shape[2:])
    np.testing.assert_equal(z[:, g.Q, g.Q], x)
    np.testing.assert_equal(z[0, 2, :, r.IX["market"], 1], g.Q)
    np.testing.assert_equal(z[0, :, 4, r.IX["market"], 5], g.Q)
    same = g.same_terms(x)
    np.testing.assert_equal(same[0], np.eye(g.N, dtype=bool))
    assert same[1].all()
    historical = np.ones((2, g.N, 2, 3))
    forecasts = np.full((2, g.N, g.N, 2, 3), 1.00000001)
    predictions = g.checks(forecasts, historical, same)
    assert (predictions[same] == 1).all() and (predictions[~same] > 1).all()
    forecasts[1, 0, 3, 1, 0] += 0.1
    with pytest.raises(AssertionError):
        g.checks(forecasts, historical, same)


@pytest.mark.parametrize(("free", "staffed", "miners"), [(100, 16, 16), (20, 16, 4), (7, 7, 0)])
def test_material_sources_compete_with_food_and_eligible_staff(monkeypatch, free, staffed, miners):
    from types import SimpleNamespace

    from anthropocene_rl.three_graph import transition_crafts as a

    plan = dict(
        Camp=1,
        Idle=100 - free,
        Work=[dict(Good="Cloth", Quantity=1)],
        Intent=dict(Assignments=[dict(Role="Gatherer", Population=100)], Labor={}),
        Extraction=[],
        Ground=None,
        Grounds=[],
    )
    home = a.p.home(1)
    actors = [
        ("assign", "craft", "Craftsperson"),
        ("craft", "recipe", "Cloth"),
        ("extract", "s/source/Wood/w", "Wood"),
        ("extract", "s/source/Clay/c", "Clay"),
        ("extract", "s/source/Clay/d", "Clay"),
    ]
    entities = {key: SimpleNamespace(concept=name) for _, key, name in actors}
    entities["worker"] = SimpleNamespace(concept="Gatherer")
    candidates = [
        SimpleNamespace(family=family, subject=home, target=key) for family, key, _ in actors
    ]
    edges = [SimpleNamespace(kind=a.p.R.ELIGIBLE, source="craft", target="recipe")]
    for i, candidate in enumerate(candidates[2:]):
        k = candidate.target
        edges.extend(
            [
                SimpleNamespace(kind=a.p.R.AT, source=k, target=f"cell:{i}"),
                SimpleNamespace(kind=a.p.R.ELIGIBLE, source="worker", target=k),
            ]
        )
    v = SimpleNamespace(
        candidates=candidates, entities=entities, edges=edges, scheduled_days=650, days_per_year=325
    )
    reference = {"plans": [plan]}
    before = copy.deepcopy(reference)
    monkeypatch.setattr(a.p.q, "funding", lambda *_: 4)
    choices = a.programs(v, reference, True)
    fit = a.programs(v, reference, False)
    assert reference == before == choices["hold"]
    assert len(fit) == 7 and "all-three" not in fit
    assert tuple(choices) == a.NAMES and len(a.UNION) == len(set(a.UNION)) == 23
    for mask, (label, version) in enumerate(choices.items()):
        if label in fit:
            assert fit[label] == version
        q = version["plans"][0]
        staff = {row["Role"]: row["Population"] for row in q["Intent"]["Assignments"]}
        assert sum(staff.values()) == 100
        assert staff.get("Craftsperson", 0) == (staffed if mask & a.STAFF else 0)
        reserved = miners if mask & a.MATERIALS else 0
        assert q["Intent"]["Labor"].get("MaterialGatherers", 0) == reserved
        assert q["Idle"] + reserved <= staff["Gatherer"]
        assert q["Work"][0]["Quantity"] == (4 if mask & a.WORK else 1)
        extraction = q["Extraction"]
        assert sum(z["WorkerYears"] for z in extraction) == pytest.approx(reserved * 2)
        if reserved:
            assert len(extraction) == 3
            assert {x["Source"]: x["WorkerYears"] for x in extraction} == pytest.approx(
                {"w": reserved, "c": reserved / 2, "d": reserved / 2}
            )
        else:
            assert not extraction
    choices["all-three"]["plans"][0]["Work"][0]["Quantity"] = 10
    assert reference == before and choices["work"]["plans"][0]["Work"][0]["Quantity"] == 4


def test_missing_investment_changes_conditional_individual_effects():
    from anthropocene_rl.three_graph import transition_craft_report as study

    # Integer masks denote staff, material workers and production work in that order.
    table = np.array([[20.0, 19.0, 18.0, 17.0, 20.0, 19.0, 26.0, 30.0]])
    effects = study.differences(table)
    assert effects["joint"] == 10
    assert effects["materials"] == -2 and effects["withWork"] == 6
    assert effects["interaction"] == 8 and effects["staffedInteraction"] == 13
    assert effects["addMaterials"] == 11 and effects["addStaff"] == 4 and effects["addWork"] == 13
    with pytest.raises(ValueError, match="incorrect factorial"):
        study.differences(table[:, :7])


def test_donor_reassignment_preserves_world_and_dose_and_weights_each_recipient_once():
    from anthropocene_rl.three_graph import transition_matching as match

    keys = ["A", "A", "A", "A", "A", "B", "B"]
    doses = [0, 0, 0, 1, 1, 0, 1]
    groups = match.groups(keys, doses)
    assert [x.tolist() for x in groups] == [[0, 1, 2], [3, 4]]
    truth = np.array([0.0, 2.0, 10.0, 15.0, 18.0, 1000.0, -1000.0])
    y, e, other = match.errors(truth, truth.copy(), groups)
    np.testing.assert_equal(y, truth[:5])
    np.testing.assert_equal(e, 0)
    np.testing.assert_equal(other, [6.0, 5.0, 9.0, 3.0, 3.0])
    fixed = np.array([2.0, 2.0, 2.0, 7.0, 7.0, 0.0, 0.0])
    truth[0] = np.nan
    _, a, b = match.errors(truth, fixed, groups)
    np.testing.assert_equal(a, b)
    assert np.isnan(a[0])


def test_strategy_tables_have_no_access_to_the_held_outcomes():
    from anthropocene_rl.three_graph import transition_matching as match

    values = np.array(
        [[2.0, 12.0, np.nan], [4.0, np.nan, np.nan], [90.0, 30.0, np.nan], [110.0, 50.0, 8.0]]
    )
    keys = ["73-X-6-native"] * 3 + ["79-X-21-flat"]
    q, count = match.fixed_tables(
        values, keys, np.array([0, 0, 0, 0]), ["83-B-6-native", "83-B-21-graph"], np.array([0, 4])
    )
    assert count == 4
    np.testing.assert_allclose(q["label-mean"], [[32.0, 21.0, 0.0], [110.0, 50.0, 8.0]])
    np.testing.assert_allclose(q["label-median"], [[4.0, 21.0, 0.0], [110.0, 50.0, 8.0]])


def test_production_observer_rejects_changed_or_arbitrary_choices():
    from anthropocene_rl.three_graph import transition_production as a

    example = dict(hash="turn", slots=[0, 1], active=[1, 2], firstScores=None)
    decision = dict(slots=[0, 1], scores=[[3.0, 3.0], [0.0, 2.0]], forecasts=3, same=1)
    record = dict(hash="turn", choice=decision)
    a.verify(record, example, 2)
    decision["scores"][0][1] += 0.01
    with pytest.raises(ValueError, match="first maximum"):
        a.verify(record, example, 2)
    decision["scores"][0][1] = np.nan
    with pytest.raises(ValueError, match="missing scores"):
        a.verify(record, example, 2)
    assert a.commitments(None) is None


def test_service_readout_inputs_use_no_orders_other_than_the_reference_and_proposal():
    from anthropocene_rl.three_graph import transition_service_readout as x

    generator = np.random.default_rng(73)
    z = generator.normal(size=(2, 8, len(x.c.HORIZONS), x.t.D))
    before = x.response_features(z)
    z[:, 2:-1] += 10
    after = x.response_features(z)
    np.testing.assert_equal(before[:, [0, 1, 7]], after[:, [0, 1, 7]])
    np.testing.assert_equal(before[:, 0, :, x.t.D :], 0)
    np.testing.assert_equal(before[:, 7, :, x.t.D :], z[:, 7] - z[:, 0])
    scales = x.units([100, 250], np.array([8.0, 10.0]))
    np.testing.assert_allclose(
        scales[:, 0, :, 0], [[8.0, 16.0, 24.0, 48.0], [25.0, 50.0, 75.0, 150.0]]
    )
    assert (scales[..., x.data.IX["exposure"]] == 0.01).all()
    estimates = np.full((2, 8, 4, len(x.data.FIELDS)), 1.5)
    physical = x.invert(estimates, scales)
    assert np.all(physical[..., x.data.IX["housing"]] == 1)
    assert (physical[..., x.data.IX["Housing"]] > 1).all()
    assert not x.invert(-estimates, scales).any()
    with pytest.raises(ValueError, match="invalid units"):
        x.units([80], np.array([0.0]))


def test_service_outputs_require_actual_receipts_and_all_linked_readings():
    from types import SimpleNamespace

    from anthropocene_rl.decision_interface.observation import Field
    from anthropocene_rl.three_graph import transition_services as study

    def camp(i, stock, new):
        fields = [Field("linked", "people", 10.0)]
        if not new:
            fields.extend([Field("housing", "ratio", 0.75), Field("clothing", "ratio", 0.3)])
        home = SimpleNamespace(kind=study.p.K.SETTLEMENT, provenance="owned", fields=fields)
        invoice = SimpleNamespace(
            kind=study.p.K.FLOW,
            provenance="receipt",
            concept="production.Cloth",
            fields=[Field("output", "output.Cloth", stock), Field("labor", "worker.year", 1.0)],
        )
        return SimpleNamespace(entities={study.p.home(i): home, "flow": invoice})

    views = {7: camp(3, 5.0, False), 8: camp(9, 3.0, True)}
    ((owner, people, q, health),) = list(study.observed(views, {3: 7, 9: 7}))
    assert owner == 7 and people == 20 and q[study.IX["Cloth"]] == 8
    assert q[study.IX["productionYears"]] == 2 and np.isnan(health).all()
    views[8].entities["flow"].provenance = "private"
    with pytest.raises(ValueError, match="public flow"):
        list(study.observed(views, {3: 7, 9: 7}))


def test_services_measure_the_held_combination_and_last_material_contribution():
    from anthropocene_rl.three_graph import transition_service_report as study

    k = study.data.IX["Cloth"]
    y = np.zeros((3, 8, 4, len(study.data.FIELDS)))
    y[:, study.PARENT, :, k] = 5
    y[:, study.TRIPLE, :, k] = 7
    y[2, study.TRIPLE, :, k] = np.nan
    shape = study.study.units(np.full(3, 100), np.full(3, 10.0))
    zero = np.zeros_like(y)
    scores = study.evaluate(y, zero, shape, np.array([True, True, True]))
    a = scores[0]["fields"]["Cloth"]
    assert a["triple"]["n"] == 2 and a["triple"]["size"] == 7
    assert a["addMaterials"]["size"] == 2 and a["addMaterials"]["tied"] == 2
    assert a["level"] == pytest.approx((5 * 3 + 7 * 2) / 23)
    ramp = np.arcsinh(np.nan_to_num(y) / shape)
    result = study.evaluate(y, ramp, shape, np.ones(3, bool))
    for row in result:
        assert row["triple"]["error"] < 1e-10
        assert row["fields"]["Cloth"]["addMaterials"]["correct"] == 2


def test_production_ranking_checks_both_dates_for_the_same_owner_and_job():
    from anthropocene_rl.three_graph import transition_craft_report as study

    index = study.t.INDEX["people"]
    actual = np.zeros((3, 23, 4, 45))
    actual[:, 20, :, index] = 10  # staffing with orders
    actual[:, 22, :, index] = [[9, 10, 10, 11], [11, 10, 10, 9], [12, 12, 12, 12]]
    predicted = actual.copy()
    predicted[1, 22, 0, index] = 9
    pairs = study.rankings(actual, predicted)
    assert pairs["addMaterials"][3]["reversal"] == dict(n=2, both=1)
    assert pairs["addMaterials"][3]["stable"] == dict(n=1, both=1)
    assert pairs["addMaterials"][1]["reversal"]["n"] == 0
    assert pairs["joint"][3]["stable"] == dict(n=3, both=3)


def test_housing_edits_are_independent_and_never_touch_the_crew():
    from anthropocene_rl.three_graph import transition_housing as h

    jobs = [dict(Good=k, Quantity=20) for k in ("Cloth", h.MATERIAL, "Pots", h.BUILD)]
    order = {"plans": [dict(Work=jobs, Intent={"n": 6})]}
    menu = h.alternatives(order, [dict(items={h.MATERIAL: [8.0, 16.0]})])
    assert tuple(menu) == h.NAMES
    for k, value in menu.items():
        (plan,) = value["plans"]
        assert plan["Intent"] == {"n": 6}
        names = [q["Good"] for q in plan["Work"]]
        if k in ("priority", "both"):
            assert names == [*h.PAIR, "Cloth", "Pots"]
        else:
            assert names == ["Cloth", h.MATERIAL, "Pots", h.BUILD]
        for q in plan["Work"]:
            reduced = k in ("limit", "both") and q["Good"] == h.MATERIAL
            assert q["Quantity"] == (6 if reduced else 20)
    assert all(x["Quantity"] == 20 for x in jobs)
    for amounts in ({}, {h.MATERIAL: [0, 0]}, {h.MATERIAL: [64, 128]}):
        variants = h.alternatives(order, [dict(items=amounts)])
        assert variants["limit"] == order
        assert variants["both"] == variants["priority"]
    short = {"plans": [dict(Work=jobs[:-1])]}
    assert all(
        x == short for x in h.alternatives(short, [dict(items={h.MATERIAL: [8, 16]})]).values()
    )


def test_unavailable_planning_has_neither_housing_edits_nor_fake_zero_bands():
    from anthropocene_rl.three_graph import transition_housing as h

    original = dict(plans=[])
    choices = h.alternatives(original, [])
    assert all(x == original for x in choices.values())
    camp = dict(orders=choices, outlook={k: [] for k in choices})
    result = np.array(h.services.bands(camp, h.NAMES))
    assert result.shape == (4, len(h.services.BANDS), 2)
    assert np.isnan(result).all()
    camp["orders"]["both"]["plans"] = [dict(Work=[])]
    with pytest.raises(ValueError, match="missing active"):
        h.services.bands(camp, h.NAMES)
