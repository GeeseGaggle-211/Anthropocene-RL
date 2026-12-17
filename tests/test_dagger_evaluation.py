"""End-evaluation checks on the development trajectories, before the final inspection."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from anthropocene_rl.three_graph import dagger_feedback as feedback
from anthropocene_rl.three_graph import dagger_transfer as transfer

g, live, ins, audit = transfer.g, feedback.live, feedback.ins, feedback.audit
b, c, d, m = g.b, g.c, g.d, g.metrics


@pytest.fixture(scope="module")
def dev():
    return d.visits(d.DEFAULT_OUT, b.SCRIPTS, 0, "dev")


@pytest.fixture(scope="module")
def rms():
    return d.scale(d.old("fit"))


def test_development_visits_are_bound_to_exact_replays(dev):
    record = c.read(d.DEFAULT_OUT / "visits" / "dev" / "rotation-0.json.gz")
    reported = c.read(d.DEFAULT_OUT / "support" / "dev-0.json.gz")["rotation"]
    assert dev.rows == 72 and dev.town.sum() == 24
    assert audit.trajectory(dev, record["entries"], "dev", b.SCRIPTS, 0) == reported["logs"]
    assert reported["logs"]["errors"] == []
    assert reported["logs"]["replayed"] == 36
    assert audit.verify(dev, b.SCRIPTS, None) == {}
    alias, conflicts = audit.aliases(dev)
    assert not conflicts and alias.sum() == 0
    for field, mask in (("maps", ~dev.town), ("towns", dev.town)):
        assert audit.coverage(dev, mask, alias) == reported[field]
    wrong = copy.deepcopy(record["entries"])
    wrong[0]["log"][1]["joint"] = "unbound"
    with pytest.raises(ValueError, match="trajectory to input"):
        audit.trajectory(dev, wrong, "dev", b.SCRIPTS, 0)


def test_teacher_marks_only_the_available_decisions(dev, rms):
    z = np.nan_to_num(dev.deltas() / rms)
    ideal = m.summarize(dev, rms, z)
    assert set(ideal["maps"]) == {"1", "2"}
    for mask in (~dev.town, dev.town):
        fields = ins.quantity(dev, z, mask)
        assert len(fields) == 8
        assert all(
            x["hits"] == x["active"] and x["regret"] == pytest.approx(0, abs=1e-9)
            for x in fields.values()
        )
    assert ideal["maps"]["1"]["state"] == 0 and ideal["towns"]["1"]["effect"] == 0
    assert ideal["maps"]["1"]["regret100"] == 0
    assert ins.comparisons(dev, z, rms, "cross")["towns-foodIn-2"]["error"] < 1e-6


def test_aggregate_train_rejects_all_post_fit_labels(dev, rms):
    with pytest.raises(ValueError):
        d.Library([dev], rms)
    with pytest.raises(ValueError):
        d.scale(dev)
    with pytest.raises(ValueError):
        ins.ctrl.data([dev], rms)


def test_no_future_or_alternate_order_inputs(dev):
    initial = dev.b
    x = d.m.assemble(initial["state"], initial["request"])
    other = initial["request"].copy()
    other[:, 8:] = 0
    altered = d.m.assemble(initial["state"], other)
    np.testing.assert_equal(altered[:, :8], x[:, :8])
    assert np.isfinite(x).all()
    assert not any(
        q in d.r.NODES for q in ("winner", "wave", "step", "best", "rank", "split", "job")
    )


def test_unseen_state_check_excludes_an_order_change_alone(dev):
    known = set(transfer.identities(dev))
    panel = copy.deepcopy(dev)
    panel.b["request"] += 1
    assert not transfer.subsets(panel, known)["newMaps"].any()
    panel.b["state"][0, 0, 0] += 1
    assert transfer.subsets(panel, known)["newMaps"].sum() == 1


def test_population_weight_and_per_decision_weight_do_not_collapse():
    result = transfer.signed_impact(
        np.array([2, 998]), np.array([0, 10]), np.array([2, 0]), np.array(["a", "b"])
    )
    assert result["pooled"] == pytest.approx(0.2)
    assert result["unweighted"] == pytest.approx(50)
    assert result["pooledGain"] == pytest.approx(0.8)
    assert result["rootWins"] == result["rootLosses"] == 1


def test_guard_recomputes_selections_on_development_only(dev):
    root = d.DEFAULT_OUT / "monitor"
    guard = c.read(root / "wave-0.json.gz")
    bundle = d.read_array(root / "wave-0.npz")
    assert len(guard["records"]) == len(bundle["runs"]) == 16
    mask = ~dev.town
    x = dev.b
    for i, name in enumerate(bundle["runs"]):
        stats = guard["records"][name]
        assert stats["stamp"]["inputs"]["cross"] == dev.origin
        actual = m.decisions(
            x["y"][mask, :, 0, 0],
            x["opening"][mask, 0],
            dev.valid()[mask],
            bundle["cross_population"][i, :, :, 0][mask],
        )
        expected = stats["stats"]["cross"]["maps"]["1"]
        assert actual == {k: expected[k] for k in actual}


def test_identity_and_opening_only_ensemble():
    anchors = live.anchors()
    assert len(anchors) == 24 and len(set(a.name for a in anchors)) == 24
    assert {job.arm for job in anchors} == {"varied", "dagger", "own"}
    assert set(live.RULES) <= set(live.policies(True))
    ticket = ins.Ticket("visited", ins.MEAN, 73, 3)
    assert [job.kind for job in ticket.members] == ["graph", "transformer"]
    assert {job.seed for job in ticket.members} == {73}


def test_partner_change_cannot_affect_a_simultaneous_choice():
    history = dict(checkpoint="same", log=[dict(actions=i, picks=[i]) for i in range(6)])
    changed = copy.deepcopy(history)
    changed["log"][3]["actions"] = 8
    live.check_pair(changed, history)
    changed["log"][2]["actions"] = 9
    with pytest.raises(ValueError, match="simultaneous"):
        live.check_pair(changed, history)
    changed["log"][0]["actions"] = 9
    with pytest.raises(ValueError, match="prefix"):
        live.check_pair(changed, history)


def test_requery_requires_same_physical_state():
    e = dict(
        key="a",
        fixed=False,
        checkpoint="start",
        name="anchor",
        weights=["frozen"],
        error=None,
        log=[dict(firstOrder="x", picks={"1": 3}, duration=1, checkpoint="a")],
    )
    r = dict(
        key="a",
        initial="start",
        source="anchor",
        weights=["frozen"],
        log=[dict(error=None, joint="x", actors={"1": 3}, duration=1, checkpoint="a")],
    )
    feedback.agree(r, e)
    with pytest.raises(ValueError, match="incomplete trajectory"):
        feedback.agree(r | dict(log=[]), e)
    r["log"][0]["checkpoint"] = "b"
    with pytest.raises(ValueError, match="different joint or physical"):
        feedback.agree(r, e)


def test_missing_one_quantity_never_censors_another(dev, rms):
    panel = copy.deepcopy(dev)
    y = panel.b["y"]
    z = np.nan_to_num(panel.deltas() / rms)
    before = ins.quantity(panel, z, panel.town)
    y[panel.town, :, 1, d.t.INDEX["coverage"]] = np.nan
    after = ins.quantity(panel, z, panel.town)
    assert after["coverage-2"]["n"] == 0
    assert before["people-2"] == after["people-2"] and after["people-2"]["n"] > 0


def test_aliases_are_scored_by_real_request_even_if_its_second_name_was_picked(dev):
    panel = copy.deepcopy(dev)
    x = panel.b
    x["hashes"][0, -1] = x["hashes"][0, 0]
    x["selected"][0] = 12
    x["y"][0, :, 0, 0] = [8] + [2] * 11 + [8]
    stats = audit.coverage(panel, np.arange(panel.rows) == 0, np.zeros((panel.rows, 3), int))
    assert stats["activeHits"] == stats["informative"] == 1
    assert stats["selected"] == {x["names"][0, 12]: 1}


def test_early_extinction_is_retained_without_imputing_undelivered_receipts():
    row = {
        k: 0
        for k in (
            "people",
            "camps",
            "births",
            "deaths",
            "yearsLived",
            "welfareYears",
            "splits",
            "foodIn",
            "foodOut",
            "trades",
            "produced",
            "herd",
            "harvest",
            "delivery",
            "traction",
            "manual",
        )
    }
    row.update(duration=50, covered=False, picks={}, deaths=100, yearsLived=6, welfareYears=3)
    recorded = live.endpoint(
        dict(log=[row], opening=100, key="x", world="demo", year=360, error=None)
    )
    assert recorded["complete"] and recorded["terminal"] and not recorded["six"]
    assert recorded["population"] == 0 and recorded["welfare"] == 0.5
    assert recorded["gross"] is None and recorded["harvest"] is None
    assert live.summary([recorded])["gross"] is None


def test_unannounced_change_must_be_invisible_even_if_third_step_fails():
    history = dict(
        checkpoint="root", log=[dict(actions="order", picks={"2": 0}) for _ in range(3)], error=None
    )
    failed = dict(
        checkpoint="root",
        log=history["log"][:2],
        error=dict(at=3, actions="different", picks={"2": 0}),
    )
    with pytest.raises(ValueError, match="simultaneous"):
        live.check_pair(history, failed)


def test_collector_by_loss_arithmetic_keeps_matched_denominators():
    from anthropocene_rl.three_graph import dagger_tables as tables

    def sample(arm, amount):
        return dict(
            wave="2",
            training=arm,
            architecture="graph",
            initialization="73",
            panel="cross",
            domain="maps",
            decisions="1",
            n=9,
            residents=513,
            effectN=221,
            pooled100=amount,
            state=amount,
            effect=amount,
            regret100=amount,
        )

    rows = [sample(k, v) for k, v in dict(dagger=9, visited=3, relabel=5, own=2).items()]
    answer = list(tables.comparisons("dev", rows))
    assert len(answer) == 4
    r = answer[0]
    assert (r["labelOnDagger"], r["labelOnOwn"]) == (6, 3)
    assert (r["collectorWithLabel"], r["collectorWithoutLabel"], r["interaction"]) == (4, 1, 3)
    with pytest.raises(ValueError):
        list(tables.comparisons("dev", rows[:3]))
    rows[-1]["residents"] += 1
    with pytest.raises(ValueError):
        list(tables.comparisons("dev", rows))


def test_live_collector_contrasts_pair_completions_before_weighting(monkeypatch, tmp_path):
    from anthropocene_rl.three_graph import dagger_tables as tables

    def trial(alive, complete=True):
        return dict(opening=100, population=alive, complete=complete)

    ends = {"native": {"a": trial(120), "b": trial(20)}}
    for kind in d.KINDS:
        for seed in d.f.SEEDS:
            for name in tables.CELLS:
                ends[f"{name}-{kind}-{seed}-{ins.FINAL}"] = dict(
                    a=trial(99 if name == "own" else 90), b=trial(100, name != "relabel")
                )
    mock = dict(ends=ends, comparisons={"maps": {"starts": ["a", "b"]}})
    monkeypatch.setattr(tables.c, "read", lambda file: mock)
    outcomes = list(tables.live_comparisons(tmp_path))
    assert len(outcomes) == 2 * len(d.KINDS) * len(d.f.SEEDS)
    assert all(r["n"] == 1 and r["own"] == 21 and r["interaction"] == -9 for r in outcomes)


def test_inspection_traces_require_the_same_model_order_and_bytes(tmp_path):
    models = ["a", "b"]
    rows = {field[0] + "value": np.arange(4).reshape(2, 2) for field in ins.FILES.values()}
    info = dict(records=dict.fromkeys(models), sha256=ins.save_traces(tmp_path, models, rows))
    restored = ins.read_traces(tmp_path, info)
    assert set(restored) == set(rows)
    for key, x in rows.items():
        np.testing.assert_equal(x, restored[key])
    with pytest.raises(ValueError, match="inconsistent predictors"):
        ins.read_traces(tmp_path, dict(info, records=dict.fromkeys(reversed(models))))
    (tmp_path / "inspection-old.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed inspection"):
        ins.read_traces(tmp_path, info)


def test_transfer_rows_name_actual_generator_separately_from_scoring_pair(monkeypatch, tmp_path):
    from anthropocene_rl.three_graph import dagger_tables as tables

    cohort = {"maps": {"1": dict(n=2)}}
    doc = {
        "flat-73": dict(
            checks={
                "own-flat-73-2": dict(panels={"rotation": cohort, "visited": cohort, "own": cohort})
            }
        )
    }
    monkeypatch.setattr(tables.c, "read", lambda file: doc)
    results = list(tables.incoming(tmp_path, 1))
    assert [r["collector"] for r in results] == ["rotation", "flat-73", "own-flat-73"]
    assert all(row["pair"] == "flat-73" for row in results)
