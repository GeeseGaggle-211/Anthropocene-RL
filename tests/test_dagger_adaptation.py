"""Test the attribution to condition-dependent choices and ambiguity among teacher ties."""

import itertools

import numpy as np
import pytest

from anthropocene_rl.three_graph import dagger_adaptation as study


def test_shuffle_matches_every_permutation_and_floors_choose_after_averaging():
    cost = np.array([[0, 1, 4], [0, 2, 1], [3, 0, 4], [3, 0, 2]])
    picks = np.array([0, 0, 1, 1])
    size = np.array([2, 2, 40, 40])
    stage = np.array([1, 2, 2, 1])
    report = study.assignment(cost, picks, size, stage)
    paths = np.array(list(itertools.permutations(picks)))
    gaps = cost[np.arange(4)[None, :], paths]
    limited = np.array([sum(p[stage == 1]) == 1 for p in paths])
    assert report["chosen100"] == 0
    assert report["shuffled100"] == pytest.approx(np.mean(100 * gaps / size))
    assert report["shuffledPooled100"] == pytest.approx(100 * gaps.sum(1).mean() / size.sum())
    assert report["withinStage100"] == pytest.approx(np.mean(100 * gaps[limited] / size))
    assert report["fixedFloor100"] == pytest.approx(100 * np.mean(cost[:, 0] / size))
    assert report["fixedFloorPooled100"] == pytest.approx(100 * cost[:, 1].sum() / size.sum())


def test_respecting_stage_can_remove_entire_gain():
    cost = np.array([[0, 2], [0, 4], [5, 0], [6, 0]])
    group = np.array([0, 0, 1, 1])
    summary = study.assignment(cost, group, np.ones(4), group)
    assert summary["shuffled100"] > 0
    assert summary["withinStage100"] == summary["chosen100"] == 0


def test_reassigning_a_single_program_never_improves_results():
    costs = np.array([[1, 2], [3, 4]])
    fixed = study.assignment(costs, np.zeros(2, dtype=int), np.array([1, 3]), np.array([5, 7]))
    assert fixed["shuffled100"] == fixed["withinStage100"] == fixed["chosen100"]
    with pytest.raises(ValueError, match="decision costs"):
        study.assignment(costs, np.array([0, 1]), np.zeros(2), np.array([0, 1]))


def test_collapsed_programs_and_incomplete_menus():
    p = study.d.visits(study.d.DEFAULT_OUT, study.b.SCRIPTS, 0, "dev")
    score = p.b["y"][:, :, 0, 0].copy()
    score[~p.valid()] = 1e9
    p.b["y"][~p.town, 0, 0, 0] = np.nan
    assert study.strategy(p, False, score)["n"] == 0
    actual = study.strategy(p, True, score)
    assert actual["chosen100"] == 0 and actual["n"] == p.town.sum()
    p.b["names"][np.flatnonzero(p.town)[0], 0] = "x"
    with pytest.raises(ValueError, match="same named strategies"):
        study.strategy(p, True, score)


def test_later_winners_can_agree_disagree_or_expose_a_tie():
    first = [[4, 1, 4], [1, 2, 1], [3, 3, 3], [4, 4, 4], [1, 3, 1]]
    later = [[2, 1, 2], [5, 1, 5], [1, 3, 1], [4, 4, 4], [4, np.nan, 4]]
    y = np.zeros((5, 3, 2, study.d.t.D))
    y[:, :, 0, 0] = first
    y[:, :, 1, 0] = later
    # Each repeated third proposal is a true alias of the first one.
    p = study.d.Panel(dict(y=y, hashes=np.tile(["a", "b", "a"], (5, 1))), [], "", True)
    summary = next(study.disagreement(p, np.ones(5, dtype=bool)))
    assert summary["target"] == "people"
    assert summary["n"] == 4 and summary["active"] == 3
    assert summary["silent"] == summary["ambiguous"] == 1
    assert summary["aligned"] == summary["conflict"] == 1
    assert summary["teacherGap"] == pytest.approx(5 / 4)
    assert summary["holdGap"] == pytest.approx(2 / 4)


def test_hidden_reversal_must_match_inputs_and_predictions():
    from types import SimpleNamespace

    econ = study.replay.ins.econ
    # Synthetic histories only. The three states stand for a stable supplier, a prior
    # change and a surprise after exactly the same prior change.
    observations = {
        "config": np.asarray([[0, 1, 1, 0], [1, 1, 0, 0], [1, 1, 0, 1]]),
        "key": np.array(["a", "a", "a"]),
        "state": np.asarray([2, 1, 1]),
        "request": np.asarray([3, 4, 4]),
    }
    for k in ("scheduled", "opening", "hashes"):
        observations[k] = np.array([1, 2, 2])
    edges = [study.d.m.local_edges(np.array([[1, 2, 1]])) for i in range(3)]
    panel = SimpleNamespace(b=observations, edges=edges)
    z = np.asarray([0, 1, 1])
    result = econ.histories(panel, z)
    np.testing.assert_equal(np.stack(list(result.values())), np.eye(3, dtype=bool))
    with pytest.raises(AssertionError):
        econ.histories(panel, np.asarray([0, 1, 2]))
    for k in ("scheduled", "state", "opening", "hashes"):
        panel.b[k][2] += 1
        with pytest.raises(AssertionError):
            econ.histories(panel, z)
        panel.b[k][2] -= 1
    panel.edges[2].endpoints[0, 0] += 1
    with pytest.raises(AssertionError):
        econ.histories(panel, z)


def test_mechanics_preserve_true_zero_and_missing_target_support():
    from types import SimpleNamespace

    ins = study.replay.ins
    econ = ins.econ
    with pytest.raises(ValueError, match="inspection"):
        econ.cohort("production", SimpleNamespace(inspection=False), {}, "")
    # Use a development panel only to exercise the scoring path with a known null.
    panel = study.d.visits(study.d.DEFAULT_OUT, study.b.SCRIPTS, 0, "dev")
    panel.b["names"] = np.asarray(["hold", "work", "staff-work", "all-three"])
    panel.b["y"][:, 3, 0, 0] = panel.b["y"][:, 2, 0, 0]
    panel.b["y"][:5, 3, 0, 0] = np.nan
    rms = np.ones_like(panel.b["y"][0, 0])

    def zero(x, links):
        return np.zeros((*x.shape[:2], *rms.shape))

    probes = {"production": panel}
    raw = econ.forecasts(probes, zero, rms)
    rows = econ.measure(probes, raw, ins.contrast)["production"]["rows"]
    assert len(rows) == 32
    assert all(r["error"] == r["zero"] and r["sign"] == 0 for r in rows)
    record = next(r for r in rows if r["target"] == "people")
    assert record["n"] == panel.rows - 5 and record["active"] == 0
    assert record["error"] == 0 and record["activeMAE"] is None

    # An asymmetric physical effect must keep its orientation, channel and time.
    target = study.d.t.INDEX["produced"]
    panel.b["y"][:, 2, 1, target] = 4
    panel.b["y"][:, 3, 1, target] = 7
    value = np.zeros_like(panel.b["y"])
    value[:, 2, 1, target] = 10
    value[:, 3, 1, target] = 12
    raw["mechanics_production"] = econ.differences("production", panel, value)
    row = econ.measure(probes, raw, ins.contrast)["production"]["rows"][1]
    assert row["target"] == "produced" and row["horizon"] == 2
    assert row["predicted"] == 2 and row["true"] == 3 and row["error"] == 1
    assert row["sign"] == panel.rows
    raw["mechanics_production"][0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        econ.measure(probes, raw, ins.contrast)


def test_balanced_mix_can_mislead_when_an_order_aliases_continuity():
    # Always ask for B. On row one it has the same local order as hold.
    panel = study.d.Panel(
        dict(
            hashes=np.asarray([["a", "a"], ["c", "d"]]),
            names=np.asarray([["hold", "B"]] * 2),
            key=np.asarray(["73-Towns-1", "73-Towns-2"]),
            step=np.asarray([2, 2]),
            opening=np.asarray([[100], [100]]),
            y=np.asarray([[100, 100], [100, 110]])[:, :, None, None],
        ),
        [],
        "",
        True,
    )
    z = np.asarray([[0, 0], [0, 1]])
    result = study.strategy(panel, True, z)
    assert result["shuffled100"] > result["fixedFloor100"] == result["chosen100"] == 0
    single = study.strategy(panel, True, z, distinct_only=True)
    assert single["n"] == 1 and single["shuffled100"] == single["chosen100"]
