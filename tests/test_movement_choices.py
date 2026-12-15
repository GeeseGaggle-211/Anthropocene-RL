"""Inspect conditional menus, masking, physical units and the limits of tied predictions."""

from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import movement_report as report

x = report.x
p = x.p
OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_identical_vectors_are_per_opening_and_external_targets_never_define_a_class():
    features = torch.tensor([[0.0, 1.0], [-0.0, 1.0], [1.0, 1.0], [1.0, 1.0], [0.0, 1.0]])
    assert p.partitions(features, [3, 2]).tolist() == [0, 0, 1, 0, 1]
    y = np.array(
        [
            [2.0, 1.0, 0.0, 3.0, 1.0, 0.2],
            [4.0, 2.0, 1.0, 0.0, 1.0, 0.6],
            [2.0, 7.0, 0.0, 2.0, 1.0, 0.8],
        ]
    )
    ids = np.array([[0, 0, 1], [0, 1, 2], [0, 0, 0]])
    bound, k = report.ceiling(ids, y)
    np.testing.assert_allclose(bound[0], [3.0, 7.0, 0.5, 2.0, 1.0, 0.4])
    np.testing.assert_allclose(bound[1], [4.0, 7.0, 1.0, 3.0, 1.0, 0.2])
    np.testing.assert_allclose(bound[2], y.mean(0))
    assert k.tolist() == [2, 3, 1]
    with pytest.raises(ValueError, match="public"):
        p.partitions(features, [6])


def test_physical_forecasts_are_centered_per_choice_set_and_unmet_demand_is_minimized():
    truth = np.array([[1.0, 0.0, 1.0, 1.0, 0.3, 0.2], [1.5, 2.0, 0.0, 0.0, 0.5, 0.4]])
    z = np.zeros((len(x.NAMES), len(truth), x.Q))
    z[2] = truth + 14
    z[x.POLICY, 1, :4] = np.log(3.0)
    top, expected, err = x.summarize(z, truth)
    np.testing.assert_allclose(expected[0], (truth[0, :4] + 3 * truth[1, :4]) / 4)
    assert np.allclose(err[2], 0)
    value, mass = report.selected(top, truth)
    np.testing.assert_allclose(value[0], truth.mean(0))
    assert value[2, -1] == 0.2 and value[2, 1] == 2.0
    np.testing.assert_allclose(mass.sum(1), 1.0)
    with pytest.raises(ValueError, match="maximizing"):
        report.selected(np.zeros_like(top), truth)
    with pytest.raises(ValueError, match="invalid"):
        x.summarize(z * float("nan"), truth)


def test_conditional_destinations_exclude_other_party_modes_and_other_subjects():
    def entry(id_, kind, mode=None):
        return dict(index=id_, kind=kind, mode=mode)

    case = dict(
        stay=0,
        control=0,
        submitted=8,
        overlap=1,
        economy=False,
        groups=[
            dict(
                subject="settlement:1", rows=[entry(0, "NoOp"), entry(1, "Move"), entry(2, "Move")]
            ),
            dict(
                subject="party:4",
                rows=[
                    entry(0, "NoOp", "Abstain"),
                    entry(3, "Fish"),
                    entry(4, "Fish"),
                    entry(5, "Move", "Abstain"),
                    entry(6, "Move", "Opportunistic"),
                    entry(7, "Move", "Abstain"),
                ],
            ),
        ],
    )
    choices = {tag: ids.tolist() for tag, _, ids in x.menus(case, 8, 1)}
    assert choices == dict(
        home=[0, 1, 2], move=[1, 2], party=[0, 3, 4, 5, 6, 7], fish=[3, 4], travel=[5, 7]
    )
    case["groups"][1]["rows"][1]["index"] = 1
    with pytest.raises(ValueError, match="unbound"):
        list(x.menus(case, 8, 1))
    np.testing.assert_allclose(report.weights([11, 13, 13, 13]), [0.5, 1 / 6, 1 / 6, 1 / 6])


def test_holdout_reference_influences_features_but_cannot_win():
    test = dict(held_sizes=[3], held_original=[3], groups=["{}"], wide_sizes=[3], wide_original=[2])
    menus = list(x.cases(test))
    assert [(q.task, q.rows.tolist()) for q in menus] == [("original", [0, 1, 2]), ("wide", [3, 4])]
    with pytest.raises(ValueError, match="multiple"):
        list(x.cases(dict(test, wide_sizes=[5])))
