import numpy as np
import pytest

from anthropocene_rl.three_graph import economic_contrasts as e


def test_ties_reversal_and_policy_units_are_distinct():
    y = np.array([[0, 2], [1, 2], [3, 2], [0, 0]], float)
    z = np.stack([y, -y, 0 * y, y + 100, np.tanh(y)])
    terms = e.measures(y, z, [3, 1])
    summary = e.summarize(terms, np.ones(2, bool), np.array([1, 1, 1, 1, 0], bool))
    assert summary["count"] == 2
    assert summary["informative"] == [1, 0]
    assert summary["missed"][0] == [0, None]
    assert summary["missed"][2] == [1, None]
    assert summary["error"] == [[0, None], [2, None], [1, None], [0, None], [None, None]]
    assert summary["sign"] == [[0, None], [1, None], [0.5, None], [0, None], [0, None]]
    for invalid in ([4, 0], [2, 1], [2.0, 2.0]):
        with pytest.raises(ValueError):
            e.measures(y, z, invalid)
    with pytest.raises(ValueError):
        e.measures(y, z * np.nan, [3, 1])


def test_within_opening_permutation_and_unequal_menu_size():
    rng = np.random.default_rng(73)
    y = rng.normal(size=(19, 4))
    z = rng.normal(size=(3, 19, 4))
    rows = [1, 2, 11, 5]
    order = np.concatenate(
        [rng.permutation(s) for s in np.split(np.arange(19), np.cumsum(rows)[:-1])]
    )
    before = e.measures(y, z, rows)
    after = e.measures(y[order], z[:, order], rows)
    for k in before:
        np.testing.assert_allclose(before[k], after[k], atol=1e-13)
    stats = e.summarize(before, np.ones(4, bool), np.ones(3, bool))
    assert stats["count"] == 4 and stats["informative"] == [3] * 4
    np.testing.assert_allclose(
        stats["physical_gap"], np.mean(before["physical_gap"], axis=0), atol=1e-7
    )


def test_flat_fractional_outcomes_have_no_choice_opportunity():
    y = np.full((13, 1), 0.1)
    z = np.stack([y, np.arange(13)[:, None]])
    m = e.measures(y, z, [3, 10])
    assert not (m["loss"].any() or m["uniform_loss"].any())
    assert e.summarize(m, np.ones(2, bool), np.ones(2, bool))["missed"] == [[None], [None]]
