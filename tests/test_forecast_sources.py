"""Check that forecast attribution replays the fitted actors on the same orders."""

import json

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import forecast_sources as s


def test_separate_diagonal_level_and_difference_from_all_remaining_predictions():
    a = torch.arange(15).view(3, 5).float()
    b = 3 - a
    w = torch.arange(-10, 10).float().view(2, 10)
    t = (2, 1)
    z = s.split(a, b, w, t)
    torch.testing.assert_close(z[0], a[:, t] * torch.tensor([-8, 1]))
    torch.testing.assert_close(z[1], b[:, t] * torch.tensor([-3, 6]))
    torch.testing.assert_close(z.sum(0), torch.cat((a, b), 1) @ w.T)
    with pytest.raises(ValueError):
        s.split(a, b, w, (1, 5))


def test_each_action_gets_every_other_forecast_once():
    gen = np.random.default_rng(73)
    for n in (1, 2, 6, 24):
        rotations = s.rotations(n, gen)
        if n == 1:
            assert rotations.tolist() == [[0]]
        else:
            assert (rotations != np.arange(n)).all()
            np.testing.assert_array_equal(np.sort(rotations), np.tile(np.arange(n), (n - 1, 1)))
            with_identity = np.vstack([np.arange(n), rotations])
            np.testing.assert_array_equal(
                np.sort(with_identity, axis=0), np.tile(np.arange(n)[:, None], (1, n))
            )


def test_equal_shares_of_an_interaction_and_an_irrelevant_forecast():
    coincident = np.array([(mask & 13) == 13 for mask in range(16)], float)
    np.testing.assert_allclose(s.paths(coincident), [1 / 3, 0, 1 / 3, 1 / 3])
    with pytest.raises(ValueError):
        s.paths(coincident[:-1])
    y = np.array([[1, 3], [3, 3]], float)
    muted = np.zeros((1, 2, 2))
    parts = np.zeros((1, 4, 2, 2))
    parts[:, 0, 1, 0] = np.log(3)
    parts[:, 3, :, 0] = 11
    result = s.one(y, muted, muted + parts.sum(1), parts, np.random.default_rng(73))
    np.testing.assert_allclose(result["gain"], [[0.5, 0]])
    np.testing.assert_allclose(result["shuffled"], [[-0.5, 0]])
    np.testing.assert_allclose(result["contribution"][0], [[0.5, 0]])
    np.testing.assert_allclose(result["contribution"][1:], 0, atol=1e-12)
    with pytest.raises(AssertionError):
        s.one(y, muted, muted, parts, np.random.default_rng(73))
    with pytest.raises(ValueError):
        s.one(y, muted, muted, parts[:, :3], np.random.default_rng(73))


def test_published_terms_replay_both_menus_and_preserve_the_same_question():
    out = s.r.OUTPUT
    files = [out / name for name in s.SOURCES]
    raw = [s.r.arrays(k) for k in files[:2]]
    doc = json.loads(files[-1].read_text())
    terms = s.r.arrays(out / (s.KEY + ".npz"))
    saved = json.loads((out / (s.KEY + ".json")).read_text())
    assert saved.pop("sha256") == {k.name: s.fresh.checksum(k) for k in files}
    assert saved == s.report(terms, *raw, doc)
    for name, rows in saved["menus"].items():
        for panel, v in rows.items():
            np.testing.assert_allclose(v["gain"], np.sum(v["contribution"], 0), atol=3e-10)
            np.testing.assert_allclose(v["gain"], doc["menus"][name][panel]["gain"], atol=2e-10)
    with pytest.raises(ValueError, match="assignment"):
        s.report(dict(terms, terms=terms["terms"][::-1]), *raw, doc)
    with pytest.raises(AssertionError):
        s.verify(raw[1], terms["wide"][:, [2, 1, 0, 3]], terms["factors"])
