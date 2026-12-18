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


def test_remove_named_forecasts_matches_explicit_logits_on_each_menu():
    from anthropocene_rl.three_graph import forecast_fields as audit

    rng = np.random.default_rng(73)
    a, b = rng.normal(size=(2, 8, 5))
    w = rng.normal(size=(3, 10))
    direct, actual = rng.normal(size=(2, 8, 3))
    both = np.hstack((a, b))
    logits = direct + both @ w.T
    sizes = np.array([2, 1, 5])
    z = audit.omit(actual, logits, direct, sizes, (a, b, w))
    for j in range(5):
        remaining = both.copy()
        remaining[:, [j, j + 5]] = 0
        alt = direct + remaining @ w.T
        for i, (k, n) in enumerate(zip([0, 2, 3], sizes, strict=True)):
            ix = slice(k, k + n)
            np.testing.assert_allclose(
                z[i, j], s.value(actual[ix], logits[ix]) - s.value(actual[ix], alt[ix]), atol=1e-12
            )
    with pytest.raises(AssertionError):
        audit.omit(actual, logits, direct, sizes, (b, a, w))
    with pytest.raises(ValueError):
        audit.omit(actual, logits, direct, sizes - 1, (a, b, w))


def test_published_field_removals_match_own_forecast_deletion_in_both_archives():
    from anthropocene_rl.three_graph import forecast_fields as audit

    out = s.r.OUTPUT
    raw = [s.r.arrays(out / k) for k in audit.INPUTS[:3]]
    scans = s.r.arrays(out / (audit.KEY + ".npz"))
    doc = json.loads((out / audit.INPUTS[-1]).read_text())
    summary = json.loads((out / (audit.KEY + ".json")).read_text())
    assert summary.pop("sha256") == {k: s.fresh.checksum(out / k) for k in audit.INPUTS}
    assert summary == audit.report(scans, *raw, doc)
    with pytest.raises(ValueError, match="range"):
        audit.report(dict(scans, wide=scans["wide"] + 1e6), *raw, doc)
    with pytest.raises(ValueError, match="labels"):
        audit.report(dict(scans, fields=scans["fields"][::-1]), *raw, doc)


def test_coincident_food_labels_are_one_quantity_with_two_forecast_pairs():
    from anthropocene_rl.three_graph import forecast_aliases as joined

    out = s.r.OUTPUT
    sources = [s.r.arrays(out / k) for k in joined.INPUTS]
    inputs = s.r.arrays(out / (joined.KEY + ".npz"))
    saved = json.loads((out / (joined.KEY + ".json")).read_text())
    assert saved.pop("sha256") == {k: s.fresh.checksum(out / k) for k in joined.INPUTS}
    assert saved == joined.report(inputs, *sources)
    original = json.loads((out / (s.KEY + ".json")).read_text())
    for menu, scores in saved["menus"].items():
        for label, measure in scores.items():
            totals = np.array(original["menus"][menu][label]["gain"])[:, joined.FOOD]
            np.testing.assert_allclose(np.sum(measure[:4], 0), totals, atol=3e-10)
            np.testing.assert_allclose(measure[-1], totals, atol=2e-10)
    altered = sources[0]["truth"].copy()
    altered[0, joined.RECEIVED] -= 1
    with pytest.raises(AssertionError):
        joined.check(altered)
    with pytest.raises(AssertionError):
        joined.report(dict(inputs, edits=inputs["edits"] * 0), *sources)
