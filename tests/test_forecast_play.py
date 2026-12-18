"""The same public forecasts, masked decisions and noise throughout repeated play."""

from __future__ import annotations

import os
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import forecast_play as play

w, d = play.w, play.d
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def test_all_frozen_profiles_are_paired():
    assert len(play.POLICIES) == len(set(play.POLICIES)) == 84
    assert set(play.CONTROLS) == {"uniform", *w.pc.SIMPLE}
    assert d.FIELDS[play.r.FOCUS[0]] == d.GOALS[0] == "first_people"
    for rule in ("sample", "max", "cost"):
        for model in ("graph", "flat", "combined"):
            for seed in (73, 79):
                for mode in play.VARIANTS:
                    key = f"{rule}_{model}_{mode}-{seed}"
                    if rule == "cost" and mode != "linked":
                        assert key not in play.POLICIES
                    else:
                        assert play.NEURAL[key] == (rule, model, mode, seed)


def test_cached_bands_are_fresh_for_each_decision_and_plan():
    a = dict(Camp=1, Work=[], Idle=0)
    b = dict(a, Idle=1)
    records = []
    plans = [dict(plans=[a]), dict(plans=[]), dict(plans=[b]), dict(plans=[a.copy()])]

    def query(plan):
        records.append(plan)
        val = len(records)
        return {
            k: SimpleNamespace(
                produced=(0, val),
                demand=(1, 2),
                shortfall=(0, 0),
                closing=(3, 4),
                opening=float("nan"),
            )
            for k in d.ITEMS
        }

    rows, count = play.estimates(plans, query)
    assert count == 2 and records == [a, b]
    assert rows[0] == rows[-1] and rows[1] == [] and rows[0] != rows[2]
    assert rows[0][0]["items"]["Food"] == [0, 1, 1, 2, 0, 0, 3, 4]
    _, bounds = d.estimates(plans, rows, SimpleNamespace(units=1))
    np.testing.assert_array_equal(bounds[:, 0, 1], [1, 0, 2, 1])
    later, count = play.estimates(plans, query)
    assert count == 2 and rows != later and records == [a, b, a, b]


@pytest.mark.parametrize("sample", [False, True])
def test_keyed_selection_is_equivariant_including_ties(sample):
    values = np.array([-3.0, 1.0, 1.0, 0.0])
    keys = ["hold", "home", "river", "work"]
    permutation = [3, 2, 0, 1]
    for owner in range(20):

        def pick(order, owner=owner):
            return play.select(
                values[order], [keys[i] for i in order], "Pangaea", 21, owner, sample
            )

        first = pick(list(range(4)))
        second = pick(permutation)
        assert first["index"] == permutation[second["index"]]
        assert first["tied"] == second["tied"] == 2
        assert first["maximum"] == second["maximum"]
        assert first["probability"] == pytest.approx(second["probability"])
        assert first["top_mass"] == pytest.approx(second["top_mass"])
        if not sample:
            assert first["index"] in (1, 2) and first["probability"] == 0.5
            assert first["top_mass"] == 1.0
    for scores, names in (([0], []), ([], []), ([1, 2], ["a", "a"]), ([np.nan], ["a"])):
        with pytest.raises(ValueError, match="invalid choice"):
            play.select(scores, names, "Pangaea", 21, 2, sample)


def test_discrete_draw_has_the_expected_categorical_probabilities():
    trials = 4096
    expected = np.array([0.05, 0.15, 0.30, 0.50])
    slots = []
    for i in range(trials):
        cell = play.select(np.log(expected), list("abcd"), "Continents", 51, i, True)
        assert cell["probability"] == pytest.approx(expected[cell["index"]])
        assert cell["top_mass"] == pytest.approx(0.5)
        slots.append(cell["index"])
    np.testing.assert_allclose(np.bincount(slots) / trials, expected, atol=0.025, rtol=0)


def test_same_noise_and_availability_for_profiles_with_or_without_staffing_prior(monkeypatch):
    calls = []

    def decode(v, graph, start, scores, key):
        calls.append((scores, key))
        return SimpleNamespace(draws=[])

    monkeypatch.setattr(w.lc, "decode", decode)
    monkeypatch.setattr(w.lc, "profile_logits", lambda v, c, i: i)
    monkeypatch.setattr(w.lc, "body", lambda v, request, i: i)
    view = SimpleNamespace(candidates=[])
    for i in range(len(w.lc.PROFILES)):
        w.lc.draw(view, None, 83, 51, 2, i)
        w.lc.draw(view, None, 83, 51, 2, i, prior=lambda v, profile: -1 - profile)
    keys = set()
    for i in range(len(w.lc.PROFILES)):
        (old, key), (new, other) = calls[i * 2 : i * 2 + 2]
        assert (old, new) == (i, -1 - i) and key == other
        keys.add(key)
    assert len(keys) == len(w.lc.PROFILES)


@pytest.mark.skipif(not PROBE, reason="requires native lab")
@torch.no_grad()
def test_querying_both_public_menus_disturbs_neither_world_nor_sampling():
    with w.DecisionClient(["dotnet", PROBE], privileged=True) as client:
        root = client.reset(83, "fixture")
        player = root.players[0]
        view = client.observe(root, player)
        before = client.save(root)
        memory = []
        for anchored in (False, True):
            options, slots, n = play.menu(
                view, "Continents", root.turn - 1, player, anchored=anchored
            )
            memory.append([options[slots[k]] for k in d.SLOTS])
            assert 0 < n <= len(w.lc.PROFILES)
            for body in options:
                w.ld.Catalog(view).program(body, Counter())
            rows, count = play.estimates(options, lambda plan: client.project(root, player, plan))
            assert count == len({w.pc.signature(p) for q in options for p in q["plans"]}) > 0
            x, _ = d.estimates(options, rows, d.Ledger(view))
            assert np.isfinite(x).all()
            assert client.observe(root, player) == view
            assert client.save(root) == before
        assert memory[0] == memory[1]
        with pytest.raises(ValueError, match="date"):
            play.menu(view, "Continents", root.turn, player)
