"""Intervening at one draw must not silently modify choices within a mode."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from anthropocene_rl.three_graph import mode_effects as r

c = r.c
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")
OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_independent_and_interacting_costs():
    x = np.array([1, 3, 5, 11], float)
    v = r.decompose(x)
    assert v == dict(total=10, interaction=4, mode=4, remaining=6)
    homes = np.array([0, 0, 1])
    choices = np.zeros((r.N, 4, 3), int)
    choices[0, [1, 3], 0] = 1
    choices[1, [1, 3], 2] = 2
    switch = r.changed_openings(choices, homes, 3)
    assert switch.sum() == 2
    assert switch[0, 0] and switch[1, 1]
    actual = np.zeros((4, 2, 3, 1))
    actual[:, 0, 0, 0] = x
    actual[:, 1, 1, 0] = 2 * x
    z = r.effects(actual, switch[:2], choices[:2], homes, np.array([True, True, False]))
    assert z["shifted"] == z["sites"] == 2
    assert z["transitions"] == [[4, 1, 1], [0, 0, 0], [0, 0, 0]]
    np.testing.assert_array_equal(z["switched"], (1.5 * x)[:, None])
    np.testing.assert_array_equal(z["unchanged"], np.zeros((4, 1)))
    choices[1, 3, 2] = 1
    with pytest.raises(ValueError, match="donor"):
        r.modes_check(choices)


@pytest.mark.skipif(not PROBE, reason="actual settlement choices")
def test_ordinary_swap_preserves_lower_action_and_exact_latent(tmp_path):
    c.m.u.settle(tmp_path, PROBE, 73, n=2)
    checked = 0
    for q, _ in c.m.u.towns(tmp_path, 73, n=2):
        v = q.view
        graph = c.d.c.lc.pack([v], c.d.c.lc.Registry.fit([v]))
        slots = list(c.d.groups(graph))
        if not slots:
            continue
        z = c.d.c.logits(v)
        base, lp, n = c.a.sample(v, graph, 0, z, b"switch")
        batch = SimpleNamespace(graph=graph)
        body, info = next(c.cross(batch, z, z, [b"switch"]))
        assert base == body and info["draws"] == n and info["logp"] == pytest.approx(float(lp))
        donor = z.clone()
        for _, home, indices in slots:
            was = c.d.selection(home, base)
            for k, rows in enumerate(indices):
                if rows:
                    donor[rows, 0] = -100 if k == was else 100
        mixed, _ = next(c.cross(batch, donor, z, [b"switch"]))
        fitted, _, _ = c.a.sample(v, graph, 0, donor, b"switch")
        for _, home, _ in slots:
            assert c.d.selection(home, mixed) == c.d.selection(home, fitted)
            assert c.d.selection(home, mixed) != c.d.selection(home, base)
            checked += 1
    assert checked


def test_saved_mode_decomposition():
    doc = json.loads((OUT / f"{r.TAG}.json").read_text())
    assert doc.pop("reference") == {k: r.l.checksum(OUT / k) for k in r.REFS}
    raw = r.r.arrays(OUT / f"{r.TAG}.npz")
    refs = [r.r.arrays(OUT / k) for k in r.REFS]
    assert r.report(raw, *refs) == doc
    assert doc["pairs"] == 384 * 12 and doc["eligible"] == 315
    published = json.loads((OUT / "likelihood.json").read_text())
    for key, groups in doc["results"].items():
        arm, _ = key.split("_")
        for area in ("all", "towns", "maps", "Archipelagos"):
            ref = published["groups"][area]["scores"]
            np.testing.assert_allclose(
                groups[area]["mean"][0], ref["pooled_" + arm + "_joint"]["mean"], atol=1e-8
            )
            np.testing.assert_allclose(groups[area]["mean"][-1], ref[key]["mean"], atol=1e-8)


def test_decision_source_splits_in_published_cross():
    raw = r.r.arrays(OUT / f"{r.TAG}.npz")
    cube, changed = r.verified(raw, *(r.r.arrays(OUT / k) for k in r.REFS))
    homes = raw["homes"]
    assert len(homes) == len(np.unique(homes))
    a, b = raw["decision"][:, 0], raw["decision"][:, 3]
    mode = r.decompose(cube.astype(float).transpose(1, 0, 2, 3))["mode"]
    np.testing.assert_array_equal(mode[~changed], 0)
    total = (cube[:, 3] - cube[:, 0]).astype(float)
    for subset, uniform, weighted in (
        (raw["population"] > 0, 0.69834, 0.83653),
        (raw["regime"] != "Pangaea", 0.43535, 0.87920),
        (raw["regime"] == "Archipelagos", 0.20888, 0.86803),
    ):
        for weights, expected in ((np.ones(len(subset)), uniform), (raw["population"], weighted)):
            z = weights * subset
            ratio = (mode[:, :, 2] @ z).sum() / (total[:, :, 2] @ z).sum()
            assert ratio == pytest.approx(expected, abs=1e-5)
    assert (b[a != b] == r.modes.index("Economy")).all()
    fields = raw["fields"].tolist()
    for original, count, dy, short in (
        ("Move", 1499, -0.02185, 0.00549),
        ("Dispatch", 559, -0.04731, 0.08030),
    ):
        where = (a == r.modes.index(original)) & (a != b)
        assert where.sum() == count
        mean = mode[:, homes][where].mean(0)
        np.testing.assert_allclose(
            mean[[fields.index("people"), fields.index("shortfall")]], [dy, short], atol=5e-6
        )
