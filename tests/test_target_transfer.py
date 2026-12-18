"""Exhaustive within-order comparisons, including duplicate and inactive requests."""

import copy

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import target_report as t

d = t.d
c = t.c


def test_external_overshoot_and_mobile_order_are_preserved():
    a = dict(
        plans=[
            dict(
                Intent=dict(
                    HerdTargetSet=True,
                    HerdTarget=220,
                    ManagedBreedingIntensity=0.3,
                    Assignments=[1],
                ),
                Work=[2],
            )
        ],
        orders=[3],
        hunts={4: 5},
    )
    snapshot = copy.deepcopy(a)
    alternatives = c.interventions(a, 10)
    assert a == snapshot == alternatives[0]
    assert [d.target(z) for z in alternatives] == [220, -1, 0, 1, 2, 3, 5, 6, 7, 8, 10]
    assert all(c.alter(z, None) == alternatives[1] for z in alternatives)
    mobile = dict(a, plans=[])
    assert all(z == mobile for z in c.interventions(mobile, 10))


def test_tied_alternatives_are_distinct_and_never_counted_twice():
    scores = np.zeros((4, 3))
    ix = np.array([[0, 1, 0, 2, 0], [3, 3, 3, 3, 3]])
    bits = d.pick(scores, ix)
    assert np.all(bits[0] == 11) and np.all(bits[1] == 1)
    weights = t.weights(bits, ix)
    np.testing.assert_allclose(weights[0, 0], [1 / 3, 1 / 3, 0, 1 / 3, 0])
    np.testing.assert_allclose(weights[1, 0], [1, 0, 0, 0, 0])
    bits[0, 0] = 5
    with pytest.raises(ValueError, match="tie"):
        t.weights(bits, ix)


def test_off_reference_must_belong_to_the_same_opening():
    rows = dict(sizes=np.array([1, 1]), off=np.array([0, 0]))
    with pytest.raises(ValueError, match="reference"):
        t.r.p.encode(rows, "none", "plain")
    rows["off"] = np.array([-1, 0])
    with pytest.raises(ValueError, match="reference"):
        t.r.p.encode(rows, "none", "plain")
    rows["off"] = np.array([0, 1])
    rows.update(
        model=np.zeros((2, 128)),
        ledger=np.ones((2, 2)),
        cells=np.ones((2, 8)),
        preview=np.ones((2, 2)),
        hints=np.ones((2, 2)),
    )
    z, *_ = t.r.p.encode(rows, "model", "preview")
    assert torch.isfinite(z).all() and (z[:, -4:] == 0).all()


def panel():
    n = 3
    h = len(c.ACTORS)
    sizes = np.full(n, 11)
    # One repeated direct program and a mobile choice per opening.
    slot = np.array([0, 0, *range(1, 10)])
    indices = np.tile(slot, (n, h, 1))
    indices[:, 0, :] = 10
    indices += (11 * np.arange(n))[:, None, None]
    animals = np.array([8, 16, 24])
    which = np.concatenate([np.array([-1, *(np.arange(9) * a // 8), -2]) for a in animals])
    native = np.zeros((n, 2, len(t.F)))
    native[:, :, 0] = np.array([0.1, 0.2, 0.3])[:, None]
    native[:, :, 1] = 0.25
    y = np.zeros((n * 11, 2, len(t.F)))
    y[:, :, 1] = 1
    y[::11, :, 0] = 0.5
    info = dict(
        by_ask=y,
        native_ask=native,
        sizes=sizes,
        slots=indices,
        which=which,
        taken=which != -2,
        stock=np.array(c.f.STOCK),
        need=np.array([100.0, 200.0, 300.0]),
        animals=animals,
        mixed=np.array([False, False, True]),
        wood=np.array([2.0, 4.0, 8.0]),
    )
    return d.pack(
        info, dict(names=np.array(["test_73", "test_79"]), scores=np.zeros((2, len(y) - n, 3)))
    )


def test_native_physical_denominators_stay_matched_to_multiple_proposers():
    x = panel()
    audit = t.report(x, n=1)
    full = audit["groups"]["all"]
    native = np.array(full["fixed"]["native"])
    np.testing.assert_allclose(native[:, 0], (10 + 40 + 90) / 3)
    np.testing.assert_allclose(native[:, 1], 4)
    np.testing.assert_allclose(audit["groups"]["low"]["fixed"]["native"][1][0], 10)
    assert full["active"] == 3 * (len(c.ACTORS) - 1)
    assert full["least_missing"] == dict(all=0.0, editable=0.0, inactive=0.0)
    assert full["useful"] == full["active"]
    fine = full["selected"]["test"]
    assert fine[0][len(t.PHYSICAL)] > 0
    x["slots"][0, 0, 0] += 1
    with pytest.raises(ValueError):
        t.report(x, n=1)


def test_archived_orders_and_paired_starts():
    import json

    out = t.r.r.OUTPUT
    data = t.r.r.arrays(out / "target-transfer.npz")
    assert str(data["reference"]) == t.checksum(out / "relief.npz")
    assert len(set(data["inputs"])) == 144
    assert [a[-2:] for a in data["actors"]] == ["73", "79"] * 13
    results = t.report(data)
    assert t.summary(results) == json.loads((out / "target-transfer.json").read_text())
    for method, row in results["low_gain"].items():
        mean = results["groups"]["low"]["selected"][method][1][len(t.PHYSICAL)]
        assert abs(np.mean(row["starts"]) - mean) < 1.1e-7
        assert sum(row["roots"]) <= 48
    assert results["groups"]["all"]["draws"] == 144 * 26
    assert results["groups"]["all"]["active"] == data["taken"][data["slots"][..., 0]].sum()
    assert results["groups"]["all"]["fixed"]["submitted"][1][8] > 0
