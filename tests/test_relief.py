"""Paired herd actions, out-of-fold return forecasts and measured food tradeoffs."""

import copy
import json
import os

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import relief_report as analysis

p = analysis.p
d = analysis.d
c = d.c
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def rows(seeds):
    n = 2 * len(seeds)
    m = len(c.SLOTS)
    stream = np.repeat(seeds, 2)
    chosen = np.repeat(stream, m)
    active = np.tile([int(not x.endswith("/off")) for x in c.SLOTS], n)
    y = np.zeros((n * m, len(d.FIELDS)))
    y[:, d.J["carcass"]] = active * chosen
    y[:, 1] = 1.0 - 0.2 * active
    return dict(
        stream=stream,
        sizes=np.full(n, m),
        slots=np.tile(np.arange(m), (n, 1)),
        truth=y,
        pressure=active[:, None],
        need=np.ones(n),
        animals=np.full(n, 3),
    )


def test_other_stream_estimates_are_independent_of_own_outcomes():
    x = rows([73, 79])
    held = rows([83])
    z, h, _ = d.hints(x, held)
    assert np.all(z[x["pressure"][:, 0] == 0] == 0)
    mask = x["stream"][d.owner(x)] == 73
    x["truth"][mask] *= 10
    changed, _, weights = d.hints(x, held)
    np.testing.assert_array_equal(changed[mask], z[mask])
    assert not np.array_equal(changed[~mask], z[~mask])
    held.pop("truth")
    np.testing.assert_array_equal(d.hints(x, held)[1], d.project(held, weights[-1]))
    assert not np.array_equal(h, d.project(held, weights[-1]))
    with pytest.raises(ValueError):
        d.hints(held, x)


def test_each_training_species_varies_across_lake_and_technology_switches():
    for seed in (73, 79):
        for k in c.KINDS:
            roots = [i for i in range(c.f.ROOTS) if c.species(seed, i) == (k,)]
            assert {i % 2 == 0 for i in roots} == {True, False}
            assert {i % 3 == 0 for i in roots} == {True, False}


def test_physical_contrasts_and_choice_under_fixed_prices():
    y = np.array([[0.7, 1.0], [0.05, 0.5], [0.0, 0.0], [0.0, 1.0]])
    z = analysis.score(y)
    np.testing.assert_allclose(z, p.values(torch.tensor(y)).numpy())
    assert z[:3].argmax(0).tolist() == [2, 1, 1]
    v = analysis.achieved(y, np.stack([z, 0 * z]), [3, 1])
    np.testing.assert_allclose(v[0, 0], y[[2, 1, 1]])
    np.testing.assert_allclose(v[0, 1], np.tile(y[:3].mean(0), (3, 1)))
    np.testing.assert_array_equal(v[1, 0], v[1, 1])


@pytest.mark.skipif(not PROBE, reason="requires paired research host")
def test_native_herd_targets_are_absent_from_bands_and_staff_is_paired(tmp_path):
    c.collect(tmp_path, PROBE, 83, n=1)
    panel = list(d.read(tmp_path, 83, 1))
    assert len(panel) == 3
    for v, r, orders, seed in panel:
        z = d.make(v, r, orders, seed)
        assert not z["mixed"]
        assert len(z["cells"]) == len(orders)
        assert z["by_ask"].shape == (len(orders), 2, len(d.FIELDS))
        assert np.array_equal(z["by_ask"][:, 0, :11], z["by_ask"][:, 1, :11])
        for k in c.ROLES:
            cols = [r["slots"][k + "/" + t] for t in c.TARGETS]
            assert len(set(cols)) == len(cols)
            assert all(r["outlook"][j] == r["outlook"][cols[0]] for j in cols)
            jobs = [orders[j]["plans"][0]["Intent"]["Assignments"] for j in cols]
            assert all(a == jobs[0] for a in jobs)
        changed = copy.deepcopy(r)
        changed["outcomes"][1]["labels"][0]["animals"] += 1
        with pytest.raises(ValueError):
            c.check(changed, 83)
    first = panel[0][1]
    _, o = first["outcomes"]
    assert (
        o["labels"][first["slots"]["continue/off"]]["first"]["starvation"]
        > o["labels"][first["slots"]["continue/half"]]["first"]["starvation"]
    )
    assert len(json.dumps(first, allow_nan=False)) > 0


def test_continuation_baseline_cannot_import_a_different_village():
    rows = dict(
        sizes=np.array([1, 2]),
        off=np.array([0, 1, 1]),
        model=np.zeros((3, 128), np.float32),
        ledger=np.ones((3, 2)),
        cells=np.ones((3, 8)),
        preview=np.ones((3, 2)),
        hints=np.ones((3, 2)),
    )
    rows["model"][1:, 0] = 4
    rows["model"][2, 64] = 2
    a = p.encode(rows, "model", "preview")[0]
    rows["continuation"] = {
        k: rows[k][:2].copy() for k in ("model", "ledger", "cells", "preview", "hints")
    }
    b = p.encode(rows, "model", "preview")[0]
    torch.testing.assert_close(a, b)
    rows["continuation"]["model"][:, 64] = 9
    other = p.encode(rows, "model", "preview")[0]
    assert (a != other).sum() == 3
    rows["continuation"]["model"][0, 0] = 4
    with pytest.raises(ValueError, match="different actor"):
        p.encode(rows, "model", "preview")


def test_archived_returns_keep_programs_receipts_and_predictions_together():
    from pathlib import Path

    out = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"
    raw = analysis.r.arrays(out / "relief.npz")
    table = json.loads((out / "relief.json").read_text())
    assert {k: v for k, v in table.items() if k not in ("sha256", "history")} == analysis.report(
        raw
    )
    assert len(table["history"]) == 36
    assert table["panels"]["all"]["full"]["count"] == 144
    raw["scores"][list(raw["names"]).index(raw["physical"][0]), 0, 0] += 1
    with pytest.raises(ValueError, match="physical predictions"):
        analysis.report(raw)
