"""No conditioning on the hidden asks or on later inventory success."""

import json
import os

import numpy as np
import pytest

from anthropocene_rl.three_graph import reserve_collect as c
from anthropocene_rl.three_graph import reserve_report as report

PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")
OUT = report.r.OUTPUT


def test_first_effect_counts_sign_once_per_trajectory():
    x = np.array(
        [
            [0.0, 0.0, 0.5, -1.0, 0.0, 0.0],
            [0.0, 0.0, -3.0, 0.0, 3.0, 3.0],
            [0.000001, 1.0, 1.0, 1.0, 0.0, 0.0],
        ]
    )
    small = report.first_effect(x, report.TOL)
    assert small == dict(
        unchanged=2, later=2, persists=1, positive=[0, 1, 1, 0, 0, 0], negative=[0, 0, 1, 0, 0, 0]
    )
    large = report.first_effect(x, 1.0)
    assert large["later"] == large["persists"] == 1 and sum(large["positive"]) == 0
    assert report.first_effect(x[:0], 1.0)["later"] == 0


def test_stocks_and_flows_and_extinction():
    a = np.zeros((6, len(c.J)))
    for k in ("people", "closingFood", "animals"):
        a[:, c.J[k]] = 1
    for k in ("years", "imports", "required", "consumed"):
        a[:, c.J[k]] = 2
    x = report.cumulative(a)
    assert x[-1, c.J["people"]] == x[-1, c.J["animals"]] == 1
    assert x[-1, c.J["required"]] == x[-1, c.J["years"]] == 12
    prior = dict(zip(c.FIELDS, x[1], strict=True))
    assert (c.path(dict(earlier=prior, path=a), prior) == a).all()
    with pytest.raises(ValueError, match="invalid economic continuation"):
        c.path(dict(earlier=prior, path=a[:2]), prior)
    with pytest.raises(ValueError, match="prefix result"):
        c.path(dict(earlier=dict(prior, people=2), path=a), prior)
    a[1] = 0
    a[1, c.J["years"]] = 2
    prior = dict(zip(c.FIELDS, report.cumulative(a)[1], strict=True))
    series = c.path(dict(earlier=prior, path=a[:2]), prior)
    assert not series[2:].any()


@pytest.mark.skipif(not PROBE, reason="native settlement")
def test_manual_reprice_and_endogenous_continuation(tmp_path):
    old = tmp_path / "risk"
    root = tmp_path / "reserves"
    old.mkdir()
    root.mkdir()
    c.risk.collect(old, PROBE, 0, 1)
    a = c.collect(root, PROBE, 0, 1, False)
    z = report.panels(root, False, 1)
    np.testing.assert_array_equal(z["native"], a["native"])
    x, _, _ = report.prior.pack(old, False, roots=1)
    idx = [list(x["modes"]).index(k) for k in c.MODES]
    report.compare_prefix(z["history"], x["truth"][0][:, :, idx])
    report.compare_prefix(z["native"], x["native"][0])
    assert np.all(z["history"][..., 0, c.J["deliveries"]] == 0)
    assert np.all(z["history"][..., -1, c.J["years"]] > 0)
    with pytest.raises(FileExistsError):
        c.collect(root, PROBE, 0, 1, False)


def test_published_reserves():
    raw = report.r.arrays(OUT / "reserves.npz")
    report.validate(raw, report.r.arrays(OUT / "risk.npz"), report.r.arrays(OUT / "risk-fresh.npz"))
    saved = json.loads((OUT / "reserves.json").read_text())
    for name, digest in saved.pop("inputs").items():
        assert digest == report.checksum(OUT / name)
    assert saved == report.tables(raw)
