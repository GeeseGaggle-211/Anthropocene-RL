"""Live supplier histories, lagged reactions and independent price comparisons."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import opportunity_report as common
from anthropocene_rl.three_graph import rolling_market as market

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_rollout_histories_are_paired_until_new_evidence():
    data = common.arrays(OUT / "rolling.npz")
    assert tuple(data["policies"]) == market.METHODS
    received = data["history"]
    np.testing.assert_array_equal(received[:, :2, :, 0], received[:, :2, :, 1])
    np.testing.assert_array_equal(received[:, :3, :, 0, :2], received[:, :3, :, 1, :2])
    assert np.any(received[:, 2, :, 0, 4] != received[:, 2, :, 1, 4])
    assert np.any(received[:, 3:, :, 0, 0] != received[:, 3:, :, 1, 0])
    assert market.summary(data) == json.loads((OUT / "rolling.json").read_text())
    # A switcher's bid is unknowable to a paired policy at step three.
    altered = received.copy()
    altered[2, 2, 0, 1, 0] += 1
    with pytest.raises(ValueError, match="hidden supplier"):
        market.summary({**data, "history": altered})


def test_price_and_crew_comparisons_match_audit_schedule():
    h = common.arrays(OUT / "rolling.npz")["history"]
    assert np.all(h[0, ..., 0] == -1)
    assert np.all((h[1:, ..., 0] >= 0) & (h[1:, ..., 0] < 24))
    x = h[..., market.KEYS.index("gain_loss")]
    y = h[..., market.KEYS.index("labor_loss")]
    assert np.isnan(x[0]).all() and np.isnan(y[0]).all()
    assert np.all(x[1:] >= -1e-6)
    mask = np.arange(market.OPENINGS) % 8 == 0
    assert np.all(y[1:, :, mask] >= -1e-6)
    assert np.isnan(y[1:, :, ~mask]).all()
    assert np.all((h[..., 4] > 1e-6) == h[..., market.KEYS.index("trade")])


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native lab")
def test_native_supplier_change_replays_in_both_directions():
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    expected = common.arrays(OUT / "rolling.npz")["history"]
    with subprocess.Popen(
        ["dotnet", probe, "--rolling", "8", "1"],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:

        def decide(name, views, step, start):
            return market.choose(name, None, None, None, views, step, start)

        trace, _ = market.episode(proc, 8, "uniform", decide)
        assert proc.wait() == 0
    np.testing.assert_array_equal(trace, expected[market.METHODS.index("uniform"), :, :8])
