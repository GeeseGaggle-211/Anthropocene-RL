"""Check weight, visibility, accounting and the fixed-price information bound."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import market_audit as a
from anthropocene_rl.three_graph import market_audit_report as r
from anthropocene_rl.three_graph import market_weighting as w

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_equal_weight_solve_holds_with_duplicated_proposals():
    x = torch.tensor([[1, 1], [3, 10], [9, 2], [9, -5], [12, -4], [12, -2]], dtype=torch.float32)
    y = torch.tensor([[6, 7], [4, 3], [1, 2], [0, 2], [1, 2], [2, 4]], dtype=torch.float32)
    owner = torch.tensor([0, 1, 1, 2, 2, 2])
    scale = x.std(0)
    values = []
    for idx in (list(range(6)), [0, 1, 2, 1, 2, 1, 2, 3, 4, 5]):
        data, target, o = x[idx], y[idx], owner[idx]
        m, sd, beta, intercept = w.fit_ridge(data, target, o, scale)
        predicted = (x - m) / sd @ beta + intercept
        z = torch.cat([data.double() / scale, torch.ones(len(o), 1)], 1)
        weight = 1 / torch.bincount(o)[o, None].double()
        matrix = z.T @ (weight * z) + torch.diag(torch.tensor([0.1, 0.1, 0.0], dtype=torch.float64))
        explicit = torch.linalg.solve(matrix, z.T @ (weight * target))
        query = torch.cat([x.double() / scale, torch.ones(len(x), 1)], 1)
        torch.testing.assert_close(predicted, (query @ explicit).float())
        bins = torch.zeros(len(o), dtype=torch.long)
        means = w.averages(bins, target, o, 2)
        expected = torch.stack([y[owner == i].mean(0) for i in range(3)]).mean(0)
        torch.testing.assert_close(means, expected.expand(2, -1))
        values.append(predicted)
    torch.testing.assert_close(*values)


def test_excess_and_hidden_supplier_terms_add_to_total_loss():
    offers = np.array([[[0, 4, 1], [0, 1, 5]], [[3, 1, 0], [5, 2, 0]]])
    chosen = offers[:, :, 0]
    # In the first pair the blind best is the third action, worth 3.
    # Foreknowledge picks the second and the third, worth 4.5.
    np.testing.assert_array_equal(r.floor(offers, chosen), [[4.5, 1.5, 3], [0, 0, 0]])
    with pytest.raises(ValueError, match="common action"):
        r.floor(offers, offers.max(-1))


def test_weighted_menus():
    old = w.r.arrays(OUT / "harvest.npz")
    raw = w.r.arrays(OUT / "market-weighting.npz")
    doc = json.loads((OUT / "market-weighting.json").read_text())
    assert doc["source"] == w.checksum(OUT / "harvest.npz")
    assert w.summary(old, raw) == doc["comparison"]
    assert doc["minimum"] < doc["maximum"]


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="native inputs")
@pytest.mark.parametrize("policy", ["native", "fish_high"])
def test_live_replay_preserves_every_input_and_resolution(policy):
    n = 2

    def pick(views, step, start):
        return a.live.choose(policy, None, None, None, views, step, start)

    for flag in ("--rolling", "--rolling-audit"):
        cmd = ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], flag, str(n), "1"]
        with subprocess.Popen(
            cmd, text=True, stdout=subprocess.PIPE, stdin=subprocess.PIPE
        ) as proc:
            if flag == "--rolling":
                history, digest = a.live.episode(proc, n, policy, lambda _, v, t, i: pick(v, t, i))
            else:
                result = a.episode(proc, n, pick)
            assert proc.wait() == 0
    np.testing.assert_array_equal(result["history"], history)
    assert result["sha256"] == digest
    values, info = r.measures(history, result["branches"])
    if policy == "native":
        assert not info
        assert not values["native_harvest"].any()
    else:
        np.testing.assert_allclose(info["bid_loss"], info["bid_unavoidable"] + info["bid_excess"])
        assert np.isfinite(values["work_local"]).all()
        assert np.isnan(history[:, 1, :, a.live.KEYS.index("labor_loss")]).all()
    corrupt = result["branches"].copy()
    corrupt[0, 0, 1, 2, 0] += 1
    with pytest.raises(AssertionError):
        a.validate(corrupt, history)


def test_whole_market_audit():
    earlier = w.r.arrays(OUT / "rolling.npz")
    raw = w.r.arrays(OUT / "market-audit.npz")
    doc = json.loads((OUT / "market-audit.json").read_text())
    assert doc["source"] == w.checksum(OUT / "rolling.npz")
    for k, v in r.summaries(raw, earlier).items():
        assert v == doc[k]
    assert doc["paths"] == 33 * 96
    for key in a.live.METHODS[1:]:
        prior = earlier["history"][a.live.METHODS.index(key)]
        before = np.nanmean(prior[..., a.live.KEYS.index("gain_loss")])
        assert doc["individual"][key]["all"]["price_value"] == pytest.approx(before, abs=1e-6)
