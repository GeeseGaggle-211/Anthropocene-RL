"""Paired branch timing, forecasts, physical observations and fresh replay."""

import copy
import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import horizon_data as d
from anthropocene_rl.three_graph import horizon_probe as n
from anthropocene_rl.three_graph import horizon_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_short_term_choice_and_cost_of_blindness_have_different_denominators():
    y = np.zeros((1, 2, r.N, r.T, len(r.J)))
    y[:, :, 0, 0, 0] = 100
    # No one action maximizes late food under both continuations.
    y[0, 0, 1, -1, 0] = 30
    y[0, 1, 2, -1, 0] = 60
    observed = r.delayed(y, np.array([[10]]))["complete"]
    assert observed["information_floor"] == 1.5
    assert observed["horizons"]["opening"]["per_person"] == 4.5
    # Ties at the second turn include a late optimizer for either policy.
    assert observed["horizons"]["settled"]["per_person"] == 0
    assert observed["changes"] == 1


def test_matched_signs_across_continuations():
    y = np.zeros((1, 2, r.N, r.T, len(r.J)))
    y[0, :, 1, 1, 0] = [10, -10]
    y[0, :, 1, 3, 0] = [-10, 40]
    pred = np.stack([y[..., 0], np.zeros_like(y[..., 0])])
    out = r.contrasting(y, pred, ["ideal", "blind"])["herd"]
    assert out["changed"] == 1 and out["reversed"] == 2
    assert out["mean"]["ideal"]["both"] == 1
    assert out["mean"]["blind"]["both"] == 0
    assert out["mean"]["blind"]["mae"] == 25


@pytest.mark.skipif(not os.getenv("RUN_HORIZON_NATIVE"), reason="longer native branch pair")
def test_opener_and_intervals(tmp_path):
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    source = tmp_path / "herds"
    source.mkdir()
    with gzip.open(source / "73.jsonl.gz", "wb") as f:
        f.write(subprocess.check_output(["dotnet", probe, "--herds", "73", "1"]))
    table = d.rules(tmp_path / "horizon")
    raw = json.loads(subprocess.check_output(["dotnet", probe, "--horizon", "73", "1"]))
    example = d.decode(raw, table)
    altered = copy.deepcopy(raw)
    altered["branches"][0]["land"][-1]["people"] += 999
    test = d.decode(altered, table)
    assert example.row == test.row and not torch.equal(example.truth, test.truth)
    altered["branches"][0]["land"][0]["days"] += 1
    with pytest.raises(ValueError, match="different calendar"):
        d.decode(altered, table)
    altered = copy.deepcopy(raw)
    altered["branches"][1]["opening"]["people"] += 1
    with pytest.raises(ValueError, match="future price"):
        d.decode(altered, table)
    fit, spec, _ = n.setup([example])
    test = n.queries([example], spec)
    b, x = test[0]
    q, _ = n.queries([example], spec)[0]
    assert torch.equal(q.x, b.x)
    assert torch.equal(b.x[: d.OPTIONS], b.x[d.OPTIONS :])
    assert torch.equal(b.common[0, :-1], b.common[1, :-1])
    assert b.common[0, -1] != b.common[1, -1]
    for arm in r.p.ARMS:
        torch.manual_seed(73)
        for v in n.VARIANTS:
            m = n.Forecast(arm, v, spec)
            a, c = m.predict(b, x)
            if v == "blind":
                swapped = copy.copy(b)
                swapped.common = b.common.flip(0)
                other = m.predict(swapped, torch.full_like(x, torch.nan))
                for result, changed in zip((a, c), other, strict=True):
                    assert torch.equal(result, changed)
                    # Sparse reductions can accumulate in different orders
                    # across offsets. Identical batch indices above are exact.
                    left, right = result.chunk(2, 0)
                    torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-4)
            sum(m.objective(*fit[0])).backward()
            assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
            assert (m.measured[0].weight.grad is not None) == (v == "linked")


def test_every_horizon_and_policy_reconstructs():
    raw = r.r.arrays(OUT / "horizon.npz")
    doc = json.loads((OUT / "horizon.json").read_text())
    assert len(raw["policies"]) == 42 and len(raw["frozen"]) == 85
    assert len(doc["training"]) == 18
    assert len(raw["population"]) == 32
    assert doc["reference"]["branches"] == 4224
    for k, q in r.report(raw).items():
        assert doc[k] == q
    corrupt = dict(raw, truth=raw["truth"].copy())
    corrupt["truth"][0, 1, 0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="future effect"):
        r.audit(corrupt)


@pytest.mark.skipif(not os.getenv("RUN_HORIZON_REPLAY"), reason="full native replay")
@pytest.mark.parametrize("seed", [73, 79, 83])
def test_horizons_replay(seed):
    doc = json.loads((OUT / "horizon.json").read_text())
    cmd = [
        "dotnet",
        os.environ["ANTHROPOCENE_CAPITAL_PROBE"],
        "--horizon",
        str(seed),
        str(d.HELD if seed == 83 else d.FIT),
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        digest = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        assert proc.wait() == 0
    assert digest == doc["sha256"][str(seed)]
