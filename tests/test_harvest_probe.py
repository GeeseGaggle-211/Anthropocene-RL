"""Validate food provenance, controlled comparisons and prior model choices."""

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import harvest_probe as h
from anthropocene_rl.three_graph import harvest_report as z

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_ties_budget_and_disjoint_food_objectives():
    sizes = np.asarray([17, 15])
    y = np.zeros((32, len(h.FIELDS)))
    y[0, z.COLUMN["receipts"]] = 2
    y[1, z.COLUMN["consumed"]] = 3
    y[4, z.COLUMN["received"]] = 2
    y[4, z.COLUMN["paid"]] = 2
    y[6, 0] = 1
    y[12, z.COLUMN["local"]] = 20
    y[12, 0] = 20
    y[14, z.COLUMN["lake"]] = 21
    y[14, 0] = 21
    picks, crew, bid = z.choices(sizes, y)
    np.testing.assert_array_equal(picks[0], [14, 12, 13, 14, 12, 6, 0, 1, 0])
    np.testing.assert_array_equal(picks[1], [12, 13, 14, 0, 1, 2, 0, 0, 0])
    np.testing.assert_array_equal(crew[0], [2, 0, 0])
    np.testing.assert_array_equal(bid[0, 1], [1, 1, 0])
    raw = dict(
        fields=h.FIELDS,
        native=y[[0, 17]],
        truth=y,
        sizes=sizes,
        policies=["oracle"],
        picks=picks[None],
        crew=crew[None],
        bid=bid[None],
    )
    result = z.report(raw)
    assert result["reference"]["outcomes"]["mixed_floor"] == 0.5
    assert result["policies"]["oracle"]["bid"] == 0
    assert result["policies"]["oracle"]["mixed"] == 0
    y[0, 0] = float("nan")
    with pytest.raises(ValueError):
        z.choices(sizes, y)


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="native lab")
def test_native_replay_and_matched_supervision():
    def run(flag):
        cmd = ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], flag, "73", "mix", "2"]
        return list(map(json.loads, subprocess.check_output(cmd).splitlines()))

    before, after = run("--opportunity"), run("--harvest")
    rows = [h.decode(a, b) for a, b in zip(before, after, strict=True)]
    for row, name in zip(rows, ("lake", "marine"), strict=True):
        assert row.labels[:, z.COLUMN[name]].max() > 0
    other = copy.deepcopy(after[0])
    other["branches"][0]["periods"][0]["lake"] += 5
    with pytest.raises(ValueError, match="unreconciled"):
        h.decode(before[0], other)
    other = copy.deepcopy(after[0])
    other["branches"][0]["tokens"].clear()
    with pytest.raises(ValueError, match="changed branch"):
        h.decode(before[0], other)
    fit, spec, _ = h.setup(rows)
    b, y, _ = fit[0]
    for arm in h.p.ARMS:
        torch.manual_seed(73)
        a = h.Forecast(arm, "aggregate", spec)
        torch.manual_seed(73)
        c = h.Forecast(arm, "sources", spec)
        for k, q in a.named_parameters():
            assert torch.equal(q, c.get_parameter(k))
        u, v, x = a.objective(b, y, None)
        w, t, j = c.objective(b, y, None)
        assert x.item() == 0 and j.item() > 0 and torch.equal(u, w) and torch.equal(v, t)
        sum((u, v, x)).backward()
        sum((w, t, j)).backward()
        assert not torch.count_nonzero(a.shared[-1].weight.grad[len(h.BASE) :])
        assert torch.count_nonzero(c.shared[-1].weight.grad[len(h.BASE) :])


def test_priors_reproduce_published_independent_choices_and_all_scores():
    raw = z.r.arrays(OUT / "harvest.npz")
    doc = json.loads((OUT / "harvest.json").read_text())
    assert len(doc["training"]) == 12
    assert len(raw["policies"]) == 72
    assert doc["all"] == z.report(raw)
    for panel in z.PANELS:
        prior = z.r.arrays(OUT / f"{panel}.npz")
        for k, indices in zip(prior["policies"], prior["picks"], strict=True):
            i = raw["policies"].tolist().index("prior_" + k)
            np.testing.assert_array_equal(raw["picks"][i, raw["panels"] == panel, :3], indices)
        assert z.report(raw, panel) == doc[panel]
        assert doc[panel]["policies"]["oracle"]["mixed"] == 0
    y = raw["truth"]
    j = z.COLUMN
    np.testing.assert_allclose(
        y[:, 0], y[:, j["land"] : j["slaughter"]].sum(1), rtol=1e-6, atol=1e-5
    )
    np.testing.assert_allclose(
        y[:, j["receipts"]],
        y[:, 0] + y[:, j["slaughter"]] - y[:, j["wasted"]],
        rtol=1e-6,
        atol=1e-4,
    )


@pytest.mark.skipif(not os.getenv("RUN_HARVEST_REPLAY"), reason="full native replay")
@pytest.mark.parametrize("pair", [(73, "mix"), (79, "mix"), *((83, k) for k in z.PANELS)])
def test_replay(pair):
    seed, label = pair
    n = h.d.N_FIT if seed in h.p.SEEDS else h.d.PARTITIONS[label]
    cmd = [
        "dotnet",
        os.environ["ANTHROPOCENE_CAPITAL_PROBE"],
        "--harvest",
        str(seed),
        label,
        str(n),
    ]
    doc = json.loads((OUT / "harvest.json").read_text())
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        digest = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        assert proc.wait() == 0
    assert digest == doc["sha256"][f"{seed}-{label}.jsonl.gz"]
