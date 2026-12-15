"""Physical twin tests, matched skill responses and information limits."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import opportunity_report as common
from anthropocene_rl.three_graph import transfer_data as data
from anthropocene_rl.three_graph import transfer_report as report

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_interactions_only_compare_effects_within_openings():
    x = torch.arange(data.STATES * data.ACTIONS).reshape(data.STATES, data.ACTIONS, 1).float()
    torch.testing.assert_close(data.response(x), torch.zeros(len(data.EDGES), data.ACTIONS, 1))
    assert len(data.EDGES) == 32
    for j, (left, right) in enumerate(data.EDGES.tolist()):
        assert left ^ right == 1 << (j // 8) and left < right
    x[15, 0, 0] += 24
    response = data.response(x)
    assert int((response[:, 0] > 0).sum()) == 4
    assert torch.count_nonzero(response.sum(1)) == 0


def test_verify_information_floor_and_every_published_choice():
    raw = {}
    for key in ("public", "band"):
        a = raw[key] = common.arrays(OUT / f"transfer-{key}.npz")
        published = json.loads((OUT / f"transfer-{key}.json").read_text())
        for name, value in report.evaluation(a).items():
            assert published[name] == value
        assert tuple(a["fields"]) == data.FIELDS
        assert a["truth"].shape == (data.TEST_N, 2, data.STATES, 8, 3, len(data.FIELDS))
        assert np.isfinite(a["score"]).all()
        assert set(("nearest", "mean", "ridge", "trees", "interaction", "exposure_ridge")) <= set(
            a["policies"]
        )
    for k in ("policies", "truth", "native", "band", "advice"):
        np.testing.assert_array_equal(raw["public"][k], raw["band"][k])
    panel = raw["public"]
    np.testing.assert_array_equal(panel["advice"][:, 0], panel["advice"][:, 1])
    ref = report.reference(panel)
    y = panel["truth"][..., 0].astype(float).mean(-1)
    cost = y.max(-1, keepdims=True) - y
    tight = cost.mean(1).min(-1)
    assert ref["all"]["unavoidable"] == pytest.approx(tight.mean())
    actual = report.regret(y, panel["score"].argmax(-1))
    assert np.all(actual.mean(2) >= tight - 1e-6)
    assert np.all(panel["band"][:, 0] < panel["band"][:, 1])
    assert np.any(raw["band"]["score"][:, :, 0] != raw["band"]["score"][:, :, 1])
    panel["score"][0, 0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="public twins"):
        report.evaluation(panel)


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native lab")
def test_caps_and_bids_never_appear_as_new_ordinary_inputs():
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    result = subprocess.check_output(["dotnet", probe, "--transfer", "83", "1"])
    rows = [json.loads(z) for z in result.splitlines()]
    left, right = [data.decode(rows[i : i + 16]) for i in (0, 16)]
    assert left.band < right.band
    assert torch.equal(left.outlook, right.outlook)
    assert not torch.equal(left.y, right.y)
    for a, b in zip(left.rows, right.rows, strict=True):
        assert a.view == b.view and a.x == b.x and a.links == b.links and a.public == b.public
        q = data.aid(a, left.band)
        assert set(q.public) - set(a.public) == {data.HINT}
        assert q.view.candidates == a.view.candidates and q.view.edges == a.view.edges
        assert q.view != a.view and q.view != data.aid(b, right.band).view


@pytest.mark.skipif(not os.getenv("RUN_TRANSFER_REPLAY"), reason="optional full native replay")
@pytest.mark.parametrize("seed", [73, 79, 83])
def test_source_replays_from_an_independent_generation(seed):
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    n = data.TEST_N if seed == 83 else data.TRAIN_N
    published = json.loads((OUT / "transfer-public.json").read_text())
    with subprocess.Popen(
        ["dotnet", probe, "--transfer", str(seed), str(n)], stdout=subprocess.PIPE
    ) as proc:
        digest = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        assert proc.wait() == 0
    assert digest == published["sha256"][f"{seed}.jsonl"]


def test_frozen_linear_audit_measures_same_technology_cube():
    from anthropocene_rl.three_graph import representation_probe as rp

    raw = common.arrays(OUT / "representations.npz")
    truth = raw["truth"].reshape(data.TEST_N, 2, data.STATES, -1)
    held = common.arrays(OUT / "transfer-band.npz")
    np.testing.assert_array_equal(truth[:, :, 0, 4], held["band"])
    for j in range(4):
        expected = np.arange(16) >> j & 1
        assert np.all(truth[..., j] == expected)
    assert tuple(raw["facts"]) == rp.FACTS
    assert rp.report(raw) == json.loads((OUT / "representations.json").read_text())
