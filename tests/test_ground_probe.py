"""Physical fishing histories, owned-site projection and held counterfactuals."""

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.three_graph import ground_probe as g
from anthropocene_rl.three_graph import ground_report as report
from anthropocene_rl.three_graph import opportunity_report as common
from anthropocene_rl.three_graph import transfer_data as t

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_follow_up_scores_and_evidence_interventions():
    reference = None
    for view in g.VIEWS:
        label = f"ground-{view}"
        raw = common.arrays(OUT / f"{label}.npz")
        published = json.loads((OUT / f"{label}.json").read_text())
        if reference is None:
            reference = raw
        for k in raw:
            if k not in ("scores", "bid"):
                np.testing.assert_array_equal(raw[k], reference[k])
        assert raw["truth"].shape[:3] == (4 * g.HELD, 8, 3)
        assert set(report.CHECKS) == set(raw["checks"])
        for k, v in report.evaluate(raw).items():
            assert published[k] == v
        assert published["reference"]["invalid_crew_pairs"] == 0
        assert np.all(raw["receipts"][::2, 0, 1] < raw["receipts"][1::2, 0, 1])
        assert np.all(raw["mask"][::2] == raw["mask"][1::2])
        assert (raw["mask"] == 15).sum() == 2 * g.HELD
        assert np.all(raw["bands"][::4] < raw["bands"][2::4])
        assert np.allclose(raw["prior"][:, 1], raw["receipts"][:, :, 0].sum(1))
        for model in ("graph", "flat", "combined"):
            assert f"{model}_joint" in published["mean"]
            assert f"{model}_shared" in published["mean"]
        if view in ("current", "band"):
            for k in ("scores", "bid"):
                np.testing.assert_array_equal(raw[k][0], raw[k][1])
                np.testing.assert_array_equal(raw[k][0], raw[k][2])
        else:
            assert not np.array_equal(raw["scores"][0], raw["scores"][1])


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native lab")
def test_ground_history_cannot_change_current_candidates_or_inject_private_labels():
    rows = [
        json.loads(line)
        for line in subprocess.check_output(
            ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], "--grounds", "83", "1"], text=True
        ).splitlines()
    ]
    assert len(rows) == 4
    items = list(map(g.decode, rows))
    observed = report.views(items, "history", "observed")
    altered = report.views(items, "history", "swap")
    absent = report.views(items, "history", "omit")
    for i, e in enumerate(items):
        assert e.row is absent[i]
        assert observed[i].view.candidates == altered[i].view.candidates == e.row.view.candidates
        assert observed[i].links == altered[i].links == e.row.links
        assert observed[i].x == altered[i].x == e.row.x
        assert observed[i].common == altered[i].common == e.row.common
        assert t.HINT not in observed[i].public
        for k, x in e.row.public.items():
            assert observed[i].public[k] == altered[i].public[k] == x
        other = observed[i ^ 2]
        for k in observed[i].public:
            if k.startswith("receipt/"):
                assert altered[i].public[k] == other.public[k]
        last = g.projection(e, "last")
        assert "receipt/lag1Food" in last.public and "receipt/lag2Food" not in last.public
    for field in ("Player", "Camp", "Tile"):
        invalid = copy.deepcopy(rows[0])
        invalid["experience"][0][field] += 1
        with pytest.raises(ValueError, match="bound"):
            g.decode(invalid)
    invalid = copy.deepcopy(rows[0])
    invalid["experience"][0]["Food"] += 1
    with pytest.raises(ValueError, match="catch"):
        g.decode(invalid)


@pytest.mark.skipif(not os.getenv("RUN_GROUND_REPLAY"), reason="optional full native replay")
@pytest.mark.parametrize("seed", [73, 79, 83])
def test_ground_replay(seed):
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    n = g.HELD if seed == 83 else g.FIT
    published = json.loads((OUT / "ground-current.json").read_text())
    with subprocess.Popen(
        ["dotnet", probe, "--grounds", str(seed), str(n)], stdout=subprocess.PIPE
    ) as proc:
        digest = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        assert proc.wait() == 0
    assert digest == published["sha256"][f"{seed}.jsonl"]
