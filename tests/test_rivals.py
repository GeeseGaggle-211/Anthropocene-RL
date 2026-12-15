"""Unknown simultaneous orders, information bounds and native parity."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from anthropocene_rl.decision_interface import Observation
from anthropocene_rl.three_graph import rival_collect as c
from anthropocene_rl.three_graph import rival_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_opponent_identity_matters_only_when_the_best_fixed_program_loses():
    conflict = np.array([[1.0, 0.0, 0.75], [0.0, 1.0, 0.75]])
    shifts = np.array([[4.0, 2.0], [9.0, 7.0]])
    top, fixed, bounds = r.decompose([conflict, shifts])
    np.testing.assert_array_equal(top, [[1.0, 4.0], [1.0, 9.0]])
    np.testing.assert_array_equal(fixed, [0.75, 6.5])
    assert bounds["per_owner"] == [0.25, 0]
    assert bounds["conflicts"] == 1
    assert bounds["changed_programs"] == 4
    assert bounds["price_of_native_assumption"] == 0.5
    z = np.array([[1.0, 1.0, 0.0], [4.0, 0.0, 1.0]])
    np.testing.assert_array_equal(r.tied_result(z, z[:1]), [[1.0], [2.0]])
    assert r.decompose([z])[2]["tied_native_assumption"] == 2.0
    assert r.decompose([z[:, ::-1]])[2]["tied_native_assumption"] == 2.0


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native lab")
def test_rival_replay_with_identical_submissions_and_generated_fingerprint():
    cmd = ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], "--rivals", "Continents", "6"]
    opening = json.loads(subprocess.check_output([*cmd, "views"], text=True))
    views = {int(i): Observation.decode(q) for i, q in opening["views"].items()}
    chosen = c.focus(views, "Continents", 6)
    assert len(chosen) == 2 and chosen[0][0] != chosen[1][0]
    assert chosen == c.focus(dict(reversed(list(views.items()))), "Continents", 6)
    player = chosen[0][0]
    sample = c.w.lc.proposals(views[player], 83, 6, player)[0]
    trial = dict(
        owner=player, fingerprint=opening["fingerprint"], menu=[sample, sample], rivals=None
    )
    with subprocess.Popen(
        [*cmd, "settle"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        print(json.dumps(trial), file=proc.stdin, flush=True)
        reply = json.loads(proc.stdout.readline())
        proc.stdin.close()
        assert proc.wait() == 0
    assert len(reply["alternatives"]) == 2
    assert reply["alternatives"][0] == reply["alternatives"][1]
    assert reply["alternatives"][0]["y"]["initial"] == reply["native"]["y"]["initial"]


def test_all_rival_comparisons_verify_from_archived_outcomes():
    raw = r.r.arrays(OUT / "rivals.npz")
    doc = json.loads((OUT / "rivals.json").read_text())
    assert len(doc.pop("sha256")) == len(r.wr.ORIGINS) * 3
    assert r.evaluate(raw) == doc
    assert doc["tables"] == 18
    assert doc["branches"] == 42 * (doc["programs"] + 18)
    for block in doc["horizons"].values():
        loss = block["reference"]["mean_hidden_loss"]
        for model in block["mean"].values():
            assert model["gap"] - model["avoidable"] == pytest.approx(loss, abs=1e-6)
            assert model["tied_gap"] - model["tied_avoidable"] == pytest.approx(loss, abs=1e-6)
    invalid = raw["submitted"].copy()
    invalid[0, 0] = raw["meta"][0, 3]
    with pytest.raises(ValueError, match="illegal choice"):
        r.audit(dict(raw, submitted=invalid))
