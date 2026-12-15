"""Prove synchronized coverage, unchanged labor and replay of repeated deployments."""

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from anthropocene_rl.three_graph import wego_probe as w
from anthropocene_rl.three_graph import wego_report as wr

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_reject_partial_submissions_and_unreported_labor_changes():
    root = SimpleNamespace(players=(1, 2))
    q = {
        "orders": [{"Entity": 5, "Kind": "Economy"}],
        "hunts": {},
        "plans": [
            {"Camp": 5, "Idle": 0, "Intent": {"Assignments": [{"Role": "Fisher", "Population": 3}]}}
        ],
    }
    with pytest.raises(ValueError, match="incomplete WEGO"):
        w.dispatch(None, root, "x", {1: q})
    bad = dict(q, hunts={2: "Abstain"})
    with pytest.raises(ValueError, match="multiple controllers"):
        w.dispatch(None, root, "x", {1: bad, 2: bad})
    receipt = dict(
        Camp=5, Idle=0, Accepted=q["plans"][0]["Intent"], FoodGatherersBeforeExpedition=0, Work=[]
    )
    tr = SimpleNamespace(
        order_receipts={1: [dict(q["orders"][0], Automated=False)]}, receipts={1: [receipt]}
    )
    assert w.audit({1: q}, tr)["labor/Fisher"] == 3
    receipt["Idle"] = 1
    with pytest.raises(ValueError, match="changed labor"):
        w.audit({1: q}, tr)
    tr.order_receipts[1][0]["Automated"] = True
    with pytest.raises(ValueError, match="automated"):
        w.audit({1: q}, tr)


class PublicPolicy:
    @torch.no_grad()
    def decide(self, name, views, shape, t):
        reqs = {}
        metadata = {}
        for player, v in views.items():
            g = w.lc.pack([v], w.d.Registry.fit([v]))
            result, _ = w.lc.draw(v, g, 83, t, player, w.lc.PROFILES.index("open"))
            reqs[player] = result
            metadata[player] = {"t": t}
        return reqs, metadata


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native lab")
def test_new_session_can_replay_the_same_manual_and_native_opening(tmp_path):
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    shape = "Continents"
    src = tmp_path / (shape + ".jsonl")
    with src.open("wb") as f:
        subprocess.run(["dotnet", probe, "--wego", shape, "6"], stdout=f, check=True)
    ((origin, checkpoint),) = w.roots(tmp_path, shape)
    with (
        w.DecisionClient(["dotnet", probe], privileged=True) as client,
        w.accountant(probe) as calc,
    ):
        root = client.load(w.Checkpoint(client.build, checkpoint, ()))
        snap = client.capture(root)
        try:

            def branch(name):
                return w.play(client, snap, calc, PublicPolicy(), shape, 6, name, steps=2)

            manual = branch("audit")
            native = branch("native")
            assert manual == branch("audit")
            assert native == branch("native")
            for row in (manual, native):
                assert not row["failure"] and len(row["intervals"]) == 2
                assert row["closing"]["people"] == origin["initial"]["people"] + sum(
                    q["births"] - q["deaths"] for q in row["intervals"]
                )
                assert row["log"][1]["owners"] == row["log"][0]["after"]
            assert sum(q["audit"]["plans"] for q in manual["log"]) > 0
        finally:
            client.drop(snap)


def test_all_deployment_outcomes_and_horizons():
    path = OUT / "wego.json.gz"
    raw = wr.load(path)
    saved = json.loads((OUT / "wego.json").read_text())
    assert saved.pop("sha256") == hashlib.sha256(path.read_bytes()).hexdigest()
    assert json.loads(json.dumps(wr.summary(raw))) == saved
    assert len(raw) == len(wr.ORIGINS) * len(w.METHODS) == 378
    missing = [q for q in raw if q["name"] != "native"]
    with pytest.raises(ValueError, match="incomplete comparison"):
        wr.summary(missing)
    manual = copy.deepcopy(missing[0])
    manual["intervals"][0]["Duration"] += 1
    with pytest.raises(ValueError, match="cadence"):
        wr.check(manual)
    bad = copy.deepcopy(raw[0])
    bad["closing"]["people"] += 1
    with pytest.raises(ValueError, match="population change"):
        wr.check(bad)
