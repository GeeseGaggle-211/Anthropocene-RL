"""Evidence, public information, timing and conservation in the history lab."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import history_probe as lab

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder"


@pytest.fixture(scope="module")
def traces():
    return [json.loads(x) for x in (EVIDENCE / "history.jsonl").read_text().splitlines()]


def test_history_report_and_blind_twins(traces):
    with np.load(EVIDENCE / "history.npz", allow_pickle=False) as data:
        preds = {k: torch.from_numpy(data[k]) for k in data.files}
    assert len(preds) == 15
    for x in preds.values():
        assert x.shape == (192, 5, 3, 6, 6)
        # Only the extra live trial may distinguish a surprise change at onset.
        assert torch.allclose(x[::6, [0, 1, 2, 4]], x[3::6, [0, 1, 2, 4]], atol=1e-5, rtol=1e-5)
        assert torch.equal(x[::3, 2], x[::3, 4])
    assert lab.summarize(traces, preds) == json.loads((EVIDENCE / "history.json").read_text())


def test_stale_and_trial_information_are_separate():
    prior = [{"offer": 1.3, "received": 0, "paid": 0}] * 3
    more = [*prior, {"offer": 3.5, "received": 6, "paid": 6}]
    probe = {"received": 4, "paid": 3}
    a = lab.information(prior, probe)
    b = lab.information(more, probe)
    c = lab.information(more, dict(received=0, paid=0))
    assert a[0] == b[0] and a[2] == b[4] and a[1] != b[1]
    assert b[:3] == c[:3] and b[3] != c[3] and b[4] == c[4]
    assert a[1] != a[0]  # An unsuccessful offer is an observed event.


def test_conservation_and_food_sources(traces):
    for row in traces:
        base = row["actions"][0]
        for idx, a in enumerate(row["actions"] + row["controls"]):
            assert a["wood"] + a["paid"] + a["crafted"] == pytest.approx(
                base["wood"] + base["crafted"]
            )
            assert a["peerWood"] - a["paid"] + a["peerCrafted"] == pytest.approx(
                base["peerWood"] + base["peerCrafted"]
            )
            assert min(a["crop"], a["fish"], a["products"]) >= 0
            job = idx // 6 if idx < 18 else (idx - 18) // 2
            if job != 1:
                assert a["products"] == 0
            if job != 2:
                assert a["fish"] == 0
        for j in (0, 6, 12):
            assert row["actions"][j]["paid"] == row["actions"][j]["received"] == 0
    y = lab.targets(traces)
    assert torch.all(y[:, :, 0, 3] > 0)
    assert torch.all(y[:, 1, :, 4] > 0)
    assert torch.all(y[:, 2, :, 5] > 0)
    assert set(y[..., 3:].sum(-1).argmax(1).flatten().tolist()) == {0, 1, 2}
    assert lab.food_gap(y, y).max() == lab.regret(y, y).max() == 0


def test_paired_workforce_supervision(traces):
    target = lab.targets(traces[:6])
    pred = target[:, None] / torch.tensor(lab.SCALE)
    assert lab.workforce_loss(pred, target) < lab.workforce_loss(-pred, target)
    assert torch.isfinite(lab.objective(pred, target, paired=True))


@pytest.mark.skipif(not os.getenv("RUN_HISTORY_REPLAY"), reason="full native history replay")
def test_native_history_replay(tmp_path, traces):
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    with (tmp_path / "83.jsonl").open("w") as f:
        subprocess.run(["dotnet", probe, "--history", "83"], stdout=f, check=True)
    records = lab.read(tmp_path, 83)
    for r, reference in zip(records, traces, strict=True):
        r.pop("view")
        assert r == reference


def test_linear_readout_and_timing_control(traces):
    from anthropocene_rl.three_graph import history_readout as readout

    saved = json.loads((EVIDENCE / "history-readout.json").read_text())
    assert readout.summarize(traces, saved["predictions"]) == saved["summary"]
    timing = json.loads((EVIDENCE / "history-switch.json").read_text())
    original = json.loads((EVIDENCE / "history.json").read_text())
    assert set(timing) == {"persistent", "delay", "reverse"}
    for condition in timing.values():
        assert condition["count"] == 32
        assert condition["models"].keys() == original["models"].keys()
    for arm, scores in timing["persistent"]["models"].items():
        for mode, metrics in scores.items():
            for name, number in metrics.items():
                assert number == pytest.approx(
                    original["models"][arm][mode][name]["switch2"], abs=1e-5
                )
