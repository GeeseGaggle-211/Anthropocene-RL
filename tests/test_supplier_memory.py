"""A supplier may change its terms after the home settlement has already decided."""

import copy
import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import supplier_data as d
from anthropocene_rl.three_graph import supplier_probe as m
from anthropocene_rl.three_graph import supplier_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


@pytest.fixture(scope="module")
def sequence():
    if not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"):
        pytest.skip("native publication")
    cmd = ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], "--supplier-sequence", "83", "1"]
    data = subprocess.check_output(cmd, text=True).splitlines()
    return data, d.opening(iter(data), 83, 0)


def test_reject_lookahead_or_synthetic_history(sequence):
    data, trial = sequence
    change = trial.change
    assert change in (2, 5) and trial.trace.shape == (2, 8, 8, 4)
    assert not trial.bids[:, 2:4, 0].any() and (trial.action[:, 2:4] % 3 == 0).all()
    rows = data.copy()
    k = change * 2 + 1
    altered = json.loads(rows[k])
    altered["input"]["past"][0]["received"] += 1
    rows[k] = json.dumps(altered)
    with pytest.raises(ValueError, match="wrong public history"):
        d.opening(iter(rows), 83, 0)
    altered = json.loads(data[k])
    altered["input"]["branches"][0]["tokens"] = []
    rows[k] = json.dumps(altered)
    with pytest.raises(ValueError, match="before publication"):
        d.opening(iter(rows), 83, 0)
    # Alter a future non-executed outcome. It cannot affect any public examples.
    rows = data.copy()
    altered = json.loads(rows[-1])
    altered["labels"]["grid"][24][d.J["harvest"]] += 1000
    rows[-1] = json.dumps(altered)
    other = d.opening(iter(rows), 83, 0)
    assert other.paths == trial.paths and not np.array_equal(other.grid, trial.grid)


def test_one_update_per_publication_and_reset_control(sequence):
    torch.set_num_threads(1)
    _, trial = sequence
    train, spec = m.setup([trial])
    chunk = train[0]
    batches = [b for b, _, _ in chunk]
    hidden = m.history(batches[-1], "current")
    assert not hidden.common[:, -8:].any() and batches[-1].common[:, -8:].any()
    assert m.history(batches[-1], "full", chunk[-1][2]).common.size(1) == hidden.common.size(1) + 24
    with pytest.raises(ValueError, match="receipts"):
        m.history(batches[-1], "full", chunk[0][2])
    for arm, mode in m.positions():
        torch.manual_seed(73)
        model = m.Forecast(arm, mode, spec)
        levels, cost = model.predict(batches)
        reset = model.predict(batches, reset=True)
        for y, z in zip((levels, cost), reset, strict=True):
            torch.testing.assert_close(y[:, :1], z[:, :1])
            assert torch.equal(y, z) == (mode in ("current", "recent"))
            k = trial.change + 1
            torch.testing.assert_close(y[0, :k], y[1, :k], rtol=2e-5, atol=2e-4)
        if mode in ("carry", "internal"):
            # No lookahead through the recurrent state.
            partial = model.predict(batches[:-1])
            torch.testing.assert_close(cost[:, :-1], partial[1])
            torch.testing.assert_close(levels[:, :-1], partial[0])
            # Changing the menu has no effect on future memory.
            other = [replace(batches[0], x=torch.zeros_like(batches[0].x)), *batches[1:]]
            changed = model.predict(other)
            assert not torch.equal(levels[:, 0], changed[0][:, 0])
            assert torch.equal(cost[:, 1:], changed[1][:, 1:])
        sum(model.objective(chunk)).backward()
        active = model.graph.gru if mode == "internal" else model.cell
        assert bool(active.weight_hh.grad.abs().sum() > 0) == (mode in ("internal", "carry"))
        assert all(t.grad.isfinite().all() for t in model.parameters() if t.grad is not None)


def test_error_uses_price_centering_and_common_choice(sequence):
    _, trial = sequence
    raw = d.physical([trial])
    forecast = raw["grid"][..., :24, :] * 0
    r.compress(raw, dict(test=forecast))
    origin = r.report(raw)
    assert (
        origin["policies"]["test"]["sections"]["all"]["loss"]
        == origin["policies"]["closed"]["sections"]["all"]["loss"]
    )
    shifted = copy.deepcopy(raw)
    forecast[..., d.J["value"]] += np.repeat(np.arange(8), 3)
    r.compress(shifted, dict(test=forecast))
    np.testing.assert_allclose(raw["mae"], shifted["mae"], atol=1e-9)
    shifted["price"][0, 0, 1, trial.change, 0] = 1
    with pytest.raises(AssertionError):
        r.validate(shifted)


def test_published_supplier_bounds():
    raw = r.r.arrays(OUT / "supplier.npz")
    doc = json.loads((OUT / "supplier.json").read_text())
    assert len(raw["methods"]) == 79 and len(doc["training"]) == 22
    assert doc["reference"]["publications"] == 768
    for k, v in r.report(raw).items():
        assert doc[k] == v
    for panel in doc["policies"].values():
        bound = panel["onset"]
        assert bound["loss"] == pytest.approx(bound["excess"] + bound["unavoidable"], abs=2e-7)
        assert bound["loss"] == pytest.approx(panel["sections"]["surprise"]["loss"])


@pytest.mark.skipif(not os.getenv("RUN_SUPPLIER_REPLAY"), reason="full native supplier replay")
@pytest.mark.parametrize("seed", [73, 79, 83])
def test_native_replay(seed):
    doc = json.loads((OUT / "supplier.json").read_text())
    cmd = [
        "dotnet",
        os.environ["ANTHROPOCENE_CAPITAL_PROBE"],
        "--supplier-sequence",
        str(seed),
        str(d.SIZES[seed]),
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        actual = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        assert proc.wait() == 0
    assert actual == doc["sha256"][str(seed)]
