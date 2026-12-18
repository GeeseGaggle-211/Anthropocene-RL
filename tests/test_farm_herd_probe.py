"""Check frozen matched contrasts and native observation aliasing without fitting."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

from anthropocene_rl.three_graph.farm_herd_probe import (
    PLANS,
    POP,
    SLOTS,
    TEST,
    TRAIN,
    Scorer,
    batch,
    contrasts,
    pairs,
    read,
    summarize,
)
from anthropocene_rl.three_graph.graph import Registry

DATA = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder"


def evidence(suffix=""):
    return [json.loads(s) for s in (DATA / f"farm-herd{suffix}.jsonl").read_text().splitlines()]


def test_reconstruct_contrasts():
    r = evidence()
    report = json.loads((DATA / "farm-herd.json").read_text())
    assert tuple(report["plans"]) == PLANS
    assert len(r) == 80 and TEST not in TRAIN
    assert {row["q"] for row in r} == {0.28, 0.4, 0.45}
    assert sum(row["q"] == 0.4 for row in r) == 40
    for row in r:
        assert len(row["branches"]) == 8
        for i, b in enumerate(row["branches"]):
            assert len(b) == 3 and b[0]["n"] == POP
            assert sum(t["food"] for t in b) == pytest.approx(row["food"][i])
            assert all(t["n"] >= 113 + row["extra"] for t in b)
            assert all(t["food"] == pytest.approx(t["crop"] + t["animal"]) for t in b)
            assert b[0]["forage"] == 0
            if i < 4:
                assert all(t["forage"] == 0 for t in b)
        assert row["branches"][3][0] == row["branches"][4][0] == row["branches"][5][0]
        assert row["branches"][0][0] == row["branches"][6][0] == row["branches"][7][0]
    assert summarize(r) == report["food_per_initial_resident"]


def test_comparison_ignores_common_offsets_and_site_labels():
    x = torch.tensor([[0, 3, 4, 5, 7, 12, 4, 6]])
    y = x[:, [0, 1, 2, 3, 5, 4, 7, 6]] + 50
    a = contrasts(x, torch.tensor([1]))
    assert a["interaction"].item() == 3
    assert a == contrasts(y, torch.tensor([0]))
    assert pairs(x).shape == (1, 28)
    assert torch.equal(pairs(x), pairs(x + 7))


def test_crossover_and_indistinguishable_views():
    sweep = evidence("-sweep")
    assert sweep[0]["branches"] == evidence()[23]["branches"]
    by_land = {r["land"]: r for r in sweep}
    assert all(r["extra"] == 12 and r["animals"] == 32 and r["lush"] == 1 for r in sweep)
    assert by_land[245]["food"][5] > by_land[245]["food"][2]
    assert by_land[300]["food"][5] < by_land[300]["food"][2]
    # Batched float32 attention can differ by a few ulps across row positions.
    for name, values in by_land[245]["scores"].items():
        assert values == pytest.approx(by_land[300]["scores"][name], abs=1e-5)


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="native lab unavailable")
def test_native_sweep(tmp_path):
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    raw = subprocess.check_output(["dotnet", probe, "--farm-sweep"])
    (tmp_path / "sweep.jsonl").write_bytes(raw)
    rows = read(tmp_path, "sweep")
    assert [r.trace["branches"] for r in rows] == [r["branches"] for r in evidence("-sweep")]
    assert rows[6].view == rows[8].view
    assert rows[0].view == rows[1].view
    registry = Registry.fit([rows[0].view])
    b = batch(rows[:2], registry)
    assert b[2].shape == (2, 8, SLOTS)
    assert b[2].count_nonzero(dim=2).max() == 2
    assert torch.allclose(b[3][:, :, :3].sum(2), torch.full((2, 8), 1.2))
    # Distinct physical receipts cannot change predictions from identical public inputs.
    with torch.no_grad():
        for arm in ("graph", "flat", "combined"):
            model = Scorer(arm, registry, b[-1].shape[-1])
            y = model(b)
            torch.testing.assert_close(y[0], y[1])
