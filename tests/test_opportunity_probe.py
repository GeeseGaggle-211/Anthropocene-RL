"""Replay opportunity readouts, question hidden prices, and verify model boundaries."""

import copy
import hashlib
import json
import os
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import history_probe as old
from anthropocene_rl.three_graph import opportunity_data as data
from anthropocene_rl.three_graph import opportunity_probe as net
from anthropocene_rl.three_graph import opportunity_readout as controlled
from anthropocene_rl.three_graph import opportunity_report as report
from anthropocene_rl.three_graph import skill_pairs

ROOT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder"
OUT = ROOT / "opportunity"
PROBE = os.environ.get("ANTHROPOCENE_CAPITAL_PROBE")


def test_structured_margins_recover_all_published_metrics():
    y = old.targets([json.loads(x) for x in (ROOT / "history.jsonl").read_text().splitlines()])
    forecast = {
        k: controlled.contrasts(torch.from_numpy(x))
        for k, x in report.arrays(ROOT / "history.npz").items()
    }
    records = report.arrays(ROOT / "opportunity-readout.npz")
    for k, x in records.items():
        if not k.endswith("_food"):
            continue
        name = k[:-5]
        y0, y1 = forecast[name] = torch.from_numpy(x), torch.from_numpy(records[name + "_trade"])
        assert not y0[:, :, 0, :].count_nonzero() and not y1[:, :, :, 0, :].count_nonzero()
        for z in (y0, y1):
            torch.testing.assert_close(z[::6, :3], z[3::6, :3], atol=1.0e-5, rtol=1.0e-5)
    assert controlled.summary(y, forecast) == json.loads(
        (ROOT / "opportunity-readout.json").read_text()
    )


def test_fixed_budget_random_control_and_changing_menu_weights():
    sample = [100.0, 0.0, 5.0, 10.0, 19.0]
    for k in range(1, len(sample) + 1):
        difference = np.mean([max(sample) - max(s) for s in combinations(sample, k)])
        assert report.chance_gap(sample, k) == pytest.approx(difference)
    owner = torch.tensor([0, 0, 0, 1, 1])
    amounts = torch.tensor([[2.0, 4.0], [9.0, 1.0], [8.0, 0.0], [10.0, -1.0], [2.0, 1.0]])
    constants = torch.tensor([[100.0, 15.0], [-60.0, 2.0]])
    torch.testing.assert_close(
        net.center(amounts, owner, 2), net.center(amounts + constants[owner], owner, 2)
    )
    torch.testing.assert_close(
        torch.zeros(2).index_add_(0, owner, net.loss_weight(owner, 2)), torch.full((2,), 0.5)
    )


@pytest.mark.parametrize("panel", list(data.PARTITIONS))
def test_irregular_decisions_recover_scores_and_supplier_bounds(panel):
    record = report.arrays(OUT / f"{panel}.npz")
    published = json.loads((OUT / f"{panel}.json").read_text())
    n = record["sizes"]
    assert len(n) == data.PARTITIONS[panel] and n.sum() == len(record["truth"])
    assert np.all(n > 12)
    split = np.cumsum(n)[:-1]
    roots = np.split(record["truth"].astype(float), split)
    alternatives = np.split(record["opposite"].astype(float), np.cumsum(n[::4])[:-1])
    blind = [report.blind(a, b) for a, b in zip(roots[::4], alternatives, strict=True)]
    assert published["paired_supplier"] == {
        k: report.summarize(np.array([b[k] for b in blind])) for k in blind[0]
    }
    assert published["paired_supplier"]["import_floor"] > 0
    j = list(record["keys"]).index("mixed")
    h = list(record["keys"]).index("top3")
    indices = record["picks"]
    assert (indices >= 12).all() and (indices < n[None, :, None]).all()
    assert (np.diff(np.sort(indices, axis=2), axis=2) > 0).all()
    scores = record["scores"]
    assert scores.shape[:2] == indices.shape[:2]
    for i, y in enumerate(roots):
        f = y[:, 0]
        values = f[indices[:, i]]
        np.testing.assert_allclose(f[12:].max() - values[:, 0], scores[:, i, j], atol=2.0e-5)
        np.testing.assert_allclose(f[12:].max() - values.max(1), scores[:, i, h], atol=2.0e-5)
    for name, x in report.pool_seeds(dict(zip(record["policies"], scores, strict=True))).items():
        assert report.summarize(x[:, j]) == pytest.approx(
            published["mean"][name]["mixed"], abs=2.0e-5
        )
    assert published["direct"]["native_received"] == 0
    coverage = json.loads((OUT / "manifest.json").read_text())["panels"][panel]
    assert coverage["actions"] == int(n.sum()) and coverage["hidden_pairs"] == len(alternatives)
    for key in ("traction", "purchase", "sold", "expedition", "WeirConstruction", "FishingTools"):
        assert coverage["positive/" + key] > 0


def test_matched_skills_and_negative_controls():
    raw = report.arrays(OUT / "skills.npz")
    assert tuple(raw["fields"]) == net.MEASURES
    published = json.loads((OUT / "skills.json").read_text())
    published.pop("sha256")
    assert skill_pairs.report(raw) == published
    for name, _, _, _ in skill_pairs.pairs():
        row = published["pairs"][name]
        assert (row["nonzero"] == 0) == ("without" in name)
    # An additive shift at each state leaves difference-in-differences unchanged.
    truth = raw["truth"][..., 0].astype(float)
    raw.update(
        policies=np.array(["perfect"]), local=(truth + np.arange(23)[None, :, None, None])[None]
    )
    scores = skill_pairs.report(raw)
    assert all(z["mae"]["perfect"] == 0 for z in scores["pairs"].values())


@pytest.fixture(scope="module")
def native_cases():
    if not PROBE:
        pytest.skip("native lab executable needed")
    raw = subprocess.check_output(["dotnet", PROBE, "--opportunity", "83", "mix", "4"])
    return [json.loads(s) for s in raw.splitlines()]


def test_hidden_receipts_and_reordered_catalog(native_cases):
    a = native_cases[0]
    ref = data.decode(a)
    b = copy.deepcopy(a)
    for key in ("native", "change", "opposite", "index"):
        b.pop(key)
    b["view"]["Candidates"].reverse()
    b["view"]["Entities"].reverse()
    b["view"]["Edges"].reverse()
    length = len(b["view"]["Candidates"])
    for act in b["branches"]:
        act.pop("y")
        act["tokens"].reverse()
        for token in act["tokens"]:
            token["address"] = length - 1 - token["address"]
    other = data.decode(b, labelled=False)
    assert ref.x == other.x and ref.links == other.links and ref.view == other.view
    assert ref.public == other.public and ref.common == other.common
    b["branches"][0]["tokens"][0]["address"] = -1
    with pytest.raises(ValueError, match="out-of-range"):
        data.decode(b, labelled=False)


@pytest.mark.parametrize("arm", net.ARMS)
def test_detachment_and_independent_candidate_evaluation(native_cases, arm):
    batch, _, spec = net.setup([data.decode(a) for a in native_cases])
    b, y = batch[0]
    model = net.Forecast(arm, spec)
    _, aux = model.objective(b, y, True)
    aux.backward()
    assert not any(
        z.grad is not None for n, z in model.named_parameters() if not n.startswith("cost.")
    )
    assert any(z.grad is not None for z in model.cost.parameters())
    model.zero_grad(set_to_none=True)
    _, aux = model.objective(b, y, False)
    aux.backward()
    assert model.state[0].weight.grad.abs().sum() > 0
    assert model.shared[0].weight.grad is None
    if model.graph is not None:
        assert model.graph.policy[-1].weight.grad.abs().sum() > 0
    a = native_cases[0]
    one = dict(a, branches=a["branches"][1:2])
    predictions = []
    with torch.no_grad():
        for sample in [a, one]:
            x = report.blocks([data.decode(sample, labelled=False)], spec)[0]
            predictions.append(model.predict(x))
    for full, single in zip(*predictions, strict=True):
        torch.testing.assert_close(full[1], single[0], atol=2.0e-4, rtol=2.0e-5)


@pytest.mark.skipif(not os.getenv("RUN_OPPORTUNITY_REPLAY"), reason="long native replay")
def test_reproduce_native_irregular_stream(tmp_path):
    manifest = json.loads((OUT / "manifest.json").read_text())
    path = tmp_path / "83-mix.jsonl"
    with path.open("wb") as f:
        subprocess.run(["dotnet", PROBE, "--opportunity", "83", "mix", "224"], stdout=f, check=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"][path.name]
