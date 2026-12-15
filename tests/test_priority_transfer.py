"""Controlled changes to one public work order, with and without early inputs."""

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.decision_interface import Observation
from anthropocene_rl.three_graph import displacement_probe as dual
from anthropocene_rl.three_graph import displacement_report as valuation
from anthropocene_rl.three_graph import priority_probe as p
from anthropocene_rl.three_graph import priority_transfer as t

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_scoring_preserves_ties_and_cost_direction():
    y = np.array([1.0, 0.0, -0.5, -0.01])
    for side in (1, -1):
        z = t.curve(y, y, side)
        assert z[:2] == [0.0, 0.0]
        assert z[2:6] == [1.0, 1.0, 1.0, 1.0]
    assert t.curve(y, np.zeros_like(y), 1)[5] == 0.5
    state = np.zeros((1, 3, len(t.RETAIN)))
    state[0, :, 0] = [0.0, 0.5, 1.0]
    assert t.choice(state, np.zeros((1, 3)))[0] == 0.5


@pytest.fixture(scope="module")
def triplet():
    if not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"):
        pytest.skip("requires native lab")
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    cmd = ["dotnet", probe, "--landscape-supplies", "73", "Pangaea", "7", "1"]
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        root = json.loads(proc.stdout.readline())
        v = Observation.decode(root["view"])
        key = hashlib.sha256(f"dependency/v1/73/Pangaea/7/{root['owner']}".encode()).digest()
        trial = p.c.script(v, key, True)
        print(json.dumps(trial["requests"]), file=proc.stdin, flush=True)
        result = json.loads(proc.stdout.readline())
        assert proc.wait() == 0
    ref = dict(root, native=result["native"])
    raw = dict(**trial, **result, owner=root["owner"], t=7, view_hash=p.p.signature(root["view"]))
    return ref, raw


def test_native_triplets_are_blind_to_outcomes_and_keep_every_other_order_fixed(triplet):
    ref, raw = triplet
    row = p.bind(ref, raw, "Pangaea")
    assert set(k for _, _, ids in row.triplets for k in ids) == set(range(len(row.y)))
    assert any("+" in label for label, _, _ in row.triplets)
    modified = copy.deepcopy(raw)
    modified["labels"][0]["food"] += 100
    altered = p.bind(ref, modified, "Pangaea")
    assert altered.features == row.features and not torch.equal(altered.y, row.y)
    corrupted = copy.deepcopy(raw)
    corrupted["requests"][0]["plans"][0]["Idle"] += 1
    with pytest.raises(ValueError, match="other controls changed"):
        p.check(corrupted)
    batches, spec, _ = p.setup([row])
    b, y = batches[0]
    scores = t.baselines(batches, spec, [b], trees=False)
    assert set(scores) >= {"mean", "nearest", "ridge", "interaction", "linked_ridge"}
    for ids in b.triplets:
        base = b.features[b.row_id == ids[0]]
        for k in ids[1:]:
            z = b.features[b.row_id == k]
            torch.testing.assert_close(base[:, : -p.ORDERED], z[:, : -p.ORDERED], rtol=0, atol=0)
    for arm in p.net.base.ARMS:
        for variant in ("unordered", "ordered"):
            torch.manual_seed(73)
            model = p.Network(arm, variant, spec)
            a, m = model.objective(b, y)
            assert torch.isfinite(a + m)
            (a + m).backward()
            weight = model.resource[0].weight.grad[:, -p.ORDERED :]
            assert (weight.abs().sum().item() > 0) == (variant == "ordered")


def test_published_work_order_experiment_recomputes_from_numeric_archive():
    raw = t.r.arrays(OUT / "dependency.npz")
    doc = json.loads((OUT / "dependency.json").read_text())
    assert set(raw["panel"]) == set(p.ld.SHAPES)
    assert len(raw["policies"]) == 9 + 2 * len(p.VARIANTS) * 2
    for key, value in t.report(raw).items():
        assert value == doc[key]
    assert doc["groups"]["two"]["triplets"] > 0
    assert doc["groups"]["herding_and_fishing"]["decisions"] == 24
    bad = raw["action"].copy()
    bad[0, 1] = bad[0, 0]
    with pytest.raises(ValueError, match="incomplete"):
        t.audit(dict(raw, action=bad))


def test_a_value_change_is_distinct_from_maximizing_fill():
    # There is a genuine tradeoff in the first triple. The second has a
    # dominant option. Reversing all scores will fail only the targeting test.
    y = np.asarray([[[0.0, 1.0], [1.0, 0.0], [0.2, 0.2]], [[0.0, 0.0], [1.0, 1.0], [0.1, 0.4]]])
    z = np.stack([y, np.zeros_like(y), -y])
    names = ["ideal", "indifferent", "reversed"]
    changes = valuation.sensitivity(y, z, names, np.array([1, 1]))
    assert changes["changes"] == changes["distinct"] == changes["conflicts"] == 1
    assert changes["mean"]["ideal"]["both"] == 1
    assert changes["mean"]["indifferent"]["both"] == pytest.approx(1 / 9)
    assert changes["mean"]["reversed"]["both"] == 0
    for w in (np.array([[1 / 3], [0.25]]), *valuation.WEIGHTS.values()):
        result = valuation.measure(y, z, names, w)
        assert result["mean"]["ideal"]["gap"] == 0
        assert result["mean"]["reversed"]["gap"] > 0


def test_one_resource_projection_shared_across_competitors(triplet):
    ref, raw = triplet
    row = dual.bind(ref, raw, "Pangaea")
    modified = copy.deepcopy(raw)
    modified["labels"][0]["food"] += 100
    changed = dual.bind(ref, modified, "Pangaea")
    assert row.rivals == changed.rivals and not torch.equal(row.y, changed.y)
    groups, spec, _ = dual.setup([row])
    b, y = groups[0]
    assert set(torch.bincount(b.proposal).tolist()) == {1, 2}
    assert "individual_ridge" in valuation.simple(groups, spec, [b], trees=False)
    for arm in p.net.base.ARMS:
        torch.manual_seed(73)
        plain = p.Network(arm, "ordered", spec)
        torch.manual_seed(73)
        net = dual.Network(arm, "individual", spec)
        assert set(plain.state_dict()) == set(net.state_dict())
        for k, v in net.state_dict().items():
            assert torch.equal(v, plain.state_dict()[k])
        net.copy_target = True
        estimated = net(b)
        for v, u in zip(plain(b), estimated, strict=True):
            assert torch.equal(v, u)
        net.copy_target = False
        b.inputs.requires_grad_(True)
        separate = net(b)
        for v, u in zip(estimated, separate, strict=True):
            assert torch.equal(v[:, :-1], u[:, :-1])
            assert not torch.equal(v[:, -1], u[:, -1])
        b.inputs.grad = None
        sum(net.objective(b, y)).backward()
        assert b.inputs.grad.abs().sum() > 0
        assert net.resource[0].weight.grad.abs().sum() > 0
        # Reversing the input edge enumeration leaves the output unchanged.
        after = copy.copy(b)
        after.job = b.job.flip(0)
        after.inputs = b.inputs.flip(0)
        for v, u in zip(net(after), separate, strict=True):
            torch.testing.assert_close(v, u)


def test_displaced_work_archive():
    source = OUT / "dependency.npz"
    baseline = t.r.arrays(source)
    estimates = t.r.arrays(OUT / "displacement.npz")
    doc = json.loads((OUT / "displacement.json").read_text())
    assert doc["source"] == valuation.checksum(source)
    assert len(doc["training"]) == 6 and len(estimates["policies"]) == 28
    assert valuation.report(baseline, estimates) == doc["results"]
    original = json.loads((OUT / "dependency.json").read_text())["groups"]["all"]
    target = doc["results"]["all"]["weights"]["target"]["mean"]
    for name, vals in original["selected"].items():
        assert vals["loss"] == target[name]["gap"]
        assert vals["rival_fill"] == target[name]["rivals"]
    bad = dict(estimates, forecasts=estimates["forecasts"].copy())
    bad["forecasts"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid method"):
        valuation.predictions(baseline, bad)


def test_priority_crossings_and_exact_uniform_integration():
    from anthropocene_rl.three_graph import priority_switch as s

    # Forward gains (1-w) and costs w. Choosing the wrong side for
    # half the domain loses a triangle of base .5 and height 1.
    y = np.array([[1.0, -1.0], [0.0, 0.0]])
    z = np.stack([y, np.ones_like(y), -y, np.zeros_like(y)])
    gap, wrong = s.pair_integral(y, z)
    np.testing.assert_array_equal(gap[:, 0], [0, 0.25, 0.5, 0.25])
    np.testing.assert_array_equal(wrong[:, 0], [0, 0.5, 1, 0.5])
    assert not (gap[:, 1].any() or wrong[:, 1].any())
    np.testing.assert_allclose(s.cutoff(np.array([[0.0625, -1]])), 1 / 17)


def test_price_switch_archive():
    from anthropocene_rl.three_graph import priority_switch as s

    doc = json.loads((OUT / "priority-switch.json").read_text())
    past = t.r.arrays(OUT / "dependency.npz")
    current = t.r.arrays(OUT / "displacement.npz")
    years = t.r.arrays(OUT / "priority-switch.npz")["years"]
    for k, digest in doc["sources"].items():
        assert s.checksum(OUT / f"{k}.npz") == digest
    for k, value in s.report(past, current, years).items():
        assert doc[k] == value
    assert doc["extreme_naive"] <= doc["extreme_switch"] == 297
    assert doc["groups"]["all"]["count"] == 390
    wrong = years.copy()
    wrong[0, 0] = 0
    with pytest.raises(ValueError, match="public job"):
        s.report(past, current, wrong)
    i = doc["example"]
    key = past["focus"][past["cases"][i]]
    for j, k in enumerate(past["slots"]):
        x = next(v for v in doc["funding"][k] if v["Good"] == key)
        amount = (x["Output"] - x["ExportOutput"]) / x["Requested"]
        assert past["truth"][past["action"][i, j], 0] == pytest.approx(amount)
