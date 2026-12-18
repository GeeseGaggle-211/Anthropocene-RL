"""Validate feature routes and the loss of changing economic connections."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

from anthropocene_rl.three_graph import landscape_controls as ctrl
from anthropocene_rl.three_graph import routing_probe as m
from anthropocene_rl.three_graph import routing_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_sparse_controls_are_degree_matched_and_order_independent():
    cols = [
        "technology/Irrigation/mastered",
        "technology/Dairying/mastered",
        "technology/Netmaking/mastered",
        "fields/irrigated",
        "animal/goat",
        "village/deficit",
        "arbitrary",
        "range/pasture/biomass",
        "grounds/food",
    ]
    names, a = m.adjacency(cols, "economic")
    assert "arbitrary" not in names
    assert a[:, names.index("village/deficit")].all()
    assert a[:, names.index("calendar/years")].all()
    _, b = m.adjacency(cols, "shuffled")
    assert not torch.equal(a, b)
    for axis in (0, 1):
        assert torch.equal(a.sum(axis), b.sum(axis))
    assert m.adjacency(cols, "dense")[1].all()
    for v in m.VARIANTS:
        first, left = m.adjacency(cols, v)
        second, right = m.adjacency(cols[::-1], v)
        assert torch.equal(left, right[:, [second.index(k) for k in first]])


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native lab")
def test_same_parameters_and_inputs_before_routing():
    cmd = ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], "--transfer", "73", "1"]
    rows = list(map(json.loads, subprocess.check_output(cmd, text=True).splitlines()))
    fit, spec, _ = m.prepared([m.t.decode(rows)], True)
    b, y, x = fit[0]
    summary = r.support(fit, spec)
    assert summary["dense"] > summary["active"] > summary["retained"]
    mb = m.Binder(spec, "economic")
    design = r.products(mb, b)
    original = ctrl.fit_ridge(design, r.p.center(y, b.owner, b.graph.size), b.owner)
    torch.testing.assert_close(r.ridge(mb, fit), original, atol=1e-5, rtol=1e-4)
    for arm in m.tr.p.ARMS:
        torch.manual_seed(73)
        base = m.Network(arm, "economic", spec)
        with torch.no_grad():
            a, direct = base.predict(b, x)
            forecast = r.forecasts(base, fit, perturb=True)
            assert torch.equal(forecast["shared"], a)
            assert torch.equal(forecast["cost"], direct)
            assert not torch.equal(forecast["postfit"], direct)
            # The engineered exposure features are supplied to earlier
            # probes. They are never read by this one.
            assert torch.equal(base.predict(b, x * float("nan"))[1], direct)
        for v in ("shuffled", "dense"):
            torch.manual_seed(73)
            model = m.Network(arm, v, spec)
            for k, q in model.named_parameters():
                assert torch.equal(q, base.get_parameter(k))
            shared, z = model.predict(b, x)
            assert torch.equal(a, shared)
            if v == "shuffled":
                assert torch.equal(z, forecast["postfit"])
        sum(base.objective(b, y, x)).backward()
        for f, row in zip(base.measured.read, base.measured.links, strict=True):
            assert not torch.count_nonzero(f[0].weight.grad[:, ~row])


@pytest.mark.parametrize("view", ["public", "band"])
def test_routing_from_published_numbers(view):
    raw = r.r.arrays(OUT / f"routing-{view}.npz")
    doc = json.loads((OUT / f"routing-{view}.json").read_text())
    assert len(raw["cube_policies"]) == 45
    assert len(doc["training"]) == 18
    for key, result in r.reports(raw, view, OUT).items():
        assert doc[key] == result
    for arm in r.p.ARMS:
        sizes = {
            entry["parameters"] for k, entry in doc["training"].items() if k.startswith(arm + "_")
        }
        assert len(sizes) == 1
        assert doc["economic_minus_control"]["cube"][arm]["postfit"]["roots"] == 48
        assert doc["economic_minus_control"]["frontier"][arm]["dense"]["roots"] == 224
