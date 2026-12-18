"""Economic slot binding, recipient isolation and the measured effect of pooling."""

import copy
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from anthropocene_rl.three_graph import node_readout as m
from anthropocene_rl.three_graph import node_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_group_averaging_preserves_count_and_only_erases_distinctions_inside_families():
    u = m.blend(True)
    torch.testing.assert_close(m.blend(False), torch.eye(len(m.SLOTS)))
    torch.testing.assert_close(u.sum(1), torch.ones(len(u)))
    torch.testing.assert_close(u @ u, u)
    torch.testing.assert_close(u, u.T)
    for sites in m.POOLS:
        ids = [m.SLOTS.index(name) for name in sites]
        for j in ids:
            assert torch.where(u[j] > 0)[0].tolist() == ids
    for role in ("village", "animals", "ground", "weir", "trade"):
        q = m.SLOTS.index(role)
        assert u[q, q].item() == 1


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="native lab")
def test_graph_never_reads_the_flat_table_and_action_queries_are_independent():
    cmd = ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], "--transfer", "73", "1"]
    records = list(map(json.loads, subprocess.check_output(cmd).splitlines()))
    cube = m.t.decode(records)
    batches, spec, _ = m.prepare([cube], True)
    b, y, q = batches[0]
    assert (q.count[:, m.SLOTS.index("water")] == 1).all()
    assert (q.count[:, m.SLOTS.index("weir")] > 0).sum() == 8
    other = copy.deepcopy(records)
    for raw in other:
        for k in ("Entities", "Edges"):
            raw["view"][k].reverse()
    alt = m.t.decode(other)
    changed = m.t.build([alt], True, b.graph.registry, spec["columns"])
    v, _, layout = m.attach(changed, spec)[0]
    torch.testing.assert_close(q.flat, layout.flat)
    torch.testing.assert_close(q.count, layout.count)
    for arm in m.tr.p.ARMS:
        for where in m.LOCATIONS[arm]:
            torch.manual_seed(73)
            separate = m.Network(arm, where + "_separate", spec)
            torch.manual_seed(73)
            pooled = m.Network(arm, where + "_pooled", spec)
            for k, t in separate.named_parameters():
                assert torch.equal(t, pooled.get_parameter(k))
            with torch.no_grad():
                z = r.forecasts(separate, batches, intervention=True)
                shared, cost = pooled.predict(b, q)
                assert torch.equal(z["shared"], shared)
                assert torch.equal(z["postfit"], cost)
                assert not torch.equal(z["cost"], cost)
                torch.testing.assert_close(separate.predict(v, layout)[1], z["cost"])
                if arm == "graph":

                    def poison(t):
                        return torch.full_like(t, float("nan"))

                    safe = separate.predict(
                        replace(b, state=poison(b.state)), replace(q, flat=poison(q.flat))
                    )
                    assert torch.equal(safe[1], z["cost"])
                moved = b.x.clone()
                moved[1, :] += 1.0
                assert torch.equal(separate.predict(replace(b, x=moved), q)[1][2:], z["cost"][2:])
            sum(separate.objective(b, y, q)).backward()
            assert torch.count_nonzero(separate.measured.output.weight.grad)


@pytest.mark.parametrize("view", ["public", "band"])
def test_matched_crossover_and_full_harvest_labels_recompute(view):
    raw = r.r.arrays(OUT / f"nodes-{view}.npz")
    doc = json.loads((OUT / f"nodes-{view}.json").read_text())
    assert len(doc["training"]) == 20
    assert len(raw["cube_policies"]) == 50
    assert raw["cross_mixed"].shape == (50, 672, 3)
    for key, v in r.reports(raw, view, OUT).items():
        assert doc[key] == v
    for x in doc["paired"]["cube"].values():
        if "pooled" in x:
            assert x["pooled"]["roots"] == 48
