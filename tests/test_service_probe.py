"""Public service inputs and paid upkeep versus observed demographic outcomes."""

import copy
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.decision_interface import Observation
from anthropocene_rl.three_graph import continuity_probe as live
from anthropocene_rl.three_graph import service_probe as p
from anthropocene_rl.three_graph import service_report as r
from anthropocene_rl.three_graph import service_returns as sr

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_signed_workforce_changes_conserve_labor():
    jobs = {"Steward": 7, "Farmer": 52, "Weaver": 41}
    for mode, expected in zip((*p.c.STAFF, *p.c.MORE), (7, 0, 13, 4, 10), strict=True):
        target = p.c.update(jobs, mode, 100)
        assert target.get("Steward", 0) == expected
        assert sum(target.values()) == 100 and target["Weaver"] == 41
    assert p.c.update({"Steward": 1, "Farmer": 1, "Weaver": 98}, "add", 100) == {
        "Steward": 2,
        "Weaver": 98,
    }


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native lab")
def test_public_orders_outlook_masks_and_demography():
    cmd = [
        "dotnet",
        os.environ["ANTHROPOCENE_CAPITAL_PROBE"],
        "--landscape-services",
        "73",
        "Pangaea",
        "7",
        "1",
    ]
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        ref = json.loads(proc.stdout.readline())
        v = Observation.decode(ref["view"])
        prior = p.c.lc.proposals(v, 83, ref["t"], ref["owner"])
        ref["requests"] = prior
        qs, slots = p.c.prepare(ref, 83, "Pangaea")
        assert qs[: len(prior)] == prior and set(slots) == set(p.SLOTS)
        print(json.dumps(qs), file=proc.stdin, flush=True)
        var = json.loads(proc.stdout.readline())
        assert proc.wait() == 0
    ref.update(native=var["native"], labels=var["labels"][: len(prior)])
    var.update(owner=ref["owner"], t=ref["t"], hash=p.c.signature(qs), choices=slots)
    row = p.bind(ref, var, 83, "Pangaea")
    assert any(row.guidance)
    assert len(row.y) == len(qs)
    for k in p.SLOTS:
        q = qs[slots[k]]
        base = qs[slots["keep-3"]]
        assert (q["orders"], q["hunts"]) == (base["orders"], base["hunts"])
        for plan, old in zip(q["plans"], base["plans"], strict=True):
            assert plan["Intent"]["Labor"] == old["Intent"]["Labor"]
            assert sum(a["Population"] for a in plan["Intent"]["Assignments"]) == sum(
                a["Population"] for a in old["Intent"]["Assignments"]
            )
            if k == "empty":
                assert not plan["Work"]
            elif k.endswith("-0"):
                assert not any(o["Good"] in p.c.MAINTENANCE for o in plan["Work"])
    changed = copy.deepcopy(var)
    changed["observations"][-1]["deaths"] += 1
    with pytest.raises(ValueError, match="unreconciled"):
        p.bind(ref, changed, 83, "Pangaea")
    changed["observations"][-1]["births"] += 1
    altered = p.bind(ref, changed, 83, "Pangaea")
    assert not torch.equal(row.y, altered.y)
    assert altered.services == row.services and altered.estimates == row.estimates
    assert altered.flat == row.flat and altered.public == row.public

    def revised(response):
        gen = torch.Generator().manual_seed(73)

        def describe(v, qs, bands):
            return sr.features(v, qs, bands, gen)

        return p.bind(ref, response, 83, "Pangaea", summarize=describe)

    expanded = revised(var)
    assert expanded.estimates == revised(changed).estimates
    assert expanded.services == row.services
    all_channels = p.setup([expanded])
    for source in sr.SOURCES:
        ((b, y),), local_spec, _ = sr.dedicated(all_channels, source)
        assert torch.isfinite(b.estimates).all()
        assert b.estimates.shape == (len(qs), sr.WIDTH)
        assert torch.equal(y, row.y)
        if source == "both":
            assert torch.equal(b.estimates, torch.tensor(row.estimates))
        for arm in p.net.base.ARMS:
            policy = p.Network(arm, "both", local_spec)
            assert all(torch.isfinite(loss) for loss in policy.objective(b, y))
    fit, spec, _ = p.setup([row])
    b, _ = fit[0]
    query = live.menu(v, "Pangaea", ref["t"], ref["owner"])
    assert query == (qs, slots, len(prior))
    current = live.inputs([v], [query], spec, p.d.Registry(spec["names"]))
    for field in ("services", "x", "state", "common", "owner"):
        assert torch.equal(getattr(current, field), getattr(b, field))
    estimates = replace(b, estimates=b.estimates * float("nan"))
    flows = replace(b, services=b.services * float("nan"))
    for arm in p.net.base.ARMS:
        for view in p.VIEWS:
            model = p.Network(arm, view, spec).eval()
            with torch.no_grad():
                y = model.predict(b)[1]
                assert y.shape == row.y.shape and y.isfinite().all()
                if view in ("plain", "outlook"):
                    assert torch.equal(y, model.predict(flows)[1])
                if view in ("plain", "services"):
                    assert torch.equal(y, model.predict(estimates)[1])
                    assert torch.equal(y, model.predict(current)[1])
    raw = r.pack([row], {"example": y})
    np.testing.assert_array_equal(r.audit(raw), [0])
    raw["truth"][0, 0] += 1
    with pytest.raises(ValueError, match="unreconciled"):
        r.audit(raw)


def test_service_results_recomputed_with_original_proposal_union():
    raw = r.r.arrays(OUT / "services.npz")
    summary = json.loads((OUT / "services.json").read_text())
    assert len(summary["training"]) == 24
    assert (len(raw["sizes"]), int(raw["n"].sum())) == (240, 224797)
    result = r.report(raw, r.r.arrays(OUT / "proposals.npz"))
    for key, record in result.items():
        assert summary[key] == record
    starts = raw["sizes"].cumsum() - raw["sizes"]
    keep, withdraw = (
        starts + raw["scripts"][:, p.SLOTS.index(k)] for k in ("keep-3", "withdraw-3")
    )
    np.testing.assert_array_equal(raw["truth"][keep, 1], raw["truth"][withdraw, 1])
    first = result["per_person"]["select"]
    ties = first["best_food"]
    assert ties["multiple"] == 112 and ties["different"] == 75
    assert ties["low"] <= ties["uniform"] <= ties["high"] <= first["best"]["first_people"]
    for i, k in enumerate(raw["policies"]):
        chosen = raw["truth"][starts + raw["picks"][i, :, 1], 0].astype(float)
        got = np.average(chosen, weights=raw["n"])
        assert first["individual"][k]["at_food_first_people"] == pytest.approx(got)
