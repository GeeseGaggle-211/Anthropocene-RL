"""Guard price integrals, contexts, visibility and identity of competing orders."""

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import order_book_collect as c
from anthropocene_rl.three_graph import order_book_probe as b
from anthropocene_rl.three_graph import order_book_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_quantities_reverse_priority_and_earlier_jobs_consume_the_surplus():
    # Small rival must go first. Large rival can wait. The common earlier
    # job consumes the capacity for both. Following work has no effect.
    x = np.array([[0.25, -1], [0.25, -1], [0, 0], [1, -0.25], [1, -0.25], [0, 0]])
    truth = np.stack([np.maximum(0, -x), np.maximum(0, x)], 1)
    delta = np.stack([x, -x, np.tile(x[0], (6, 1)), x])
    delta[-1, 1] = x[3]
    data = dict(
        cases=np.zeros(6, int),
        panel=np.array(["Pangaea"]),
        focus=np.array(["Housing"]),
        rival=np.repeat("FishingTools", 6),
        scale=np.repeat("quantity", 6),
        extra=np.ones(6, int),
        magnitude=np.repeat([0, 1], 3),
        context=np.tile(c.CONTEXTS, 2),
        shared=np.ones(6, bool),
        crew=np.ones(6, bool),
        units=np.array([[1, 0.25]] * 3 + [[1, 4]] * 3),
        labor=np.array([[2, 1]] * 3 + [[2, 16]] * 3),
        truth=truth,
        delta=delta,
        policies=np.array(["oracle", "flipped", "fixed", "error"]),
    )
    doc = r.report(data)
    assert doc["tail"]["same"] == doc["lead"]["material"] == 2
    for k in ("oracle", "units"):
        assert doc["levels"]["all"]["mean"][k]["gap"] == 0
        assert doc["switches"]["0.05"]["mean"][k]["both"] == 1
    assert doc["switches"]["0.05"]["reversals"] == 2
    assert doc["switches"]["0.05"]["mean"]["equal"]["both"] == 0
    assert doc["tail"]["mean"]["error"]["harm"] > 0
    assert doc["lead"]["mean"]["oracle"]["detected"] == 1
    assert doc["lead"]["mean"]["fixed"]["detected"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        r.report(dict(data, context=np.repeat("bare", 6)))
    with pytest.raises(ValueError, match="physical"):
        r.report(dict(data, labor=np.zeros((6, 2))))


@pytest.fixture(scope="module")
def intervention():
    if not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"):
        pytest.skip("requires native lab")
    cmd = [
        "dotnet",
        os.environ["ANTHROPOCENE_CAPITAL_PROBE"],
        "--landscape-supplies",
        "73",
        "Pangaea",
        "7",
        "1",
    ]
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        root = json.loads(proc.stdout.readline())
        key = hashlib.sha256(f"dependency/v1/73/Pangaea/7/{root['owner']}".encode()).digest()
        case = c.c.script(c.c.Observation.decode(root["view"]), key, False)
        trial = c.books(root, case, 73, "Pangaea")
        print(json.dumps(trial["requests"]), file=proc.stdin, flush=True)
        result = json.loads(proc.stdout.readline())
        assert proc.wait() == 0
    ref = dict(root, native=result["native"])
    return ref, dict(
        trial, **result, owner=root["owner"], t=7, view_hash=c.c.signature(root["view"])
    )


def test_full_actor_and_outcome_blind_prefix(intervention):
    ref, raw = intervention
    full, short = [b.bind(ref, raw, "Pangaea", k) for k in b.MODES]
    assert len(full.triplets) == 12
    assert full.flat == short.flat and full.links == short.links
    assert torch.equal(full.y, short.y)
    for group in raw["slots"]:
        for row in group["order"]:
            for i, j in zip(*row[:2], strict=True):
                assert short.features[i] == short.features[j]
                assert short.rivals[i] == short.rivals[j]
    changed = copy.deepcopy(raw)
    changed["labels"][0]["food"] += 100
    alt = b.bind(ref, changed, "Pangaea", "full")
    assert alt.features == full.features and alt.rivals == full.rivals
    assert not torch.equal(alt.y, full.y)
    fit, spec, _ = b.dual.setup([full])
    block, y = fit[0]
    predictions = {}
    for arm, v in b.dual.VARIANTS:
        torch.manual_seed(73)
        model = b.dual.Network(arm, v, spec)
        sum(model.objective(block, y)).backward()
        assert model.resource[0].weight.grad.isfinite().all()
        predictions[arm] = model.predict(block)[1].detach()
    doc = r.report(r.capture([full], predictions))
    assert doc["levels"]["all"]["n"] == 12


def test_intervention_changes_exactly_what_it_claims(intervention):
    _, raw = intervention
    for mode in ("controls", "extra", "position", "size"):
        # The generator shares immutable work entries in memory. Corrupt
        # just one request as it would appear in the serialized archive.
        bad = json.loads(json.dumps(raw))
        k = bad["slots"][0]["order"][0]
        body = c.owner_plan(bad["requests"][k[1][1]], bad["camp"])
        if mode == "controls":
            body["Idle"] += 1
        if mode == "extra":
            body["Work"][-1]["Quantity"] += 1
        if mode == "position":
            k[0].reverse()
        if mode == "size":
            i = k[0][0]
            c.owner_plan(bad["requests"][i], bad["camp"])["Work"][-2]["Quantity"] *= 2
        with pytest.raises(ValueError):
            b.check(bad)


def test_published_price_and_sensitivity_tables():
    raw = r.r.arrays(OUT / "order-book.npz")
    doc = json.loads((OUT / "order-book.json").read_text())
    assert len(doc["training"]) == 12 and len(doc["sha256"]) == 7
    for k, v in r.report(raw).items():
        assert doc[k] == v
    assert set(raw["panel"]) == set(c.c.ld.SHAPES)
    assert raw["extra"].max() > 2
    for mode in b.MODES:
        for arm, v in b.dual.VARIANTS:
            for seed in b.p.d.TRAINING:
                assert f"{mode}_{arm}_cost_{seed}" in raw["policies"]
                assert f"frozen_{arm}_{v}_cost_{seed}" in raw["policies"]
