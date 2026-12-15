"""Direct workforce prior, physical score separation and exact pre-rounding supervision."""

import copy
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import anchored_collect as c
from anthropocene_rl.three_graph import anchored_play as play
from anthropocene_rl.three_graph import anchored_probe as p
from anthropocene_rl.three_graph import anchored_report as report

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_empty_professions_remain_available():
    q = {"Gatherer": 0, "Steward": 2, "Farmer": 100, "Fisher": 0}
    initial = c.locations(q)
    assert np.isfinite(list(initial.values())).all()
    assert initial["Fisher"] == initial["Gatherer"] == 0
    assert c.locations(q, "Fisher")["Fisher"] > 0
    assert c.locations(q, "Fisher")["Farmer"] == initial["Farmer"]
    assert c.locations(q, "Gatherer")["Farmer"] < initial["Farmer"]


def test_tie_breaks_use_only_a_second_forecast():
    labels = np.array([[4], [3], [1], [2]])
    z = np.array([[[1, 0], [1, 5], [1, 9], [2, 0]]])
    picked = report.select(labels, z, np.array([2, 2]))
    np.testing.assert_array_equal(picked.ravel(), [3, 2])
    tied = report.select(labels, np.ones_like(z), np.array([2, 2]))
    np.testing.assert_array_equal(tied.ravel(), [3.5, 1.5])
    raw = dict(
        index=[0, 1, 2, 3],
        t=10,
        owner=4,
        labels=[dict(firstPeople=a, firstFood=b) for a, b in z[0]],
    )
    assert p.winner(raw, 73, "Pangaea") == 3
    raw["labels"][3]["firstPeople"] = 1
    assert p.winner(raw, 73, "Pangaea") == 2


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="native map")
def test_previous_plan_is_only_a_public_location_with_exact_draw_replay():
    cmd = [
        "dotnet",
        os.environ["ANTHROPOCENE_CAPITAL_PROBE"],
        "--landscape-audit",
        "73",
        "Pangaea",
        "7",
        "1",
    ]
    with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        row = json.loads(proc.stdout.readline())
        menu = c.propose(row, 73, "Pangaea")
        print(json.dumps(menu["requests"]), file=proc.stdin, flush=True)
        result = json.loads(proc.stdout.readline())
        assert proc.wait() == 0
    raw = dict(**row, **menu, **result)
    v = c.Observation.decode(row["view"])
    g = c.lc.pack([v], c.lc.Registry.fit([v]))
    neutral = c.logits(v, anchored=False)
    previous = c.logits(v)
    assign = [i for i, z in enumerate(v.candidates) if z.family == "assign"]
    assert assign and (neutral != previous).any()
    same = neutral.clone()
    same[assign, 1] = previous[assign, 1]
    assert torch.equal(same, previous)
    changed = copy.deepcopy(raw)
    for y in changed["labels"]:
        y["firstPeople"] += 1
    assert c.propose(changed, 73, "Pangaea") == menu
    label = p.teacher(v, 73, "Pangaea", raw)
    for i in range(len(c.PROFILES)):
        proposal, target = c.draw(v, g, 73, "Pangaea", raw, i)
        assert c.pc.signature(proposal) == c.pc.signature(menu["requests"][menu["index"][i]])
        for offsets in (neutral, previous):
            other, likelihood, _ = c.a.sample(v, g, 0, offsets, b"", target)
            assert torch.isfinite(likelihood) and other == proposal
    sample = p.ld.decode(raw)
    batches, spec, _ = p.net.specification([sample])
    b, y = batches[0]
    for arch in p.a.base.ARMS:
        for variant in p.VARIANTS:
            torch.manual_seed(73)
            model = p.actor(arch, variant, spec)
            losses = model.losses(b, y, neutral if variant == "neutral" else previous, [label])
            sum(losses).backward()
            assert all(q.grad is None or q.grad.isfinite().all() for q in model.parameters())
            with torch.no_grad():
                fresh = list(play.draw(b, f"{arch}_{variant}_73", model, [b"novel"]))
                assert len(fresh) == 1 and fresh[0][1]["draws"] > 0
    prior = play.Frozen(Path("."), ["direct-previous-73"])
    sent, _ = prior.decide("direct-previous-73", {row["owner"]: v}, "Pangaea", 7)
    assert (
        sent[row["owner"]]
        == c.a.sample(v, g, 0, previous, c.a.key("Pangaea", 7, row["owner"], 73))[0]
    )


def test_published_direct_orders():
    raw = report.r.arrays(OUT / "anchored.npz")
    old = report.r.arrays(OUT / "proposals.npz")
    services = report.r.arrays(OUT / "services.npz")
    doc = json.loads((OUT / "anchored.json").read_text())
    assert len(doc["training"]) == 18 and sum(doc["teachers"].values()) == 320
    assert len(raw["methods"]) == 32 and len(raw["scorers"]) == 41
    assert doc["groups"]["all"]["openings"] == 240
    for k, v in report.report(raw, old, services).items():
        assert doc[k] == v
    for k, v in doc["sources"].items():
        assert v == report.lr.checksum(OUT / f"{k}.npz")
    bad = raw["indices"].copy()
    bad[0, 0] = raw["counts"][0]
    with pytest.raises(ValueError, match="wrong decision"):
        report.audit(dict(raw, indices=bad), old, services)


def test_published_repeated_actors():
    import hashlib

    from anthropocene_rl.three_graph import anchored_wego as repeated

    file = OUT / "anchor-play.json.gz"
    prior = OUT / "wego.json.gz"
    doc = json.loads((OUT / "anchor-play.json").read_text())
    assert doc.pop("sha256") == {
        q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in (file, prior)
    }
    rebuilt = repeated.summary(repeated.w.load(file), repeated.w.load(prior))
    assert doc == json.loads(json.dumps(rebuilt, allow_nan=False))
    assert doc["deployments"] == 9 * 57 and len(doc["contrasts"]) == 15
