"""Public batching checks preserve semantic addresses and latent support."""

import io
import json
import os
from collections import Counter

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import stability_probe as q
from anthropocene_rl.three_graph import stability_report as report

PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def test_apportioned_integer_and_scalar_differences_are_separate():
    y = dict(plan=[dict(workers=4, price=0.5)], orders=[])
    assert q.values(y, dict(y)) == (False, 0)
    assert q.values(y, dict(y, plan=[dict(workers=3, price=0.5)])) == (True, 0)
    flag, dist = q.values(y, dict(y, plan=[dict(workers=4, price=0.50001)]))
    assert not flag and dist == pytest.approx(0.00001)
    assert q.values(y, dict(y, orders=["Move"]))[0]
    assert q.values(y, dict(y, extra=0))[0]
    assert q.values(y, dict(y, plan=[dict(workers=4.0, price=0.5)]))[0]


def test_reordered_forecasts_are_scored_within_the_same_world():
    y = np.zeros((3, len(q.p.ld.FIELDS)))
    y[:, 0] = [3, 4, 8]
    old = dict.fromkeys(q.SCORES, torch.zeros_like(torch.tensor(y)))
    new = dict.fromkeys(q.SCORES, torch.tensor(y))
    z = q.compare_forecast(y, old, new)
    np.testing.assert_allclose(z[:, 0], np.tile([8, 1, -3], (len(q.SCORES), 1)))
    assert np.count_nonzero(z[:, 1:]) == 0
    stats = report.predictions(z[None])
    assert stats["changed_value"] == stats["different"] == len(q.SCORES)
    assert q.delta(torch.tensor([0.1, 2000.0]), torch.tensor([0.1, 2001.0])) == pytest.approx(
        0.0005
    )


@pytest.mark.skipif(not PROBE, reason="public trading town")
def test_latent_replay_under_reordered_rows(tmp_path):
    q.m.u.settle(tmp_path, PROBE, 73, n=1)
    row, raw = next(q.m.u.towns(tmp_path, 73, n=1))
    shape = q.m.u.TOWN
    label = q.p.teacher(row.view, 73, shape, dict(raw, owner=0))
    batches, spec, _ = q.p.batches_for([row], {id(row.view): label})
    control = q.pc.ProposalControls(batches * 8, spec)
    scores = q.lr.Controls([(b, y) for b, y, _, _ in batches], spec)
    torch.manual_seed(73)
    policies = {name: q.p.actor(q.p.MODELS[name][0], "joint", spec).eval() for name in q.m.LEARNED}
    live = {**dict.fromkeys(q.m.BASE, control), **dict.fromkeys(q.m.FIXED), **policies}
    prior = dict(traces={}, requests=[], lookup={})
    with torch.no_grad():
        q.m.publish([raw], [prior], shape, "pooled", spec, live)
    behavior = {}
    for tag in q.METHODS:
        trace = prior["traces"][q.repeated.source(tag)]
        behavior[tag] = (q.pc.signature(prior["requests"][trace["index"]]), trace)
    item = q.Entry(
        shape, raw["t"], raw["owner"], row.view, raw["requests"], row.y.numpy(), behavior
    )
    buffer = io.StringIO()
    measured = q.run_block([item], (spec, policies, control, scores), buffer)
    assert measured["actions"].shape == (1, 4, 20, len(q.ACTION))
    assert not measured["actions"][0, 1:, :, q.ACTION.index("discrete")].any()
    trace = list(map(json.loads, buffer.getvalue().splitlines()))
    assert Counter(v["mode"] for v in trace) == Counter(("reference", *q.PERTURB))
    assert all(len(t["trace"]) == len(q.METHODS) for t in trace)
    assert np.all(measured["actions"][..., q.ACTION.index("can_replay")])
    with pytest.raises(ValueError, match="distinct entries"):
        q.run_block([item, item], None, None)


def test_published_permutations():
    out = report.r.OUTPUT
    raw = report.r.arrays(out / "stability.npz")
    earlier = report.r.arrays(out / "union.npz")
    saved = json.loads((out / "stability.json").read_text())
    assert saved.pop("source") == q.lr.checksum(out / "union.npz")
    assert len(saved.pop("draws")) == 6
    assert report.summary(raw, earlier) == saved
