"""Mode frequencies, loss masks and unchanged lower-level sampling."""

import json
import os

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import gate_play as play
from anthropocene_rl.three_graph import gate_probe as q

d = q.d
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def test_path_length_changes_the_constant_optimum_independent_of_rewards():
    data = dict(
        draws=np.array([2, 8, 8]),
        choice=np.array([2, 1, 1]),
        mask=np.array([[False, True, True]] * 3),
    )
    table = d.distribution(data, np.ones(3, bool))
    assert table["relative"] == [0, 2 / 3, 1 / 3]
    np.testing.assert_allclose(table["effective"], [0, 1 / 3, 2 / 3])
    assert q.weights(data, True).mean() == 1
    for name, field in (("frequency", "relative"), ("effective", "effective")):
        logit = q.constant(data, name)[6]
        np.testing.assert_allclose(logit[1:].softmax(0), table[field][1:], atol=1e-6)


def test_coverage_of_teacher_modes_does_not_define_actor_support_or_mask():
    features = torch.randn(5, 8)
    before = torch.randn(5, 3)
    valid = torch.tensor([[True, True, False]] * 5)
    observed = valid.clone()
    observed[0, 0] = False
    y = torch.randn(5, 3, q.Y)
    norm = q.normalization(features, y, observed)
    model = q.Gate("linked", norm)
    inputs = features, before, valid
    gates, u, v = model(*inputs)
    assert torch.equal(torch.isfinite(gates), valid)
    assert torch.equal(gates[valid], before[valid])
    assert torch.isfinite(u).all() and torch.isfinite(v).all()
    data = (*inputs, torch.ones(5, dtype=torch.long), torch.ones(5), y, observed)
    a = torch.stack(model.losses(torch.arange(5), data))
    y[~observed] = 10000
    torch.testing.assert_close(a, torch.stack(model.losses(torch.arange(5), data)))
    model.zero_grad()
    model(*inputs)[0][valid].sum().backward()
    assert model.project.weight.grad is not None
    assert model.relative.weight.grad is model.absolute.weight.grad is None


@pytest.mark.skipif(not PROBE, reason="requires the diagnostic settlement")
def test_native_draw_uses_original_targets_and_offsets_for_every_conditional_subchoice(tmp_path):
    panel = d.m.u
    panel.settle(tmp_path, PROBE, 73, n=2)
    exercised = 0
    for example, row in panel.towns(tmp_path, 73, n=2):
        view = example.view
        g = d.c.lc.pack([view], d.c.lc.Registry.fit([view]))
        active = list(d.groups(g))
        if not active:
            continue
        scores = d.c.logits(view)
        base = d.locations(scores, active)
        shifted = {}
        for i, (_, home, indices) in enumerate(active):
            scores_i = base[i] + torch.tensor([1.0, -1.0, 0.5])
            scores_i[[j for j, k in enumerate(indices) if not k]] = -torch.inf
            shifted[home + "/ordinary"] = scores_i
        capture = []
        body, lp, count = d.p.a.sample(view, g, 0, scores, b"gate", capture=capture.append)
        edited = []
        replay, prob, n = d.p.a.sample(
            view,
            g,
            0,
            scores,
            b"",
            capture[0],
            capture=edited.append,
            decoder=play.at_gate(shifted),
        )
        assert replay == body and count == n and abs(float(prob - lp)) > 1e-5
        for left, right in zip(capture[0].raw, edited[0].raw, strict=True):
            assert (
                left.slot == right.slot
                and left.sample == right.sample
                and left.support == right.support
            )
            if left.slot not in shifted:
                assert left == right
        for info in d.labels(view, row, 73, "Towns"):
            assert info["frequency"].sum() == len(d.c.PROFILES)
            assert info["frequency"][info["choice"]] > 0
        with pytest.raises(ValueError, match="unused"):
            d.p.a.sample(view, g, 0, scores, b"", decoder=play.at_gate({"not-an-order": base[0]}))
        exercised += 1
    assert exercised


def test_archived_gate_weights_and_predictions():
    from anthropocene_rl.three_graph import gate_report as report

    with np.load(report.r.OUTPUT / "gate-weight.npz", allow_pickle=False) as f:
        data = dict(f)
    metrics = report.summary(data)
    assert metrics["fitting"]["all"]["count"] == [34, 448, 70]
    assert metrics["inspection"]["all"]["teacher"]["count"] == [25, 245, 45]
    assert np.isclose(metrics["fitting"]["all"]["effective"][1], 0.1989303369)
    assert metrics["mode_observations"] == 797
    doc = json.loads((report.r.OUTPUT / "gate-weight.json").read_text())
    assert {k: doc[k] for k in metrics} == metrics
    changed = dict(data)
    changed["logp"] = data["logp"].copy()
    changed["logp"][0, 0, :] = 0
    with pytest.raises(ValueError, match="unnormalized"):
        report.summary(changed)


def test_crossed_price_gate_evidence():
    from anthropocene_rl.three_graph import gate_prices as prices

    out = prices.r.OUTPUT
    raw = prices.r.arrays(out / "gate-prices.npz")
    prior = prices.r.arrays(out / "inventory-fresh.npz")
    published = json.loads((out / "gate-prices.json").read_text())
    assert prices.inv.opening(raw) == published["audit"]
    doc = prices.combined(raw, prior)
    for k, v in doc.items():
        assert v == published[k]
    assert doc["panels"]["food"]["count"] == 18
    for data in doc["panels"]["all"]["methods"].values():
        if "interaction" in data:
            assert not np.any(data["interaction"][0])
    prior["native"][0, 0] += 1
    with pytest.raises(ValueError, match="unmatched"):
        prices.combined(raw, prior)


def test_published_gates_across_stocks():
    from anthropocene_rl.three_graph import gate_pressure as pressure

    out = pressure.r.OUTPUT
    data = pressure.r.arrays(out / "gate-pressure.npz")
    previous = pressure.r.arrays(out / "risk-fresh.npz")
    doc = pressure.combined(data, previous)
    reported = json.loads((out / "gate-pressure.json").read_text())
    for field, results in doc.items():
        assert reported[field] == results
    for row in doc["actors"].values():
        for k in ("managed", "both"):
            t = row[k]
            assert t["totals"][0] - t["totals"][-1] == t["only_low"] - t["only_ample"]
        assert np.max(np.abs(row["policies"]["closed"]["vs_closed"])) == 0
    previous["stock"][0] += 0.1
    with pytest.raises(ValueError):
        pressure.combined(data, previous)
