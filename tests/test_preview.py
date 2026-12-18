"""Pre-decision information, separate losses, and exact recovery of named interventions."""

import copy
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import preview_components as c
from anthropocene_rl.three_graph import preview_probe as p
from anthropocene_rl.three_graph import preview_report as report

d = p.d
q = d.q
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")
OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_published_forecasts_and_individual_products():
    raw = report.r.arrays(OUT / "preview.npz")
    doc = json.loads((OUT / "preview.json").read_text())
    assert len(raw["sizes"]) == 384
    for k, v in report.report(raw).items():
        assert json.loads(json.dumps(v)) == doc[k]
    components = report.r.arrays(OUT / "components.npz")
    sub = json.loads((OUT / "components.json").read_text())
    assert sub.pop("source") == report.checksum(OUT / "preview.npz")
    assert json.loads(json.dumps(c.report(components, raw))) == sub
    broken = raw["bounds"].copy()
    broken[0, 0, 0] = broken[0, 0, 1] + 1
    with pytest.raises(ValueError, match="invalid preview"):
        report.check(dict(raw, bounds=broken))


def example():
    return {
        "sizes": np.array([2, 3]),
        "slots": np.zeros((2, len(d.SLOTS)), dtype=int),
        "ledger": np.ones((5, 2)),
        "preview": np.full((5, 3), 2.0),
        d.ACTORS[0]: np.arange(640).reshape(5, 128) / 640,
    }


def test_equal_width_public_factorial_no_outcomes_or_owner_ids():
    z = example()
    for mode in p.MODES:
        x, _, owner = p.representations(z, d.ACTORS[0], mode)
        assert owner.tolist() == [0, 0, 1, 1, 1]
        assert torch.all(x[:, 128:130] == int(mode not in ("plain", "outlook")))
        assert torch.all(x[:, 130:133] == 2 * int(mode not in ("plain", "ledger")))
        assert torch.all(x[[0, 2], 133:] == 0)
        blind = copy.deepcopy(z)
        for key in ("truth", "actual", "owner", "native", "panel", "trading", "work"):
            blind[key] = object()
        np.testing.assert_array_equal(p.representations(blind, d.ACTORS[0], mode)[0], x)
    z["slots"][0, 0] = 2
    with pytest.raises(ValueError, match="continuation"):
        p.representations(z, d.ACTORS[0], "plain")


def test_choice_gradients_and_conditional_ties():
    z = example()
    x, sizes, owner = p.representations(z, d.ACTORS[0], "linked")
    y = torch.zeros(5, len(d.FIELDS))
    y[[0, 2, 3], d.TARGET[0]] = 2
    norm = p.norm(x, y, owner, len(sizes))
    assert norm["frequency"][0] == 1
    model = p.Policy("linked", norm)
    logits = torch.zeros(5, 4, requires_grad=True)
    loss = p.choices(logits, y, sizes.tolist(), norm["frequency"])
    assert torch.isclose(loss.detach(), torch.log(torch.tensor(6.0)) / 8)
    loss.backward()
    assert torch.all(logits.grad[:, 1:] == 0)
    assert logits.grad[2, 0] == logits.grad[3, 0] < 0
    with torch.no_grad():
        model.returns.weight.fill_(0.1)
    *_, decision = model(x)
    decision.square().mean().backward()
    assert model.returns.weight.grad is not None
    assert all(a.grad is None for head in (model.levels, model.costs) for a in head.parameters())
    model.use_link = False
    assert not torch.allclose(decision, model(x)[-1])
    teacher = p.Policy("choice", norm)
    sum(teacher.losses(x, y, sizes.tolist(), owner)).backward()
    assert all(
        a.grad is None for head in (teacher.levels, teacher.costs) for a in head.parameters()
    )


def test_invalid_bands_and_crossed_streams():
    lab = {"stream": np.array([83, 73]), "panel": ["mix"] * 2, "time": [0, 0], "owner": [2, 2]}
    with pytest.raises(ValueError, match="mixed"):
        d.verify_ids(lab, True)
    record = dict(Camp=1, items={k: [0.0, 1.0] * 4 for k in d.ITEMS})
    record["items"]["Food"][1] = -1
    with pytest.raises(ValueError, match="invalid projected"):
        d.estimates([dict(plans=[dict(Camp=1)])], [[record]], None)


@pytest.mark.skipif(not PROBE, reason="paired diagnostic executable")
def test_crew_by_work_and_lagged_trade_coverage(tmp_path):
    (tmp_path / "common").mkdir()
    path = tmp_path / "trial"
    path.mkdir()
    d.mix.u.settle(tmp_path / "common", PROBE, 73, n=2)
    q.crews.collect(
        path, PROBE, 73, "Towns", 2, proposer=q.propose, validator=q.verify, preview=True
    )
    rows = list(d.panel(path, 73, "Towns", limit=2))
    y = d.evaluator(rows)
    assert len(y["coverage"]) == sum(len(raw["requests"]) for _, raw, _ in rows)
    assert np.all(y["trading"][:, 2] == 0)
    assert np.all(y["trading"][:, 0] <= y["trading"][:, 1])
    assert (y["staff"][:, d.ROLES.index("Builder")] > 0).any()
    for v, raw, _ in rows:
        orders = raw["requests"]
        assert len(d.targets(v, raw)) == len(orders) + 1
        x = d.Ledger(v)
        z = x.plans(orders)
        assert np.isfinite(z).all()
        np.testing.assert_allclose(
            z[:, : len(x.opening())], np.broadcast_to(x.opening(), (len(z), len(x.opening())))
        )
        i, j = (raw["slots"][key] for key in ("low", "high"))
        expected, bounds = d.estimates(orders, raw["outlook"], x)
        assert np.array_equal(expected[i], expected[j]) and np.array_equal(bounds[i], bounds[j])
        assert not np.array_equal(z[i], z[j])
        assert raw["ledgers"][i + 1]["deals"][0] == raw["ledgers"][j + 1]["deals"][0]
        k = raw["slots"]
        for title in q.PROJECTS:
            for mode in q.PREFIX:
                left, right = orders[k[mode]], orders[k[mode + "/" + title]]
                assert [a["Intent"] for a in left["plans"]] == [a["Intent"] for a in right["plans"]]
    source = q.crews.filename(path, 73, "Towns")
    with gzip.open(source, "rt") as f:
        first, second = list(map(json.loads, f))
    first["slots"]["keep-3"] = first["slots"]["high"]
    with gzip.open(source, "wt") as f:
        for record in (first, second):
            print(json.dumps(record), file=f)
    with pytest.raises(ValueError, match="alternatives differ"):
        list(d.panel(path, 73, "Towns", limit=2))


def test_recover_conditional_project_with_no_offer_on_another_opening():
    n = len(d.SLOTS)
    total = n + 1
    just = "CanalConstruction"
    i = d.SLOTS.index("Builder/" + just)
    j = d.SLOTS.index("supplies/" + just)
    k = d.PROJECT.index(just)
    x = dict(
        panel=np.array(["mix", "frontier"]),
        time=np.array([3, 4]),
        owner=np.array([2, 2]),
        stream=np.array([83] * 2),
        old=np.array([1, 1]),
        slots=np.vstack([np.arange(n), np.zeros(n, int)]),
        population=np.full(2, 10),
        rate=np.ones(2),
        sizes=np.array([n, 1]),
        truth=np.zeros((total, len(d.FIELDS))),
        native=np.zeros((2, len(d.FIELDS))),
        actual=np.zeros((total, len(d.PREVIEW))),
        work=np.zeros((total, len(d.PROJECT))),
        coverage=np.tile([1, 1, 10, 10], (total, 1)),
        trading=np.zeros((total, 6)),
        staff=np.zeros((total, len(d.ROLES))),
        bounds=np.zeros((total, len(d.PREVIEW), 2)),
        source=np.array([]),
        raw=np.array([]),
        fields=np.array(d.FIELDS),
        menu=np.array(d.SLOTS),
    )
    x["actual"][i, 4 + k] = 5
    x["work"][i, k] = 1
    x["bounds"][[i, j], 4 + k] = [4, 6]
    x["truth"][i, d.FIELDS.index("work_" + just)] = 0.5
    x["truth"][i, d.FIELDS.index("first_capital")] = 1
    x["staff"][[i, j], d.ROLES.index("Builder")] = 2
    x["coverage"][-1] = [1, 0, 10, 0]
    x = report.pack(x, {"fake_policy_73": x["truth"][:, d.TARGET]})
    result = report.report(x)
    assert result["calibration"]["all"]["absent"] == 1
    assert result["panels"]["towns"]["informative"] == [0, 0, 1, 0]
    z = result["investment"]["towns"][just]
    assert z["Builder"]["produced"] == 1 and z["supplies"]["zero_realized"] == 1
    assert z["supplies"]["difference_in_differences"]["units"] == -5
    assert result["edits"]["Builder->Builder/" + just]["sign"][-1][2] == 0
    raw = dict(
        targets=np.array(c.NAMES),
        selected=np.arange(total),
        forecasters=np.array(["perfect"]),
        forecast=x["truth"][None, :, :][:, :, c.FOCUS],
    )
    component = c.report(raw, x)
    assert component["methods"] == ["uniform", "specific_band", "perfect", "fake_policy_73"]
    stat = component["items"][just]["groups"]["all"]
    assert stat["achieved"] == [pytest.approx(0.5 / 12), 0.125, 0.25, 0.25]
    assert stat["error"][-2:] == [0, None]
    assert stat["informative"] == 1
    assert json.loads(json.dumps(component, allow_nan=False)) == component
    x["bounds"][d.SLOTS.index("low"), 0] = [5, 6]
    with pytest.raises(ValueError, match="price changed"):
        report.market(x, np.ones(2, bool))
