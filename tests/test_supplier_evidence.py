"""Live supplier evidence must describe the same start, actual work, prices and receipts."""

import copy
import gzip
import json
import os
import subprocess

import numpy as np
import pytest

from anthropocene_rl.three_graph import supplier_evidence as e


@pytest.fixture(scope="module")
def trials(tmp_path_factory):
    if not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"):
        pytest.skip("live supplier evidence")
    cmd = ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"]]
    assert subprocess.run([*cmd, "--supplier-quiet", "73", "1"], check=False).returncode == 2
    values = []
    for kind in e.KINDS:
        tmp = tmp_path_factory.mktemp(kind)
        data = subprocess.check_output([*cmd, "--supplier-" + kind, "83", "1"])
        with gzip.open(tmp / "83.jsonl.gz", "wb") as f:
            f.write(data)
        values.append(
            (e.collect(tmp, kind == "quiet", 1), json.loads(data.splitlines()[0])["input"])
        )
    return values


def test_distinct_price_paths_match_opening_and_actual_exploration(trials):
    (a, x), (b, y) = trials
    assert x == y
    state = e.matching(a, b)
    assert state["strategies"]["publications"] == 16
    assert (b["action"] % 3 == 0).all()
    np.testing.assert_array_equal(a["action"][0, 0] % 3, [2, 2, 0, 0, 2, 0, 0, 2])
    for field in ("current", "terms", "jobs", "grid"):
        c = copy.deepcopy(b)
        c[field][0, 0, 0] = 0
        with pytest.raises(AssertionError):
            e.matching(a, c)
    change = a["action"].copy()
    change[:, :, 5] += 2
    with pytest.raises(ValueError, match="schedule"):
        e.matching(dict(a, action=change), b)
    assert e.cumulative(a, b)["active"]["mean_totals"]["all"]["open_count"] == 4


def test_semantic_work_and_quote_identity(trials):
    (_, wire), _ = trials
    jobs, terms, prices, _ = e.actions(wire)
    assert jobs.shape == (8,) and prices.shape == (3,)
    alt = copy.deepcopy(wire)
    v = alt["view"]["Candidates"]
    v.reverse()
    for branch in alt["branches"]:
        for token in branch["tokens"]:
            token["address"] = len(v) - 1 - token["address"]
    work, keys, _, _ = e.actions(alt)
    np.testing.assert_array_equal(jobs, work)
    assert keys == terms
    alt["branches"][1]["tokens"][0]["x"][0] += 1
    with pytest.raises(ValueError, match="unpaired"):
        e.actions(alt)


def test_no_ranking_signal_from_splitting_common_ties(trials):
    (a, _), _ = trials
    z = e.contrasts(a)
    assert z["exchange"]["all"]["comparisons"] == 8 * (7 - int(a["change"][0]))
    for k in ("exchange", "trade_only"):
        assert z[k]["eighth"]["paired_dates"] == 1
        assert z[k]["eighth_paused"]["comparisons"] == 8
        assert z[k]["all"]["policies"]["closed"]["responded"] == 0


def test_archived_supplier_scores():
    paths = [e.r.OUTPUT / f"supplier-{kind}.npz" for kind in e.KINDS]
    data = [e.r.arrays(path) for path in paths]
    doc = json.loads((e.r.OUTPUT / "supplier-evidence.json").read_text())
    assert len(doc["models"]) == len(doc["training"]) == 2 * len(e.m.positions())
    assert set(doc["fit"]) == {"73", "79"}
    for name, result in e.report(*data).items():
        assert doc[name] == result


def test_only_past_payments_move_and_no_lookahead():
    from dataclasses import dataclass

    import torch

    r = e.recall
    t = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 5.0, 6.0], [1.0, 2.0, 0.1, 0.4, 1.0, 2.0, 0.3, 0.6]]
    )
    swapped = r.exchange(t, 1)
    assert torch.equal(swapped[:, :2], t[:, :2])
    assert torch.equal(swapped[:, 2:4], t.flip(0)[:, 2:4])
    assert torch.equal(swapped[:, 4:], t[:, 4:])
    assert torch.equal(t, r.exchange(swapped, 1))
    bad = t.clone()
    bad[0, 1] += 1
    with pytest.raises(ValueError, match="quote"):
        r.exchange(bad, 1)

    @dataclass
    class Row:
        common: torch.Tensor
        graph: object

    class Model:
        scale = costs = 1
        means = 0

        def __call__(self, b, prev):
            x = b.common.sum(-1) + (0 if prev is None else prev * 1.5)
            q = x[:, None, None] * torch.arange(24)[None, :, None]
            return q, -q, x

        def predict(self, items):
            h = None
            out = []
            for z in items:
                values, _, h = self(z, h)
                out.append(values)
            x = torch.stack(out, 1)
            return x, -e.m.demean(x)

    from types import SimpleNamespace

    items = [Row(t * (j + 1), SimpleNamespace(size=2)) for j in range(8)]
    a = r.counterfactual(Model(), items)
    b = r.direct(Model(), items)
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    changed = items.copy()
    changed[5:] = [Row(t * 100, z.graph) for z in items[5:]]
    z = r.counterfactual(Model(), changed)
    torch.testing.assert_close(z[0][:, :5], a[0][:, :5])
    assert not torch.equal(z[0], a[0])


def test_forecast_of_repeating_a_previous_purchase():
    raw = np.zeros((1, 2, 8, 8, 4))
    raw[:, :, 7, 4, :] = [[1, 1, 1, 1], [1, 1, 1, 2]]
    a = dict(bids=np.broadcast_to([0, 0.2, 3.9], (1, 2, 8, 3)), trace=raw)
    z = e.recall.past_price(a, 8, 0)
    np.testing.assert_array_equal(z[0, :, 7], [2, 0])
    np.testing.assert_array_equal(e.recall.past_price(a, 8, 0, swap=True), z[:, ::-1])
    assert (e.recall.past_price(a, 2, 2) == 2).all()
    assert not z[..., :7].any()
