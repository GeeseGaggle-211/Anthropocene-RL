"""Native production labor is neither an amount of sales nor a filled request."""

import gzip
import json
import os

import numpy as np
import pytest

from anthropocene_rl.three_graph import delivery_report as report
from anthropocene_rl.three_graph import work_order_collect as orders

d = report.d
c = d.c
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def test_request_and_focal_boundaries():
    def plan(camp, good):
        return dict(Camp=camp, Work=[dict(Good=good, Quantity=3)])

    def receipt(camp, good, out):
        return dict(
            Camp=camp,
            Good=good,
            Requested=3,
            Output=out,
            Ceiling=3,
            ExportOutput=0,
            WorkerIntervals=2,
        )

    body = dict(plans=[plan(7, "WeirConstruction"), plan(3, "Cloth")])
    loads = [receipt(3, "Cloth", 3 * d.LIMIT), receipt(7, "WeirConstruction", 1.5)]
    flags = {f"{k}/{g}": 1 for k in ("requested", "made") for g in ("WeirConstruction", "Cloth")}
    flags.update({"work/Cloth/Filled": 1, "work/WeirConstruction/Partial": 1})
    y = dict(requests=2, delivered=2)
    first = d.receipt(body, y, flags, loads, 7)
    np.testing.assert_array_equal(d.quantity(first), [2, 1, 0, 0.5, 2, 1, 0, 0.5])
    other = d.receipt(body, y, flags, loads, 3)
    np.testing.assert_allclose(d.quantity(other), [2, 1, 1, d.LIMIT, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="wrong order"):
        d.receipt(body, y, flags, loads[::-1], 7)
    with pytest.raises(ValueError, match="different receipt"):
        d.receipt(body, y, {}, loads, 7)


def test_same_labor_winner_can_hide_quantity_loss():
    details = np.zeros((2, 2, len(d.GOODS), len(d.VALUES)))
    details[:, 0, 0] = [[3, 3, 3, 0, 1], [3, 3, 1, 0, 2]]
    context = np.zeros((2, 2, len(d.CONTEXT)))
    meta = dict(
        sizes=np.array([2]),
        donor=np.array([True, False]),
        conditions=["on", "off"],
        details=details,
        context=context,
    )
    tally = report.tally(meta, np.array([True]))
    line = tally["on"]["production"]["first"]
    assert line["more"] == line["any_loss"] == line["fewer_filled"] == 1
    assert line["more_positive"] == line["any_gain"] == 0
    assert line["achieved_if_max_labor"][2] == 0
    assert tally["off"]["production"]["first"]["more"] == 0
    assert tally["on"]["production"]["two"]["achieved_if_max_labor"][2] == 0.5


@pytest.mark.skipif(not PROBE, reason="paired native replays")
def test_replay_first_and_filled_orders(tmp_path):
    common = tmp_path / "common"
    common.mkdir()
    c.u.settle(common, PROBE, 83, n=1)
    for details, sub in ((False, "work"), (True, "delivery")):
        c.collect(
            tmp_path / sub,
            PROBE,
            83,
            c.u.TOWN,
            limit=1,
            proposer=orders.propose,
            validator=orders.verify,
            supplies=details,
        )
    [cell] = d.source(tmp_path / "delivery", True, 83, c.u.TOWN)
    ledger, context = d.ledger(cell)
    assert ledger.shape[:2] == (len(cell["roles"]), 5)
    assert context.shape == (*ledger.shape[:2], len(d.CONTEXT))
    assert np.all(d.quantity(ledger)[:, 1] == 0)
    assert (ledger[:, :, 0, 0] >= 0).all()
    with gzip.open(c.filename(tmp_path / "work", 83, c.u.TOWN), "rt") as f:
        assert "funding" not in json.loads(next(f))


def test_published_delivery_ledger():
    data = d.r.arrays(d.r.OUTPUT / "delivery.npz")
    fit = {k.removeprefix("fit_"): v for k, v in data.items() if k.startswith("fit_")}
    doc = json.loads((d.r.OUTPUT / "delivery.json").read_text())
    assert report.panels(fit) == doc["fit_ledger"]
    for k, v in report.summary(data).items():
        assert doc[k] == v
