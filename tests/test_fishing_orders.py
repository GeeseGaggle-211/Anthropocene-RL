"""The inspection comparison never gives an actor the other donor's order or outcomes."""

import json
from copy import deepcopy
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from anthropocene_rl.three_graph import fishing_order_report as report

f = report.f
a = f.audit


def test_settlement_party_and_policy_swap_by_subject():
    view = SimpleNamespace(entities={"settlement:1": True, "party:3": True})
    base = dict(
        orders=[
            dict(Kind="FissionPolicy", Entity=1, Target=1),
            dict(Kind="Dispatch", Entity=1, Population=4),
            dict(Kind="Move", Entity=3, Destination=9),
        ],
        plans=[],
        hunts={"3": "Abstain"},
    )
    fishing = dict(
        orders=[
            dict(Kind="FissionPolicy", Entity=1, Target=0),
            dict(Kind="Fish", Entity=3, Target=5),
        ],
        plans=[dict(Camp=1, Grounds=[5], price=100)],
        hunts={"3": "Opportunistic"},
    )
    original = deepcopy((base, fishing))
    ids = {}

    def keys(x):
        block = a.split(view, x, ids)
        return [block[a.J[k]] for k in a.BLOCKS]

    for i in range(8):
        parts = [fishing if i & flag else base for flag in (1, 2, 4)]
        order = f.assemble(view, *parts)
        assert keys(order) == [keys(b)[j] for j, b in enumerate(parts)]
        assert order["plans"] == parts[0]["plans"] and order["hunts"] == parts[1]["hunts"]
        if i in (0, 7):
            assert order == (fishing if i else base)
    assert (base, fishing) == original
    assert a.split(view, base, ids)[a.J["move"]] == 0
    bad = deepcopy(base)
    bad["orders"][-1]["Entity"] = 5
    with pytest.raises(ValueError, match="subject"):
        f.assemble(view, base, bad, fishing)
    with pytest.raises(ValueError):
        a.split(view, dict(base, tag="untracked"), {})
    move = dict(Kind="Move", Entity=1, Destination=8)
    assert a.split(view, dict(base, orders=[move]), {})[a.J["move"]] == 1
    with pytest.raises(ValueError, match="only a destination"):
        a.split(view, dict(base, orders=[dict(move, Priority=3)]), {})


def test_marginals_average_the_six_paths_for_all_questions():
    y = np.random.default_rng(79).normal(size=(3, 8, 6))
    parts = report.effects(y)
    expected = np.zeros_like(parts["share"])
    for permutation in permutations(range(3)):
        slot = 0
        for j in permutation:
            both = slot + (1 << j)
            expected[:, j] += (y[:, both] - y[:, slot]) / 6
            slot = both
    np.testing.assert_allclose(expected, parts["share"])
    # An interaction requiring both parties and policy is divided equally.
    y[:] = 0
    y[:, 6:] = 2
    mixed = report.effects(y)
    np.testing.assert_allclose(mixed["share"][0, :, 0], [0, 1, 1])
    np.testing.assert_allclose(mixed["first"][0, :, 0], 0)
    np.testing.assert_allclose(mixed["last"][0, :, 0], [0, 2, 2])
    with pytest.raises(ValueError):
        report.effects(y[:, :7])


def test_matched_plan_partition_and_reply_with_no_orders():
    left = np.zeros((2, 1, len(a.SCHEMA)))
    right = left.copy()
    right[1, 0, a.J["plans"]] = 1
    right[1, 0, a.J["settlement"]] = 1
    change = np.array([[[0.0, 0.0]], [[1.0, -0.25]]])
    x = np.zeros((2, 1))
    y = a.paired(left, right, x, x, change)
    assert y["none"] == y["neither"] and y["none"]["n"] == 1
    assert y["leave"]["total"] == y["settlement"]["total"] == 0.375
    with pytest.raises(ValueError, match="identical"):
        a.paired(left, left, x, x, change)


def test_fishing_path_publication_bound_to_direct_drafts_and_two_decision_outcomes():
    out = f.g.OUTPUT
    inputs = (out / "priorities-direct.npz", out / "priorities.json")
    raw = a.r.arrays(inputs[0])
    doc = json.loads(inputs[1].read_text())
    paths = a.r.arrays(out / (a.KEY + ".npz"))
    saved = json.loads((out / (a.KEY + ".json")).read_text())
    assert saved.pop("source") == {k.name: f.g.lr.checksum(k) for k in inputs}
    assert saved == a.report(raw, paths["paths"], doc)
    for policy, results in saved["groups"]["all"].items():
        assert results["pairs"] == 384 * 7 * 2
        for groups in (a.STAFF, a.DIFFERENCES):
            assert sum(results["changes"][k]["n"] for k in groups) == results["pairs"]
            assert sum(results["changes"][k]["total"] for k in groups) == pytest.approx(
                doc["orders"]["all"]["tasks"]["fishing"]["methods"][policy]["gain"], abs=1e-8
            )
    with pytest.raises(ValueError, match="missing managed"):
        a.report(raw, paths["paths"] * 0, doc)


def test_all_crossed_program_endpoints_and_block_contributions_match_native_outcomes():
    out = f.g.OUTPUT
    data = report.r.arrays(out / (report.KEY + ".npz"))
    raw = report.r.arrays(out / report.SOURCE[0])
    original = json.loads((out / report.SOURCE[1]).read_text())
    saved = json.loads((out / (report.KEY + ".json")).read_text())
    sources = saved.pop("source")
    for name in report.SOURCE:
        assert sources[name] == f.g.lr.checksum(out / name)
    assert set(sources) == set(report.SOURCE) | {f"direct-83-{k}.gz" for k in f.g.mix.INSPECT}
    paths = report.r.arrays(out / report.SOURCE[2])["paths"]
    assert saved == report.report(data, raw, original, paths)
    for block in saved["groups"]["all"]["methods"].values():
        row = block["changes"]
        pieces = [v for k, v in row.items() if k != "party_fish"]
        assert sum(v["n"] for v in pieces) == 384 * 7 * 2
        np.testing.assert_allclose(
            np.sum([v["amount"] for v in pieces], 0), np.array(block["share"])[:, 2], atol=3e-10
        )
    assert saved["comparisons"] == 11 * 384 * 2 * 7
    assert saved["groups"]["all"]["fresh"] == (data["sizes"] - data["prior"]).sum()
    changed = dict(data, index=data["index"].copy())
    changed["index"][0, 0, 0, 0, 7] = changed["prior"][0]
    with pytest.raises(ValueError, match="unbound"):
        report.check(changed, raw)
    changed = dict(data, truth=data["truth"].copy())
    changed["truth"][data["index"][0, 0, 0, 0, 7], 3] += 1
    with pytest.raises(AssertionError):
        report.check(changed, raw)
