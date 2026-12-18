"""Checks of the transfer split, graph union and published diagnostic. No fitting."""

import itertools
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from anthropocene_rl.three_graph.dependency_probe import (
    ARMS,
    HELD,
    NAMES,
    SEEN,
    TEST,
    TRAIN,
    collect,
    compare,
    mae,
    project,
)

DATA = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder"


def test_pair_split():
    def pairs(trio):
        return {frozenset(pair) for pair in itertools.combinations(trio, 2)}

    known = set.union(*(pairs(t) for t in SEEN))
    assert set("".join(SEEN)) == set(NAMES)
    assert HELD not in TRAIN
    assert "MFC" not in SEEN and pairs("MFC") <= known
    assert pairs("MPH") - known == {frozenset("MP")}
    assert pairs("MKC") - known == {frozenset("MK")}


def test_report_from_held_out_receipts():
    rows = [json.loads(s) for s in (DATA / "dependencies.jsonl").read_text().splitlines()]
    report = json.loads((DATA / "dependencies.json").read_text())["percentage_points"]
    assert [(p["template"], p["mix"], p["trio"]) for p in rows] == list(
        itertools.product(range(3), range(3), TEST)
    )
    y = torch.tensor([p["native"] for p in rows])
    assert y.shape == (45, 6, 3) and torch.all((y >= 0) & (y <= 1))
    links = [p["shared"] is not None for p in rows]
    actual_shared = torch.tensor([p["shared"] for p in rows if p["shared"] is not None])
    assert mae(actual_shared - y[links]) == pytest.approx(
        report["native"]["shared_change"], abs=0.0002
    )
    stocks = torch.tensor([p["stocks"] for p in rows]).reshape(3, 3, 5, 5)
    total = stocks[:, :, :, :2].sum(-1)
    torch.testing.assert_close(total, total[:, :1, :].expand_as(total))
    torch.testing.assert_close(
        stocks[:, :, :, 2:], stocks[:, :1, :, 2:].expand_as(stocks[:, :, :, 2:])
    )
    assert torch.all(stocks[:, 0, :, 1] == 0) and torch.all(stocks[:, 2, :, 0] == 0)
    for arm in ARMS:

        def predicted(mode, arm=arm):
            return torch.tensor(
                [r["predictions"][arm][mode] for r in rows if mode in r["predictions"][arm]]
            )

        base = predicted("one")
        for split in ("seen", "recombined", "new_pair"):
            mask = [TEST[r["trio"]] == split for r in rows]
            for k, v in compare(base[mask], y[mask]).items():
                assert report[arm][split][k] == pytest.approx(v, abs=0.0002)
        for mode in ("two", "four"):
            assert report[arm][mode]["drift"] == pytest.approx(
                mae(predicted(mode) - base), abs=0.0002
            )
        assert report[arm]["shared"]["fill_mae"] == pytest.approx(
            mae(predicted("shared") - actual_shared), abs=0.0002
        )


def test_disconnected_and_shared_inputs():
    host = os.environ.get("ANTHROPOCENE_CAPITAL_PROBE")
    if not host:
        pytest.skip("Set ANTHROPOCENE_CAPITAL_PROBE to the built probe DLL")
    p = collect(Path(host), TRAIN[0])[0]
    a, _ = project(p, "MHF", {})
    union, x = project(p, "MHF", {1: (p, "CKP")})
    merged, _ = project(p, "CKPMHF", {})
    assert all(e.source[0] == e.target[0] for e in union.edges)
    assert {k: v for k, v in union.entities.items() if k.startswith("0/")} == a.entities
    assert "1/HandTools" in union.entities and "1/HandTools" not in merged.entities
    assert {"0/C", "0/K", "0/F", "0/P", "0/H"} <= {
        e.source for e in merged.edges if e.target == "0/HandTools"
    }
    fake = replace(p, paid=torch.full_like(p.paid, -123.0))
    assert project(fake, "MHF", {1: (fake, "CKP")}) == (union, x)
