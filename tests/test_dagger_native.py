"""Optional native smoke checks on the existing training roots only."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from anthropocene_rl.three_graph import dagger_live as live

b, c, a, d = live.b, live.c, live.a, live.d
ENGINE = os.environ.get("DAGGER_DIAGNOSTIC_PROBE")
pytestmark = pytest.mark.skipif(
    not ENGINE, reason="requires original transition probe and histories"
)


@pytest.fixture(scope="module")
def client():
    with c.w.DecisionClient(["dotnet", ENGINE], privileged=True) as cli:
        assert cli.build == d.BUILD
        yield cli


def obtain(key):
    return next(row for row in b.jobs(Path(os.environ["TX"]), "fit") if row[0] == key)


@pytest.mark.parametrize("key", ["73-Towns-1", "73-Continents-51-native"])
def test_complete_new_blocks_enter_manual_wego(client, key):
    _, initial, addr, prior = obtain(key)
    root, _ = c.load_save(client, initial, addr, prior)
    views = {i: client.observe(root, i) for i in root.players}
    parents = c.book.founders(views)
    state = c.book.state(views, parents)
    snap = client.capture(root)
    seen = set()
    try:
        for block in (*a.BLOCKS, a.CROSS):
            ref = client.restore(snap)
            options = {i: b.encode(client, ref, i, v, a.menu(v, block)) for i, v in views.items()}
            first = next(iter(options.values()))
            assert len(first.programs) == a.M and first.names[0] == "hold"
            assert not set(first.names[7:]) & seen
            seen.update(first.names[7:])
            for slot in range(7, a.M):
                orders = {i: q.programs[slot] for i, q in options.items()}
                step = c.step(
                    client, client.restore(snap), orders, f"test-{block}-{slot}", state, parents
                )
                assert step[0]["requests"] == b.SIGN(orders)
    finally:
        client.drop(snap)
    assert len(seen) == 42


@pytest.mark.parametrize("name", ["native", "hold", b.SCRIPTS])
def test_paired_future_supplier_schedules(client, name):
    job = obtain("73-Towns-1")
    paired = [live.episode(client, job, name, None, fixed) for fixed in (False, True)]
    live.check_pair(*paired)
    for row in paired:
        out = live.endpoint(row)
        assert out["complete"] and out["six"] and out["lived"] > 0


def test_renewed_bids_reproduce_the_first_market_fixture(client):
    import numpy as np

    from anthropocene_rl.three_graph import dagger_market as market

    job, position = market.towns(Path(os.environ["TX"]), "fit")[0]
    info, rows = market.collect(client, job, "fit", position)
    q = market.load(d.DEFAULT_OUT, "fit")
    assert info["key"] == q.b["key"][0]
    for ix, sample in enumerate(rows):
        for k in ("joint", "state", "request", "labels", "hashes", "opening", "y", "years"):
            np.testing.assert_equal(sample[k], q.b[k][ix])
        np.testing.assert_equal(d.m.local_edges(sample["edge"]).endpoints, q.edges[ix].endpoints)
