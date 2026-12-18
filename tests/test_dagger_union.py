"""Unilateral choices on nested public menus. All numbers below are synthetic."""

import numpy as np
import pytest

from anthropocene_rl.three_graph import dagger_union_eval as e

u, d = e.u, e.d


def fixture():
    n, k = 2, u.WIDTHS[-1]
    opening = np.zeros((n, d.t.D))
    opening[:, 0] = [100, 300]
    y = np.zeros((n, k, len(d.H), d.t.D))
    y[:, :, 2:] = np.nan
    y[:, :, :2, 0] = opening[:, None, None, 0]
    y[:, 13, 0, 0] += [10, -30]
    y[0, 14, 0, 0] += 14
    request = np.zeros((n, k, d.r.N, d.r.ORDER + d.r.BANDS), dtype=np.float32)
    request[:, :, 0, 0] = np.arange(k)
    b = dict(
        key=np.array(["79-Pangaea-6-native", "73-Towns-0"]),
        hashes=np.tile(np.arange(k), (n, 1)),
        opening=opening,
        scheduled=np.ones(n),
        state=np.zeros((n, d.r.N, d.r.STATIC), dtype=np.float32),
        request=request,
        y=y,
    )
    return d.Panel(b, [None] * n, "stub", True).check("dev")


def test_wider_menu_can_raise_the_ceiling_and_harm_the_second_community():
    panel = fixture()
    scores = np.zeros_like(panel.b["hashes"], dtype=float)
    scores[:, 13] = 1
    report = e.compare(
        panel.b["y"][:, :, 0, 0], panel.b["opening"][:, 0], panel.valid(), scores, 25
    )
    assert report["additionalBest"] == report["improved"] == report["harmed"] == 1
    assert report["opportunity100"] == 7
    assert report["realized100"] == 0
    assert report["realizedPooled100"] == -5
    assert report["extraMiss100"] == report["regret100"] == 7
    assert report["extraMissPooled100"] == 8.5


def test_incomplete_union_excludes_row_for_all_widths_and_aliases_never_win():
    panel = fixture()
    z = np.zeros((panel.rows, panel.arms))
    z[0, 37] = 100
    panel.b["hashes"][0, 37] = 0
    z[0, 0] = z[0, 13] = 1
    assert e.select(z, panel.valid(), 49).tolist() == [0, 0]
    panel.b["y"][0, 48, 0, 0] = np.nan
    data = dict(runs=["test"], scores=z[None], base=z[None, :, :13])
    with pytest.raises(ValueError, match="invalid union rows"):
        list(e.choices(panel, data))


def test_visibility_collision_separates_masks_from_values_and_exact_duplicate():
    panel = fixture()
    panel.b["hashes"][0, 38] = 0
    q = panel.b["request"]
    q[0, [13, 14, 38]] = q[0, 0]
    q[0, 13, 0, 0] = -0.0
    panel.b["y"][0, 13, 1, 3] = np.nan
    panel.b["y"][0, 14, 1, 4] = 7.0
    (record,) = u.collisions(panel)
    assert record["slots"] == [0, 13, 14]
    assert record["people"] == [True, False]
    assert record["masks"] == [0, 1]
    assert record["different"] == [["people"], [d.t.TARGETS[4]]]


def test_distinct_within_each_block_and_zero_inversion():
    panel = fixture()
    panel.b["hashes"][0, 14] = 13
    panel.b["hashes"][0, 19] = 13
    blocks = {key: valid for key, _, valid in e.blocks(panel)}
    assert blocks["donors"][0].sum() == 6
    assert blocks["prices"][0].sum() == 7
    original = d.Panel(
        {k: (v[:, :13] if k in u.SLOTS else v) for k, v in panel.b.items()},
        panel.edges,
        "old",
        True,
    )

    def zero(x, edges):
        return np.zeros((*x.shape[:2], len(d.H), d.t.D), dtype=np.float32)

    saved, err = e.evaluate(panel, original, np.ones((len(d.H), d.t.D)), zero)
    assert len(err) == 32
    assert all(q["effect"] == q["effectZero"] for q in err)
    rows = dict(runs=["zero"], **{k: v[None] for k, v in saved.items()})
    assert len(list(e.choices(panel, rows))) == 10
    effects = list(e.impacts(panel, rows))
    assert len(effects) == 16 * len(e.TASKS)
    assert all(q["error"] == q["zero"] for q in effects)


def test_replayed_history_ignores_only_new_refusals():
    events = [dict(slot=None), dict(slot=12), dict(slot=13)]
    key, initial, n, logs = u.replay(
        dict(key="fixture", initial="sha", rows=1, log=[dict(events=events)])
    )
    assert (key, initial, n) == ("fixture", "sha", 1)
    assert logs == [dict(events=events[:2])]
