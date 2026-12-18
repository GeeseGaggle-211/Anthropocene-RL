"""Fresh proposals are full active samples and ties preserve multiplicity."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import redraw_probe as q
from anthropocene_rl.three_graph import redraw_report as d

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def test_ties_comparison_and_ordinal_keys():
    ids = [q.key("Towns", 3, 2, 79, j) for j in range(4)]
    assert len(set(ids)) == 4 and ids[0] == q.p.a.key("Towns", 3, 2, 79)
    assert ids[1] != q.key("Towns", 3, 2, 73, 1)
    y = np.array([[[[3, 1], [3, 1], [3, 4], [2, 5]]]], float)
    z = np.stack((y, np.zeros_like(y), -y))
    ref, scores, people = d.evaluate(y, z, np.array([[2.5, 6]]))
    np.testing.assert_allclose(ref[0, :, 1], [2.75, 2.75])
    np.testing.assert_allclose(ref[0, :, 3], [0, 1])
    np.testing.assert_allclose(scores[0, 0, :, 0], 0)
    np.testing.assert_allclose(scores[0, 0, :, 3:5], 1)
    np.testing.assert_allclose(scores[1, 0, :, 2], 0)
    np.testing.assert_allclose(scores[1, 0, :, 6], [0.25, 0])
    np.testing.assert_allclose(people[:, 0], [[3, 4], [2.75, 2.75], [2, 5]])
    ix = np.arange(20 * 2 * 4).reshape(20, 2, 4)
    raw = dict(indices=ix, counts=np.array([80, 80]))
    panels = dict(d.menus(raw))
    assert len(panels) == 40
    assert panels["diverse"].shape == (2, 2, 4)
    for j, k in enumerate(q.PANELS["diverse"]):
        np.testing.assert_array_equal(panels["diverse"][:, :, j], panels[k + "/1"][:, :, 0])
    for name, names in q.PANELS.items():
        for start in range(4):
            selected = panels[f"{name}_independent{start}"]
            for i, k in enumerate(names):
                np.testing.assert_array_equal(
                    selected[:, :, i], panels[k + "/4"][:, :, (start + i) % 4]
                )


@pytest.mark.skipif(not PROBE, reason="native order")
@torch.no_grad()
def test_native_fresh_orders_are_public_and_repeated(tmp_path):
    q.u.u.settle(tmp_path, PROBE, 83, n=1)
    [(row, raw)] = q.u.u.towns(tmp_path, 83, n=1)
    _, spec, _ = q.p.net.specification([row])
    seed = 73
    torch.manual_seed(seed)
    actors = {f"{arm}_joint_{seed}": q.p.actor(arm, "joint", spec) for arm in q.p.a.base.ARMS}
    actors.update(dict(previous_73=None, equal_73=None))
    group = [dict(view=raw["view"], t=raw["t"], owner=raw["owner"])]
    shape = q.u.u.TOWN
    [samples] = q.records(group, shape, actors, spec)
    prior = dict(lookup={}, requests=[], traces={})
    q.u.publish(group, [prior], shape, "pooled", spec, actors)
    for name, draws in samples["traces"].items():
        original = prior["traces"][q.source(name)]
        assert draws[0]["logp"] == original["logp"] and len(draws) == q.COUNT
        assert samples["requests"][draws[0]["index"]] == prior["requests"][original["index"]]
    with q.gzip.open(tmp_path / f"drafts-{shape}.gz", "xt") as f:
        f.write(json.dumps(samples) + "\n")
    q.u.u.settle(tmp_path, PROBE, 83, direct=True, n=1)
    [(drawn, _)] = q.u.u.towns(tmp_path, 83, direct=True, n=1)
    assert 1 < len(drawn.y) <= len(actors) * q.COUNT


def test_published_redraw():
    doc = json.loads((OUT / "redraw.json").read_text())
    data = d.r.arrays(OUT / "redraw.npz")
    old = d.r.arrays(OUT / "union.npz")
    assert doc["reference"] == d.u.checksum(OUT / "union.npz")
    assert doc["decisions"] == 384 and doc["proposed"] == 30720
    expected = {f"{method}/{size}" for method in q.KINDS for size in (1, 2, 4)}
    for panel in ("diverse", "simple"):
        expected.add(panel)
        expected.update(f"{panel}_independent{j}" for j in range(4))
    assert set(doc["catalogs"]) == expected and len(expected) == 40
    for k, v in d.summary(data, old).items():
        assert doc[k] == v
    with pytest.raises(ValueError, match="incomplete"):
        d.validate(dict(data, indices=data["indices"] + 1), old)
