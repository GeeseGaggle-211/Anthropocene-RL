"""The matching term is allowed to change, the measured economic choices are not."""

import gzip
import json
import os
import subprocess

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import field_neighbor_report as r

n, p, d = r.n, r.p, r.d
PROBE = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")


def test_interventions_pair_same_roots_and_same_skills():
    # Input stream is original A and B across roots, then new A' and B'.
    values = torch.tensor([1, 10, 2, 20, 5, 15, 7, 24])
    x = n.interleave(values.repeat_interleave(n.PARTS))
    assert x[:: n.PARTS].tolist() == [1, 10, 5, 15, 2, 20, 7, 24]
    far = n.contrasts(x, "far")
    near = n.contrasts(x, "near")
    assert far[..., 0].tolist() == [[9, 10], [18, 17]]
    assert near[..., 0].tolist() == [[4, 5], [5, 4]]
    assert far.shape == near.shape == (2, 2, n.PARTS)
    with pytest.raises(ValueError):
        n.interleave(x[1:])
    with pytest.raises(ValueError):
        n.contrasts(x, "nearby")


def test_full_and_targeted_heads_differentiate_one_intervention():
    g = torch.Generator().manual_seed(73)
    raw = torch.randn(n.WIDTH, d.N, 7, generator=g)
    y = torch.randn(n.WIDTH, d.N, len(p.FIELDS), generator=g)
    spec = p.norms(raw, torch.arange(len(raw)), y)
    scale = n.scales(y, spec)
    net = p.Readout(spec)
    reference = net.losses(raw, y)[:2]
    for kind in n.LOSSES:
        net.zero_grad(set_to_none=True)
        losses = n.terms(net, raw, y, scale, kind)
        torch.testing.assert_close(reference, losses[:2])
        assert len(losses) == (2 if kind == "single" else 3)
        losses.mean().backward()
        assert all(a.grad is not None and torch.isfinite(a.grad).all() for a in net.parameters())
    x = torch.zeros_like(y)
    i = n.PAIRS[0][0]
    x[n.PARTS : 2 * n.PARTS, i * 3 : i * 3 + 3, n.FARM] = 7
    assert n.jobs(n.contrasts(x, "far"))[0, 0, :, 0].eq(7).all()
    # Constant changes across all proposed jobs vanish.
    torch.testing.assert_close(n.jobs(x), n.jobs(x + 4))
    assert r.coverage(n.jobs(y))["near"]["pairs"] == n.WIDTH // 2


def test_pairs_that_a_public_actor_cannot_distinguish():
    z = torch.tensor([3.0, 4.0, -2.0, 7.0]).repeat_interleave(n.PARTS).unsqueeze(-1)
    ids = np.repeat(np.array([["a", "x"], ["b", "y"], ["a", "x"], ["c", "z"]]), n.PARTS, axis=0)
    table = r.coverage(z, ids)
    assert table["far"]["identical"] == 0
    assert table["near"]["identical"] == n.PARTS
    assert table["near"]["hidden"] == [n.PARTS]
    assert table["near"]["visible"] == [0]
    assert table["near"]["indistinguishable_loss"] == [0.5]
    ids[-2 * n.PARTS, 1] = "b"
    with pytest.raises(ValueError, match="changed projection"):
        r.coverage(z, ids)


@pytest.mark.skipif(not PROBE, reason="native nearby field pair")
def test_native_neighbors_and_stream_boundaries(tmp_path):
    near, base = tmp_path / "nearby", tmp_path / "herds"
    near.mkdir()
    base.mkdir()
    for cmd, path in (("--herds", base / "73.jsonl.gz"), ("--field-neighbors", near / "73.gz")):
        line = ["dotnet", PROBE, cmd, "73", "1"]
        output = subprocess.check_output(line)
        with gzip.open(path, "wb") as out:
            out.write(output)
    rows = list(d.blocks(near, 73, 1, nearby=True))
    assert len(rows) == d.STRIDE
    for j in range(n.PARTS):
        d.audit_pair(rows[j][0], rows[j + n.PARTS][0])
    for cmd, seed in (("--field-neighbors", 83), ("--field-transfer", 79)):
        assert subprocess.run(["dotnet", PROBE, cmd, str(seed), "1"], check=False).returncode == 2
    with pytest.raises(ValueError, match="training only"):
        next(d.blocks(near, 83, 1, nearby=True))


def test_saved_coverage_and_policy_interventions():
    path = r.r.OUTPUT
    data = r.r.arrays(path / f"{r.KEY}.npz")
    doc = json.loads((path / f"{r.KEY}.json").read_text())
    refs = [path / f"{k}.npz" for k in r.REF]
    assert doc["sha256"] == {a.name: d.checksum(a) for a in refs}
    assert len(doc["history"]) == 72
    assert len(doc["held"]) == 3
    for key, value in r.summary(data, [r.r.arrays(a) for a in refs]).items():
        assert value == doc[key]
    assert all(t["pairs"] == 1536 for t in doc["coverage"].values())
    assert doc["coverage"]["near"]["public"] == 2244
    assert doc["coverage"]["near"]["identical"] == 828
    assert doc["coverage"]["near"]["hidden"] == [18, 2, 2]
    assert doc["coverage"]["far"]["identical"] == 0
    assert "native_then_script" not in doc["field"]["menu"]
    for panel, records in [("uneven", r.r.arrays(refs[2])), ("nearby", data)]:
        menu = doc[panel]["menu"]
        for ref, label in [("opening", "native_then_script"), ("native", "native")]:
            assert menu[label]["complete"] == pytest.approx(
                np.mean(records[ref][..., r.c.J["complete"]], dtype=float)
            )
    assert np.isfinite(data["scores"]).all()
