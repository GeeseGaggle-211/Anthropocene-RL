"""Verify causal contrasts, public species attributes and native labels."""

import copy
import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import herd_data as h
from anthropocene_rl.three_graph import herd_probe as n
from anthropocene_rl.three_graph import herd_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_one_state_change_at_a_time(monkeypatch):
    # Encode deliberately different effects for each axis. Misplacing
    # the species or land axis must spoil at least one contrast.
    shape = (1, *r.SHAPE[1:])
    programs = (*shape, len(h.CHOICES), 3)
    monkeypatch.setattr(r, "SHAPE", shape)
    monkeypatch.setattr(r, "PROGRAMS", programs)
    truth = torch.zeros((*programs, len(h.FIELDS)))
    _, soil, grass, breed, dairy = torch.meshgrid(*map(torch.arange, shape), indexing="ij")
    y = truth[..., 0]
    y[..., 0, :] = 100 * soil[..., None]
    y[..., 1, :] = (0.5 + 10 * dairy + 3 * breed)[..., None]
    y[..., 6, :] = y[..., 1, :] + 80 * grass[..., None]
    truth[..., h.FIELDS.index("received")] = torch.tensor([0, 2, 1])
    truth[..., h.FIELDS.index("grazing")][..., 6, :] = 5
    data = dict(
        truth=truth.numpy(),
        fields=np.array(h.FIELDS),
        herds=np.array(h.HERDS),
        plans=np.array(h.CHOICES),
        policies=np.array(["perfect", "zero"]),
        native_fields=np.array(r.p.MEASURES),
        native=np.zeros((*shape, len(r.p.MEASURES))),
    )
    first = r.compact(truth)
    second = r.compact(torch.zeros_like(truth))
    for k in first:
        data[k] = np.stack([first[k], second[k]])
    doc = r.evaluation(data)
    for section in doc["sections"].values():
        assert section["mean"]["perfect"]["menu"] == section["mean"]["perfect"]["price"] == 0
        assert section["mean"]["zero"]["price"] == 2
        for field, amount in (("dairying", 10), ("better_fields", -100), ("better_pasture", 80)):
            q = section["comparisons"][field]
            assert q["average"] == amount
            assert q["mean"]["perfect"]["sign"] == 1
            assert q["mean"]["zero"]["mae"] == abs(amount)
    assert doc["orders"]["grazing"]["mean"]["zero"]["mae"] == 5
    data["first"][0, 0, 0, 0, 0, 0] = 255
    with pytest.raises(ValueError, match="invalid selection"):
        r.evaluation(data)


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native lab")
def test_identical_requests_and_species_mask(monkeypatch, tmp_path):
    cmd = ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], "--herds", "73", "1"]
    raw = subprocess.check_output(cmd)
    with gzip.open(tmp_path / "73.jsonl.gz", "wb") as f:
        f.write(raw)
    monkeypatch.setattr(h, "TRAIN", 1)
    cases = h.read(tmp_path, [73])
    assert len(cases) == 6 and all(len(z.row.x) == 48 for z in cases)
    rules = cases[0].rules
    for species in h.SINGLE:
        assert bool(rules[species]["milk"]) == (species not in ("bison", "antelope"))
        assert bool(rules[species]["draft"]) == (species == "cattle")
    # Before accepting any imported cattle, domestic antelope have no milking benefit.
    j = h.FIELDS.index("firstProducts")
    torch.testing.assert_close(cases[2].y[:, j], cases[3].y[:, j])
    hidden = json.loads(raw.splitlines()[0])
    changed = copy.deepcopy(hidden)
    changed["branches"][0]["y"]["land"] += 127
    changed["grass"] += 33
    changed["field"] += 11
    altered = h.decode(changed)
    assert not torch.equal(altered.y, cases[0].y)
    assert altered.row == cases[0].row
    batches, spec, _ = n.setup(cases)
    assert not any(k.startswith("rule/") for k in spec["columns"])
    assert "animal/camel" not in spec["columns"]
    b, y, (x, traits) = batches[0]
    for arm in n.p.ARMS:
        for v in n.VARIANTS:
            torch.manual_seed(73)
            model = n.Forecast(arm, v, spec)
            scores = model.predict(b, (x, traits))
            assert torch.isfinite(scores[1]).all()
            if v != "traits":
                z = model.predict(b, (x, torch.full_like(traits, torch.nan)))
                for u, ref in zip(z, scores, strict=True):
                    assert torch.equal(u, ref)
            sum(model.objective(b, y, (x, traits))).backward()
            assert all(
                torch.isfinite(t.grad).all() for t in model.parameters() if t.grad is not None
            )


def test_all_stored_herd_opportunities():
    stated = json.loads((OUT / "herds.json").read_text())
    raw = r.r.arrays(OUT / "herds.npz")
    assert len(raw["policies"]) == 43 and len(stated["training"]) == 18
    assert stated["sections"]["all"]["reference"]["offers"] == 98304
    for k, q in r.evaluation(raw).items():
        assert stated[k] == q


@pytest.mark.skipif(not os.getenv("RUN_HERD_REPLAY"), reason="complete native replay")
@pytest.mark.parametrize("seed", [73, 79, 83])
def test_all_herd_openings_replay(seed):
    doc = json.loads((OUT / "herds.json").read_text())
    name = f"{seed}.jsonl.gz"
    cmd = [
        "dotnet",
        os.environ["ANTHROPOCENE_CAPITAL_PROBE"],
        "--herds",
        str(seed),
        str(h.HELD if seed == 83 else h.TRAIN),
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        digest = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        assert proc.wait() == 0
    assert digest == doc["sha256"][name]
