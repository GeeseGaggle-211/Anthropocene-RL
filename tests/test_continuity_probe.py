"""Selection, visibility and paired accounting for receding-horizon service proposals."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from anthropocene_rl.three_graph import continuity_probe as p
from anthropocene_rl.three_graph import continuity_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_independent_objectives_and_first_ties():
    queries = [(["a", "b", "c"], {"keep-3": 1, "keep-2": 2}, 1), (["d", "e"], {"add-3": 1}, 1)]
    z = torch.zeros((5, len(p.p.FIELDS)))
    z[:, p.p.FIELDS.index("first_people")] = torch.tensor([0, 2, 2, 0, 5])
    z[:, p.p.FIELDS.index("first_food")] = torch.tensor([0, 2, 3, 5, 0])
    result = list(p.compare(queries, z, -z, "first_people"))
    assert [k for k, _ in result] == ["b", "e"]
    assert all(q["diff_readout"] and q["diff_target"] for _, q in result)
    assert result[0][1]["source"] == "keep-3"
    assert result[1][1]["choices"] == 2 and result[1][1]["index"] == 1
    result = list(p.compare(queries, z, None, "first_food"))
    assert [k for k, _ in result] == ["c", "d"]
    assert "diff_readout" not in result[0][1]
    z[0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        list(p.compare(queries, z, None, "first_food"))


def test_policy_factorial_and_timing():
    assert len(p.CONTROLS) == 18 and len(p.SCRIPTS) == 5 and len(p.MODELS) == 48
    assert len(set(p.POLICIES)) == len(p.POLICIES)
    for k in p.MODELS:
        goal, view, arm, head, seed = p.MODELS[k]
        assert goal in p.OBJECTIVES and view in ("plain", "services")
        assert head in p.CHANNELS and seed in p.p.d.TRAINING
        assert arm in p.p.net.base.ARMS


def test_service_deployment_results():
    path = OUT / "continuity.json.gz"
    base = OUT / "wego.json.gz"
    published = json.loads((OUT / "continuity.json").read_text())
    assert published.pop("sha256") == {
        q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in (base, path)
    }
    rows = r.wr.load(path)
    assert len(rows) == 639
    assert json.loads(json.dumps(r.summary(rows, r.wr.load(base)))) == published
    broken = next(q for q in rows if q["name"] in p.MODELS)
    next(iter(broken["log"][0]["metadata"].values()))["diff_target"] = 4
    with pytest.raises(ValueError, match="invalid decision"):
        r.decisions([broken])
