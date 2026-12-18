"""First acquisition, useful work, observation isolation and public equivalence."""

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

from anthropocene_rl.three_graph import practice_data as d
from anthropocene_rl.three_graph import practice_probe as n
from anthropocene_rl.three_graph import practice_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_distinct_opportunities_thresholds_and_trades():
    y = np.zeros((2, 72, len(d.FIELDS)))
    y[:, 0, 0] = 2
    y[:, 1, r.J["received"]] = 2
    y[:, 1, r.J["paid"]] = 2
    y[:, 2, r.J["received"]] = 4
    y[:, 2, r.J["paid"]] = 8
    y[:, 6, r.J["production"]] = 10
    y[:, 7, r.J["production"]] = 4
    y[:, 3, r.J["credit/Pottery"]] = np.log1p(20)
    y[:, 7, r.J["credit/Pottery"]] = np.log1p(17)
    y[:, 3, r.J["opened/Pottery"]] = 1
    y[:, 7, r.J["opened/Pottery"]] = 1
    raw = dict(truth=y, gaps=np.ones((2, r.S)))
    a = r.choose(torch.from_numpy(y), raw, True)
    assert np.all(a["first"][:, 1] == 3)
    assert np.all(a["direct"][:, 1] == 7)
    assert np.all(a["practice"][:, 1] == 3)
    assert np.all(a["rule"][:, 1] == 7)
    assert np.all(a["errors"] == 0)
    assert np.all(a["bid"][:, 0] == np.array([2, 1, 0]))
    relative = r.choose(torch.from_numpy(y + 60), raw, False)
    assert np.all(relative["rule"] == 255)
    assert np.allclose(relative["errors"], 0)
    assert np.array_equal(a["first"], relative["first"])


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="native economic fixture")
def test_first_credit_timing_climate_and_matched_models(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "HELD", 1)
    text = subprocess.check_output(
        ["dotnet", os.environ["ANTHROPOCENE_CAPITAL_PROBE"], "--practice", "83", "1"]
    )
    raw = list(map(json.loads, text.splitlines()))
    with gzip.open(tmp_path / "83.jsonl.gz", "wb") as f:
        f.write(text)
    x = d.read(tmp_path, [83])
    assert len(x) == 12 and x[0].row.x == x[3].row.x and x[0].row.view == x[2].row.view
    job = 21
    assert x[1].y[job, r.J["Pots"]] == x[3].y[job, r.J["Pots"]] > 0
    assert x[1].y[job, r.J["opened/Pottery"]] == 1 and x[3].y[job, r.J["opened/Pottery"]] == 0
    copy_row = copy.deepcopy(raw[1])
    for a in copy_row["branches"][21:24]:
        a["first"]["credit"][1] = 0
    with pytest.raises(ValueError, match="credited"):
        d.decode(copy_row)
    sample = copy.deepcopy(raw[0])
    sample["branches"][0]["first"]["AnimalFood"] += 1
    with pytest.raises(ValueError, match="future prices"):
        d.decode(sample)
    sample = copy.deepcopy(raw[1])
    sample["cold"] = True
    sample["index"] = 8
    sample["native"]["y"]["food"] = 999
    sample["branches"][0]["y"]["animals"] = 0
    assert d.decode(sample).row.public == x[1].row.public
    fit, spec, _ = n.setup(x)
    ((b, y, links),) = fit
    for arm in n.p.ARMS:
        models = []
        for variant in n.VARIANTS:
            torch.manual_seed(73)
            model = n.Forecast(arm, variant, spec)
            models.append(model)
            assert all(
                torch.equal(q, models[0].get_parameter(k)) for k, q in model.named_parameters()
            )
            sum(model.objective(b, y, links)).backward()
            assert all(t.grad is None or t.grad.isfinite().all() for t in model.parameters())
            changed = links.clone()
            changed[..., 4:] = torch.nan
            forecast = model.predict(b, changed)[0]
            assert forecast.isfinite().all().item() == (variant != "linked")
    ratings = r.physical(x)
    observed = torch.from_numpy(ratings["truth"])
    # Average the two climate outcomes, the best squared-error predictor
    # given a uniform prior within each identical public pair.
    avg = observed.reshape(3, 2, 2, d.N, -1).mean(1, keepdims=True)
    mean = avg.expand(-1, 2, -1, -1, -1).reshape(observed.shape)
    result = r.choose(mean, ratings, True)
    ratings.update(
        names=np.array(["public"]),
        absolute=np.array([True]),
        **{k: z[None] for k, z in result.items()},
    )
    assert r.summarize(ratings)["skills"]["Pottery"]["mastery_disagreements"] > 0
    ratings["first"][0, 0, 0] = 71
    with pytest.raises(ValueError, match="identical"):
        r.summarize(ratings)


def test_published_practice_margins():
    raw = r.r.arrays(OUT / "practice.npz")
    info = json.loads((OUT / "practice.json").read_text())
    assert len(info["training"]) == 18
    assert len(raw["names"]) == 42
    for k, z in r.summarize(raw).items():
        assert z == info[k]
    assert info["proposals"] == 27648
    assert info["skills"]["Dairying"]["first"] > 0
    assert info["skills"]["Netmaking"]["first"] > 0
    assert info["skills"]["FishWeirs"]["first"] > 0
    np.testing.assert_array_equal(
        raw["truth"][..., d.LEARN],
        (np.expm1(raw["truth"][..., d.CREDIT]) >= raw["gaps"][:, None])
        & (raw["gaps"][:, None] > 0),
    )


@pytest.mark.skipif(not os.getenv("RUN_PRACTICE_REPLAY"), reason="complete native replay")
@pytest.mark.parametrize("seed", [73, 79, 83])
def test_all_practice_replays(seed):
    info = json.loads((OUT / "practice.json").read_text())
    cmd = [
        "dotnet",
        os.environ["ANTHROPOCENE_CAPITAL_PROBE"],
        "--practice",
        str(seed),
        str(d.HELD if seed == 83 else d.FIT),
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        digest = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        assert proc.wait() == 0
    assert digest == info["sha256"][str(seed)]


def test_first_discovery_and_price_paid_vs_repeating_one_recipe_per_skill():
    from anthropocene_rl.three_graph import practice_costs as costs

    x = r.r.arrays(OUT / "practice.npz")
    report = json.loads((OUT / "practice-costs.json").read_text())
    assert report["source"] == r.checksum(OUT / "practice.npz")
    assert tuple(report["skills"]) == d.SKILLS
    table = np.array(report["counts"])
    got = costs.compare(x, table)
    assert got == report["groups"]
    qty = got["all"]["count"] - got["fixed_misses"]["count"]
    assert qty == 930
    check = json.loads((OUT / "practice.json").read_text())["groups"]["all"]
    for k, m in got["all"]["comparisons"]["first"].items():
        assert m["hit"] == check["learning"][k]["hit"]
        assert m["within_tenth"] <= m["hit"] and m["extra"] >= 0
    with pytest.raises(ValueError, match="invalid training"):
        costs.compare(x, table.T)
