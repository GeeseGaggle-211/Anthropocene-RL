"""Public generated-world inputs and independent replay of opportunity-cost evidence."""

import gzip
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import coastal_probe as sea
from anthropocene_rl.three_graph import landscape_collect as collect
from anthropocene_rl.three_graph import landscape_data as data
from anthropocene_rl.three_graph import landscape_probe as net
from anthropocene_rl.three_graph import landscape_report as report
from anthropocene_rl.three_graph import opportunity_report as common

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


@pytest.mark.parametrize("panel", ("world", "coast"))
def test_replay_all_choices(panel):
    raw = common.arrays(OUT / f"{panel}.npz")
    published = json.loads((OUT / f"{panel}.json").read_text())
    assert published["test"]["actions"] == len(raw["truth"]) == raw["sizes"].sum()
    assert all(z in raw["policies"] for z in ("mean", "nearest", "ridge", "trees", "interaction"))
    assert np.all(raw["picks"] < raw["sizes"][None, :, None])
    splits = np.cumsum(raw["sizes"])[:-1]
    primary = np.split(raw["primary"], splits, axis=1)
    expected = np.stack([np.argsort(-k, axis=1, kind="stable")[:, :3] for k in primary], axis=1)
    np.testing.assert_array_equal(expected, raw["shortlist"])
    recomputed = report.score(raw, {})
    for key in ["comparators", "means", "per_fit", "effects", "paired"]:
        assert recomputed[key] == published[key]
    if panel == "world":
        assert tuple(raw["fields"]) == data.FIELDS
        assert set(raw["panel"]) == set(collect.SHAPES)
        for name in collect.SHAPES:
            mask = raw["panel"] == name
            values, counts = np.unique(raw["index"][mask], return_counts=True)
            np.testing.assert_array_equal(values, collect.AGES)
            assert np.all(counts == 10)
        test = published["test"]
        assert test["work/ordered"] > test["work/delivered"] > 0
        for k in (
            "hunt",
            "fish",
            "gather",
            "products",
            "deliveries",
            "migrants",
            "daughters",
            "enterprise",
        ):
            assert test["realized/" + k] > 0
        for k in ("Watercraft", "AnimalHusbandry", "Dairying", "Netmaking", "Plough", "KilnFiring"):
            assert test["mastered/" + k] > 0
    else:
        assert tuple(raw["fields"]) == sea.FIELDS
        assert report.coastal(raw) == published["skills"]
        np.testing.assert_array_equal(raw["index"], np.tile(np.arange(8), 48))
        outcomes = raw["truth"].reshape(48, 8, 10, -1)
        assert (
            not outcomes[:, ::2, :, 3].any()
            and (outcomes[:, 1::2, :, 3] > 0).sum() == published["test"]["offshore"]
        )
        for j in range(3):
            present = [i for i in range(8) if i >> j & 1]
            assert not outcomes[:, present, :, 6 + j].any()


@pytest.mark.skipif(not os.getenv("ANTHROPOCENE_CAPITAL_PROBE"), reason="requires native lab")
def test_generate_and_rebind_a_real_public_menu(tmp_path):
    probe = os.environ["ANTHROPOCENE_CAPITAL_PROBE"]
    path = tmp_path / "tiny.gz"
    collect.collect(probe, path, 73, "Pangaea", [0], 1)
    with gzip.open(path, "rt") as f:
        raw = json.loads(next(f))
    row = data.decode(raw)
    assert row.y.isfinite().all() and len(row.y) == len(raw["requests"])
    # Published answers have no influence on any actor request.
    assert collect.proposals(row.view, 73, row.t, raw["owner"]) == raw["requests"]
    with pytest.raises(ValueError, match=r"partial|public"):
        invalid = raw["requests"][0].copy()
        invalid["orders"] = [
            dict(Kind="Move", Entity=raw["requests"][0]["orders"][0]["Entity"], Destination=333)
        ]
        data.Catalog(row.view).program(invalid, data.Counter())
    batch, spec, _ = net.specification([row])
    b, y = batch[0]
    other = data.decode(dict(raw, requests=raw["requests"][::-1], labels=raw["labels"][::-1]))
    reverse = data.batches([other], data.d.Registry(spec["names"]), spec["columns"], spec["acts"])[
        0
    ][0]
    for arm in net.base.ARMS:
        model = net.Network(arm, "detached", spec)
        _, contrast = model.objective(b, y)
        contrast.backward()
        assert all(
            z.grad is None for k, z in model.named_parameters() if not k.startswith("heads.")
        )
        with torch.no_grad():
            for normal, flipped in zip(model.predict(b), model.predict(reverse), strict=True):
                torch.testing.assert_close(normal, flipped.flip(0), atol=1.0e-5, rtol=1.0e-5)


@pytest.mark.skipif(
    not os.getenv("ANTHROPOCENE_COASTAL_PROBE"), reason="requires separate coastal build"
)
def test_held_coastal_native_replay():
    probe = os.environ["ANTHROPOCENE_COASTAL_PROBE"]
    published = json.loads((OUT / "coast.json").read_text())
    subprocess.run(["dotnet", probe, "--checks"], check=True)
    raw = subprocess.check_output(["dotnet", probe, "83"])
    assert hashlib.sha256(raw).hexdigest() == published["sha256"]["83.jsonl"]
