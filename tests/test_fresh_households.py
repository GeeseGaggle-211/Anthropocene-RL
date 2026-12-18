"""Adjudication of direct household choices and their natural continuations."""

import json
import os
import subprocess

import numpy as np
import pytest

from anthropocene_rl.three_graph import household_report as h

f = h.f
d = f.d
c = f.c


def test_short_run_separates_foregone_today_and_later():
    x = np.zeros((5, 2, 4, len(h.X)))
    old = x.copy()
    x[1, :, 0, h.X["first_score"]] = 0.015
    x[1, 0, -1, h.X["people"]] = -1
    x[1, 1, -1, h.X["missing"]] = 3
    z = h.shifts(old, x)
    assert z["score_up"] == 2
    assert z["score_up_lost_people"] == z["score_up_more_missing"] == 1
    assert z["gain"][-1][h.X["missing"]] == 0.3
    with pytest.raises(ValueError, match="inspection"):
        c.command("fake", "follow", 0, c.ROOTS + 1)


def test_interaction_averages_quotes_then_draws_before_comparing_openings():
    x = np.zeros((3, 2, 2, 1, 1))
    x[1, 0, 0] = 8
    x[1, 1, 1] = -4
    x[2, :, :] = -1
    same = np.array([[True, True], [False, False], [False, False]])
    report = h.paired_effect(x, same)
    assert report["overall"] == [[0]]
    assert report["positive"] == report["negative"] == [[1]]
    assert report["leave_one_min"] == [[-0.5]]
    assert report["leave_one_max"] == [[0.5]]
    assert report["by_ask"] == report["by_run"] == [[[1]], [[-1]]]
    with pytest.raises(ValueError, match="identical request"):
        h.paired_effect(x, np.ones_like(same))


def test_fresh_trajectory_reproduces_first_receipts_and_total():
    probe = os.getenv("ANTHROPOCENE_CAPITAL_PROBE")
    if not probe:
        pytest.skip("live native continuations")
    views = list(
        map(
            json.loads,
            subprocess.check_output(c.command(probe, "views", 0, 1), text=True).splitlines(),
        )
    )
    assert len(views) == 3
    assert (
        subprocess.run(["dotnet", probe, "--household", "0", "1", "73"], check=False).returncode
        == 2
    )
    orders = []
    for i, q in enumerate(views):
        c.opening(q, i)
        v = c.c.c.Observation.decode(q["view"])
        plans, slots = c.c.base.menu(v, 83, 0)
        orders.append([plans[slots["continue/" + mode]] for mode in ("off", "half")])

    def launch(mode):
        data = "".join(json.dumps(x) + "\n" for x in orders)
        doc = subprocess.check_output(c.command(probe, mode, 0, 1), input=data, text=True)
        return iter(map(json.loads, doc.splitlines()))

    a, b = launch("targets"), launch("follow")
    for v, p in zip(views, orders, strict=True):
        assert next(a) == next(b) == v
        assert set(next(a)) == {"outlook"}
        pair = [next(a), next(a)]
        c.c.verify_pair(p, pair)
        for item in pair:
            later = next(b)
            assert later["ask"] == item["ask"]
            f.series(later["native"], item["native"])
            for x, y in zip(later["labels"], item["labels"], strict=True):
                z = f.series(x, y)
                assert z.shape == (6, len(f.J))
                with pytest.raises(ValueError):
                    f.series(x, dict(y, animals=y["animals"] + 1))
    assert not list(a) and not list(b)


def test_preserve_every_selected_tie_and_unedited_simple_order():
    a = d.r.arrays(d.OUT / "target-transfer.npz")
    b = d.r.arrays(d.OUT / "herd-prior.npz")
    size = a["sizes"][: c.N].sum()
    for k in ("which", "taken", "by_ask"):
        a[k] = a[k][:size]
    for k in (
        "sizes",
        "slots",
        "population",
        "need",
        "animals",
        "mixed",
        "stock",
        "wood",
        "native_ask",
    ):
        a[k] = a[k][: c.N]
    for k in ("fine", "coarse"):
        for item in (a, b):
            item[k] = item[k][:, : c.N]
    e = f.elections(a, b)
    assert e["ids"].shape[:2] == (c.N, 146)
    orig = e["keys"][:, 2] == "original"
    assert orig.sum() == len(c.c.ACTORS)
    assert np.all(e["weights"][:, orig, 0] == 1)
    for j in range(c.N):
        assert set(a["slots"][j, :, 0]) <= set(f.take(e, j))
    # Make a synthetic tie crossing two valid distinct requests.
    k = list(a["selectors"]).index("rough")
    g = np.where(
        (e["keys"][:, 0] == f.LEARNED[0]) & (e["keys"][:, 1] == "73") & (e["keys"][:, 2] == "rough")
    )[0][0]
    draws = e["ids"][:, g]
    i = np.where(draws[:, 0] != draws[:, 2])[0][0]
    actor = list(c.c.ACTORS).index(f.LEARNED[0] + "_73")
    a["fine"][k, i, actor, 1] = b["fine"][0, i, actor, 1] = 5
    z = f.elections(a, b)
    assert z["weights"][i, g, 0] == z["weights"][i, g, 2] == 0.5
    assert set(draws[i, [0, 2]]) <= set(f.take(z, i))


def test_fresh_saved_predictions():
    doc = json.loads((d.OUT / "fresh-households.json").read_text())
    files = [d.r.arrays(d.OUT / k) for k in (d.PRIMARY, d.EXTRA)]
    for k, v in d.report(*files).items():
        assert v == doc[k]
    for name, value in doc["reference"].items():
        assert d.s.checksum(d.OUT / name) == value


def test_fresh_saved_follow_up():
    doc = json.loads((d.OUT / f"{h.DEST}.json").read_text())
    for name, value in doc["reference"].items():
        assert d.s.checksum(d.OUT / name) == value
    files = [d.r.arrays(d.OUT / k) for k in (d.PRIMARY, d.EXTRA)]
    raw = d.r.arrays(d.OUT / f"{h.DEST}.npz")
    for k, v in h.report(*files, raw).items():
        assert v == doc[k]
    first = json.loads((d.OUT / "fresh-households.json").read_text())
    for arm, groups in doc["ordinary_choice"].items():
        for group, z in groups.items():
            checks = first["transitions"][arm][group]
            assert z["changed_on"] == checks["switched_on"]
            assert z["changed_off"] == checks["switched_off"]
            assert z["other"] == checks["unchanged_mode_different_order"]
            means = doc["groups"][group]["proposers"]
            for action, expected in z["interactions"].items():
                left = means[arm + "_linked"][action]["vs_original"]["gain"]
                right = means["pooled_" + arm + "_joint"][action]["vs_original"]["gain"]
                np.testing.assert_allclose(
                    np.array(left) - np.array(right), expected["overall"], atol=2e-7, rtol=0
                )
    raw["physical"][0, :, 0, h.J["people"]] += 1
    with pytest.raises(AssertionError):
        h.check(*files, raw)
