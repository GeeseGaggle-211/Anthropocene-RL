"""Check matched end dates, unchanged requests and attribution through fission."""

from __future__ import annotations

import numpy as np
import pytest

from anthropocene_rl.three_graph import transition_reobserve_report as study

f, play, c = study.f, study.play, study.c
out = f.DEFAULT_OUT


def test_calendar_boundary_is_selected_before_the_step():
    assert not play.due(42, 1010, 31, 10, 100)
    assert play.due(42, 1010, 32, 10, 100)
    assert play.due(42, 1010, 40, 10, 100)
    assert not play.due(42, 1042, 40, 10, 100)


def test_inactive_camp_records_only_count_as_empty_with_zero_flow():
    assert play.at_boundary({12: 9, 30: 11}, {12: 9, 19: 7, 30: 9}) == {12: 9, 19: -1, 30: 11}
    assert play.inactive({"state": {"-1": {"demographics": 2, "food": 0, "people": 0}}}) == 2
    assert play.inactive({"state": {"9": {"food": 33, "people": 12}}}) == 0
    with pytest.raises(ValueError, match="real activity"):
        play.inactive({"state": {"-1": {"demographics": 2, "yearsLived": 1}}})
    with pytest.raises(ValueError, match="unexpected"):
        play.at_boundary({12: 9, 30: 11}, {12: 9})


def test_initial_owners_and_local_profile_permutations_survive_extinction_and_fission():
    primary = dict(
        key=np.array(["a-native", "a-native", "b-graph"]),
        owner=np.array([7, 8, 7]),
        names=["hold", "one", "two"],
        branch=np.array([[0, 2, 1], [0, 1, 2], [0, 1, 2]]),
    )
    b = dict(
        key=np.array(["a-native"] * 4),
        founder=np.array([7, 7, 8, 7]),
        slot=np.array(["one", "one", "one", "two"]),
        threshold=np.array([100, 100, 100, 300]),
    )
    idx, coord = study.positions(b, primary)
    assert list(idx) == [0, 1]
    z = study.aggregate((2, 3, 3), coord, np.array([14, 19, 43, 22]))
    assert z[0, 2, 0] == 33 and z[1, 1, 0] == 43 and z[0, 1, 1] == 22 and z[1, 1, 1] == 0
    assert z.sum() == 98


def test_reobserved_and_initial_forecasts_have_identical_population_labels():
    book = c.read(out / "reobserve-scores.json.gz")
    source = c.read(out / "reobserve.json.gz")
    assert source["sha256"] == f.data.digest(out / "reobserve.npz")
    primary = f.Panel(out, True, True)
    original = c.read(out / "calendar-scores.json.gz")
    base = c.read(out / "decision-scores.json.gz")
    assert book["inputs"] == [source["sha256"], primary.sha, base["inputs"][0]]
    assert book["original"] == original["population"]
    assert book["estimates"] == f.data.digest(out / "reobserve-people.npz")
    with np.load(out / "reobserve.npz", allow_pickle=False) as file:
        b = dict(file)
    study.validate(b, source["histories"])
    starts = {
        q["key"]: q["checkpoint"] for q in c.read(out / "calendar-inspection.json.gz")["openings"]
    }
    for note in source["histories"]:
        assert note["checkpoint"] == starts[note["key"]]
        for q in note["log"]:
            assert q["inactiveRows"][1] <= q["inactiveCamps"]
    idx, coord = study.positions(b, primary.data)
    assert len(idx) == 52
    people = primary.data["y"][idx, :, :, study.PEOPLE]
    np.testing.assert_equal(
        study.aggregate(people.shape, coord, b["y"][:, 1, study.PEOPLE]), people
    )
    assert len(book["results"]) == 31
    with np.load(out / "reobserve-people.npz", allow_pickle=False) as predictions:
        assert set(predictions) == set(book["results"])
        for name, scores in book["results"].items():
            est = predictions[name]
            summed = study.aggregate(people.shape, coord, est[:, 1])
            assert study.founders(people, summed) == scores["updated"]
            for i, year in enumerate(study.YEARS):
                actual = original["results"][name]["values"][i]["native"]
                assert scores["original"][i]["mae"] == pytest.approx(actual["people"])
                assert scores["original"][i]["effect"]["error"] == pytest.approx(
                    actual["peopleEffect"]["error"]
                )
                mask = b["threshold"] == year
                fresh = scores["last"][i]
                y = b["y"][mask, :, study.PEOPLE]
                assert fresh["owners"] == len(y)
                assert fresh["people"] == pytest.approx(np.abs(y[:, 1] - est[mask, 1]).mean())
                assert fresh["peopleEffect"]["error"] == pytest.approx(
                    np.nanmean(np.abs(np.diff(y, axis=1) - np.diff(est[mask], axis=1)))
                )
                assert fresh["changed"]["n"] + fresh["same"]["n"] == fresh["peopleEffect"]["n"]
