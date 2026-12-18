"""Check the distinction between continuing a controller and replaying one order."""

import copy

import numpy as np
import pytest

from anthropocene_rl.three_graph import one_order_report as o

u = o.trial


def sample():
    first = dict(t=7, days=42, owners=[2, 5])
    origin = dict(shape="Pangaea", t=6, DaysPerYear=2, initial=dict(people=18))
    native = dict(
        origin=origin,
        build="fixture",
        log=[first],
        intervals=[dict(births=2, deaths=2, exposure=18)] * 6,
    )
    events = [dict(**first, duration=2, after=[2, 5, 7], requests="abc", audit={"plans": 2})]
    for i in range(1, 6):
        events.append(
            dict(
                t=i + 7,
                days=42 + 2 * i,
                duration=2,
                owners=[2, 5, 7],
                native=[2, 5, 7],
                after=[2, 5, 7],
            )
        )
    ledgers = [
        dict(
            StartDays=42 + i * 2,
            Duration=2,
            births=2,
            deaths=1,
            exposure=19,
            required=21,
            missing=2,
            trades=4,
        )
        for i in range(6)
    ]
    branch = dict(
        origin=origin,
        build="fixture",
        terminal="ab" * 32,
        log=events,
        intervals=ledgers,
        closing=dict(Turn=13, Days=54, people=24, parties=3, camps=4),
    )
    return native, branch


def test_native_continuation_accepts_all_successors_and_counts_person_years():
    native, branch = sample()
    u.check(branch, native, "abc")
    fields = dict(zip(o.FIELDS, o.metrics(branch, native), strict=True))
    assert fields["relative_person_years"] == pytest.approx(19 / 18)
    assert fields["step_6"] == pytest.approx(24 / 18)
    assert fields["years"] == 6 and fields["survival"] == 1
    assert fields["coverage"] == pytest.approx(19 / 21) and fields["away"] == 0.125
    assert fields["trades"] == 24


def test_cannot_relabel_another_first_order_or_drop_new_owners():
    ref, branch = sample()
    with pytest.raises(ValueError, match="opening"):
        u.check(branch, ref, "another")
    branch["log"][1]["native"] = [2, 5]
    with pytest.raises(ValueError, match="continuation"):
        u.check(branch, ref, "abc")
    branch["log"][1]["owners"] = [2, 5]
    with pytest.raises(ValueError, match="roster"):
        u.check(branch, ref, "abc")


def test_receipts_and_first_ledger_must_match_the_learned_path():
    _, branch = sample()
    repeat = copy.deepcopy(branch)
    repeat.update(name="test", failure=None)
    repeat["log"][0]["metadata"] = {"2": {}, "5": {}}
    submission = ("abc", repeat["log"][0]["metadata"])
    o.match(branch, repeat, "first", submission)
    repeat["intervals"][1]["trades"] = 99
    o.match(branch, repeat, "first", submission)
    repeat["intervals"][0]["trades"] = 3
    with pytest.raises(ValueError, match="first response"):
        o.match(branch, repeat, "first", submission)
    repeat["intervals"][0]["trades"] = 4
    repeat["log"][0]["audit"]["plans"] = 5
    with pytest.raises(ValueError, match="first response"):
        o.match(branch, repeat, "first", submission)


def test_losses_are_signed_and_partition_requires_matching_opening():
    a = np.ones((2, 3, len(o.FIELDS)))
    b = a.copy()
    a[:, :, 5] = 1.1
    b[:, :, 5] = 0.95
    y = o.partition(a, b)
    np.testing.assert_allclose(y[..., 0], -0.1)
    np.testing.assert_allclose(y[..., 1], 0.15)
    np.testing.assert_allclose(y[..., 2], 0.05)
    b[0, 0, 0] = 0.95
    with pytest.raises(ValueError, match="unpaired"):
        o.partition(a, b)


def test_extinction_pads_people_and_incomplete_active_path_fails():
    ref, branch = sample()
    branch["log"] = branch["log"][:2]
    branch["intervals"] = branch["intervals"][:2]
    branch["closing"].update(Turn=9, Days=46, people=20)
    with pytest.raises(ValueError, match="horizon"):
        u.check(branch, ref, "abc")
    with pytest.raises(ValueError, match="incomplete"):
        o.metrics(branch, ref)
    branch["closing"].update(people=0, parties=0, camps=0)
    branch["log"][-1]["after"] = []
    branch["intervals"][-1]["deaths"] += 20
    u.check(branch, ref, "abc")
    metrics = o.metrics(branch, ref)
    np.testing.assert_array_equal(metrics[1:6], 0)


def test_json_party_ids_are_restored_without_changing_the_joint_program():
    raw = {"hunts": {"3": "Abstain", "21": "Opportunistic"}, "orders": [], "plans": []}
    converted = u.request_for_client(raw)
    assert set(converted["hunts"]) == {3, 21}
    assert u.w.pc.signature(raw) == u.w.pc.signature(converted)
    assert "3" in raw["hunts"]
    with pytest.raises(ValueError, match="party key"):
        u.request_for_client(dict(raw, hunts={"03": "Abstain"}))


def test_native_rejection_keeps_only_the_verified_prefix():
    ref, branch = sample()
    branch["log"] = branch["log"][:3]
    branch["intervals"] = branch["intervals"][:3]
    branch["closing"].update(Turn=10, Days=48, people=21)
    branch["failure"] = dict(reason="rejected", decision=4, t=10, days=48, owners=[2, 5, 7])
    u.check(branch, ref, "abc")
    with pytest.raises(ValueError, match="incomplete"):
        o.metrics(branch, ref)
    for k, bad in (
        ("reason", "invalid_request"),
        ("owners", [2, 5]),
        ("decision", 3),
        ("days", 50),
        ("t", 9),
    ):
        with pytest.raises(ValueError, match="rejected continuation"):
            u.check(dict(branch, failure=dict(branch["failure"], **{k: bad})), ref, "abc")


def test_missing_continuation_cannot_be_scored_as_zero_or_replace_real_play():
    import json

    p = np.ones((4, len(o.FIELDS)))
    p[:, 5] = [0.4, 0.5, 0.6, 0.7]
    r = np.ones(len(o.FIELDS))
    r[5] = 0.9
    table = json.loads(json.dumps(o.paired_paths([r, None, r, r], p, 2, 2), allow_nan=False))
    assert table["available"] == [[True, False], [True, True]]
    assert table["complete_starts"] == [False, True]
    assert table["handback"][0][1] == [None] * len(o.FIELDS)
    assert table["gaps"][0][1] == [None] * 3
    assert table["repeated"][0][1][5] == 0.5
    assert table["gaps"][0][0] == [0.1, 0.5, 0.6]
    assert table["gaps"][1][1] == [0.1, 0.2, 0.3]
    with pytest.raises(ValueError, match="count"):
        o.paired_paths([r, r], p, 2, 2)


def test_common_starts_require_every_controller_with_both_proposal_generators():
    left = dict(
        starts=[["A", 6], ["B", 6], ["C", 6]],
        methods=["m", "n"],
        complete_starts=[True, False, True],
    )
    right = dict(left, complete_starts=[False, True, True])
    assert o.intersection(left, right) == [["C", 6]]
    for field in ("starts", "methods"):
        with pytest.raises(ValueError, match="different proposal"):
            o.intersection(left, dict(right, **{field: left[field][::-1]}))


def test_only_known_rejections_after_the_initial_dispatch_can_be_recorded(monkeypatch):
    from types import SimpleNamespace

    _, branch = sample()
    start = SimpleNamespace(turn=7, days=42, players=(2, 5))
    after = SimpleNamespace(turn=8, days=44, players=(2, 5, 7))

    def refuse(*args, **kwargs):
        raise u.w.DecisionError("rejected")

    client = SimpleNamespace(
        build=branch["build"],
        restore=lambda snap: start,
        step=refuse,
        save=lambda root: SimpleNamespace(native="1:build:" + "ab" * 32),
    )
    monkeypatch.setattr(u.w, "dispatch", refuse)
    request = {2: {}, 5: {}}
    origin = dict(branch["origin"], sha="xyz")

    def calc(n, checkpoint):
        assert n == 1 and checkpoint.endswith("ab" * 32)
        return dict(closing=dict(Turn=8, Days=44, people=19), intervals=branch["intervals"][:1])

    def attempt():
        return u.resolve(client, None, calc, origin, u.w.pc.signature(request), request)

    with pytest.raises(u.w.DecisionError, match="rejected"):
        attempt()
    monkeypatch.setattr(u.w, "dispatch", lambda *args: SimpleNamespace(after=after, duration=2))
    monkeypatch.setattr(u.w, "audit", lambda *args: {"plans": 2})
    row = attempt()
    assert row["failure"] == dict(t=8, days=44, owners=[2, 5, 7], reason="rejected", decision=2)
    assert len(row["log"]) == len(row["intervals"]) == 1

    def protocol_error(*args, **kwargs):
        raise u.w.DecisionError("invalid_request")

    client.step = protocol_error
    with pytest.raises(u.w.DecisionError, match="invalid_request"):
        attempt()


def test_trace_identifies_movement_even_if_the_destination_remains_visible():
    _, partial = sample()
    partial["origin"]["sha"] = "A"
    partial["log"] = partial["log"][:2]
    partial["failure"] = dict(t=9, decision=3)
    good = dict(Camp=2, Home=100, Destination=112, Seen=True, Steps=4, Range=4, Husbandry=True)
    moved = dict(good, Home=99, Steps=-1)
    other = dict(good, Camp=3)
    traces = [
        dict(
            Nonce=f"A/abc/{i}",
            Turn=7 + i,
            Destinations=dest,
            Error="error" if i == 2 else None,
            Message="msg" if i == 2 else None,
        )
        for i, dest in enumerate([[], [good, other], [moved, other]])
    ]
    result = o.diagnose([partial], traces[::-1])
    assert result[0]["decision"] == 3 and result[0]["destinations"] == 2
    assert result[0]["stale"] == [
        dict(camp=2, visible=True, steps=-1, husbandry=True, moved=True, same_destination=True)
    ]
    with pytest.raises(ValueError, match="duplicate diagnostic"):
        o.diagnose([partial], traces + traces)
    with pytest.raises(ValueError, match="unmatched"):
        o.diagnose([], traces)
    with pytest.raises(ValueError, match="wrong step"):
        o.diagnose([partial], [dict(traces[0], Message="bad"), *traces[1:]])
    with pytest.raises(ValueError, match="missing or shifted"):
        o.diagnose([partial], [traces[0], traces[2]])
    with pytest.raises(ValueError, match="duplicate standing"):
        o.diagnose([partial], [*traces[:2], dict(traces[2], Destinations=[moved, moved])])
