"""Checks for the replay-only renewal audit."""

from __future__ import annotations

import copy
import csv
import json

import numpy as np
import pytest

from anthropocene_rl.three_graph import transition_fission_audit as audit

out = audit.DEFAULT
c = audit.c


def sample():
    return dict(
        Nonce="frozen/HLH/renew/0",
        Turn=10,
        Rules=dict(
            Physical=True,
            FissionMinimumDaughter=12,
            Policies=[
                dict(Code=i, Name=key)
                for i, key in enumerate(("Neutral", "Discourage", "Encourage"))
            ],
        ),
        Camps={
            "12": dict(
                Stage="committed-Crowding",
                Daughter=16,
                Threshold=0.08,
                MoverChange=0.09,
                MoverPass=True,
            ),
            "13": dict(
                Stage="reject-mover", Daughter=15, Threshold=0.08, MoverChange=0.04, MoverPass=False
            ),
            "15": dict(Stage="not-legal-size"),
        },
        Reports=[
            dict(
                ParentCamp=12,
                DaughterCamp=16,
                ParentBefore=108,
                Daughter=16,
                Policy=1,
                Trigger="Crowding",
            )
        ],
    )


def test_no_policy_inversion_or_ambiguous_camp_receipts():
    row = sample()
    prior = dict(turn=10, children=[[12, 16, 2]])
    audit.validate(row, "HLH", prior)
    with pytest.raises(ValueError, match="policy"):
        audit.validate(row, "HLL", prior)
    with pytest.raises(ValueError, match="different fissions"):
        audit.validate(row, "HLH", dict(turn=10, children=[[12, 18, 3]]))
    row["Camps"]["13"]["MoverChange"] = 0.09
    with pytest.raises(ValueError, match="mover gate"):
        audit.validate(row, "HLH", prior)


def test_interpretable_denominators_and_boundaries(tmp_path):
    row = sample()
    data = audit.tally(row)
    assert data["visits"] == 3 and data["evaluated"] == 2 and data["committed"] == 1
    assert data["moved"] == 16 and data["thresholdSum"] == 0.16
    duplicate = tmp_path / "log"
    duplicate.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate"):
        audit.load([duplicate])


def test_first_pair_uses_common_support_and_records_both_thresholds():
    high = sample()["Camps"]
    low = copy.deepcopy(high)
    low["12"].update(
        Threshold=0.0955, Daughter=43, MoverChange=0.082, MoverPass=False, Stage="reject-mover"
    )
    low["13"]["Stage"] = "no-viable-site"
    del low["15"]
    q = audit.compare(low, high)
    assert q["union"] == 3 and q["overlap"] == 2 and q["paired"] == 1
    assert q["Daughter/falls"] == q["MoverChange/rises"] == q["Threshold/falls"] == 1
    assert q["high/pass"] == q["low/otherThreshold"] == 1
    assert q["high/otherThreshold"] == q["low/pass"] == 0


def test_published_filter_and_rows_are_bound_to_the_same_trajectories():
    result = c.read(out / audit.FILE)
    audit.summarize(out, result)
    rules = result["rules"]
    assert rules["Physical"]
    assert [(u["Code"], u["Name"], u["Share"]) for u in rules["Policies"]] == [
        (0, "Neutral", 30),
        (1, "Discourage", 15),
        (2, "Encourage", 40),
    ]
    with (out / "renewal-fission.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3 * 10 * 4
    assert rows == [{k: str(v) for k, v in item.items()} for item in audit.rows(result)]
    result["worlds"][0]["programs"]["LLH"]["600"]["committed"] += 1
    with pytest.raises(ValueError, match="ledger"):
        audit.summarize(out, result)


def test_split_totals_match_all_three_renewed_factorial_effects():
    doc = c.read(out / audit.FILE)
    rows = list(audit.rows(doc))
    grade = c.read(out / "renewal-scores.json.gz")["byPolicy"]["renewed"]["results"]["persistence"]
    for h, period in enumerate(audit.CHECKS[1:]):
        actual = grade[h]["FissionPolicy/factorial"]["splits"]
        totals = [
            sum(
                r["committed"]
                for r in rows
                if r["through"] == period and r["background"] != "00" and r["policy"] == policy
            )
            for policy in ("Encourage", "Discourage")
        ]
        assert actual["n"] == 208
        assert totals[1] - totals[0] == pytest.approx(actual["actual"] * actual["n"])
    assert totals == [4, 881]
    assert any(row["committed"] for row in rows if row["policy"] == "Encourage")
    np.testing.assert_equal(sum(r["evaluated"] > r["visits"] for r in rows), 0)
