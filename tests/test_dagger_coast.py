"""Keep claims and work orders fixed across like-for-like transfers."""

import copy

import pytest

from anthropocene_rl.three_graph import dagger_coast as coast


def setup_programs():
    plan = dict(
        Camp=4,
        Intent=dict(
            Assignments=[dict(Role="Farmer", Population=32), dict(Role="Steward", Population=20)],
            Labor={},
        ),
        Idle=0,
        Extraction=[],
        Grounds=[],
        Work=[],
    )
    start = dict(plans=[plan])
    coastal = coast.CREWS.intervention(start, 0, "Steward", "Fisher", 14, False)
    coastal["plans"][0]["Grounds"] = [dict(Tile=5)]
    coastal["plans"][0]["Work"] = [dict(Good="FishingTools", Quantity=2)]
    return start, coastal


def test_matching_crews_claims_and_tools():
    hold, coastal = setup_programs()
    original = copy.deepcopy((hold, coastal))
    orders = coast.contrasts(hold, coastal)
    assert original == (hold, coastal)
    assert tuple(orders) == coast.ORDER
    for name, x in orders.items():
        assert sum(coast.assigned(x).values()) == 52
        assert bool(x["plans"][0]["Work"]) == (name in {"tools", "coastal-shift", "farmers-tools"})
        if name in {"hold", "tools"}:
            assert coast.assigned(x) == coast.assigned(hold)
        else:
            assert x["plans"][0]["Grounds"] == coastal["plans"][0]["Grounds"]
            assert coast.assigned(x)["Fisher"] == 14
            assert coast.assigned(x)["Steward"] == (20 if name.startswith("farmers") else 6)


def test_unrelated_changes_cannot_enter_a_matched_transfer():
    hold, coastal = setup_programs()
    coastal["plans"][0]["Intent"]["Labor"]["Extra"] = True
    with pytest.raises(ValueError, match="other decision"):
        coast.contrasts(hold, coastal)
    with pytest.raises(ValueError, match="different transfer"):
        coast.contrasts(hold, hold)
