"""Control only the public travel policy before drawing any action."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from anthropocene_rl.decision_interface import Candidate, Edge, Entity, EntityKind, Field, Relation
from anthropocene_rl.three_graph import mobility_probe as m
from anthropocene_rl.three_graph import mobility_report as r

OUT = Path(__file__).resolve().parents[1] / "evidence" / "three-graph-elder" / "opportunity"


def test_admissible_return_uses_visible_directed_paths_and_preserves_ties():
    rev = defaultdict(
        list, {"a": [("b", 1), ("z", 1)], "b": [("c", 2)], "z": [("c", 1)], "d": [("c", 1)]}
    )
    distances = m.distances(rev, "a")
    assert distances == {"a": 0, "b": 1, "z": 1, "c": 2}
    options = [Candidate("p", "Move", t, (), ()) for t in ("z", "b", "d", "c")]
    assert m.preferred(options, "s", "c", distances) == set(options[:2])
    assert not m.preferred(options, "s", "d", distances)
    rejoin = Candidate("p", "Reintegrate", "s", (), ())
    assert m.preferred([*options, rejoin], "s", "c", distances) == {rejoin}


@pytest.mark.parametrize("recall", [0, 1])
@pytest.mark.parametrize("cell", m.CELLS)
def test_only_targeted_pre_draw_logits_change(recall, cell):
    home = Entity(EntityKind.SETTLEMENT, "v", "owned", ())
    party = Entity(EntityKind.PARTY, "p", "owned", (Field("recall", "flag", recall),))
    rows = [
        Candidate("s", "Economy", "s", (), ()),
        Candidate("s", "Move", "c", (), ()),
        Candidate("s", "Dispatch", "s", (), ()),
        Candidate("p", "Move", "b", (), ()),
        Candidate("p", "NoOp", "p", (), ()),
    ]
    edge = (Field("hunterCost", "days", 2),)
    es = [
        Edge(Relation.AT, "p", "c", ()),
        Edge(Relation.AT, "s", "a", ()),
        Edge(Relation.RESIDES, "p", "s", ()),
        Edge(Relation.NEIGHBORS, "c", "b", edge),
        Edge(Relation.NEIGHBORS, "b", "a", edge),
    ]
    view = SimpleNamespace(candidates=rows, entities={"s": home, "p": party}, edges=es)
    logits = torch.arange(25, dtype=torch.float32).reshape(5, 5)
    original = logits.clone()
    stats = m.Intervention(cell)(view, logits)
    directed = cell.endswith("return") or (recall and cell.endswith("recall"))
    assert stats["opportunities"].get("directed", 0) == int(directed)
    assert torch.equal(original[:, 1:], logits[:, 1:])
    assert (logits[:, 0] < -1e5).tolist() == [
        False,
        cell.startswith("stay"),
        cell.startswith("stay"),
        False,
        bool(directed),
    ]


def test_all_mobility_work_orders_are_on_the_reference_save():
    path = OUT / "mobility.json.gz"
    saved = json.loads((OUT / "mobility.json").read_text())
    assert saved.pop("sha256") == hashlib.sha256(path.read_bytes()).hexdigest()
    base = r.wr.load(OUT / "wego.json.gz")
    raw = r.wr.load(path)
    assert len(raw) == 360
    assert json.loads(json.dumps(r.summary(raw, base))) == saved
    x = raw[0]
    x["origin"]["sha"] = "0" * 64
    with pytest.raises(ValueError, match="different seed"):
        r.summary(raw, base)
