"""One changed quantity. Unchanged economic state, action binding and support."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import torch

from anthropocene_rl.three_graph import tool_cut_probe as p

source, x, old = p.source, p.x, p.old
t = source.t


def fixture():
    def plan(workforce):
        work = [
            dict(Good=k, Quantity=q)
            for k, q in zip(["Pots", "HandTools", "Tools", "Cloth"], [4, 8, 3, 7], strict=True)
        ]
        return dict(
            orders=["stay"],
            plans=[
                dict(
                    Camp=9,
                    Intent=dict(
                        Assignments=[dict(Role=workforce, Population=8)],
                        Labor=dict(TradeValues=[1.5]),
                    ),
                    Work=work,
                ),
                dict(Camp=11, Work=deepcopy(work)),
            ],
        )

    return dict(
        t=1,
        owner=9,
        view_hash="public",
        source=0,
        roles=["Gatherer", "Toolmaker", "Weaver"],
        shift=8,
        camp=9,
        donor="Gatherer",
        plan=0,
        index=[[0, 1, 2]],
        requests=[plan(k) for k in ["Gatherer", "Toolmaker", "Weaver"]],
        funding=[[]],
        native={},
        labels=[{"first": 2}],
        execution=[{}],
    )


def test_quarter_and_zero_change_only_one_item():
    base = fixture()
    original = deepcopy(base)
    prior = t.trial(base, False)
    held = t.trial(base, True)
    assert prior["roles"] == held["roles"] == ["Gatherer", "Weaver", "Toolmaker"]
    assert held["requests"][0] == prior["requests"][0] == original["requests"][0]
    for j, k in enumerate([0, 2, 1], 1):
        untouched = original["requests"][k]
        changed = deepcopy(untouched)
        changed["plans"][0]["Work"][1]["Quantity"] = 2.0
        assert held["requests"][j] == changed
        changed["plans"][0]["Work"].pop(1)
        assert prior["requests"][j] == changed
    assert base == original
    with pytest.raises(ValueError):
        t.reduce_order(changed, 0)
    with pytest.raises(ValueError, match="unregistered"):
        t.menu(None, None, None, 30, "Towns")


def test_refuse_a_repriced_or_mislabeled_intervention():
    base = fixture()
    edit = t.trial(base, True)
    state = dict(t=1, owner=9, view_hash="public")
    public = dict(
        **state,
        roles=edit["roles"],
        orders=list(map(t.c.p.signature, edit["requests"])),
        values=[{}] * 4,
    )
    a = dict(base, **edit)
    assert source.audit(base, public, a, True) == edit
    with pytest.raises(ValueError, match="order mismatch"):
        source.audit(base, dict(public, orders=public["orders"][::-1]), a, True)
    with pytest.raises(ValueError, match="receipt mismatch"):
        source.audit(base, public, dict(a, funding=[["new"]]), True)
    b = deepcopy(a)
    b["requests"][1]["plans"][0]["Intent"]["Labor"]["TradeValues"][0] = 1.51
    with pytest.raises(ValueError, match="intervention"):
        source.audit(base, public, b, True)


def test_forward_reverse_and_self_use_only_visible_inputs():
    a = torch.tensor([[[1.0, 0.0], [0.0, 0.0], [0.25, 0.0]]])
    v = p.as_pair(a, False)
    torch.testing.assert_close(v[:, :, 2], torch.tensor([[-1.0, -0.75, 0.0, 1.0, 0.75]]))
    torch.testing.assert_close(v[:, :, 0], torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.25]]))
    with pytest.raises(ValueError):
        p.as_pair(a, True)
    count = np.ones((1, 3, len(x.d.GOODS)))
    public = np.zeros((1, 3, len(x.f.BANDS), 8))
    public[0, :, x.f.BANDS.index("Cloth"), 0] = [4, 0, 1.5]
    data = dict(request=count, bands=public, capacity=np.zeros((1, 3, 5)))
    signal = p.fixed(data, False, "midpoint")
    np.testing.assert_array_equal(signal.numpy().ravel(), [-1, -0.25, 0, 1, 0.25])
    data["details"] = np.full((1, 3, 6), -np.inf)
    torch.testing.assert_close(signal, p.fixed(data, False, "midpoint"))


def test_pair_term_reweights_the_same_labels():
    g = torch.Generator().manual_seed(73)
    sizes = torch.tensor([2, 3])
    owner = torch.tensor([0, 0, 1, 1, 1])
    model = old.Predictor(3)
    a = torch.randn((5, 2, 3), generator=g)
    y = torch.randn((5, 2, 2), generator=g)
    basic = p.joint_loss(model, a, y, owner, sizes, False)
    prior = torch.stack(
        [old.objective(model, a[:, j], y[:, j], owner, sizes) for j in (0, 1)]
    ).mean(0)
    torch.testing.assert_close(basic, prior)
    better = p.joint_loss(model, a, y, owner, sizes, True)
    torch.testing.assert_close(basic, better[:3])
    same = p.joint_loss(model, a[:, 0:1].expand_as(a), y[:, 0:1].expand_as(y), owner, sizes, True)
    assert same[3].item() == 0
    better.sum().backward()
    assert all(v.grad is not None and v.grad.isfinite().all() for v in model.parameters())


def test_direct_and_level_controls_keep_distinct_opening_weights():
    z = torch.arange(15).reshape(5, 3).float()
    sizes = torch.tensor([1, 4])
    for k in (1, 2):
        y = torch.tensor([1, 0, 0, 0, 0]).float()[:, None].expand(-1, k)
        f = old.regressors(z, z[:, None].repeat(1, 3, 1), y, sizes, z, z)
        assert set(f) == set(old.SIMPLE)
        for forecast in f.values():
            assert forecast.shape == (5, 3, k)
            assert forecast.isfinite().all()
        torch.testing.assert_close(f["mean"], torch.full((5, 3, k), 0.5))
        torch.testing.assert_close(f["nearest"], f["mean"])


def test_same_delta_tie_regret_identity_reversal_and_physical_units():
    from anthropocene_rl.three_graph import tool_cut_report as r

    pair = np.array([[0.5, 0.25, 0, -0.5, -0.25], [-1, -0.75, 0, 1, 0.75], [0, 0, 0, 0, 0.0]])
    estimates = np.stack([pair, pair * 0, -pair, pair * 2])
    w = np.array([0.5, 0.25, 0.25])
    quantity = np.array([4, 2, 9])
    actual = np.array([2, -2, 0.0])
    h = r.column(estimates, actual, quantity, np.array([1, 0, 0], bool), w, 0)
    assert (h["gain"], h["loss"], h["changed"]) == (1, 1, 2)
    d = dict(zip(r.METRICS, np.array(h["values"]).T, strict=True))
    np.testing.assert_allclose(d["mae"], [0, 0.5, 1, 0.25])
    np.testing.assert_allclose(d["physical"], [0, 1.5, 3, 1])
    np.testing.assert_allclose(d["choice"], [0, 0.25, 0.5, 0])
    np.testing.assert_allclose(d["saturation"], [0, 0, 0, 0.25])
    np.testing.assert_allclose(d["wins"], [1, 0.5, 0, 1])
    np.testing.assert_allclose(d["losses"], [1, 0.5, 0, 1])
    np.testing.assert_array_equal(d["self"], 0)
    np.testing.assert_array_equal(d["antisymmetric"], 0)
    for name in ("subtract_self", "reverse_average"):
        np.testing.assert_array_equal(d[name], d["mae"])
    shifted = r.column(estimates[:1] + 0.125, actual, quantity, np.zeros(3, bool), w, 0)
    check = dict(zip(r.METRICS, shifted["values"][0], strict=True))
    assert check["mae"] > 0 and check["self"] == 0.125
    assert check["subtract_self"] == check["reverse_average"] == 0
    k = r.column(estimates, actual * 0.75, quantity, np.array([1, 0, 0], bool), w, 1)
    assert k["values"][0][r.METRICS.index("proportional")] == 0
    assert k["values"][0][r.METRICS.index("mae")] > 0


def test_always_rank_staff_within_one_list():
    from anthropocene_rl.three_graph import tool_cut_report as r

    y = np.array([[1.0, 2.0, 1.0], [2.0, 2.0, 1.0], [2.0, 0.0, 2.0]])
    counts = np.array([2, 1])
    q = np.full(3, 5.0)
    z = np.stack((y, -y, y * 0.0))[..., None]
    result = r.ranking(counts, y, z, q)
    np.testing.assert_allclose(result, r.ranking(counts, y, z + np.arange(3)[:, None], q))
    np.testing.assert_allclose(np.array(result)[:, 0, 0], [0, 0.1, 0.05])
    with pytest.raises(ValueError):
        r.ranking(counts, y, z, np.array([5.0, 4.0, 5.0]))


def synthetic(held):
    n, m = 4, 3 if held else 2
    req = np.ones((n, m, len(x.d.GOODS)), float)
    req[:, 1, x.HAND] = 0
    if held:
        req[:, 2, x.HAND] = 0.25
    rank = (req > 0).astype(float)
    result = np.zeros((*req.shape, 5))
    result[..., 0] = req
    result[..., x.TEXTILE, x.OUTPUT] = np.array([[0.25, 0.75], [0.5, 0.1], [0.5, 0.5], [0, 1]])[
        :, [0, 1, 0] if held else [0, 1]
    ]
    return dict(
        request=req,
        rank=rank,
        opening=np.ones((n, m, 4)),
        capacity=np.zeros((n, m, 5)),
        bands=np.zeros((n, m, len(x.f.BANDS), 8)),
        sizes=np.array([2, 2]),
        people=np.array([[1.0, 0], [0, 1], [1, 0], [0, 1]]),
        roles=np.array(["Farmer", "Toolmaker", "Fisher", "Weaver"]),
        state_graph_joint_73=np.zeros((n, 5)),
        local=np.arange(n)[:, None].astype(float),
        details=result,
    )


def test_fitted_comparisons_never_read_an_inspection_outcome(monkeypatch):
    train, held = synthetic(False), synthetic(True)
    monkeypatch.setattr(old.q.BASE, "EPOCHS", 1)

    def draw():
        return {name: x for _, name, x, _ in p.neural(train, held, "capacity", "graph", 73)}

    first = draw()
    held["details"].fill(np.nan)
    again = draw()
    assert len(first) == 10
    for key in first:
        assert torch.equal(first[key], again[key]) and torch.isfinite(first[key]).all()
        assert first[key].shape == ((4, 5) if "direct" in key else (4, 3, 2))
    source = p.simple(train, held, "bands")
    assert {name for _, name, _, _ in source} == {
        f"{k}_bands_{v}"
        for k in old.SIMPLE
        for v in ("intact", "exposed", "direct_zero", "direct_midpoint")
    }


def test_published_pair_practice_replays_the_intact_estimates_and_opening_weights():
    import json

    from anthropocene_rl.three_graph import tool_cut_report as r

    out = r.r.OUTPUT
    prior = out / "textile.npz"
    base = r.r.arrays(prior)
    data = r.r.arrays(out / (r.TAG + ".npz"))
    doc = json.loads((out / (r.TAG + ".json")).read_text())
    assert doc.pop("source") == x.d.d.core.checksum(prior)
    assert set(doc.pop("inputs")) == {"fit", "held"}
    fit = doc.pop("fit")
    assert (fit["openings"], fit["staff"]) == (491, 1680)
    assert 0 < fit["gain"] + fit["loss"] < fit["staff"]
    assert doc == r.summary(data, base)
    assert len(doc["effects"]) == 273 and len(doc["occupations"]) == 140
    panel = doc["panels"]["all"]
    assert (panel["openings"], panel["rows"]) == (275, 986)
    assert (panel["removed"]["loss"], panel["removed"]["gain"]) == (180, 26)
    old_doc = json.loads((out / "textile.json").read_text())
    checks = old_doc["panels"]["all"]["calibration"]
    effects = doc["effects"]
    found = np.array(panel["removed"]["values"])
    assert found[effects.index("zero"), 0] == pytest.approx(checks["zero_fraction_error"])
    for name, row in zip(old_doc["absolute"], checks["effect_fraction_error"], strict=True):
        if name in ("midpoint", "optimistic"):
            key = name
        elif name == "mean":
            key = "mean_request_intact_fraction"
        else:
            label = (
                name.replace("_absolute_", "_intact_absolute_")
                if "_absolute_" in name
                else name + "_intact"
            )
            key = label + "_fraction"
        assert found[effects.index(key), 0] == pytest.approx(row[0], abs=1e-6)
    levels = np.array(["_direct_" not in k for k in effects])
    for cut in ("removed", "quarter"):
        table = dict(zip(doc["metrics"], np.array(panel[cut]["values"]).T, strict=True))
        np.testing.assert_allclose(table["mae"], table["unchanged"] + table["changed"], atol=2e-9)
        np.testing.assert_allclose(
            table["mae"], table["band_static"] + table["band_moves"], atol=2e-9
        )
        for column in ("subtract_self", "reverse_average"):
            np.testing.assert_allclose(table["mae"][levels], table[column][levels])
        np.testing.assert_array_equal(table["self"][levels], 0)
        np.testing.assert_array_equal(table["antisymmetric"][levels], 0)
        assert np.all(table["choice"] >= -1e-9)
        np.testing.assert_allclose(
            table["keep_on_tie"] + table["cut_on_tie"], 2 * table["choice"], atol=2e-9
        )
        assert np.all(np.minimum(table["keep_on_tie"], table["cut_on_tie"]) >= -1e-9)
        by_edit = doc["panels"]["all"][cut]
        assert by_edit["tied_gains"][0] == by_edit["gain"]
        assert by_edit["tied_losses"][0] == by_edit["loss"]
    with pytest.raises(ValueError, match="traces"):
        r.audit(dict(data, history=data["history"][:-1]), base)
    with pytest.raises(ValueError, match="comparison"):
        r.audit(dict(data, changes_names=data["changes_names"][::-1]), base)
    request = data["request"].copy()
    request[0, 2, x.HAND] *= 0.8
    with pytest.raises(AssertionError):
        source.validate(dict(data, request=request), True)
