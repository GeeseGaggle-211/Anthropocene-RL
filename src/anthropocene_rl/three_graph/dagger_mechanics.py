"""Frozen transfer to archived economic interventions, without retraining or extra features."""

from __future__ import annotations

import numpy as np

from . import dagger_guard as g
from . import transition_cattle as cattle
from . import transition_civic_data as civic
from . import transition_craft_data as crafts
from . import transition_supplier_data as supplier

d, t = g.d, g.d.t
PRODUCTION = ("produced", "HousingMaterial", "Housing", "people")
INTERVENTIONS = {
    "production": (
        ("all-three", "staff-work", PRODUCTION),
        ("staff-work", "work", PRODUCTION),
    ),
    "civic": (
        ("H00", "L00", ("coverage", "stratification", "people")),
        ("0H0", "0L0", ("people",)),
        ("00H", "00L", ("splits", "people")),
    ),
    "cattle": (
        ("buy", "low", ("animalsTraded", "herd", "people")),
        ("buy-draft", "buy", ("traction", "produced", "people")),
    ),
    "supplier": (("fixed-dear", "fixed-cheap", ("foodIn", "trades", "people")),),
}


def cohort(name, source, raw, digest):
    """Preserve hold in slot zero. No forecast depends on another non-reference slot."""
    if not source.inspection or source.physical:
        raise ValueError("end inspection only")
    if "index" in raw:
        indices = raw["index"]
        edges = [source.edges[i] for i in indices]
        data = {k: source.data[k][indices] for k in ("state", "key", "scheduled", "opening")}
    else:
        edges = cattle.topology(raw)
        data = {k: raw[k] for k in ("state", "key", "scheduled")}
        data["opening"] = raw["initial" if name == "supplier" else "opening"]
    if name == "supplier":
        data["config"] = raw["config"]
    names = list(raw["names"])
    selected = {slot for plus, minus, _ in INTERVENTIONS[name] for slot in (plus, minus)}
    indices = [0, *[names.index(slot) for slot in sorted(selected)]]
    if names[0] != "hold" or len(set(indices)) != len(indices):
        raise ValueError("unexpected reference")
    data["names"] = raw["names"][indices]
    for k in ("hashes", "request", "y"):
        data[k] = raw[k][:, indices]
    unilateral = name in ("cattle", "supplier")
    return d.Panel(data, edges, digest, unilateral).check("inspection")


def panels():
    root = d.f.DEFAULT_OUT
    source = d.f.Panel(root, False, True)
    return {
        name: cohort(name, source, *loader.load(root, source if name != "cattle" else True))
        for name, loader in (
            ("production", crafts),
            ("civic", civic),
            ("supplier", supplier),
            ("cattle", cattle),
        )
    }


def histories(panel, prediction=None):
    if "config" not in panel.b:
        return {"all": np.ones(panel.rows, dtype=bool)}
    grid, first, current, surprise = panel.b["config"].T
    order = np.flatnonzero(surprise)
    if not len(order) or order[0] == 0:
        raise ValueError("missing paired supplier condition")
    before = order - 1
    for i, j in zip(order, before, strict=True):
        np.testing.assert_equal(panel.edges[i].endpoints, panel.edges[j].endpoints)
        np.testing.assert_equal(panel.edges[i].recipients, panel.edges[j].recipients)
    fields = ("key", "state", "request", "opening", "scheduled", "hashes")
    for x in (grid, first, current, *(panel.b[k] for k in fields)):
        np.testing.assert_equal(x[order], x[before])
    np.testing.assert_equal(surprise[before], 0)
    if prediction is not None:
        np.testing.assert_allclose(prediction[order], prediction[before], atol=2e-5, rtol=2e-5)
    return {
        "steady": (first == current) & (surprise == 0),
        "changed": (first != current) & (surprise == 0),
        "reversal": surprise == 1,
    }


def comparisons(name, panel):
    names = list(panel.b["names"])
    for plus, minus, targets in INTERVENTIONS[name]:
        for target in targets:
            yield names.index(plus), names.index(minus), target


def differences(name, panel, levels):
    return np.stack(
        [
            levels[:, i, :, t.INDEX[k]] - levels[:, j, :, t.INDEX[k]]
            for i, j, k in comparisons(name, panel)
        ],
        axis=1,
    )


def forecasts(panels, predict, scale):
    traces = {}
    for name, q in panels.items():
        z = g.predict(predict, q)
        histories(q, z)
        raw = t.invert(z, q.b["opening"], q.units, scale)
        traces["mechanics_" + name] = differences(name, q, raw)
    return traces


def measure(panels, traces, compare):
    """Named differences include real zero effects when orders or physical outcomes agree."""
    results = {}
    for name, q in panels.items():
        groups = histories(q)
        actual = differences(name, q, q.b["y"])
        forecast = traces["mechanics_" + name]
        if forecast.shape != actual.shape or not np.isfinite(forecast).all():
            raise ValueError("invalid intervention trace")
        records = []
        for ix, (i, j, target) in enumerate(comparisons(name, q)):
            tol = 0.005 if target in t.book.WEIGHTED else 1.0
            for group, mask in groups.items():
                for h, horizon in enumerate(d.H):
                    records.append(
                        dict(
                            history=group,
                            major=str(q.b["names"][i]),
                            minor=str(q.b["names"][j]),
                            target=target,
                            horizon=horizon,
                            **compare(actual[:, ix, h], forecast[:, ix, h], mask, tol),
                        )
                    )
        results[name] = dict(digest=q.origin, rows=records)
    return results
