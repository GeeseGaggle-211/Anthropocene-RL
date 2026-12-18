"""Pair conditional changes in scarcity, trade and animal wealth over real time."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import food_risk_report as prior
from . import opportunity_report as r
from . import reserve_collect as c
from .landscape_report import checksum

J = c.J
ROOTS = c.risk.ROOTS
METHODS = (*c.C.PROFILES, *c.DIRECT)
DIMS = (len(c.MODES), len(c.risk.ASK), c.HORIZON, len(c.FIELDS))
TOL = 1e-5
BANDS = prior.BANDS


def cumulative(z):
    result = z.cumsum(-2)
    for k in c.SNAPSHOT:
        result[..., J[k]] = z[..., J[k]]
    return result


def panels(root, direct, n):
    cursor = 0
    parts = []
    methods = c.DIRECT if direct else c.C.PROFILES
    for f in sorted(root.glob(c.name(direct) + "-??-??.npz")):
        start, number = map(int, f.stem.split("-")[1:])
        if cursor != start or not number:
            raise ValueError("different continuation intervals")
        row = r.arrays(f)
        if (
            tuple(row["methods"]) != methods
            or tuple(row["asks"]) != c.risk.ASK
            or tuple(row["stock"]) != c.risk.STOCK
            or tuple(row["modes"]) != c.MODES
            or tuple(row["fields"]) != c.FIELDS
            or row["history"].shape != (number * len(BANDS), len(methods), *DIMS)
            or row["native"].shape != (number * len(BANDS), *DIMS[1:])
            or row["counts"].shape != (number * len(BANDS),)
        ):
            raise ValueError("incomplete resolution")
        parts.append(row)
        cursor += number
    if cursor != n:
        raise ValueError("incomplete path")
    return {k: np.concatenate([x[k] for x in parts]) for k in ("history", "native", "counts")}


def pack(root, n=ROOTS):
    a, b = (panels(root, kind, n) for kind in (False, True))
    np.testing.assert_array_equal(a["native"], b["native"])
    return dict(
        history=np.concatenate([a["history"], b["history"]], 1),
        counts=np.stack([a["counts"], b["counts"]], 1),
        native=a["native"],
        methods=np.array(METHODS),
        fields=np.array(c.FIELDS),
        asks=np.array(c.risk.ASK),
        stock=np.array(c.risk.STOCK),
        modes=np.array(c.MODES),
    )


def compare_prefix(y, old):
    step = cumulative(y)[..., 1, :]
    for field in set(J).intersection(prior.J):
        np.testing.assert_allclose(
            step[..., J[field]], old[..., prior.J[field]], atol=1e-6, rtol=1e-7
        )


def validate(raw, old, fresh, n=ROOTS):
    if (
        tuple(raw["fields"]) != c.FIELDS
        or tuple(raw["methods"]) != METHODS
        or tuple(raw["asks"]) != c.risk.ASK
        or tuple(raw["stock"]) != c.risk.STOCK
        or tuple(raw["modes"]) != c.MODES
        or raw["history"].shape != (n * len(BANDS), len(METHODS), *DIMS)
        or raw["native"].shape != (n * len(BANDS), *DIMS[1:])
        or raw["counts"].shape != (n * len(BANDS), 2)
        or (raw["counts"] <= 0).any()
    ):
        raise ValueError("incomplete reserves")
    for x in (raw["native"], raw["history"]):
        if not np.isfinite(x).all() or (x < -1e-7).any() or (x[..., 0, J["deliveries"]] != 0).any():
            raise ValueError("invalid history")
        years = x[..., J["years"]]
        if (
            (years[..., 0] <= 0).any()
            or (np.diff((years > 0).astype(int), axis=-1) > 0).any()
            or ((x[..., J["people"]] != 0) & (years == 0)).any()
        ):
            raise ValueError("non-contiguous economic record")
    for baseline, names in ((old, c.C.PROFILES), (fresh, c.DIRECT)):
        prior.validate(baseline)
        idx = [list(baseline["proposers"]).index(k) for k in names]
        mode = [list(baseline["modes"]).index(k) for k in c.MODES]
        original = baseline["truth"].reshape(n * len(BANDS), *baseline["truth"].shape[2:])
        compare_prefix(
            raw["history"][:, [METHODS.index(k) for k in names]], original[:, idx][:, :, mode]
        )
        compare_prefix(raw["native"], baseline["native"].reshape(n * len(BANDS), 2, -1))


def average(z):
    return round(float(np.mean(z)), 8)


def accounts(b):
    return {k: average(b[..., i]) for k, i in J.items()}


def difference(z, threshold):
    record = {}
    for t in c.STEPS:
        x = z[..., t - 1, :]
        record[str(t)] = dict(
            change=accounts(x),
            higher_food=int((x[..., J["consumed"]] > threshold).sum()),
            lower_food=int((x[..., J["consumed"]] < -threshold).sum()),
            more_people=int((x[..., J["people"]] > 0).sum()),
            fewer_people=int((x[..., J["people"]] < 0).sum()),
            more_herd=int((x[..., J["animals"]] > 0).sum()),
            fewer_herd=int((x[..., J["animals"]] < 0).sum()),
        )
    return record


def first_effect(v, threshold):
    """Count one first detectable difference in cumulative intake per branch."""
    hit = abs(v) > threshold
    initial = hit[..., :2].any(-1)
    when = np.where(hit.any(-1), hit.argmax(-1) + 1, 0)
    return dict(
        unchanged=int((~initial).sum()),
        later=int((~initial & (when > 2)).sum()),
        persists=int((~initial & hit[..., -1]).sum()),
        positive=[int(((when == i + 1) & (v[..., i] > 0)).sum()) for i in range(c.HORIZON)],
        negative=[int(((when == i + 1) & (v[..., i] < 0)).sum()) for i in range(c.HORIZON)],
    )


def contrast(x, control, *, detail=True):
    delta = x - control
    ate = delta[..., J["consumed"]]
    got = x[..., 1, J["imports"]] > TOL
    record = dict(
        pairs=got.size,
        delivered=int(got.sum()),
        years=average(x[..., -1, J["years"]]),
        steps=difference(delta, TOL),
        events=first_effect(ate, TOL),
        substantial=first_effect(ate, 1.0),
        helped=int((ate[..., -1] > 1).sum()),
        hurt=int((ate[..., -1] < -1).sum()),
    )
    if detail:
        matters = abs(ate[..., -1]) > 1
        record.update(
            substantial_with_delivery=int((matters & got).sum()),
            substantial_without_delivery=int((matters & ~got).sum()),
            later_with_delivery=first_effect(ate[got], TOL),
            final=accounts(x[..., -1, :]),
            deferred=average(ate[..., -1] - ate[..., 1]),
            absolute_change=average(abs(ate[..., -1])),
        )
    return record


def measures(x, detail=True):
    base = x[:, :, c.MODES.index("closed")]
    return {mode: contrast(x[:, :, i], base, detail=detail) for i, mode in enumerate(c.MODES)}


def tables(raw, n=ROOTS):
    x = cumulative(raw["history"])
    auto = cumulative(raw["native"])

    def split(name):
        return [METHODS.index(k) for k in METHODS if k in (name, name + "_73", name + "_79")]

    members = len(c.C.PROFILES)
    groups = {}
    stock = np.tile(np.arange(len(BANDS)), n)
    for label, mask in [("all", stock >= 0), *((name, stock == i) for i, name in enumerate(BANDS))]:
        groups[label] = dict(
            decisions=int(mask.sum()),
            native={str(t): accounts(auto[mask, :, t - 1, :]) for t in c.STEPS},
            explored=measures(x[mask, :members]),
            direct=measures(x[mask, members:]),
        )
    families = (*c.C.PROFILES, *(k[:-3] for k in c.DIRECT if k.endswith("_73")))
    per_method = {k: measures(x[:, split(k)], detail=False) for k in families}
    starts = {k: measures(x[:, [METHODS.index(k)]], detail=False) for k in c.DIRECT}
    by_ask = {
        str(k): dict(
            explored=measures(x[:, :members, :, i : i + 1]),
            direct=measures(x[:, members:, :, i : i + 1]),
        )
        for i, k in enumerate(c.risk.ASK)
    }
    return dict(
        roots=n,
        groups=groups,
        methods=per_method,
        individual=starts,
        asks=by_ask,
        unique=raw["counts"].sum(0).tolist(),
        early_terminal=int((raw["history"][..., -1, J["years"]] == 0).sum()),
    )


def run(root, out):
    z = pack(root)
    sources = [out / (k + ".npz") for k in ("risk", "risk-fresh")]
    validate(z, *(r.arrays(f) for f in sources))
    doc = tables(z)
    doc["inputs"] = {f.name: checksum(f) for f in sources}
    with (out / "reserves.npz").open("xb") as f:
        np.savez_compressed(f, **z)
    r.write(out / "reserves.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.root, args.out)
