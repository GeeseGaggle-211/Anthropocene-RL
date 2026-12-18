"""Bind the isolated staffing interventions to their original actor inputs and forecasts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import transition_omit as omit
from . import transition_steward as work
from .transition_omit_support import workers
from .transition_supplier_fit import predict_batch

f, t, c, r, d = work.f, work.t, work.c, work.r, work.d
GROUPS = ("narrow", "varied", "fields", "pastoral")
TAG = work.TAG
WIDTHS = (9, 17)


def verify_crew(request, size):
    """Check all public non-band columns, including changes to staffing levels."""
    order = request[..., : r.ORDER]
    changed = order != order[:1]
    expected = {k: np.zeros(len(order), dtype=int) for k in ("Farmer", "Herder", "Steward")}
    doses = work.portions(int(size))
    for i, (donor, target) in enumerate(work.POLICIES[: (len(order) - 1) // 4]):
        slots = slice(4 * i + 1, 4 * i + 5)
        expected[donor][slots] = -np.asarray(doses)
        expected[target][slots] = doses
    for role, delta in expected.items():
        staffing = workers(request[None], role)[0]
        np.testing.assert_equal(staffing - staffing[0], delta)
        if np.any(staffing < 0):
            raise ValueError("negative allocation")
        changed[delta != 0, r.IX[role], :6] = False
    changed[:, r.IX["village"], 4] = False
    if changed.any():
        raise ValueError("changed a different order")


def validate(panel, bundle, records):
    b = panel.data
    idx = work.positions(b)
    np.testing.assert_equal(bundle["index"], idx)
    np.testing.assert_equal(bundle["names"], work.NAMES)
    q = bundle["request"]
    eligible = bundle["active"]
    width = eligible.sum(1)
    if eligible.dtype != bool or not np.isin(width, WIDTHS).all():
        raise ValueError("unknown labor menu")
    np.testing.assert_equal(eligible, np.arange(len(work.NAMES)) < width[:, None])
    if not np.isfinite(q).all() or q[~eligible].any():
        raise ValueError("unexpected proposal padding")
    np.testing.assert_equal(q[:, 0], b["request"][idx, 0])
    np.testing.assert_equal(bundle["y"][:, 0], b["y"][idx, 0, 0])
    source = workers(b["request"][idx], "Steward")
    np.testing.assert_equal(bundle["size"], source[:, 0] - source[:, panel.names.index("fields")])
    if (bundle["y"][..., t.INDEX["people"]] < 0).any():
        raise ValueError("negative population")
    rejected = 0
    opening = {}
    for j, (i, record) in enumerate(zip(idx, records, strict=True)):
        n = int(width[j])
        verify_crew(q[j, :n], bundle["size"][j])
        key = str(b["key"][i])
        owner = int(b["owner"][i])
        receipts = record["receipts"]
        if (record["key"], record["owner"], record["queries"], len(receipts)) != (key, owner, n, n):
            raise ValueError("unbound inspection owner")
        digests = [a["local"] for a in receipts]
        scope = work.signature(
            [TAG, panel.sha, record["config"], owner, int(bundle["size"][j]), digests]
        )
        if (
            len(set(digests)) != n
            or record["scope"] != scope
            or bytes.fromhex(digests[0]) != b["hashes"][i, 0:1].tobytes()
            or len({a["joint"] for a in receipts}) != n
        ):
            raise ValueError("unmatched request")
        frozen = (
            record["config"],
            record["checkpoint"],
            receipts[0]["joint"],
            receipts[0]["identity"],
        )
        if opening.setdefault(key, frozen) != frozen:
            raise ValueError("different continuity")
        good = np.zeros(len(work.NAMES), dtype=bool)
        for k, a in enumerate(receipts):
            good[k] = a["error"] is None
            if good[k] != ("identity" in a):
                raise ValueError("bad settlement receipt")
        rejected += n - int(good.sum())
        y = bundle["y"][j]
        years = bundle["years"][j]
        if not np.isnan(y[~good]).all() or not np.isnan(years[~good]).all():
            raise ValueError("outcome without action")
        np.testing.assert_equal(years[good], np.full(good.sum(), b["years"][i, 0, 0]))
        if not np.isfinite(y[good, t.INDEX["people"]]).all():
            raise ValueError("missing demographic result")
    return dict(
        histories=len(opening),
        owners=len(idx),
        herder=int((width == 17).sum()),
        uniqueJoint=len(opening) + int(width.sum()) - len(idx),
        rejected=rejected,
    )


def pack(path, out, panel):
    rows = []
    for i in work.positions(panel.data):
        with np.load(
            work.entry(path, panel.data["key"][i], panel.data["owner"][i]), allow_pickle=False
        ) as data:
            rows.append(dict(data))
    records = [json.loads(str(a.pop("info"))) for a in rows]
    bundle = {k: np.stack([a[k] for a in rows]) for k in rows[0]}
    bundle["names"] = np.asarray(work.NAMES)
    counts = validate(panel, bundle, records)
    file = out / (TAG + ".npz")
    np.savez_compressed(file, **bundle)
    c.dump(
        out / (TAG + ".json.gz"),
        dict(inspection=panel.sha, sha256=d.digest(file), counts=counts, records=records),
    )
    print(counts, flush=True)


def load(out, panel):
    file = out / (TAG + ".npz")
    doc = c.read(out / (TAG + ".json.gz"))
    if doc["inspection"] != panel.sha or d.digest(file) != doc["sha256"]:
        raise ValueError("unverified staff experiment")
    with np.load(file, allow_pickle=False) as data:
        bundle = dict(data)
    if doc["counts"] != validate(panel, bundle, doc["records"]):
        raise ValueError("changed population")
    return bundle, doc


def name(group, job):
    return f.Run(job.kind, group, job.seed).name


def forecasts(net, panel, idx, request, valid):
    z = np.full((*valid.shape, t.D), np.nan, dtype=np.float32)
    for width in WIDTHS:
        rows = np.flatnonzero(valid.sum(1) == width)
        if not len(rows):
            continue
        positions = idx[rows]
        result = predict_batch(
            net,
            panel.data["state"][positions],
            request[rows, :width],
            [panel.edges[i] for i in positions],
        )
        z[rows, :width] = result[:, :, 0]
    if not np.isfinite(z[valid]).all():
        raise ValueError("failed to forecast")
    return z


def training(train, group):
    if group in ("varied", "narrow"):
        return Path(f.study(False)), train.sha
    return Path(omit.TAG) / group, omit.fingerprint(train.sha, train.names, group)


def infer(path, out, panel):
    train = f.Panel(out, False, False)
    bundle, doc = load(out, panel)
    idx = bundle["index"]
    scale = t.standardizer(train.deltas())
    forecasts_by_fit = {}
    meta = {}
    for group in GROUPS:
        folder, sha = training(train, group)
        for job in omit.jobs(group):
            model = omit.predict.Frozen(path / "fits" / folder, job, sha)
            np.testing.assert_equal(model.scale, scale)
            z = forecasts(model, panel, idx, bundle["request"], bundle["active"])
            with np.load(
                path / "predictions" / folder / (job.name + ".npz"), allow_pickle=False
            ) as old:
                if old["fit"] != model.meta["sha256"] or old["inspection"] != panel.sha:
                    raise ValueError("different original model or test observations")
                np.testing.assert_allclose(z[:, 0], old["z"][idx, 0, 0], rtol=1e-5, atol=3e-5)
            key = name(group, job)
            forecasts_by_fit[key] = z
            meta[key] = dict(data=sha, sha256=model.meta["sha256"], original=job.name)
        print(group, len(forecasts_by_fit), flush=True)
    file = out / (TAG + "-predictions.npz")
    np.savez_compressed(file, **forecasts_by_fit)
    c.dump(
        out / (TAG + "-predictions.json.gz"),
        dict(
            fitting=train.sha,
            inspection=panel.sha,
            source=doc["sha256"],
            sha256=d.digest(file),
            metadata=meta,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--infer", action="store_true")
    args = parser.parse_args()
    f.setup()
    panel = f.Panel(args.out, False, True)
    (infer if args.infer else pack)(args.path, args.out, panel)
