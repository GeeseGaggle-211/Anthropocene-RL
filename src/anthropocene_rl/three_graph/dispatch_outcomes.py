"""Account for changes in the demand target when changing only the size of a dispatch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import conditional_report as report

x, d, data = report.m, report.c.d, report.m.data
KEY = "dispatch-outcomes"
RECEIPTS = ("party", "requirement", "births", "deaths", "two_step_consumption")
SHARED = ("first_missing", "first_food", "first_people", "people")
FIELDS = (*RECEIPTS, "covered", *SHARED, "shortfall")


def collect(path, raw):
    offsets = raw["held_sizes"].cumsum() - raw["held_sizes"]
    openings = {
        (k, int(t), int(p)): j
        for j, (k, t, p) in enumerate(zip(raw["panel"], raw["time"], raw["owner"], strict=True))
        if raw["groups"][j] != "{}"
    }
    extra = {}
    for seed, shape in data.m.ld.HELD:
        for view, trial, name in data.alternatives(path, seed, shape):
            j = openings.pop((name, trial["t"], trial["owner"]))
            pop = raw["population"][j]
            unit = d.measure(view)[0] * pop
            group = json.loads(raw["groups"][j])["groups"][0]
            source = trial["groups"][0]
            if group["subject"] != source["subject"]:
                raise ValueError("different settlement")
            for a, b in zip(source["rows"], group["rows"], strict=True):
                if a["kind"] != b["kind"]:
                    raise ValueError("different home command")
                if a["kind"] != "Dispatch":
                    continue
                i = a["index"]
                pos = offsets[j] + b["index"]
                program, label = trial["requests"][i], trial["labels"][i]
                obs = trial["observations"][i]
                (order,) = [o for o in program["orders"] if o["Kind"] == "Dispatch"]
                if (
                    pos in extra
                    or label["initial"] != pop
                    or group["subject"] != "settlement:" + str(order["Entity"])
                    or trial["aliases"].get(i, data.signature(program)) != raw["held_digest"][pos]
                    or not np.allclose(
                        [obs["missing"] / unit, label["firstFood"] / unit, label["people"] / pop],
                        raw["held_truth"][
                            pos,
                            [d.FIELDS.index(k) for k in ("first_missing", "first_food", "people")],
                        ],
                        rtol=0,
                        atol=1e-8,
                    )
                ):
                    raise ValueError("unmatched dispatch")
                extra[pos] = (
                    order["Population"] / pop,
                    label["firstRequired"] / unit,
                    obs["births"] / pop,
                    obs["deaths"] / pop,
                    label["consumed"] / unit,
                )
    idx = np.array(sorted(extra))
    if openings or len(idx) != 270:
        raise ValueError("incomplete dispatch sample")
    return dict(index=idx, digest=raw["held_digest"][idx], values=np.array([extra[i] for i in idx]))


def account(extra, raw, cases):
    rows = np.stack([c.rows for c in cases if c.task == "dispatch"])
    idx = extra["index"]
    if (
        rows.shape != (90, 3)
        or not np.array_equal(idx, np.sort(rows.ravel()))
        or not np.array_equal(extra["digest"], raw["held_digest"][idx])
        or extra["values"].shape != (270, len(RECEIPTS))
    ):
        raise ValueError("wrong dispatch choices")
    measured = extra["values"][np.searchsorted(idx, rows)]
    other = raw["held_truth"][rows][:, :, [d.FIELDS.index(k) for k in (*SHARED, "shortfall")]]
    # The label clips the residual separately in each camp. Requirement
    # minus that total measures coverage, not unconstrained consumption.
    covered = measured[:, :, 1] - other[:, :, 0]
    y = np.concatenate([measured, covered[:, :, None], other], axis=-1)
    if (
        not np.isfinite(y).all()
        or y.min() < -1e-8
        or np.any(np.diff(y[:, :, 0]) <= 0)
        or np.any(y[:, :, 0] > 1)
        or np.any(y[:, :, 0] <= 0)
        or np.any(covered > measured[:, :, 4] + 1e-7)
        or not np.allclose(1 + y[:, :, 2] - y[:, :, 3], other[:, :, 2], rtol=0, atol=1e-7)
    ):
        raise ValueError("unbalanced dispatch or changed ordering")
    return y


def replay(out):
    raw = data.read(out, x.KEY)
    trace = data.read(out, report.KEY)
    cases = list(x.cases(raw))
    mask = report.check(trace, cases, raw)
    truth = account(data.read(out, KEY), raw, cases)
    where = np.concatenate([np.full(len(c.rows), c.task == "dispatch") for c in cases])
    top = mask[:, where].reshape(len(mask), len(truth), 3, len(report.c.FIELDS))
    chosen = (top / top.sum(2, keepdims=True)).transpose(0, 1, 3, 2) @ truth
    source = out / (report.KEY + ".json")
    old = json.loads(source.read_text())
    match = [report.c.FIELDS.index(k) for k in SHARED]
    if old["methods"] != list(report.NAMES) or not np.allclose(
        chosen.mean(1)[:, :, [FIELDS.index(k) for k in SHARED]],
        np.asarray(old["groups"]["dispatch"]["all"]["utility"])[:, :, match],
        rtol=0,
        atol=1e-8,
    ):
        raise ValueError("different objective or case weights")
    delta = truth[:, 2] - truth[:, 0]
    keys = [x.KEY + ".npz", report.KEY + ".npz", source.name, KEY + ".npz"]
    return dict(
        fields=list(FIELDS),
        questions=list(report.c.FIELDS),
        methods=list(report.NAMES),
        openings=len(truth),
        sizes=truth.mean(0).round(8).tolist(),
        larger_up=(delta > 1e-7).sum(0).tolist(),
        larger_down=(delta < -1e-7).sum(0).tolist(),
        attained=chosen.mean(1).round(8).tolist(),
        source={k: x.r.checksum(out / k) for k in keys},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=x.r.r.OUTPUT)
    args = parser.parse_args()
    data.save(args.out, KEY, collect(args.path, data.read(args.out, x.KEY)))
    x.r.r.write(args.out / (KEY + ".json"), replay(args.out))
