"""Do supplier changes force a different bid, and was there evidence in the past trades?"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import supplier_report as s

EPS = 1.0e-6


def conflicts(v):
    """One value per branch, work choice and quote. Keep all tied optima."""
    if v.ndim != 4 or v.shape[1] != 2 or v.shape[-1] != 3 or not np.isfinite(v).all():
        raise ValueError("unpaired prices")
    short = v.max(-1, keepdims=True) - v
    either = short <= EPS
    common = (either[:, 0] & either[:, 1]).any(-1)
    return short, ~common, short.mean(1).min(-1)


def category(short, conflict, bound, proposals, sample):
    if sample.shape != short.shape[:1] or not sample.any():
        raise ValueError("empty evidence group")
    target = conflict & sample[:, None]
    stable = ~conflict & sample[:, None]
    earned = short[sample, :, :, 1]
    aggregate = dict(
        paired_dates=int(sample.sum()),
        comparisons=int(conflict[sample].size),
        must_change=int(target.sum()),
        required_share=s.mean(conflict[sample]),
        low_optimal=s.mean(earned <= EPS),
        low_loss=s.mean(earned),
        common_floor=s.mean(bound[sample]),
    )
    policies = {}
    for name, prices in proposals.items():
        error = np.take_along_axis(short, prices[..., None], axis=-1).squeeze(-1)
        reacted = prices[:, 0] != prices[:, 1]
        both = (error <= EPS).all(1)
        z = dict(
            loss=s.mean(error[sample]), both=s.mean(both[sample]), responded=s.mean(reacted[sample])
        )
        if target.any():
            z.update(
                required_both=s.mean(both[target]),
                required_response=s.mean(reacted[target]),
                required_loss=s.mean(error.mean(1)[target]),
            )
        if stable.any():
            z.update(
                common_response=s.mean(reacted[stable]), common_loss=s.mean(error.mean(1)[stable])
            )
        policies[str(name)] = z
    return dict(**aggregate, policies=policies)


def report(raw):
    s.validate(raw)
    later = s.slices(raw)["later"][:, 0]
    rows, times = np.where(later)
    v = s.grid(raw)[rows, :, times, ..., s.J["value"]].astype(float)
    short, conflict, bound = conflicts(v)
    bids = raw["bids"][rows, :, times]
    np.testing.assert_array_equal(bids[:, 0], bids[:, 1])
    tape = raw["trace"][rows, :, times]
    signal = (tape[:, 0] != tape[:, 1]).any(-1)
    # These masks describe only the availability of distinguishing receipts.
    # Inventory and other information in the world may differ separately.
    masks = dict(
        all=np.ones(len(rows), bool),
        no_receipt_difference=~signal.any(-1),
        recent=signal[:, -2:].any(-1),
        older_only=signal[:, :-2].any(-1) & ~signal[:, -2:].any(-1),
        changed_cheaper=raw["expensive"][rows],
        changed_dearer=~raw["expensive"][rows],
    )
    proposals = {k: b[rows, :, times] for k, b in s.scripts(raw)}
    proposals.update(
        {k: b[rows, :, times] for k, b in zip(raw["methods"], raw["price"], strict=True)}
    )
    result = {
        k: category(short, conflict, bound, proposals, sample)
        for k, sample in masks.items()
        if sample.any()
    }
    if sum(
        result[k]["paired_dates"]
        for k in ("no_receipt_difference", "recent", "older_only")
        if k in result
    ) != len(rows):
        raise ValueError("lost a public history")
    return result


def run(out):
    source = out / "supplier.npz"
    tables = report(s.r.arrays(source))
    s.r.write(out / "supplier-response.json", dict(reference=s.checksum(source), tables=tables))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=s.r.OUTPUT)
    run(parser.parse_args().out)
