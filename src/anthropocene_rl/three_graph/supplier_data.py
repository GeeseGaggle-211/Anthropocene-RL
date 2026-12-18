"""Ordered public publications in a paired native supplier experiment."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass

import numpy as np

from . import market_audit as audit
from . import opportunity_data as d
from . import rolling_market as live

STEPS = 8
SIZES = {73: 32, 79: 32, 83: 48}
J = {name: i for i, name in enumerate(audit.FIELDS)}
BID = d.ACTION_NAMES.index("bid")


def event(bid, received, paid):
    return [1.0, bid / 4, received / 10, paid / 10]


@dataclass(frozen=True)
class Start:
    paths: list[list[d.Example]]
    trace: np.ndarray
    grid: np.ndarray
    bids: np.ndarray
    action: np.ndarray
    panel: str
    good: str
    change: int
    pause: bool
    expensive: bool


def opening(stream, seed, i):
    history = [[], []]
    paths = [[], []]
    trials, bids, action, traces = [], [], [], []
    identity = None
    for t in range(STEPS):
        pair, values, offers, choices, past = [], [], [], [], []
        for side in (0, 1):
            record = json.loads(next(stream))
            wire, labels = record["input"], record["labels"]
            if (labels["i"], labels["t"], labels["side"]) != (i, t, side):
                raise ValueError("unordered supplier decisions")
            change = labels["changeAt"]
            if change not in ((2, 5) if seed == 83 else (3, 4)):
                raise ValueError("incorrect intervention date")
            meta = (
                labels["panel"],
                d.GOODS[wire["good"]],
                change,
                labels["pause"],
                labels["expensive"],
            )
            if identity is None:
                identity = meta
            if meta != identity or wire["past"] != history[side]:
                raise ValueError("wrong public history")
            pair.append(wire)
            if side and t <= change and wire != pair[0]:
                raise ValueError("supplier terms disclosed before publication")
            # No labels in this decoding path.
            row = d.decode(wire, labelled=False)
            paths[side].append(row)
            recent = [event(x["offer"], x["received"], x["paid"]) for x in wire["past"]]
            trace = np.array([[0.0] * 4] * (STEPS - t) + recent)
            np.testing.assert_array_equal(trace[-2:].ravel(), row.common[-8:])
            past.append(trace)
            grid = np.asarray(labels["grid"])
            quotes = np.asarray(row.x)[:, BID].reshape(8, 3) * 4
            if (
                grid.shape != (25, len(J))
                or not np.isfinite(grid).all()
                or (quotes != quotes[:1]).any()
                or (quotes[:, 0] != 0).any()
                or (np.diff(quotes) <= 0).any()
            ):
                raise ValueError("invalid action grid")
            j = labels["choice"]
            if not 0 <= j < 24 or (labels["pause"] and t in (2, 3) and j % 3 != 0):
                raise ValueError("invalid explored program")
            x = labels["executed"]
            measured = dict(zip(live.KEYS, live.result(j, x), strict=True))
            if not np.isclose(quotes[0, j % 3], x["bid"]):
                raise ValueError("executed price differs from request")
            for field in set(J) & set(measured):
                np.testing.assert_allclose(grid[j, J[field]], measured[field], atol=1e-9, rtol=0)
            np.testing.assert_allclose(
                grid[(j // 3) * 3 : (j // 3 + 1) * 3, J["value"]], x["values"], rtol=0, atol=1e-9
            )
            if x["food"]:
                np.testing.assert_allclose(
                    grid[j % 3 : 24 : 3, J["local"]], x["food"], rtol=0, atol=1e-9
                )
            history[side].append(
                dict(offer=x["bid"], received=x["y"]["received"], paid=x["y"]["paid"])
            )
            values.append(grid)
            offers.append(quotes[0])
            choices.append(j)
        if t < change:
            np.testing.assert_array_equal(values[0], values[1])
        if choices[0] != choices[1]:
            raise ValueError("exploration differed by path")
        trials.append(values)
        bids.append(offers)
        action.append(choices)
        traces.append(past)
    return Start(paths, *[np.stack(x, axis=1) for x in (traces, trials, bids, action)], *identity)


def read(path, seed, n=None):
    with gzip.open(path / f"{seed}.jsonl.gz", "rt") as f:
        result = [opening(f, seed, i) for i in range(n or SIZES[seed])]
        if f.readline():
            raise ValueError("extra supplier decisions")
    return result


def physical(rows):
    return {
        k: np.stack([getattr(r, k) for r in rows])
        for k in (
            "trace",
            "grid",
            "bids",
            "action",
            "good",
            "change",
            "panel",
            "pause",
            "expensive",
        )
    }
