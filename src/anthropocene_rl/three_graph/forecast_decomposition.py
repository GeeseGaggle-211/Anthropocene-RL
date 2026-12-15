"""Matched first-decision decomposition across unilateral and simultaneous native resolutions."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import forecast_gap as gap
from . import forecast_play_report as play

KEY = "forecast-decomposition"
FIELDS = (
    "native_minus_best",
    "best_minus_solo",
    "solo_minus_joint",
    "native_minus_joint",
    "best",
    "solo",
    "joint",
    "expected_solo",
    "unavailable",
    "surplus",
)


def decompose(b, subset, observed):
    solo = np.array(subset["actual"])
    expected = np.array(subset["expected"])
    best = np.broadcast_to(subset["best"], solo.shape)
    loss = np.broadcast_to(subset["unavailable"], solo.shape)
    extra = np.broadcast_to(subset["surplus"], solo.shape)
    if (
        (best + 1e-8 < solo).any()
        or (best + 1e-8 < expected).any()
        or not np.allclose(1 - best, loss - extra, rtol=1e-8, atol=2e-9)
    ):
        raise ValueError("incorrect best or opportunity")
    # There is no joint comparator for the second outcome after handback.
    # The submitted actions answer the population question for every policy.
    if observed.shape != (b, 2) or len(solo) != b:
        raise ValueError("unmatched methods")
    values = [v[:, :2] for v in (1 - best, best - solo)]
    values.extend(
        [
            solo[:, :2] - observed,
            1 - observed,
            best[:, :2],
            solo[:, :2],
            observed,
            expected[:, :2],
            loss[:, :2],
            extra[:, :2],
        ]
    )
    result = np.stack(values, axis=2)
    if not np.allclose(result[:, :, :3].sum(2), result[:, :, 3], rtol=1e-10, atol=1e-10):
        raise ValueError("population or food did not reconcile")
    return result


def paired(records, baselines, aligned, doc):
    summaries = {}
    for source in gap.SOURCES:
        groups = defaultdict(list)
        bykey = {}
        for row in records[source]:
            pos = play.production.origin(row)
            if pos in aligned:
                address = (pos, row["name"])
                if address in bykey or row["failure"]:
                    raise ValueError("unmatched rollout")
                bykey[address] = row
        for pos in aligned:
            n = baselines[pos]
            observation = []
            for tag in gap.f.POLICIES:
                z = bykey[pos, tag]
                if z["origin"] != n["origin"] or z["build"] != n["build"]:
                    raise ValueError("different reference")
                observation.append(
                    [
                        play.series(z)[0] / play.series(n)[0],
                        z["intervals"][0]["received"] / n["intervals"][0]["received"],
                    ]
                )
            panel = doc["panels"][source][f"{pos[0]}-{pos[1]}"]
            result = decompose(len(gap.f.POLICIES), panel, np.array(observation))
            for key in gap.subsets(pos):
                groups[key].append(result)
        summaries[source] = {
            name: np.mean(values, axis=0).round(8).tolist() for name, values in groups.items()
        }
    return summaries


def linked_files(out):
    return [
        play.KEY + ".json",
        gap.KEY + ".json",
        gap.KEY + ".json.gz",
        "wego.json.gz",
        *[s + ".json.gz" for s in gap.SOURCES],
    ]


def replay(out):
    joint = json.loads((out / (play.KEY + ".json")).read_text())
    individual = json.loads((out / (gap.KEY + ".json")).read_text())
    if (
        not joint["matched"]
        or tuple(individual["methods"]) != gap.f.POLICIES
        or joint["unavailable"]
    ):
        raise ValueError("missing successful joint requests")
    for manifest in (joint["sources"], individual["source"]):
        if any(gap.f.r.checksum(out / name) != digest for name, digest in manifest.items()):
            raise ValueError("different opening or closing evidence")
    records = {s: gap.op.wr.load(out / (s + ".json.gz")) for s in gap.SOURCES}
    matched = [tuple(k) for k in joint["matched"]]
    aligned = paired(records, gap.one.reference(out), matched, individual)
    return dict(
        methods=list(gap.f.POLICIES),
        fields=list(FIELDS),
        selected_for="firstPeople",
        outcomes=list(gap.QUESTIONS[:2]),
        starts=joint["matched"],
        panels=aligned,
        source={q: gap.f.r.checksum(out / q) for q in linked_files(out)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=gap.op.wr.r.OUTPUT)
    args = parser.parse_args()
    gap.op.wr.r.write(args.out / (KEY + ".json"), replay(args.out))
