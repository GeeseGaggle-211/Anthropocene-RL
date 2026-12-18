"""Evaluate added forecast gradients with fixed imitation targets and paired actor noise."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from . import actor_losses as a
from . import opportunity_report as r
from . import proposal_report as previous
from .landscape_report import checksum

FIELDS = a.pc.data.FIELDS
SCORED = (
    "food",
    "non_slaughter",
    "people",
    "first_people",
    "shortfall",
    "trades",
    "imports",
    "sites",
    "daughters",
    "migration",
)
EFFECTS = {
    "level": ("detached", "imitate"),
    "contrast": ("contrast", "imitate"),
    "level_given_contrast": ("joint", "contrast"),
    "contrast_given_level": ("joint", "detached"),
    "both": ("joint", "imitate"),
}
EPS = 1e-6


def choices(reference):
    n = reference["sizes"]
    samples = reference["samples"][..., 0]
    if (
        tuple(reference["actors"]) != previous.ACTORS
        or tuple(reference["fields"]) != FIELDS
        or not np.equal(samples, samples.astype(int)).all()
        or (samples < 0).any()
        or (samples >= n).any()
    ):
        raise ValueError("different original actor archive")
    return reference["truth"][samples.astype(int) + (n.cumsum() - n)]


def capture(path, reference):
    work = path / "losses"
    stored = choices(reference)
    truth, draws, staff, identical = [], [], [], []
    for seed, shape in a.pc.data.HELD:
        with (
            gzip.open(work / f"direct-{shape}.gz", "rt") as fresh,
            gzip.open(path / f"direct-{shape}.gz", "rt") as old,
        ):
            for ref, line, earlier in zip(
                a.pc.data.read(path, seed, shape), fresh, old, strict=True
            ):
                new, prior = json.loads(line), json.loads(earlier)
                j = len(truth)
                union, _, _, traces = previous.merge(ref, prior)
                if (
                    new["view_hash"] != prior["view_hash"]
                    or new["t"] != ref["t"]
                    or new["owner"] != ref["owner"]
                    or shape != reference["panel"][j]
                    or new["t"] != reference["index"][j]
                    or new["owner"] != reference["owner"][j]
                    or set(new["traces"]) != set(a.EXTRA)
                    or len(new["requests"]) != len(new["execution"])
                ):
                    raise ValueError("changed opening or actor set")
                legacy = a.pc.data.decode(union)
                np.testing.assert_array_equal(reference["native"][j], legacy.native)
                np.testing.assert_array_equal(reference["samples"][:, j], traces)
                np.testing.assert_array_equal(stored[:, j], legacy.y[[t[0] for t in traces]])
                known = {
                    a.pc.signature(ask): label
                    for ask, label in zip(union["requests"], union["labels"], strict=True)
                }
                seen = set()
                for order, label in zip(new["requests"], new["labels"], strict=True):
                    k = a.pc.signature(order)
                    if k in seen or (k in known and known[k] != label):
                        raise ValueError("invalid repeated request")
                    seen.add(k)
                ids = [new["traces"][k] for k in a.EXTRA]
                if {i for i, _, _ in ids} != set(range(len(seen))):
                    raise ValueError("incomplete fresh samples")
                y = a.pc.data.decode(dict(new, view=ref["view"], native=ref["native"])).y
                truth.append(y[[i for i, _, _ in ids]].numpy())
                draws.append([[lp, n] for _, lp, n in ids])
                origin = ref["native"]["initial"]

                def command(label, prior=prior, new=new):
                    row = prior if label in prior["traces"] else new
                    return row["requests"][row["traces"][label][0]]

                changes = []
                repeats = []
                for name, (arm, _, s) in a.KEYS.items():
                    anchor = command(f"{arm}_imitate_{s}")
                    choice = command(name)
                    changes.append(
                        previous.moved(previous.staff(choice), previous.staff(anchor)) / origin
                    )
                    repeats.append(a.pc.signature(choice) == a.pc.signature(anchor))
                staff.append(changes)
                identical.append(repeats)
    return dict(
        extra=np.array(a.EXTRA),
        models=np.array(list(a.KEYS)),
        truth=np.stack(truth, 1),
        draws=np.stack(draws, 1),
        staff=np.stack(staff, 1),
        identical=np.stack(identical, 1),
        likelihood=a.likelihoods(path),
    )


def mean(x):
    return round(float(x.mean()), 7)


def summarize(reference, raw):
    previous_y = choices(reference)
    n = len(reference["index"])
    names = list(a.KEYS)
    y = raw["truth"]
    scores = raw["likelihood"]
    if (
        list(raw["extra"]) != list(a.EXTRA)
        or list(raw["models"]) != names
        or y.shape != (len(a.EXTRA), n, len(FIELDS))
        or scores.shape != (n, 3 + len(names))
        or raw["draws"].shape != (len(a.EXTRA), n, 2)
        or raw["staff"].shape != (len(names), n)
        or raw["identical"].shape != (len(names), n)
        or not all(np.isfinite(raw[k]).all() for k in ("truth", "likelihood", "draws", "staff"))
    ):
        raise ValueError("invalid supervision panel")
    starts = np.cumsum(reference["sizes"]) - reference["sizes"]
    slots = scores[:, 0].astype(int)
    if (slots < 0).any() or (slots >= reference["sizes"]).any() or (scores[:, 1] < 0).any():
        raise ValueError("invalid teacher slot")
    # Original offers precede new orders by construction.
    origin = reference["membership"] & 1
    maximum = np.maximum.reduceat(np.where(origin, reference["truth"][:, 0], -np.inf), starts)
    np.testing.assert_array_equal(reference["truth"][starts + slots, 0], maximum)
    actors = {
        **dict(zip(previous.ACTORS, previous_y, strict=True)),
        **dict(zip(a.EXTRA, y, strict=True)),
    }
    native = reference["native"]
    support = dict(
        all=np.ones(n, bool),
        **{shape: reference["panel"] == shape for shape in a.pc.data.SHAPES},
    )
    pooled = r.pool_seeds(actors)
    outcomes, comparisons = {}, {}
    for part, select in support.items():
        result = {}
        for key, t in actors.items():
            row = t[select]
            data = {k: mean(row[:, FIELDS.index(k)]) for k in SCORED}
            data["over_native"] = mean(row[:, 0] > native[select, 0] + EPS)
            if key in a.KEYS:
                i = names.index(key)
                data["teacher_nll"] = mean(scores[select, 3 + i])
                data["staff_changed"] = mean(raw["staff"][i, select])
                data["order_unchanged"] = mean(raw["identical"][i, select])
            result[key] = data

        def combine(v):
            return {k: round(float(x), 7) for k, x in v.items()}

        averaged = {}
        for key in pooled:
            averaged[key] = combine(
                {
                    field: np.mean([result[f"{key}_{s}"][field] for s in a.a.base.SEEDS])
                    for field in result[f"{key}_73"]
                }
            )
        outcomes[part] = dict(
            openings=int(select.sum()),
            native={k: mean(native[select, FIELDS.index(k)]) for k in SCORED},
            prior_nll=mean(scores[select, 2]),
            teacher_max=mean(maximum[select]),
            mean=averaged,
            individual=result,
        )
        table = {}
        for arm in a.a.base.ARMS:
            table[arm] = {}
            for contrast, (end, start) in EFFECTS.items():
                finish, initial = f"{arm}_{end}", f"{arm}_{start}"
                delta = (pooled[finish] - pooled[initial])[select]
                q = delta[:, 0]
                by_seed = [
                    mean((actors[f"{finish}_{s}"] - actors[f"{initial}_{s}"])[select, 0])
                    for s in a.a.base.SEEDS
                ]
                nll = np.mean(
                    np.stack(
                        [
                            scores[:, 3 + names.index(f"{finish}_{s}")]
                            - scores[:, 3 + names.index(f"{initial}_{s}")]
                            for s in a.a.base.SEEDS
                        ]
                    ),
                    axis=0,
                )[select]
                table[arm][contrast] = dict(
                    **{k: mean(delta[:, FIELDS.index(k)]) for k in SCORED},
                    teacher_nll=mean(nll),
                    improved=int((q > EPS).sum()),
                    worsened=int((q < -EPS).sum()),
                    both_improved=int(((nll < 0) & (q > EPS)).sum()),
                    food_by_init=by_seed,
                )
        comparisons[part] = table
    return dict(outcomes=outcomes, comparisons=comparisons)


def run(path, out):
    earlier = r.arrays(out / "proposals.npz")
    data = capture(path, earlier)
    work = path / "losses"
    results = summarize(earlier, data)
    doc = dict(
        source=checksum(out / "proposals.npz"),
        training=json.loads((work / "training.json").read_text()),
        sha256={s: checksum(work / f"direct-{s}.gz") for s in a.pc.data.SHAPES},
        **results,
    )
    with (out / "actor-losses.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    r.write(out / "actor-losses.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
