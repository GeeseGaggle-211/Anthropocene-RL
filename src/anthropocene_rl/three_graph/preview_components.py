"""Can the policy recognize a particular project's staffing and input dependencies?"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import preview_report as r

d = r.d
q = r.q
FOCUS = tuple(d.FIELDS.index("work_" + k) for k in q.PROJECTS) + tuple(
    d.FIELDS.index("first_" + k) for k in d.SOURCES
)
NAMES = (*q.PROJECTS, *d.SOURCES)


def menu(item):
    if item in q.PROJECTS:
        return (q.REFERENCE, item, "Builder", "Builder/" + item, "supplies", "supplies/" + item)
    if item in d.SOURCES:
        return (q.REFERENCE, *q.ROLES)
    raise ValueError("unknown physical target")


def collect(path, fit, held, spec, reference):
    for key in r.TRANSFER:
        if not np.array_equal(held[key], reference[key]):
            raise ValueError("different openings")
    indices = np.unique(np.concatenate([r.ids(held, k) for k in NAMES for k in menu(k)]))
    masks = {}
    for regime in d.REGIMES:
        scores = r.controls(fit, held, spec, regime, FOCUS)
        masks.update({k: v[indices] for k, v in scores.items()})
    predicted, _ = r.networks(path, held, FOCUS)
    for k, v in predicted.items():
        if "_policy_" in k:
            j = reference["names"].tolist().index(k)
            if not np.array_equal(reference["score"][j], v):
                raise ValueError("policy changed during component evaluation")
        else:
            masks[k] = v[indices]
    return dict(
        selected=indices,
        forecast=np.stack(list(masks.values())).astype(np.float32),
        targets=np.array(NAMES),
        forecasters=np.array(list(masks)),
    )


def table(raw, ref, k):
    # Include the broader decision head as a separate comparison. It
    # maximizes breadth of new work or all food, never a particular item.
    project = k in q.PROJECTS
    j = NAMES.index(k)
    slots = np.column_stack([r.ids(ref, name) for name in menu(k)])
    distinct = [np.unique(line) for line in slots]
    ix = np.concatenate(distinct)
    sizes = np.array(list(map(len, distinct)))
    idx = np.searchsorted(raw["selected"], ix)
    if not np.array_equal(raw["selected"][idx], ix):
        raise ValueError("missing project")
    y = ref["truth"][:, FOCUS[j]]
    outputs = raw["forecast"][:, idx, j]
    policy = np.array(["_policy_" in z for z in ref["names"]])
    broad = ref["score"][policy][:, ix, 2 if project else 1]
    # The public calculation does not separate all food sources.
    bands = np.zeros((1, len(ix)))
    if project:
        bands[0] = ref["bounds"][ix, j - len(q.PROJECTS)].mean(-1) / np.repeat(
            ref["population"], sizes
        )
    method = [
        "uniform",
        "specific_band",
        *raw["forecasters"].tolist(),
        *ref["names"][policy].tolist(),
    ]
    physical = np.array([True, project, *([True] * len(outputs)), *([False] * len(broad))])
    z = np.vstack((np.zeros_like(bands), bands, outputs, broad))
    terms = r.pair.measures(y[ix, None], z[:, :, None], sizes)
    panels = {}
    for area, take in r.regimes(ref).items():
        if area not in ("all", "towns", "maps", "Archipelagos"):
            continue
        stat = r.pair.summarize(terms, take, physical)
        reports = {
            f: np.array(stat[f], dtype=object).reshape(-1).tolist()
            for f in ("achieved", "missed", "error", "sign")
        }
        denom = terms["uniform_loss"][take].mean()
        optimal = terms["best"][take]
        fixed = y[slots[take]]
        reports.update(
            openings=int(take.sum()),
            informative=stat["informative"][0],
            best=stat["best"][0],
            uniform_loss=stat["uniform_loss"][0],
            fixed_achieved=fixed.mean(0).tolist(),
            fixed_missed=r.pair.divide_or_missing((optimal - fixed).mean(0), denom),
        )
        panels[area] = reports
    return method, dict(choices=list(menu(k)), groups=panels)


def report(raw, ref):
    if (
        tuple(raw["targets"]) != NAMES
        or raw["forecast"].shape != (len(raw["forecasters"]), len(raw["selected"]), len(NAMES))
        or not np.isfinite(raw["forecast"]).all()
        or not np.array_equal(np.unique(raw["selected"]), raw["selected"])
    ):
        raise ValueError("invalid forecast table")
    groups = {}
    names = None
    for k in NAMES:
        keys, result = table(raw, ref, k)
        if names is not None and keys != names:
            raise ValueError("wrong policy axis")
        groups[k] = result
        names = keys
    return dict(methods=names, items=groups)


def run(path, out):
    fit, held = r.p.load(path), r.p.load(path, True)
    actors, spec = d.controllers(path)
    del actors
    source = out / "preview.npz"
    ref = r.r.arrays(source)
    r.check(ref)
    raw = collect(path, fit, held, spec, ref)
    doc = report(raw, ref)
    with (out / "components.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.r.write(out / "components.json", dict(**doc, source=r.checksum(source)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
