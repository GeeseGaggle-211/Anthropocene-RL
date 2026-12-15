"""Use the same scored service proposals and verify the two existing observation channels."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import service_report as r
from . import service_returns as sr

p = sr.p
VIEWS = ("services", *sr.SOURCES)
PREDICT = (
    "first_people",
    "first_food",
    "first_births",
    "first_deaths",
    "first_arrivals",
    "first_exits",
)
STAGES = ("reference", "new")
SIMPLE = ("nearest", "ridge", "interaction", "trees")
HEADS = ("absolute", "cost")
TAG = "service-returns"


def expected(stage):
    kinds = VIEWS[:2] if stage == "reference" else sr.EXTRA
    if stage == "reference":
        yield "mean_plain"
    for view in kinds:
        yield from (f"{k}_{view}" for k in SIMPLE)
        for arm in p.net.base.ARMS:
            for seed in p.d.TRAINING:
                for head in HEADS:
                    yield f"{arm}_{view}_{head}_{seed}"


def old_alignment(ref, rows):
    r.audit(ref)
    first = r.pack(rows, {"placeholder": torch.cat([q.y for q in rows])})
    for k in first.keys() - {"score", "policies", "picks"}:
        np.testing.assert_array_equal(first[k], ref[k], err_msg=k)


@torch.inference_mode()
def scores(path, cohort, view, spec, batches, old):
    candidates = {}
    histories = {}
    layout = cohort if old else "both"
    training = [(r.augmented(b, layout), y) for b, y in view]
    models = r.ctrl.Controls(training, spec)
    control = models.predict([r.augmented(b, layout) for b in batches])
    del models
    for method, x in control.items():
        if method == "mean":
            if cohort == "services":
                candidates["mean_plain"] = x
        else:
            candidates[f"{method}_{cohort}"] = x
    for arm in p.net.base.ARMS:
        for seed in p.d.TRAINING:
            if old:
                actor, weights = p.net.restore(
                    path.parent / "live", arm, cohort, seed, "services", network=p.Network
                )
            else:
                actor, weights = p.net.restore(
                    path, arm, "both", seed, "civic-" + cohort, network=p.Network
                )
            if not r.lr.matches(weights["spec"], spec):
                raise ValueError(f"training or normalization differs for {cohort}")
            key = f"{arm}_{cohort}"
            y = [actor.predict(b) for b in batches]
            for head, parts in zip(HEADS, zip(*y, strict=True), strict=True):
                candidates[f"{key}_{head}_{seed}"] = torch.cat(parts)
            histories[f"{key}_{seed}"] = weights["history"]
    return candidates, histories


def run(path, out, stage):
    cache = path / f"{stage}.npz"
    live = path.parent / "live"
    ref = r.r.arrays(out / "services.npz")
    old = stage == "reference"
    # Rebuild the original reduction at its original width. Splitting a wider
    # floating-point reduction afterwards can change the last few bits.
    setup = p.setup((p.panel if old else sr.panel)(live, p.ld.FIT))
    spec = setup[1]
    print("Loaded original fitting cases", flush=True)
    held = sr.panel(live, p.ld.HELD)
    old_alignment(ref, held)
    batches = [
        b for b, _ in p.batches(held, p.d.Registry(spec["names"]), spec["columns"], spec["acts"])
    ]
    estimates = torch.cat([b.estimates for b in batches])
    cases = np.stack([sr.select(estimates, v).numpy()[:, : 1 + sr.LENGTH] for v in sr.EXTRA])
    values = {}
    history = {}
    active = VIEWS[:2] if old else sr.EXTRA
    for cohort in active:
        fit, local, _ = setup if old else sr.dedicated(setup, cohort)
        batch = [replace(b, estimates=sr.select(b.estimates, cohort)) for b in batches]
        scores_for_view, log = scores(path, cohort, fit, local, batch, old)
        history.update(log)
        for k, x in scores_for_view.items():
            values[k] = x[:, [p.FIELDS.index(name) for name in PREDICT]].numpy().copy()
            if old:
                before = ref["score"][ref["policies"].tolist().index(k)]
                np.testing.assert_array_equal(values[k][:, 0], before, err_msg=k)
        print(cohort, len(values), flush=True)
    if set(values) != set(expected(stage)):
        raise ValueError("missing methods")
    names = list(expected(stage))
    with cache.open("xb") as f:
        np.savez_compressed(
            f,
            methods=np.array(names),
            predictions=np.stack([values[k] for k in names]),
            capacity=cases,
            history=np.array(list(history.values())),
            runs=np.array(list(history)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--out", type=Path, default=r.r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out, args.stage)
