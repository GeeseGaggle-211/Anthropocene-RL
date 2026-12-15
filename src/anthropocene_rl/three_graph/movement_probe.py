"""Fixed data and visibility contrasts for local decisions on the full economic menus."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import movement_data as data

p = data.p
d = data.d
r = data.wide.p
FIELDS = (*d.GOALS, "first_non_slaughter", "first_missing")
INDEX = tuple(d.FIELDS.index(k) for k in FIELDS)
KINDS = ("policy", "cost")
SIMPLE = tuple(d.wego.pc.SIMPLE)
CELLS = tuple((practice, view) for practice in data.PRACTICE for view in data.VIEWS)
BASES = ("uniform", "rule")
SPLITS = ("held", "wide")


def folder(path, practice, view):
    if (practice, view) not in CELLS:
        raise ValueError("unknown exposure or input")
    return path / (practice + "-" + view)


def training(path, practice):
    if practice not in data.PRACTICE:
        raise ValueError("invalid fitting sample")
    rows = data.prior(path, False) if practice == "same" else data.read(path, "fit")
    data.verify(rows, False)
    if not np.array_equal(rows["source"], d.source(path)):
        raise ValueError("different encoder")
    return rows


def train(path, practice, seed, views):
    if seed not in p.SEEDS:
        raise ValueError("inspection cannot fit")
    rows = training(path, practice)
    for view in views:
        dest = folder(path, practice, view)
        dest.mkdir(exist_ok=True)
        print(practice, view, seed, len(rows["truth"]), flush=True)
        p.train(dest, seed, data.inputs(rows, view), variants=("linked",))


def names():
    return (
        *SIMPLE,
        *(f"{arm}_{kind}_{seed}" for seed in p.SEEDS for arm in p.ARMS for kind in KINDS),
    )


def reference(scores):
    # Rule has no population, construction or trade estimate. Zero is
    # a uniform tie and never a population or trade forecast.
    out = np.zeros((len(scores), len(INDEX)), dtype=np.float64)
    out[:, [0, 1, 4, 5]] = scores
    return out


def partitions(features, sizes):
    """Opening-local equivalence classes. No outcomes or action identities."""
    if features.ndim != 2 or len(features) != sum(sizes) or not torch.isfinite(features).all():
        raise ValueError("incomplete public vectors")
    labels = []
    for block in features.split(list(map(int, sizes))):
        groups = {}
        values = block.contiguous().numpy()
        for row in values:
            bits = (row + np.float32(0)).tobytes()
            labels.append(groups.setdefault(bits, len(groups)))
    return np.array(labels, dtype=np.int32)


@torch.no_grad()
def predict(path, practice, view, fit, test, spec):
    dest = folder(path, practice, view)
    features = data.inputs(fit, view)
    y = torch.tensor(fit["truth"][:, INDEX], dtype=torch.float32)
    controls = r.simple.Controls([(r.covariates(features, "preview"), y)], spec)
    public = {k: data.inputs(v, view) for k, v in test.items()}
    values = {
        k: {tag: x.numpy() for tag, x in controls.predict([r.covariates(raw, "preview")]).items()}
        for k, raw in public.items()
    }
    details = {}
    classes = {k: [] for k in public}
    for seed in p.SEEDS:
        for arm in p.ARMS:
            tag = f"{arm}_linked_{seed}"
            model, checkpoint = p.restore(dest, tag, fit["source"])
            details[tag] = dict(
                sha256=r.checksum(dest / (tag + ".pt")),
                last=checkpoint["history"][-1],
                epochs=len(checkpoint["history"]),
                width=len(model.avg),
                weights=sum(x.numel() for x in model.parameters()),
            )
            for k, raw in public.items():
                if not np.array_equal(fit["source"], raw["source"]):
                    raise ValueError("different actor base")
                x = p.representations(raw, p.key(arm, seed), "linked")[0]
                classes[k].append(
                    partitions(((x - model.avg) / model.sd).clamp(-8, 8), raw["sizes"])
                )
                _, cost, logits = model.predict(x)
                # Policy columns 4 and 5 do not exist. Keep both as uniform
                # ties and omit from all architecture comparisons.
                values[k][f"{arm}_policy_{seed}"] = np.pad(logits.numpy(), ((0, 0), (0, 2)))
                values[k][f"{arm}_cost_{seed}"] = cost[:, INDEX].numpy()
    for key, scores in values.items():
        if set(scores) != set(names()):
            raise ValueError("missing comparator")
        table = np.stack([scores[k] for k in names()]).astype(np.float32)
        if not np.isfinite(table).all():
            raise ValueError("invalid return")
        data.save(
            dest,
            key,
            dict(
                score=table,
                names=np.array(names()),
                fields=np.array(FIELDS),
                digest=test[key]["digest"],
                classes=np.stack(classes[key]),
            ),
        )
    r.r.write(
        dest / "fit.json",
        dict(
            methods=details,
            features=view,
            practice=practice,
            encoders=fit["source"].tolist(),
            count=len(fit["truth"]),
            openings=len(fit["sizes"]),
            streams=sorted(set(fit["stream"].tolist())),
        ),
    )


def evaluate(path, practice, views, *, opening=False):
    fit = training(path, practice)
    tests = {k: data.read(path, k) for k in SPLITS}
    for raw in tests.values():
        data.verify(raw, True)
    if opening:
        test = data.read(path, "opening")
        if (
            set(test["stream"]) != {83}
            or len(test["sizes"]) != 386
            or test["sizes"].sum() != len(test["digest"])
            or {"native", "truth"}.intersection(test)
        ):
            raise ValueError("different transfer openings")
        tests["opening"] = test
    _, spec = d.controllers(path)
    for view in views:
        print("score", practice, view, flush=True)
        predict(path, practice, view, fit, tests, spec)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("practice", choices=data.PRACTICE)
    parser.add_argument("--views", nargs="+", choices=data.VIEWS, default=data.VIEWS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=p.SEEDS)
    mode.add_argument("--evaluate", action="store_true")
    parser.add_argument(
        "--opening", action="store_true", help="also score repeated openings at evaluation"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.evaluate:
        evaluate(args.path, args.practice, args.views, opening=args.opening)
    else:
        if args.opening:
            parser.error("opening transfer is evaluation only")
        train(args.path, args.practice, args.seed, args.views)


if __name__ == "__main__":
    run()
