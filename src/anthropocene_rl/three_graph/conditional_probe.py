"""Match the same six forecast questions with whole-menu and subject-conditional supervision."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import movement_choices as m

p = m.p.p
x = m.p
d = p.d
PATHS = ("pooled", "subject")
FIELDS = (*d.GOALS, "people", "first_missing")
INDEX = tuple(d.FIELDS.index(k) for k in FIELDS)
QUESTIONS = (*FIELDS[:-1], "min_" + FIELDS[-1])
METHODS = (
    *x.SIMPLE,
    *(f"{mode}/{name}" for mode in PATHS for name in x.names() if name not in x.SIMPLE),
)
KEY = "conditional-returns"


def targets(y):
    return y[:, INDEX] * y.new_tensor([1.0, 1.0, 1.0, 1.0, 1.0, -1.0])


def per_choice(logits, utility):
    optimal = (utility == utility.amax(0)).float()
    active = (optimal.sum(0) < len(logits)).float()
    loss = -(optimal * logits.log_softmax(0)).sum(0) / optimal.sum(0)
    return active * loss, active


def combine(pairs):
    loss, valid = zip(*pairs, strict=True)
    count = torch.stack(valid).sum(0)
    return torch.stack(loss).sum(0) / count.clamp_min(1), (count > 0).float()


def lesson(logits, utility, groups):
    global_loss, active = per_choice(logits, utility)
    if not groups:
        return global_loss, active
    subjects = []
    for sets in groups:
        subjects.append(combine([per_choice(logits[ids], utility[ids]) for ids in sets]))
    local, available = combine(subjects)
    return global_loss * (1 - 0.5 * available) + local * 0.5, active


class Conditional:
    def __init__(self, groups):
        self.groups = groups

    def __call__(self, logits, y, sizes, frequency, *, targets):
        # All restrictions are on the trainer's comparison, never on
        # the representation, logits or menu at evaluation time.
        losses = []
        for a, r, subjects in zip(
            logits.split(sizes), targets(y).split(sizes), self.groups, strict=True
        ):
            cost, _ = lesson(a, r, subjects)
            losses.append(cost)
        return (torch.stack(losses) / frequency).mean()


def draw_groups(raw):
    result = []
    for blob, n, old in zip(raw["groups"], raw["sizes"], raw["original"], strict=True):
        subjects = defaultdict(list)
        for _family, who, ids in m.menus(json.loads(blob), n, old):
            subjects[who].append(torch.from_numpy(ids))
        result.append(list(subjects.values()))
    return result


def batches(raw, perm):
    groups = draw_groups(raw)
    return [Conditional([groups[i] for i in ids]) for ids in perm.split(p.BATCH)]


def coverage(raw):
    starts = raw["sizes"].cumsum() - raw["sizes"]
    result = {}
    fields = ("first_people", "first_food", "first_missing", "people")
    idx = [d.FIELDS.index(k) for k in fields]
    for j, blob in enumerate(raw["groups"]):
        item = json.loads(blob)
        for name, _, ids in m.menus(item, raw["sizes"][j], raw["original"][j]):
            y = raw["truth"][starts[j] + ids][:, idx]
            for key in (name, name + ("/enabled" if item["economy"] else "/unserved")):
                record = result.setdefault(key, dict(decisions=0, **dict.fromkeys(fields, 0)))
                record["decisions"] += 1
                for field, count in zip(fields, np.ptp(y, 0) > 1e-7, strict=True):
                    record[field] += int(count)
    return result


def source(path):
    return m.data.inputs(x.training(path, "extra"), "projected")


def fit(path, seed):
    if seed not in p.SEEDS:
        raise ValueError("cannot fit from inspection")
    raw = source(path)
    for mode in PATHS:
        folder = path / KEY / mode
        folder.mkdir(parents=True, exist_ok=True)
        print("training", mode, len(raw["truth"]), seed, flush=True)
        p.train(
            folder,
            seed,
            raw,
            variants=("linked",),
            targets=targets,
            goals=QUESTIONS,
            choice_batches=batches if mode == "subject" else None,
        )


@torch.inference_mode()
def evaluate(path):
    fit = source(path)
    _, spec = d.controllers(path)
    y = torch.tensor(fit["truth"][:, INDEX], dtype=torch.float32)
    controls = x.r.simple.Controls([(x.r.covariates(fit, "preview"), y)], spec)
    history = {}
    for k in x.SPLITS:
        raw = m.data.inputs(m.data.read(path, k), "projected")
        m.data.verify(raw, True)
        if not np.array_equal(raw["source"], fit["source"]):
            raise ValueError("different encoders")
        values = {
            name: value.numpy()
            for name, value in controls.predict([x.r.covariates(raw, "preview")]).items()
        }
        for arm in p.ARMS:
            for seed in p.SEEDS:
                key = f"{arm}_linked_{seed}"
                inputs = p.representations(raw, p.key(arm, seed), "linked")[0]
                normalization = None
                for mode in PATHS:
                    folder = path / KEY / mode
                    model, checkpoint = p.restore(
                        folder, key, fit["source"], goals=QUESTIONS, targets=targets
                    )
                    if normalization is not None and any(
                        not torch.equal(value, normalization[field])
                        for field, value in checkpoint["norm"].items()
                    ):
                        raise ValueError("different scales for paired lessons")
                    normalization = checkpoint["norm"]
                    _, cost, logits = model.predict(inputs)
                    values[f"{mode}/{arm}_cost_{seed}"] = cost[:, INDEX].numpy()
                    # Stored scores are always oriented as physical levels.
                    values[f"{mode}/{arm}_policy_{seed}"] = logits.numpy() * m.SIGN
                    history[f"{mode}/{key}"] = dict(
                        sha256=x.r.checksum(folder / (key + ".pt")),
                        loss=checkpoint["history"][-1],
                        width=len(model.avg),
                        parameters=sum(z.numel() for z in model.parameters()),
                    )
        if set(values) != set(METHODS):
            raise ValueError("missing method")
        score = np.stack([values[name] for name in METHODS]).astype(np.float32)
        if not np.isfinite(score).all():
            raise ValueError("invalid estimates")
        m.data.save(
            path / KEY,
            k,
            dict(
                score=score, names=np.array(METHODS), fields=np.array(FIELDS), digest=raw["digest"]
            ),
        )
        print("scored", k, score.shape, flush=True)
    x.r.r.write(
        path / KEY / "fit.json",
        dict(
            fits=history,
            fitting=coverage(fit),
            encoders=fit["source"].tolist(),
            streams=sorted(set(fit["stream"].tolist())),
            openings=len(fit["sizes"]),
            programs=len(fit["truth"]),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=p.SEEDS)
    mode.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.evaluate:
        evaluate(args.path)
    else:
        fit(args.path, args.seed)
