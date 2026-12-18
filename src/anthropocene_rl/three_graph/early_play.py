"""Deploy frozen mobility and conditional forecasts in the three early simultaneous worlds."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from . import conditional_probe as c
from . import forecast_openings as op

f, w, p, d = op.f, op.w, op.p, op.d
m, data = c.x, c.m.data
KEY = "early-play"
AGE = 6
ORIGINS = [(shape, AGE) for shape in w.ld.SHAPES]
QUESTIONS = ("first_people", "first_food", "people", "first_missing")
BLOCKS = {a + "_" + b: (a, b) for a, b in m.CELLS}
EXTRA = "conditional"
KINDS = ("neural", "control")


class Method(NamedTuple):
    block: str
    target: str
    model: str
    lesson: str = ""
    seed: int = 0


def methods():
    for block in (*BLOCKS, EXTRA):
        conditional = block == EXTRA
        for q in QUESTIONS if conditional else QUESTIONS[:1]:
            for model in m.SIMPLE:
                yield f"{block}_{q}_{model}", Method(block, q, model)
            if conditional and q in ("first_food", "first_missing"):
                yield f"rule_{q}", Method(block, q, "rule")
            for lesson in c.PATHS if conditional else (block,):
                for arm in p.ARMS:
                    for seed in p.SEEDS:
                        yield (
                            f"sample_{lesson}_{q}_{arm}-{seed}",
                            Method(block, q, arm, lesson, seed),
                        )


METHODS = dict(methods())


def subset(block, kind):
    return tuple(
        k
        for k, task in METHODS.items()
        if task.block == block and bool(task.seed) == (kind == "neural")
    )


def control_score(values, task):
    sign = -1 if task.target == "first_missing" else 1
    if task.model == "rule":
        return sign * values[:, {"first_food": 1, "first_missing": 3}[task.target]]
    fields = c.FIELDS if task.block == EXTRA else m.FIELDS
    return sign * values[task.model][:, fields.index(task.target)].numpy()


def panels(table, raw):
    """Match frozen public rows to the actual owner, menu and inference batch size."""
    offset = start = 0
    if {"truth", "native"}.intersection(raw) or set(raw["stream"]) != {83}:
        raise ValueError("inspection frames must be public")
    for item in table:
        origin, source = op.indices(item)
        entries = item["cells"]
        for j in range(0, len(entries), p.BATCH):
            group = entries[j : j + p.BATCH]
            rows = slice(start, start + len(group))
            sizes = raw["sizes"][rows]
            orders = [w.pc.signature(q) for entry in group for q in entry["orders"]]
            end = offset + len(orders)
            if (
                sizes.tolist() != [len(entry["orders"]) for entry in group]
                or raw["slots"][rows].tolist() != [entry["slots"] for entry in group]
                or raw["digest"][offset:end].tolist() != orders
            ):
                raise ValueError("different initial offers")
            if origin in ORIGINS and source == f.ANCHORED:
                feat = {
                    k: raw[k][offset:end] for k in ("x", "ledger", "preview", *d.ACTORS, *data.EXT)
                }
                yield dict(**feat, sizes=sizes, state=raw["state"][rows], slots=raw["slots"][rows])
            start += len(group)
            offset = end
    if start != len(raw["sizes"]) or offset != len(raw["digest"]):
        raise ValueError("missing openings")


class Frozen(f.Frozen):
    def __init__(self, path, names, intervention=None):
        blocks = {METHODS[k].block for k in names}
        neural = {bool(METHODS[k].seed) for k in names}
        if len(blocks) != 1 or len(neural) != 1 or intervention != f.ANCHORED:
            raise ValueError("mixed early cohorts")
        self.anchored = True
        self.names = names
        self.block = block = blocks.pop()
        practice, self.view = BLOCKS.get(block, ("extra", "projected"))
        root = self.root = path.parent / "mobile"
        self.actors, self.spec = d.controllers(root)
        self.source = d.source(root)
        self.adapters = {}
        self.hashes = {}
        if neural.pop():
            for name in names:
                task = METHODS[name]
                addr = (task.model, task.seed, task.lesson)
                if addr in self.adapters:
                    continue
                tag = f"{task.model}_linked_{task.seed}"
                if block == EXTRA:
                    dest = root / c.KEY / task.lesson
                    options = dict(goals=c.QUESTIONS, targets=c.targets)
                else:
                    dest = m.folder(root, practice, self.view)
                    options = {}
                self.adapters[addr] = p.restore(dest, tag, self.source, **options)[0]
                self.hashes[task.lesson + "/" + tag] = f.r.checksum(dest / (tag + ".pt"))
        else:
            fit = data.inputs(m.training(root, practice), self.view)
            target = c.INDEX if block == EXTRA else m.INDEX
            y = torch.tensor(fit["truth"][:, target], dtype=torch.float32)
            self.simple = f.r.simple.Controls([(f.r.covariates(fit, "preview"), y)], self.spec)
            self.hashes = {
                k: f.r.checksum(root / (k + ".npz"))
                for k in (("fit",) if practice == "extra" else ("old-fit",))
            }
            if practice == "same":
                self.hashes["reviewed"] = f.r.checksum(root.parent / "reviewed" / "fit.npz")

    def predict(self, task, raw, cache):
        if task.model == "rule":
            return control_score(raw["rule"], task)
        if not task.seed:
            if "simple" not in cache:
                cache["simple"] = self.simple.predict([f.r.covariates(raw, "preview")])
            return control_score(cache["simple"], task)
        key = (task.model, task.seed, task.lesson)
        if key not in cache:
            inputs, *_ = p.representations(raw, p.key(task.model, task.seed), "linked")
            cache[key] = self.adapters[key].predict(inputs)[-1].numpy()
        # All logits already maximize utility, including lower unmet demand.
        fields = c.FIELDS if task.block == EXTRA else d.GOALS
        return cache[key][:, fields.index(task.target)]

    @torch.no_grad()
    def score(self, name, examples, slots):
        task = METHODS[name]
        actors = {}
        if task.seed:
            tag = p.key(task.model, task.seed)
            actors[tag] = self.actors[tag]
        raw = d.public(examples, actors, self.spec)
        raw.update(data.joined([data.augment(*ex) for ex in examples]))
        raw["slots"] = np.array([[q[k] for k in d.SLOTS] for q in slots])
        return self.predict(task, data.inputs(raw, self.view), {})

    @torch.no_grad()
    def archive(self, table, output, kind):
        public = data.read(self.root, "opening")
        if not np.array_equal(public["source"], self.source):
            raise ValueError("different public encoders")
        scores = []
        for batch in panels(table, public):
            raw = data.inputs(batch, self.view)
            cache = {}
            scores.append(
                np.column_stack([self.predict(METHODS[k], raw, cache) for k in self.names])
            )
        record = dict(
            scores=np.vstack(scores),
            names=np.array(self.names),
            source=self.source,
            keys=np.array(list(self.hashes)),
            hashes=np.array(list(self.hashes.values())),
        )
        key = self.block + "_" + kind
        if (output / (key + ".npz")).exists():
            saved = data.read(output, key)
            if set(saved) != set(record) or any(
                not np.array_equal(saved[k], v) for k, v in record.items()
            ):
                raise ValueError("changed initial predictions")
        else:
            data.save(output, key, record)


def run(path, probe, blocks, kinds, out):
    table, _ = op.read(out)
    directory = path / KEY
    directory.mkdir(exist_ok=True)
    for block in blocks:
        for kind in kinds:
            names = subset(block, kind)
            print("preparing", block, kind, len(names), flush=True)

            def prepare(location, names, intervention, kind=kind):
                policy = Frozen(location, names, intervention)
                policy.archive(table, directory, kind)
                return policy

            w.run(
                path,
                probe,
                w.ld.SHAPES,
                [AGE],
                names,
                w.STEPS,
                KEY,
                intervention=f.ANCHORED,
                factory=prepare,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--blocks", nargs="+", choices=(*BLOCKS, EXTRA), default=(*BLOCKS, EXTRA))
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    parser.add_argument("--out", type=Path, default=op.wr.r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.probe, args.blocks, args.kinds, args.out)
