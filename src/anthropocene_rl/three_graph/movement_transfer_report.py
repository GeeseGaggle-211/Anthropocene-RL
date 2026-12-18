"""Apply the fixed movement readouts to the first choices in repeated play."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import forecast_gap as gap
from . import movement_transfer as transfer

x = transfer.x
d = x.d
KEY = transfer.KEY


def extract(path, out):
    test = x.data.read(path, "opening")
    scores, partitions = x.stack(path, "opening", test)
    # An unchanged tie rule must also preserve every opening maximum and
    # policy distribution used for transfer. There are no economic labels here.
    sizes = test["sizes"]
    _, groups = x.layout(
        dict(
            held_sizes=sizes,
            wide_sizes=np.array([], int),
            classes=partitions,
            control_classes=x.control_classes(test),
        )
    )
    paired = scores[:, :, :2]
    same, _ = x.precision.pool(paired, groups, sizes)
    starts = sizes.cumsum() - sizes

    def maxima(v):
        return v == np.repeat(np.maximum.reduceat(v, starts, axis=1), sizes, axis=1)

    if not np.array_equal(paired[x.POLICY], same[x.POLICY]) or not np.array_equal(
        maxima(paired), maxima(same)
    ):
        raise ValueError("choice changed for identical opening inputs")
    fixed = x.data.read(out, x.KEY)
    run = json.loads(str(fixed["manifest"]))
    paths = [x.p.folder(path, *key) for key in x.p.CELLS]
    for key in paths:
        verified = json.loads((key / "fit.json").read_text())
        if verified != run["models"][verified["practice"] + "/" + verified["features"]]:
            raise ValueError("different movement fit")
        for method, row in verified["methods"].items():
            if x.r.checksum(key / (method + ".pt")) != row["sha256"]:
                raise ValueError("different controller")
    return dict(
        names=np.array(x.NAMES),
        digest=test["digest"],
        sizes=test["sizes"],
        score=scores[2:, :, :2].astype(np.float32),
        rule=scores[1, :, :2],
        source=np.array(x.r.checksum(out / (x.KEY + ".npz"))),
    )


def forecast(z, y):
    if z.shape != (len(x.NAMES), len(y), 2) or not np.isfinite(z).all():
        raise ValueError("invalid movement score")
    advantage = z - z.max(1, keepdims=True)
    optimum = (advantage == 0).astype(float)
    optimum /= optimum.sum(1, keepdims=True)
    prob = np.exp(advantage[x.POLICY])
    prob /= prob.sum(1, keepdims=True)
    return dict(top=optimum.transpose(0, 2, 1) @ y, expected=prob.transpose(0, 2, 1) @ y)


def decisions(rows, table, traces):
    if tuple(traces["names"]) != x.NAMES or len(traces["digest"]) != sum(traces["sizes"]):
        raise ValueError("missing controllers or requests")
    z = np.concatenate([np.zeros_like(traces["rule"])[None], traces["rule"][None], traces["score"]])
    if z.shape != (len(x.NAMES), 8994, 2) or len(traces["sizes"]) != 386:
        raise ValueError("changed opening policy set")
    offset = 0
    idx = 0
    prior = {}
    for j, root in enumerate(table):
        key, source = gap.op.indices(root)
        blocks = []
        for cell, r in zip(root["cells"], rows[j // 2]["responses"], strict=True):
            y, base = gap.offered(r, j % 2)
            n = len(y)
            if traces["sizes"][idx] != n:
                raise ValueError("different opening size")
            end = offset + n
            part = z[:, offset:end]
            for i, q in enumerate(cell["orders"]):
                digest = x.data.signature(q)
                if traces["digest"][offset + i] != digest:
                    raise ValueError("misaligned observation or program")
                marker = (key, cell["owner"], digest)
                if marker in prior and not np.allclose(
                    prior[marker], part[:, i], rtol=1e-5, atol=2e-5
                ):
                    raise ValueError("changing other proposals changed the prediction")
                prior[marker] = part[:, i]
            blocks.append(
                dict(
                    **gap.effects(y, base),
                    **forecast(part, y),
                    eligible=cell["queries"] > 0,
                    initial=r["native"]["y"]["initial"],
                    count=n,
                )
            )
            offset = end
            idx += 1
        yield key, source, blocks
    if offset != z.shape[1] or len(prior) != 6057:
        raise ValueError("incomplete selection")


def replay(out):
    trials, table, _ = gap.load(out)
    raw = x.data.read(out, KEY)
    if str(raw["source"]) != x.r.checksum(out / (x.KEY + ".npz")):
        raise ValueError("not the same adapters")
    groups = gap.aggregate(decisions(trials, table, raw))
    base = json.loads((out / (gap.KEY + ".json")).read_text())["panels"]
    for source, regions in groups.items():
        for name, items in regions.items():
            if any(
                base[source][name][k] != v for k, v in items.items() if k not in ("top", "expected")
            ):
                raise ValueError("different physical outcomes or offered orders")
    files = (
        x.KEY + ".npz",
        KEY + ".npz",
        gap.KEY + ".json",
        gap.KEY + ".json.gz",
        gap.op.KEY + ".json.gz",
    )
    return dict(
        names=list(x.NAMES),
        policies=np.array(x.NAMES)[x.POLICY].tolist(),
        panels=groups,
        questions=list(gap.QUESTIONS[:2]),
        effects=list(gap.QUESTIONS),
        source={k: x.r.checksum(out / k) for k in files},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=x.r.r.OUTPUT)
    args = parser.parse_args()
    x.data.save(args.out, KEY, extract(args.path, args.out))
    x.r.r.write(args.out / (KEY + ".json"), replay(args.out))
