"""Count alternative physical decisions separately from numerical movement."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import opportunity_report as r
from . import stability_probe as q

CONSTANTS = dict(
    methods=q.METHODS,
    modes=q.PERTURB,
    action=q.ACTION,
    scorers=q.SCORES,
    metrics=q.FORECAST,
    fields=q.p.ld.FIELDS,
)
DATA = ("panel", "time", "owner", "sizes", "context", "actions", "forecasts")


def load(root):
    chunks = [r.arrays(root / f"block-{i}.npz") for i in range(6)]
    for z in chunks:
        if any(tuple(z[k]) != names for k, names in CONSTANTS.items()):
            raise ValueError("inconsistent control names")
    return {
        **{k: np.array(v) for k, v in CONSTANTS.items()},
        **{k: np.concatenate([part[k] for part in chunks]) for k in DATA},
    }


def confirm(raw, union):
    for k, names in CONSTANTS.items():
        if tuple(raw[k]) != names:
            raise ValueError("unexpected field")

    def cases(x):
        return list(zip(x["panel"], x["time"], x["owner"], strict=True))

    expected = cases(union)
    current = cases(raw)
    if sorted(expected) != sorted(current) or len(set(current)) != 384:
        raise ValueError("different economic worlds")
    pos = [expected.index(k) for k in current]
    np.testing.assert_array_equal(raw["sizes"][:, -1], union["sizes"][pos])
    count = len(current)
    shape = (count, len(q.PERTURB))
    if (
        raw["sizes"].shape != (count, 4)
        or raw["context"].shape != shape
        or raw["actions"].shape != (*shape, len(q.METHODS), len(q.ACTION))
        or raw["forecasts"].shape != (*shape, len(q.SCORES), len(q.p.ld.FIELDS), len(q.FORECAST))
        or any(not np.isfinite(raw[k]).all() for k in DATA if k != "panel")
    ):
        raise ValueError("incomplete tests")
    changed = raw["actions"][..., q.ACTION.index("profile")]
    can = raw["actions"][..., q.ACTION.index("can_replay")]
    if not (changed + can == 1).all():
        raise ValueError("unmatched likelihood")


def count(flag):
    return int(np.count_nonzero(flag))


def proposals(values):
    d = dict(zip(q.ACTION, np.moveaxis(values, -1, 0), strict=True))
    out = dict(decisions=d["not_exact"].size)
    for k in ("not_exact", "discrete", "profile", "can_replay"):
        out[k] = count(d[k])
    for k in ("logits", "quantity", "likelihood"):
        out[k] = dict(
            max=float(d[k].max()),
            mean=float(d[k].mean()),
            above=count(d[k] > q.TOL),
            nonzero=count(d[k]),
        )
    return out


def predictions(v):
    field = q.p.ld.FIELDS
    err = v[..., 0]
    change = v[..., 2]
    return dict(
        comparisons=int(err.size),
        any=count(err),
        above=count(err > q.TOL),
        maximum=float(err.max()),
        different=count(v[..., 1]),
        changed_value=count(abs(change) > q.TOL),
        maximum_absolute_loss_change=dict(
            zip(field, abs(change).reshape(-1, len(field)).max(0).tolist(), strict=True)
        ),
    )


def groups(names):
    tags = {}
    for i, key in enumerate(names):
        stem = key[:-3] if key.endswith(("_73", "_79")) else key
        tags.setdefault(stem, []).append(i)
    return tags


def summary(raw, union):
    confirm(raw, union)
    result = {}
    for i, mode in enumerate(q.PERTURB):
        commands = raw["actions"][:, i]
        forecasts = raw["forecasts"][:, i]
        result[mode] = dict(
            state_max=float(raw["context"][:, i].max()),
            all=proposals(commands),
            score=predictions(forecasts),
            policies={k: proposals(commands[:, ids]) for k, ids in groups(q.METHODS).items()},
            rankings={k: predictions(forecasts[:, ids]) for k, ids in groups(q.SCORES).items()},
        )
    return dict(
        panels=dict(
            zip(*[x.tolist() for x in np.unique(raw["panel"], return_counts=True)], strict=True)
        ),
        decision_sizes=dict(min=raw["sizes"].min(0).tolist(), max=raw["sizes"].max(0).tolist()),
        tolerance=q.TOL,
        tests=result,
    )


def run(path, out):
    raw = load(path)
    source = out / "union.npz"
    doc = summary(raw, r.arrays(source))
    doc["source"] = q.lr.checksum(source)
    doc["draws"] = [q.lr.checksum(path / f"draws-{j}.gz") for j in range(6)]
    with (out / "stability.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "stability.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
