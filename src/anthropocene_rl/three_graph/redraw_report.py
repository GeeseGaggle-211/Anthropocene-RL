"""Separate support and selection costs on fresh four-draw catalogs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import redraw_probe as q
from . import union_report as u

p = q.p
m = q.u
r = u.r
RANKERS = (
    *m.play.pc.SIMPLE,
    *(k + "_" + kind for k in p.a.base.ARMS for kind in ("absolute", "cost")),
)
BUDGETS = (1, 2, q.COUNT)
KEYS = ("panel", "owner", "time", "regime", "species", "population")
COLUMNS = ("regret", "gain_first", "gain_random", "best", "worst", "centered_mae", "reachable_miss")


def verify(raw, earlier):
    if raw["native"] != earlier["native"] or raw["view_hash"] != earlier["view_hash"]:
        raise ValueError("different public state")
    if set(raw["traces"]) != set(q.METHODS):
        raise ValueError("unexpected sampling policies")
    known = {
        p.c.pc.signature(a): (y, v)
        for a, y, v in zip(
            earlier["requests"], earlier["labels"], earlier["execution"], strict=True
        )
    }
    for a, y, v in zip(raw["requests"], raw["labels"], raw["execution"], strict=True):
        if known.get(p.c.pc.signature(a), (y, v)) != (y, v):
            raise ValueError("changed repeated outcomes")
    for method, items in raw["traces"].items():
        first = earlier["traces"][q.source(method)]
        same = {**items[0], "index": first["index"]} == first
        if (
            len(items) != q.COUNT
            or not same
            or (raw["requests"][items[0]["index"]] != earlier["requests"][first["index"]])
        ):
            raise ValueError("different first sample")


def inspect(path):
    rows, meta, choices, logs = [], [], [], []
    common = path.parent / "common"
    for shape in m.INSPECT:
        prior = m.panel(common, shape, direct=True)
        repeated = m.panel(path, shape, direct=True)
        for (a, earlier), (b, raw) in zip(prior, repeated, strict=True):
            if a.view != b.view:
                raise ValueError("changed observations")
            verify(raw, earlier)
            choices.append([[t["index"] for t in raw["traces"][k]] for k in q.METHODS])
            logs.append([[[t["logp"], t["draws"]] for t in raw["traces"][k]] for k in q.METHODS])
            rows.append(b)
            meta.append(
                (
                    shape,
                    raw["owner"],
                    raw["t"],
                    raw.get("panel", shape),
                    raw.get("species", ""),
                    raw["native"]["initial"],
                )
            )
        print(shape, len(rows), flush=True)
    data = {k: np.asarray(v) for k, v in zip(KEYS, zip(*meta, strict=True), strict=True)}
    data.update(
        methods=np.array(q.METHODS),
        fields=np.array(m.p.ld.FIELDS),
        primary=np.array(u.PRIMARY),
        native=torch.stack([b.native for b in rows]).numpy(),
        counts=np.array([len(x.y) for x in rows]),
        outputs=torch.cat([b.y for b in rows]).numpy(),
        indices=np.array(choices, dtype=np.int16).transpose(1, 0, 2),
        traces=np.array(logs).transpose(1, 0, 2, 3),
    )
    return rows, data


def name(ranker, seed):
    return "pooled_" + ranker + ("" if ranker in m.play.pc.SIMPLE else "_" + str(seed))


def validate(data, old):
    u.validate(old)
    n = len(old["panel"])
    for key in (*KEYS, "fields", "native", "primary"):
        np.testing.assert_array_equal(data[key], old[key])
    counts = data["counts"]
    heads = data["scorers"]
    expected = {name(k, s) for k in RANKERS for s in q.SEEDS}
    if (
        set(heads) != expected
        or len(heads) != len(expected)
        or tuple(data["methods"]) != q.METHODS
        or counts.shape != (n,)
        or (counts < 1).any()
        or data["traces"].shape != (len(q.METHODS), n, q.COUNT, 2)
        or (data["traces"][..., 1] < 0).any()
        or data["indices"].shape != (len(q.METHODS), n, q.COUNT)
        or data["outputs"].shape != (counts.sum(), len(u.J))
        or data["forecasts"].shape != (len(heads), counts.sum(), len(u.PRIMARY))
        or not all(np.isfinite(data[k]).all() for k in ("traces", "forecasts", "outputs"))
    ):
        raise ValueError("wrong repeated proposal set")
    for i, z in enumerate(counts):
        if set(data["indices"][:, i].ravel()) != set(range(z)):
            raise ValueError("incomplete repeated proposals")
    reference = old["counts"].cumsum() - old["counts"]
    start = counts.cumsum() - counts
    for j, k in enumerate(q.METHODS):
        i = list(old["methods"]).index(q.source(k))
        np.testing.assert_array_equal(data["traces"][j, :, 0], old["traces"][:, i])
        np.testing.assert_array_equal(
            data["outputs"][start + data["indices"][j, :, 0]],
            old["outputs"][reference + old["indices"][i]],
        )


def menus(data):
    loc = data["indices"].astype(int) + (data["counts"].cumsum() - data["counts"])[:, None]
    proposals = loc.reshape(len(q.KINDS), len(q.SEEDS), -1, q.COUNT)
    for budget in BUDGETS:
        for i, k in enumerate(q.KINDS):
            yield f"{k}/{budget}", proposals[i, :, :, :budget]
    for k, src in q.PANELS.items():
        yield k, np.stack([proposals[q.KINDS.index(a), :, :, 0] for a in src], -1)
        # Disjoint draw keys, as in the one-policy four-proposal menus.
        # Rotate the key assignment to keep any one member from always
        # receiving the original sample.
        for start in range(q.COUNT):
            yield (
                f"{k}_independent{start}",
                np.stack(
                    [
                        proposals[q.KINDS.index(a), :, :, (i + start) % q.COUNT]
                        for i, a in enumerate(src)
                    ],
                    -1,
                ),
            )


def evaluate(y, z, native):
    # y [start,opening,draw,field]. z [ranker,start,opening,draw,field].
    hi = y.max(-2)
    low = y.min(-2)
    first = y[:, :, 0]
    uniform = y.mean(-2)
    best = z == z.max(-2, keepdims=True)
    worst = z == z.min(-2, keepdims=True)

    def expectation(kept, x):
        return (kept * x).sum(-2) / kept.sum(-2)

    result = expectation(best, y)
    hit = expectation(best, hi[:, :, None] - y <= 1e-7)
    bottom = expectation(worst, y - low[:, :, None] <= 1e-7)
    gaps = hi - result
    ref = native[:, None]
    possible = hi >= native - 1e-7
    missed = expectation(best, y < ref - 1e-7) * possible
    error = np.abs((z - z.mean(-2, keepdims=True)) - (y - uniform[:, :, None])).mean(-2)
    # More people first, then more food. Take the expected result if
    # both forecasts tie, maintaining multiplicities of repeated draws.
    better = np.where(best[..., 0], z[..., 1], -np.inf)
    tied = better == better.max(-1, keepdims=True)
    secondary = expectation(tied[..., None], y)
    physical = np.stack((first, uniform, hi, ~possible, hi - low > 1e-7), axis=-1).mean(0)
    metrics = np.stack(
        (gaps, result - first, result - uniform, hit, bottom, error, missed), axis=-1
    ).mean(1)
    return physical, metrics, secondary.mean(1)


def scores(data, ix):
    labels = data["outputs"][:, u.TOP][ix].astype(float)
    models = list(data["scorers"])
    pred = np.stack(
        [
            np.stack(
                [
                    data["forecasts"][models.index(name(kind, seed)), ix[i]]
                    for i, seed in enumerate(q.SEEDS)
                ]
            )
            for kind in RANKERS
        ]
    ).astype(float)
    return evaluate(labels, pred, data["native"][:, u.TOP].astype(float))


def summary(data, old):
    validate(data, old)
    results = {}
    for key, ix in menus(data):
        physical, metrics, secondary = scores(data, ix)
        distinct = 1 + (np.diff(np.sort(ix, axis=-1), axis=-1) != 0).sum(-1)
        lookup = {}
        for part, keep in u.split(old).items():
            if part != "all" and key.endswith(("/1", "/2")):
                continue
            observed = physical[keep].mean(0)
            detail = metrics[:, keep].mean(1)
            people = secondary[:, keep].mean(1)
            # Compact numeric tables retain all objectives on the entire
            # panel. For subsets print the two initial teacher metrics.
            count = len(u.PRIMARY) if part == "all" else 2
            table = dict(
                n=int(keep.sum()),
                distinct=float(distinct[:, keep].mean().round(5)),
                teacher_order=people[:, :2].round(7).tolist(),
            )
            for j, k in enumerate(u.PRIMARY[:count]):
                table[k] = dict(
                    zip(
                        ("first", "random", "best", "unreachable", "active"),
                        observed[j].round(7).tolist(),
                        strict=True,
                    )
                )
                table[k]["scored"] = detail[:, j].round(7).tolist()
            lookup[part] = table
        results[key] = lookup
    return dict(
        rankers=list(RANKERS),
        columns=list(COLUMNS),
        catalogs=results,
        decisions=len(old["panel"]),
        unique=int(data["counts"].sum()),
        proposed=data["indices"].size,
    )


def run(path, out):
    rows, data = inspect(path)
    z, _ = u.predict(path.parent / "common", "pooled", rows)
    data.update(forecasts=torch.stack(list(z.values())).numpy(), scorers=np.array(list(z)))
    original = out / "union.npz"
    doc = summary(data, r.arrays(original))
    doc["reference"] = u.checksum(original)
    files = [*path.glob("direct-*.gz"), *(path.parent / "common").glob("direct-*.gz")]
    doc["sha256"] = {str(k.relative_to(path.parent)): u.checksum(k) for k in sorted(files)}
    with (out / "redraw.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    r.write(out / "redraw.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
