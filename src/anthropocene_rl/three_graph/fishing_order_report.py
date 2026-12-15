"""Report realized changes when swapping one set of decisions at a time on frozen openings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import fishing_orders as f

q, g, r = f.q, f.g, f.audit.r
KEY = "fishing-orders"
COLUMNS = (
    "first_fishing",
    "second_fishing",
    "fishing",
    "residents",
    "first_food",
    "people",
    "food",
    "slaughter",
    "shortfall",
    "crop",
    "terrestrial",
    "products",
    "exchange",
)
META = ("panel", "regime", "time", "owner", "population", "view")
BLOCKS = f.audit.BLOCKS
CONTROLLERS = q.play.ASKED
SOURCE = ("priorities-direct.npz", "priorities.json", "priority-paths.npz")


def amounts(view, raw):
    y, source = g.d.outcomes(view, raw)
    output = np.empty((len(raw["labels"]), len(COLUMNS)))
    for j, label in enumerate(raw["labels"]):
        v = dict(zip(g.p.ld.FIELDS, g.p.ld.target(label, view), strict=True))
        v.update(zip(g.d.TASKS, y[j + 1], strict=True))
        first, second = source[j + 1, :, g.d.PARTS.index("fishing")]
        v["first_fishing"] = v["fishing"] * first / (first + second) if first + second else 0.0
        v["second_fishing"] = v["fishing"] - v["first_fishing"]
        output[j] = [v[k] for k in COLUMNS]
    return output


def resolve(view, original, crossed):
    public = {k: original[k] for k in (*f.FIELDS, "requests", "traces")}
    wanted, ix = f.catalog(view, public)
    if any(crossed[k] != v for k, v in wanted.items()):
        raise ValueError("different mixed submission")
    if (
        original["native"] != crossed["native"]
        or any(original[k][0] != crossed[k][0] for k in ("labels", "execution"))
        or original["sources"][:2] != crossed["sources"][:2]
    ):
        raise ValueError("different reference settlement")
    programs = original["requests"] + crossed["requests"][1:]
    keys = [g.play.pc.signature(m) for m in programs]
    if len(set(keys)) != len(keys):
        raise ValueError("redundant mixed proposal")
    outcome = np.concatenate([amounts(view, original), amounts(view, crossed)[1:]])
    return ix, len(original["requests"]), keys, outcome


def collect(path):
    rows, metadata = [], []
    for shape in g.mix.INSPECT:
        for (opening, source), before, after in zip(
            g.d.menu(path.parent / "priorities", 83, shape),
            g.rollout("priorities", shape, path),
            g.rollout(path.name, shape, path),
            strict=True,
        ):
            if any(before[k] != source[k] for k in (*f.FIELDS, "native")):
                raise ValueError("unaligned reference")
            rows.append(resolve(opening.view, before, after))
            metadata.append(g.opening(shape, source))
        print(shape, len(rows), flush=True)
    index, old, keys, outcome = zip(*rows, strict=True)
    return dict(
        **g.stack(metadata),
        methods=np.array(CONTROLLERS),
        targets=np.array(COLUMNS),
        others=np.array(f.OTHERS),
        blocks=np.array(BLOCKS),
        index=np.stack(index),
        prior=np.array(old),
        sizes=np.array([len(q) for q in keys]),
        identities=np.concatenate(keys),
        truth=np.concatenate(outcome),
    )


def effects(y):
    """Program index bits encode settlement, existing parties and policy, in that order."""
    if y.ndim < 2 or y.shape[-2] != 8 or not np.isfinite(y).all():
        raise ValueError("invalid eight-way comparison")
    initial, final, share = [], [], []
    for bit in (1, 2, 4):
        lo = y[..., bit, :] - y[..., 0, :]
        hi = y[..., 7, :] - y[..., 7 - bit, :]
        middle = sum(
            y[..., other + bit, :] - y[..., other, :] for other in (1, 2, 4) if other != bit
        )
        initial.append(lo)
        final.append(hi)
        share.append((lo + hi) / 3 + middle / 6)
    total = y[..., 7, :] - y[..., 0, :]
    np.testing.assert_allclose(sum(share), total, rtol=1e-10, atol=1e-10)
    return dict(
        total=total,
        first=np.stack(initial, -2),
        last=np.stack(final, -2),
        share=np.stack(share, -2),
    )


def check(data, raw):
    for k in META:
        np.testing.assert_array_equal(data[k], raw[k])
    n = len(data["panel"])
    size, ref, index, truth = (data[k] for k in ("sizes", "prior", "index", "truth"))
    if (
        n != 384
        or tuple(data["methods"]) != CONTROLLERS
        or tuple(data["blocks"]) != BLOCKS
        or tuple(data["targets"]) != COLUMNS
        or tuple(data["others"]) != f.OTHERS
        or size.shape != (n,)
        or ref.shape != (n,)
        or not ((ref > 0) & (ref <= size)).all()
        or truth.shape != (sum(size), len(COLUMNS))
        or data["identities"].shape != (sum(size),)
        or index.shape != (n, *f.COUNTS)
        or not np.issubdtype(index.dtype, np.integer)
        or np.any(index < 0)
        or not np.isfinite(truth).all()
    ):
        raise ValueError("incomplete goal crossover")
    offset = size.cumsum() - size
    for i, (a, m, p) in enumerate(zip(offset, size, ref, strict=True)):
        loc = index[i]
        if (
            loc.max() >= m
            or len(set(data["identities"][a : a + m])) != m
            or set(loc[loc >= p]) != set(range(p, m))
            or np.any(loc[..., [0, 7]] >= p)
        ):
            raise ValueError("unbound or unused alternate")
    np.testing.assert_allclose(truth[:, 0] + truth[:, 1], truth[:, 2], atol=1e-12)
    outputs = truth[index + offset[:, None, None, None, None]]
    lookup = q.gather(raw)
    columns = [q.J[k] for k in COLUMNS[2:]]
    for j, name in enumerate(CONTROLLERS):
        selected = q.view(lookup, name, "fishing").swapaxes(0, 1)
        for k, target in enumerate(f.OTHERS):
            other = q.view(lookup, name, target).swapaxes(0, 1)
            for slot, refrow in ((0, other), (7, selected)):
                np.testing.assert_array_equal(outputs[:, j, :, k, slot, 2:], refrow[..., columns])
    return outputs


def transitions(raw, paths, name):
    """Disjoint classes of settlement orders and an independent party comparison."""
    offsets = raw["counts"].cumsum() - raw["counts"]
    idx = dict(zip(raw["methods"], raw["indices"] + offsets, strict=True))

    def rows(task):
        return paths[np.stack([idx[f"{name}_{task}_{s}"] for s in f.play.STARTS], axis=1)]

    right = rows("fishing")[:, :, None]
    left = np.stack([rows(task) for task in f.OTHERS], axis=2)
    j = f.audit.J

    def single(x, key):
        return (x[..., j[key]] == 1) & (x[..., :3].sum(-1) == 1)

    mode = left[..., j["mode"]] != right[..., j["mode"]]
    same_move = ~mode & single(left, "move") & single(right, "move")
    new_destination = left[..., j["destination"]] != right[..., j["destination"]]
    part = left[..., j["fishing"]] != right[..., j["fishing"]]
    changed = left[..., j["settlement"]] != right[..., j["settlement"]]
    if np.any(same_move & (changed != new_destination)):
        raise ValueError("unexpected change in a single move")
    return dict(
        destination=same_move & new_destination,
        plans=~mode & changed & single(left, "plans") & single(right, "plans"),
        mode=mode,
        other=~mode & changed & ~same_move & ~single(left, "plans"),
        unchanged=~changed,
        party_fish=part,
    )


def by_change(labels, mask, share):
    # Each amount contributes to the overall mean. The last row overlaps
    # the settlement partition because existing parties can change as well.
    rows = {}
    for k, member in labels.items():
        included = member[mask]
        rows[k] = dict(
            n=int(included.sum()),
            amount=(share * included[..., None]).mean((0, 1, 2)).round(10).tolist(),
        )
    partition = [labels[k][mask] for k in labels if k != "party_fish"]
    np.testing.assert_array_equal(np.stack(partition).sum(0), 1)
    np.testing.assert_allclose(share[labels["unchanged"][mask], 0], 0, atol=1e-12)
    return rows


def report(data, raw, orig, paths):
    cube = check(data, raw)
    categories = {key: transitions(raw, paths, key) for key in CONTROLLERS}
    n, old = data["sizes"], data["prior"]
    results = {}
    for label, mask in q.sets(data):
        values = {}
        for j, name in enumerate(CONTROLLERS):
            y = cube[mask, j]
            parts = effects(y)
            before = orig["orders"][label]["tasks"]["fishing"]["methods"][name]
            delta = parts["total"].mean((0, 1, 2))
            np.testing.assert_allclose(
                delta[2:], [before["effects"][q.J[k]] for k in COLUMNS[2:]], atol=1e-8
            )
            np.testing.assert_allclose(
                parts["total"].mean((0, 2))[:, 2], before["individual"], atol=1e-8
            )
            values[name] = {k: v.mean((0, 1, 2)).round(10).tolist() for k, v in parts.items()}
            values[name]["changes"] = by_change(categories[name], mask, parts["share"][..., 2])
            if label == "all":
                values[name]["per_start"] = parts["share"].mean((0, 2)).round(10).tolist()
                values[name]["per_alternative"] = parts["share"].mean((0, 1)).round(10).tolist()
                values[name]["weighted"] = (
                    np.average(
                        parts["share"].mean((1, 2)), axis=0, weights=data["population"][mask]
                    )
                    .round(10)
                    .tolist()
                )
            different = parts["first"] - parts["last"]
            values[name]["dependence"] = abs(different).mean((0, 1, 2)).round(10).tolist()
        results[label] = dict(
            openings=int(mask.sum()), fresh=int((n - old)[mask].sum()), methods=values
        )
    return dict(
        columns=list(COLUMNS),
        blocks=list(BLOCKS),
        alternatives=list(f.OTHERS),
        comparisons=int(np.prod(cube.shape[:-2])),
        groups=results,
    )


def run(path, out):
    files = [out / k for k in SOURCE]
    data = collect(path)
    doc = report(
        data, r.arrays(files[0]), json.loads(files[1].read_text()), r.arrays(files[2])["paths"]
    )
    files.extend(path / f"direct-83-{k}.gz" for k in g.mix.INSPECT)
    with (out / (KEY + ".npz")).open("xb") as h:
        np.savez_compressed(h, **data)
    r.write(out / (KEY + ".json"), dict(**doc, source={v.name: g.lr.checksum(v) for v in files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=g.OUTPUT)
    a = parser.parse_args()
    run(a.path, a.out)
