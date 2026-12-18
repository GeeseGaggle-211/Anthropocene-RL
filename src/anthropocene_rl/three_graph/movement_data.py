"""Attach public mobility estimates. Preserve fitting, editing and transfer menus separately."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from . import forecast_report as wide
from . import movement_features as mf

p = wide.p.p
m = mf.collect
d = p.d
signature = m.c.pc.signature
EXT = ("near", "budget", "rule", "digest")
PROGRAM = ("x", "ledger", "preview", *d.ACTORS, *EXT, "truth")
ROOT = ("panel", "stream", "time", "owner", "population", "native", "slots", "state", "sizes")
CONSTANT = ("source", "fields")
VIEWS = ("prior", "local", "projected")
PRACTICE = ("same", "extra")


def augment(view, programs, estimates):
    near, budget, rule = mf.Public(view).encode(programs, estimates)
    digest = np.array([signature(x) for x in programs])
    if len(set(digest)) != len(programs) or not all(
        np.isfinite(v).all() for v in (near, budget, rule)
    ):
        raise ValueError("bad public order features or duplicated programs")
    return dict(near=near, budget=budget, rule=rule, digest=digest)


def save(path, name, table):
    with (path / (name + ".npz")).open("xb") as out:
        np.savez_compressed(out, **table)


def read(path, name):
    with np.load(path / (name + ".npz"), allow_pickle=False) as src:
        return dict(src)


def joined(rows):
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def split(held):
    return "held" if held else "fit"


def stored(path, held):
    root = path.parent / "reviewed"
    base = p.load(root, held)
    panels = m.crew.HELD if held else m.crew.FIT
    cached = []
    for seed, shape in panels:
        for v, r, name in d.panel(root, seed, shape):
            j = len(cached)
            keys = (seed, name, r["t"], r["owner"], len(r["requests"]))
            if keys != tuple(base[k][j] for k in ("stream", "panel", "time", "owner", "sizes")):
                raise ValueError("different opening address")
            cached.append(augment(v, r["requests"], r["outlook"]))
        print(split(held), seed, shape, len(cached), flush=True)
    if len(cached) != len(base["sizes"]) or list(base["raw"]) != [
        wide.checksum(m.crew.filename(root, *k)) for k in panels
    ]:
        raise ValueError("different pretraining archive")
    return dict(**joined(cached), raw=base["raw"])


def prior(path, held):
    old = p.load(path.parent / "reviewed", held)
    ext = read(path, "old-" + split(held))
    if not np.array_equal(old["raw"], ext.pop("raw")) or set(ext) != set(EXT):
        raise ValueError("mismatched feature cache")
    return {**{k: old[k] for k in (*ROOT, *CONSTANT, *set(PROGRAM).difference(EXT))}, **ext}


def materialize(examples, actors, spec):
    # The public encoders never receive a receipt, an outcome or the native request.
    packed = d.public(examples, actors, spec)
    return {
        **{k: packed[k] for k in ("sizes", "state", "x", "ledger", "preview", *d.ACTORS)},
        **joined([augment(*ex) for ex in examples]),
    }


def external(path):
    old = p.load(path.parent / "reviewed", True)
    actors, spec = d.controllers(path)
    rows, batch, detail, answer = [], [], [], []
    starts = old["sizes"].cumsum() - old["sizes"]
    for shape in wide.m.INSPECT:
        for ex, ix, y, native, panel, pop in wide.cases(
            path.parent / "forecast", shape, all_fields=True
        ):
            j = len(detail)
            if (panel, ix["t"], ix["owner"], pop) != tuple(
                old[k][j] for k in ("panel", "time", "owner", "population")
            ) or not np.array_equal(native, old["native"][j]):
                raise ValueError("changed physical opening")
            detail.append(ix)
            n = ix["limits"][-1]
            if len(y) != n or len(ex[1]) != max(n, ix["ref"] + 1) or ix["ref"] > n:
                raise ValueError("invalid prediction-only reference")
            ref = old["truth"][starts[j] + old["slots"][j, d.SLOTS.index(d.q.REFERENCE)]]
            if ix["ref"] == n:
                y = np.vstack([y, ref])
            elif not np.array_equal(y[ix["ref"]], ref):
                raise ValueError("reference changed")
            answer.append(y)
            batch.append(ex)
            if len(batch) == p.BATCH:
                rows.append(materialize(batch, actors, spec))
                batch = []
        print("external", shape, len(detail), flush=True)
    if len(detail) != len(old["sizes"]) or batch:
        raise ValueError("incomplete wide menu")
    return dict(
        **joined(rows),
        **{
            k: old[k]
            for k in (*CONSTANT, "panel", "owner", "population", "time", "stream", "native")
        },
        slots=np.array([[z["ref"]] for z in detail]),
        original=np.array([z["limits"][-1] for z in detail]),
        truth=np.vstack(answer),
    )


def alternatives(path, seed, shape):
    # Rebuild the decision sets from public observations. A stale view, an
    # order rewrite, or a different continuation invalidates the comparison.
    old = d.panel(path.parent / "reviewed", seed, shape, limit=len(m.AGES) * 10)
    with gzip.open(m.crew.filename(path, seed, shape), "rt") as src:
        for (v, r, name), trial in zip(old, map(json.loads, src), strict=True):
            check = {k: r[k] for k in ("view_hash", "owner", "t")}
            menu = m.draft(v, check, r, seed, shape)
            if any(trial[k] != x for k, x in {**check, **menu}.items()):
                raise ValueError("different action grammar")
            m.verify(menu, r, trial)
            if trial["benchmark"] != r["benchmark"]:
                raise ValueError("different benchmark outcome")
            yield v, dict(trial, aliases=aliases(r, trial)), name


def unordered(order):
    # Joint instructions are keyed by subject and kind. Do not sort a
    # camp's work queue, price schedule, priority or expedition route.
    keys = [(a["Entity"], a["Kind"]) for a in order["orders"]]
    if len(set(keys)) != len(keys):
        raise ValueError("repeated instruction key")
    return signature(
        dict(order, orders=[a for _, a in sorted(zip(keys, order["orders"], strict=True))])
    )


def aliases(previous, trial):
    lookup = {unordered(x): j for j, x in enumerate(previous["requests"])}
    if len(lookup) != len(previous["requests"]):
        raise ValueError("ambiguous practice order")
    results = {}
    entries = ("execution", "labels", "comparison", "observations", "outlook", "sources", "ledgers")
    seen = set()
    for i, order in enumerate(trial["requests"]):
        key = unordered(order)
        if i != trial["control"]:
            if key in seen:
                raise ValueError("duplicate intervention")
            seen.add(key)
        if key not in lookup:
            continue
        j = lookup[key]
        for entry in entries:
            off = int(entry in ("sources", "ledgers"))
            if previous[entry][j + off] != trial[entry][i + off]:
                raise ValueError("instruction ordering changed " + entry)
        if signature(order) != signature(previous["requests"][j]):
            results[i] = signature(previous["requests"][j])
    return results


def row_map(before, after, control):
    old = {key: j for j, key in enumerate(before)}
    extra, positions = [], []
    within = [a for i, a in enumerate(after) if i != control]
    if len(old) != len(before) or len(set(within)) != len(within) or after[control] != before[0]:
        raise ValueError("missing replay or duplicate proposals")
    for i, key in enumerate(after):
        if key in old:
            positions.append(old[key])
        else:
            positions.append(len(before) + len(extra))
            extra.append(i)
    return positions, np.array(extra, dtype=np.int64)


def reindex(groups, positions):
    return [
        dict(subject=g["subject"], rows=[dict(x, index=positions[x["index"]]) for x in g["rows"]])
        for g in groups
    ]


def extend(batch, old, starts, actors, spec):
    z = materialize([(v, r["requests"], r["outlook"]) for j, v, r in batch], actors, spec)
    offsets = z["sizes"].cumsum() - z["sizes"]
    for u, (j, v, r) in enumerate(batch):
        answers = d.targets(v, r)
        if not np.array_equal(answers[0], old["native"][j]) or not np.array_equal(
            z["state"][u], old["state"][j]
        ):
            raise ValueError("changed control or public state")
        here = slice(offsets[u], offsets[u] + z["sizes"][u])
        extra = {k: z[k][here] for k in PROGRAM if k != "truth"}
        extra["truth"] = answers[1:]
        # Use the earlier representative only after comparing the physical
        # outcomes above. The next check also compares every public feature.
        for trial, canonical in r["aliases"].items():
            extra["digest"][trial] = canonical
        previous = slice(starts[j], starts[j] + old["sizes"][j])
        positions, added = row_map(old["digest"][previous], extra["digest"], r["control"])
        a = np.flatnonzero(np.asarray(positions) < old["sizes"][j])
        b = starts[j] + np.asarray(positions)[a]
        for k in PROGRAM:
            test = extra[k][a]
            reference = old[k][b]
            ok = (
                np.allclose(test, reference, atol=2e-5, rtol=1e-5)
                if k in d.ACTORS
                else np.array_equal(test, reference)
            )
            if not ok:
                raise ValueError("different duplicated request, inputs or outcomes for " + k)
        meta = dict(
            economy=r["economy"],
            groups=reindex(r["groups"], positions),
            stay=positions[r["slots"]["stay"]],
            overlap=len(set(b)),
            submitted=len(set(positions)),
            wire=len(positions),
            reordered=len(r["aliases"]),
            control=positions[r["control"]],
        )
        yield j, {k: x[added] for k, x in extra.items()}, meta


def merged(path, held):
    old = prior(path, held)
    starts = old["sizes"].cumsum() - old["sizes"]
    ids = {
        tuple(old[k][j] for k in ("stream", "panel", "time", "owner")): j
        for j in range(len(starts))
    }
    extra = {}
    actors, spec = d.controllers(path)
    panels = m.ld.HELD if held else m.ld.FIT
    for seed, shape in panels:
        batch = []
        for v, r, name in alternatives(path, seed, shape):
            index = ids[(seed, name, r["t"], r["owner"])]
            batch.append((index, v, r))
        if len(batch) != 10 * len(m.AGES):
            raise ValueError("incomplete panel")
        for start in range(0, len(batch), p.BATCH):
            for j, rows, item in extend(batch[start : start + p.BATCH], old, starts, actors, spec):
                if j in extra:
                    raise ValueError("repeated treatment")
                extra[j] = (rows, item)
        print(split(held), seed, shape, len(extra), flush=True)
    output = {k: old[k] for k in (*ROOT, *CONSTANT)}
    output["original"] = old["sizes"]
    output["sizes"] = old["sizes"].copy()
    groups = []
    pieces = []
    for i, (start, n) in enumerate(zip(starts, old["sizes"], strict=True)):
        pieces.append({k: old[k][start : start + n] for k in PROGRAM})
        item = {}
        if i in extra:
            rows, item = extra[i]
            output["sizes"][i] += len(rows["digest"])
            pieces.append(rows)
        groups.append(json.dumps(item, allow_nan=False, separators=(",", ":")))
    return dict(**output, **joined(pieces), groups=np.array(groups))


def inputs(raw, view):
    if view not in VIEWS:
        raise ValueError("unknown public visibility")
    ledger = np.column_stack(
        [
            raw["ledger"],
            raw["near"] if view != "prior" else np.zeros_like(raw["near"]),
            raw["budget"] if view == "projected" else np.zeros_like(raw["budget"]),
        ]
    )
    return dict(raw, ledger=ledger)


def verify(raw, held):
    d.verify_ids(raw, held)
    n = int(raw["sizes"].sum())
    if (
        tuple(raw["fields"]) != d.FIELDS
        or np.any(raw["sizes"] <= 0)
        or len(raw["sizes"]) != (384 if held else 640)
    ):
        raise ValueError("incomplete cases")
    for k in (*ROOT, *PROGRAM):
        x = raw[k]
        if len(x) != (n if k in PROGRAM else len(raw["sizes"])) or (
            x.dtype.kind != "U" and not np.isfinite(x).all()
        ):
            raise ValueError("bad input or label")
    p.layout(raw["sizes"], raw["slots"])


def build(path, name):
    held = name.endswith("held") or name == "wide"
    if name.startswith("old-"):
        result = stored(path, held)
    else:
        result = external(path) if name == "wide" else merged(path, held)
        verify(result, held)
    save(path, name, result)
    print("stored", name, len(result["digest"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("mode", choices=("old-fit", "old-held", "wide", "fit", "held"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    build(args.path, args.mode)
