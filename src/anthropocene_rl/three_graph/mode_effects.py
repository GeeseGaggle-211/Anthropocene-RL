"""Replay the two-by-two choice intervention and apportion its measured physical effects."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from . import likelihood_report as l
from . import mode_cross as c

g = l.g
r = g.r
m = c.m
modes = c.d.MODES
SEEDS = c.p.d.TRAINING
PARENTS = tuple(c.l.METHODS)
REFS = ("union.npz", "likelihood.npz", "gate-weight.npz")
ORDER = ("pooled", "mode", "remaining", "refit")
N = len(PARENTS)
TAG = "mode-cross"


def names(tag):
    arm, v, seed = c.l.METHODS[tag]
    return (
        f"pooled_{arm}_joint_{seed}",
        f"{arm}_{v}_mode_{seed}",
        f"{arm}_{v}_remaining_{seed}",
        tag,
    )


def read(path):
    for shape in m.INSPECT:
        with gzip.open(path / f"direct-83-{shape}.gz", "rt") as f:
            yield from map(json.loads, f)


def check_opening(q, rows):
    base, mixed, fitted = rows
    for row in (base, fitted):
        if any(row[k] != mixed[k] for k in ("t", "view_hash", "owner", "native")):
            raise ValueError("different opening or other owners")
    slots = list(c.d.offered(q.view))
    cache = {}

    def get(row, name):
        info = row["traces"][name]
        if row is mixed and info["gates"] != len(slots):
            raise ValueError("wrong decision count")
        k = info["index"]
        key = (id(row), k)
        if key not in cache:
            order = row["requests"][k]
            cache[key] = (
                bytes.fromhex(m.play.pc.signature(order)),
                [c.d.selection(s, order) for s, _, _ in slots],
            )
        return cache[key]

    signatures = []
    decisions = []
    for tag in PARENTS:
        sig, choices = zip(
            *(get(row, n) for row, n in zip((base, mixed, mixed, fitted), names(tag), strict=True)),
            strict=True,
        )
        signatures.append(np.frombuffer(b"".join(sig), dtype=np.uint8).reshape(4, 32))
        decisions.append(choices)
    return (
        np.stack(signatures),
        np.array(decisions, dtype=np.int8),
        [int(c.p.d.measures(q.view.entities[k])["population"]) for k, _, _ in slots],
    )


def record(path, views, raw):
    matched = [
        check_opening(q, rows)
        for q, *rows in zip(
            views,
            read(path.parent / "common"),
            read(path),
            read(path.parent / "likelihood"),
            strict=True,
        )
    ]
    signatures, decisions, n = zip(*matched, strict=True)
    raw.update(
        signatures=np.stack(signatures, axis=1),
        decision=np.concatenate(decisions, axis=-1),
        homes=np.repeat(np.arange(len(matched)), list(map(len, n))),
        residents=np.concatenate(n),
    )


def values(data):
    idx = data["indices"] + (data["counts"].cumsum() - data["counts"])
    merged = np.concatenate((data["outputs"], data["behavior"]), axis=1)
    return {
        name: (merged[ix], data["traces"][:, j])
        for j, (name, ix) in enumerate(zip(data["methods"], idx, strict=True))
    }


def modes_check(decision):
    if (
        decision.ndim != 3
        or decision.shape[:2] != (N, 4)
        or not np.isin(decision, np.arange(3)).all()
    ):
        raise ValueError("invalid choice table")
    if not np.array_equal(decision[:, 0], decision[:, 2]) or not np.array_equal(
        decision[:, 1], decision[:, 3]
    ):
        raise ValueError("sampled mode differs from donor")
    return decision[:, 0] != decision[:, 3]


def changed_openings(decision, homes, n):
    change = modes_check(decision)
    return np.stack([np.bincount(homes[s], minlength=n) > 0 for s in change])


def verified(raw, original, fit, gate):
    g.combined(raw, original, c.METHODS)
    g.combined(fit, original, c.l.METHODS)
    homes = raw["homes"]
    n = len(raw["panel"])
    if raw["signatures"].shape != (N, n, 4, 32) or len(homes) != raw["decision"].shape[-1]:
        raise ValueError("wrong policy count")
    if (homes < 0).any() or (homes >= n).any() or (np.diff(homes) < 0).any():
        raise ValueError("invalid owner alignment")
    for k, v in (("time", "t"), ("regime", "panel"), ("owner", "owner")):
        np.testing.assert_array_equal(raw[k][homes], gate[v])
    np.testing.assert_array_equal(raw["residents"], gate["residents"])
    changed = changed_openings(raw["decision"], homes, n)
    all_rows = values(original) | values(fit) | values(raw)
    groups = [[all_rows[k] for k in names(tag)] for tag in PARENTS]
    cube = np.array([[x[0] for x in group] for group in groups])
    traces = np.array([[x[1] for x in group] for group in groups])
    if not np.isfinite(cube).all() or not np.isfinite(traces).all():
        raise ValueError("corrupt measurement")
    # Verify the density adjustment when both decoders took the same path.
    probs = []
    for tag in PARENTS:
        arm, _, seed = c.l.METHODS[tag]
        probs.append(gate["logp"][list(gate["names"]).index(f"{arm}_base_{seed}")])
    log_ratio = fit["upper"] - np.array(probs)
    choices = raw["decision"][:, 0]
    if (
        not gate["mask"][np.arange(len(homes)), choices].all()
        or not gate["mask"][np.arange(len(homes)), raw["decision"][:, 3]].all()
    ):
        raise ValueError("inactive mode selected")
    parts = np.take_along_axis(log_ratio, choices[..., None], axis=-1).squeeze(-1)
    joint = np.stack([np.bincount(homes, weights=term, minlength=n) for term in parts])
    for i, j in ((0, 1), (2, 3)):
        same = (raw["signatures"][:, :, i] == raw["signatures"][:, :, j]).all(-1)
        np.testing.assert_array_equal(same, ~changed)
        np.testing.assert_array_equal(cube[:, i][same], cube[:, j][same])
        np.testing.assert_array_equal(traces[:, i, :, 1][same], traces[:, j, :, 1][same])
        diff = traces[:, j, :, 0] - traces[:, i, :, 0]
        np.testing.assert_allclose(diff[same], joint[same], rtol=1e-5, atol=1e-5)
    return cube, changed


def decompose(rows):
    a, b, cost, e = rows
    interaction = (e - b) - (cost - a)
    mode, remaining = b - a + interaction / 2, cost - a + interaction / 2
    np.testing.assert_allclose(mode + remaining, e - a, rtol=1e-9, atol=1e-10)
    return dict(total=e - a, interaction=interaction, mode=mode, remaining=remaining)


def effects(cube, changed, choices, homes, group):
    if cube.shape[:3] != (len(ORDER), len(SEEDS), len(group)) or changed.shape != cube.shape[1:3]:
        raise ValueError("expected policy, run and opening axes")
    active = changed & group[None, :]
    table = choices[:, :, group[homes]]
    a, b = table[:, 0], table[:, 3]
    switches = np.bincount((3 * a + b).ravel(), minlength=9).reshape(3, 3)
    selection = cube[:, :, group]
    means = selection.mean(2)
    differences = decompose(means)

    def fmt(z):
        return np.round(z, 9).tolist()

    def by(x):
        data = cube[:, x]
        return fmt(data.mean(1)) if data.shape[1] else None

    return dict(
        n=int(group.sum()),
        shifted=int(active.sum()),
        sites=int(active.any(0).sum()),
        transitions=switches.tolist(),
        mean=fmt(means.mean(1)),
        individual=fmt(means.transpose(1, 0, 2)),
        changes={k: fmt(x.mean(0)) for k, x in differences.items()},
        switched=by(active),
        unchanged=by(group[None, :] & ~changed),
    )


def report(raw, original, fit, gate):
    cube, changed = verified(raw, original, fit, gate)
    rows = g.regions(raw["regime"])
    rows["ordinary_maps"] = rows["maps"] & (raw["owner"] != 0)
    series = {}
    for key in dict.fromkeys(k[:-3] for k in PARENTS):
        loc = [PARENTS.index(f"{key}_{s}") for s in SEEDS]
        data = cube[loc].transpose(1, 0, 2, 3).astype(float)
        changes = changed[loc]
        choices = raw["decision"][loc]
        series[key] = {
            k: effects(data, changes, choices, raw["homes"], pick) for k, pick in rows.items()
        }
    return dict(
        fields=[*raw["fields"].tolist(), *raw["side"].tolist()],
        seeds=list(SEEDS),
        order=list(ORDER),
        modes=list(modes),
        eligible=len(raw["homes"]),
        affected=len(np.unique(raw["homes"])),
        programs=int(raw["counts"].sum()),
        pairs=int(changed.size),
        switched=int(changed.sum()),
        results=series,
    )


def run(path, out):
    q, data, _ = g.u.inspect(path, tuple(c.METHODS), path.parent / "common")
    record(path, q, data)
    doc = report(data, *(r.arrays(out / k) for k in REFS))
    with (out / f"{TAG}.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    r.write(out / f"{TAG}.json", dict(**doc, reference={k: l.checksum(out / k) for k in REFS}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.path, args.out)
