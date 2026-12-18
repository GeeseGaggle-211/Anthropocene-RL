"""Which submitted decisions accompany a change of fishing priority? No new policy or labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import goal_report as q

g, r = q.g, q.r
KEY = "priority-paths"
COUNTS = ("plans", "move", "dispatch", "sent", "fish", "grounds")
BLOCKS = ("settlement", "party", "society")
SCHEMA = (*COUNTS, *BLOCKS, "mode", "destination", "fishing")
J = {name: i for i, name in enumerate(SCHEMA)}
STAFF = ("neither", "enter", "leave", "more", "less", "equal")
DIFFERENCES = ("none", *BLOCKS, "several")


def split(v, body, ids):
    if set(body) != {"plans", "orders", "hunts"}:
        raise ValueError("unexpected fields")
    home, policy, other = [], [], []
    for item in body["orders"]:
        if item["Kind"] in ("FissionPolicy", "ImmigrationPolicy", "CivicFocus"):
            policy.append(item)
        elif f"settlement:{item['Entity']}" in v.entities:
            home.append(item)
        else:
            other.append(item)
    plans = body["plans"]
    mode = [(z["Camp"], "Economy") for z in plans] + [(z["Entity"], z["Kind"]) for z in home]
    fishing = [z for z in other if z["Kind"] == "Fish"]
    if any(z["Kind"] == "Fish" for z in home):
        raise ValueError("settlement selected party fishing")
    moves = [z for z in home if z["Kind"] == "Move"]
    if any(set(z) != {"Kind", "Entity", "Destination"} for z in moves):
        raise ValueError("settlement movement no longer specifies only a destination")
    blocks = [
        (plans, home),
        (other, body["hunts"]),
        policy,
        sorted(mode),
        moves,
        fishing,
    ]

    def code(block):
        key = json.dumps(block, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return ids.setdefault(key, len(ids))

    return [
        len(plans),
        len(moves),
        sum(k["Kind"] == "Dispatch" for k in home),
        sum(k["Population"] for k in home if k["Kind"] == "Dispatch"),
        len(fishing),
        sum(len(p.get("Grounds") or []) for p in plans),
        *map(code, blocks),
    ]


def extract(path, raw):
    result = []
    i = 0
    for shape in g.mix.INSPECT:
        for (row, earlier), direct, old in zip(
            g.d.menu(path, 83, shape),
            g.rollout(path.name, shape, path),
            g.rollout("common", shape, path),
            strict=True,
        ):
            if any(raw[k][i] != v for k, v in g.opening(shape, earlier).items()):
                raise ValueError("different inspection openings")
            programs, choices, _, ledger, _ = g.combine(row.view, direct, old, earlier)
            block = slice(len(result), len(result) + len(programs))
            np.testing.assert_array_equal(raw["outputs"][block], programs)
            np.testing.assert_array_equal(raw["ledger"][block], ledger)
            np.testing.assert_array_equal(raw["indices"][:, i], choices)
            ids = {}
            labels = {}
            for table, methods in [(direct, g.play.METHODS), (old, g.FIXED)]:
                for name in methods:
                    j = table["traces"][name]["index"]
                    body = table["requests"][j]
                    key = g.play.pc.signature(body)
                    if key not in labels:
                        labels[key] = split(row.view, body, ids)
            if len(labels) != raw["counts"][i]:
                raise ValueError("incomplete action groups")
            result.extend(labels.values())
            i += 1
        print(shape, i, flush=True)
    return np.asarray(result, dtype=np.int32)


def response(raw, goal):
    y = raw["outputs"][:, q.J[goal]]
    v = raw["ledger"][:, :, list(raw["parts"]).index(goal)]
    total = v.sum(-1)
    if not np.isfinite(v).all() or (v < 0).any() or np.any((total > 0) != (y > 0)):
        raise ValueError("incompatible source accounting")
    split = y[:, None] * v / np.where(total > 0, total, 1)[:, None]
    np.testing.assert_allclose(split.sum(-1), y, rtol=1e-9)
    return split


def paired(a, b, employees, base, delta):
    plan1, plan0 = a[..., J["plans"]] > 0, b[..., J["plans"]] > 0
    both = plan1 & plan0
    cases = [
        ~plan1 & ~plan0,
        plan1 & ~plan0,
        ~plan1 & plan0,
        both & (employees > base),
        both & (employees < base),
        both & (employees == base),
    ]
    changed = np.stack([a[..., J[k]] != b[..., J[k]] for k in BLOCKS], -1)
    n = changed.sum(-1)
    edit = [n == 0, *[changed[..., i] & (n == 1) for i in range(len(BLOCKS))], n > 1]
    if np.any(abs(delta[n == 0]) > 1e-10):
        raise ValueError("return changed with identical blocks")

    def stats(mask):
        gain = delta * mask[..., None]
        return dict(
            n=int(mask.sum()), early=float(gain[..., 0].mean()), total=float(gain.sum(-1).mean())
        )

    result = {}
    for names, parts in [(STAFF, cases), (DIFFERENCES, edit)]:
        np.testing.assert_array_equal(np.stack(parts).sum(0), 1)
        for name, x in zip(names, parts, strict=True):
            result[name] = stats(x)
    for key in ("mode", "destination", "fishing"):
        result[key] = stats(a[..., J[key]] != b[..., J[key]])
    return result


def report(raw, paths, ref):
    if (
        paths.shape != (len(raw["outputs"]), len(SCHEMA))
        or np.any(paths < 0)
        or tuple(raw["methods"]) != tuple(g.DIRECT)
        or list(raw["fields"]) != list(q.J)
    ):
        raise ValueError("misaligned path audit")
    active = raw["outputs"][:, q.J["managed"]] > 0
    if not np.array_equal(active, paths[:, J["plans"]] > 0):
        raise ValueError("missing managed workers")
    index = raw["indices"] + (raw["counts"].cumsum() - raw["counts"])
    idx = dict(zip(g.DIRECT, index, strict=True))
    fish = response(raw, "fishing")
    worker = raw["outputs"][:, q.J["Fisher"]]
    result = {}
    for panel, mask in q.sets(raw):
        entries = {}
        for policy in q.play.ASKED:

            def rows(task, policy=policy, mask=mask):
                return np.stack([idx[f"{policy}_{task}_{seed}"][mask] for seed in q.play.STARTS])

            selected = rows("fishing")
            other = np.stack([rows(task) for task in g.d.TASKS if task != "fishing"])
            a, b = paths[selected], paths[other]
            delta = fish[selected] - fish[other]
            target = ref["orders"][panel]["tasks"]["fishing"]["methods"][policy]
            np.testing.assert_allclose(delta.sum(-1).mean(), target["gain"], atol=1e-8)
            np.testing.assert_allclose(
                fish[selected].sum(-1).mean(), target["requested"], atol=1e-8
            )
            count = len(COUNTS)
            entries[policy] = dict(
                pairs=int(other.size),
                requested=fish[selected].mean((0, 1)).tolist(),
                difference=delta.mean((0, 1, 2)).tolist(),
                orders=(a[..., :count] > 0).mean((0, 1)).tolist(),
                alternatives=(b[..., :count] > 0).mean((0, 1, 2)).tolist(),
                changes=paired(a, b, worker[selected], worker[other], delta),
            )
        result[panel] = entries
    return dict(fields=list(SCHEMA), staff=list(STAFF), blocks=list(DIFFERENCES), groups=result)


def run(path, out):
    files = [out / "priorities-direct.npz", out / "priorities.json"]
    raw = r.arrays(files[0])
    paths = extract(path, raw)
    doc = report(raw, paths, json.loads(files[1].read_text()))
    with (out / (KEY + ".npz")).open("xb") as file:
        np.savez_compressed(file, paths=paths)
    r.write(out / (KEY + ".json"), dict(**doc, source={p.name: g.lr.checksum(p) for p in files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=g.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
