"""Grade paired samples, including induced changes in orders after changing staffing."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import crew_score as c
from . import union_report as u

q = c.q
p = c.p
mix = c.mix
r = c.r
INDUCED = ("material", "expansion", "idle", "extraction", "grounds", "hunts", "work", "other")
AUDIT = (
    "gaussians",
    "abs_shift_sum",
    "active",
    "changed",
    "relocated",
    "different_order",
    "different_outcome",
    "additional_order",
    *INDUCED,
)


def assigned(request):
    return {
        (plan["Camp"], item["Role"]): item["Population"]
        for plan in request["plans"]
        for item in plan["Intent"]["Assignments"]
    }


def following(request):
    """Isolate submitted fields beyond the assignments, including dependent quantities."""
    result = {k: {} for k in INDUCED}
    result["hunts"] = request.get("hunts")
    if request.keys() - {"plans", "orders", "hunts"}:
        raise ValueError("untracked direct fields")
    for row in request["plans"]:
        plan = row.copy()
        camp = plan.pop("Camp")
        if camp in result["other"]:
            raise ValueError("duplicate staffing decision")
        for name in ("Idle", "Grounds", "Extraction", "Work"):
            result[name.lower()][camp] = plan.pop(name, None)
        intent = plan.pop("Intent").copy()
        intent.pop("Assignments")
        labor = intent.pop("Labor", {}).copy()
        result["material"][camp] = labor.pop("MaterialGatherers", None)
        result["expansion"][camp] = labor.pop("ExpansionFarmers", None)
        result["other"][camp] = (plan, intent, labor)
    return result


def pair(raw, linked, muted):
    on, off = (raw["traces"][k] for k in (linked, muted))

    def program(ref):
        return raw["requests"][ref["index"]]

    a, b = map(program, (on, off))
    if on["workers"] != off["workers"] or off["shift"] or a["orders"] != b["orders"]:
        raise ValueError("different gates or nonstaff controls")
    left, right = map(assigned, (a, b))
    changed = sum(max(0, v - right.get(k, 0)) for k, v in left.items())
    before = Counter()
    after = Counter()
    for (camp, _), v in left.items():
        before[camp] += v
    for (camp, _), v in right.items():
        after[camp] += v
    if before != after or (not changed and a != b) or (changed and not on["workers"]):
        raise ValueError("assignment contrast is not conserving labor")
    result = raw["labels"][on["index"]] != raw["labels"][off["index"]]
    lft, rgt = following(a), following(b)
    extra = [lft[k] != rgt[k] for k in INDUCED]
    return [
        on["workers"],
        on["shift"],
        on["workers"] > 0,
        changed > 0,
        changed,
        a != b,
        result,
        any(extra),
        *extra,
    ]


def changes(path):
    values = []
    keys = list(q.MUTED.values())
    for shape in mix.INSPECT:
        with gzip.open(path / (p.c.stem(83, shape, True) + ".gz"), "rt") as f:
            for raw in map(json.loads, f):
                values.append([pair(raw, linked, muted) for muted, linked in q.MUTED.items()])
    return dict(
        linked=np.array(keys), contrast=np.array(AUDIT), change=np.transpose(values, (1, 0, 2))
    )


def join(data, old, crew):
    u.validate(old)
    for k in (
        "panel",
        "owner",
        "time",
        "regime",
        "population",
        "truth",
        "native",
        "sizes",
        "species",
    ):
        np.testing.assert_array_equal(data[k], old[k])
        if k in ("panel", "owner", "time", "regime"):
            np.testing.assert_array_equal(data[k], crew[k])
    n = len(old["panel"])
    if (
        tuple(data["methods"]) != q.METHODS
        or tuple(data["linked"]) != tuple(q.MUTED.values())
        or tuple(data["fields"]) != p.ld.FIELDS
        or tuple(data["side"]) != tuple(u.old.SIDE)
        or tuple(data["contrast"]) != AUDIT
        or data["change"].shape != (len(q.MUTED), n, len(AUDIT))
        or data["outputs"].shape != (data["counts"].sum(), len(c.J))
        or data["behavior"].shape != (data["counts"].sum(), len(u.old.SIDE))
        or data["indices"].shape != (len(q.METHODS), n)
        or data["traces"].shape != (n, len(q.METHODS), 2)
        or any(not np.isfinite(data[k]).all() for k in ("outputs", "traces", "change", "behavior"))
        or np.any(data["change"] < 0)
        or np.any(data["traces"][..., 1] < 0)
    ):
        raise ValueError("invalid direct transfer results")
    for j, k in enumerate(data["counts"]):
        if k < 1 or set(data["indices"][:, j]) != set(range(k)):
            raise ValueError("invalid direct policy index")
    changes = data["change"]
    if (
        np.any(changes[..., 2] != (changes[..., 0] > 0))
        or np.any(changes[..., 3] != (changes[..., 4] > 0))
        or np.any(changes[..., 3] > changes[..., 2])
        or np.any(changes[..., 4] > data["population"])
        or np.any(changes[..., 3] != changes[..., 5])
        or np.any(changes[..., 6] > changes[..., 5])
        or np.any(changes[..., 7] > changes[..., 3])
        or np.any(changes[..., 7] != changes[..., 8:].max(-1))
    ):
        raise ValueError("invalid paired movement")
    flags = crew["sizes"] > 0
    modes = dict(eligible=flags, ineligible=~flags)
    for key, mask in u.split(data).items():
        modes[key] = mask

    def outcomes(x):
        rows = x["indices"] + x["counts"].cumsum() - x["counts"]
        values = np.concatenate((x["outputs"], x["behavior"]), 1).astype(float)
        return dict(zip(x["methods"], values[rows], strict=True))

    available = outcomes(old)
    reference = {k: v for k, v in available.items() if k.startswith("pooled_") or k in mix.FIXED}
    reference.update(outcomes(data))
    columns = (*c.J, *u.old.SIDE)
    paired = r.pool_seeds(reference)
    result = {}
    for key, mask in modes.items():
        if not mask.any():
            continue
        weighted = key in ("all", "maps", mix.u.TOWN)
        base = {k: v[mask] for k, v in paired.items()}
        row = dict(
            n=int(mask.sum()),
            population=int(data["population"][mask].sum()),
            native=dict(
                zip(c.J, data["native"][mask].astype(float).mean(0).round(8).tolist(), strict=True)
            ),
            direct=u.old.summarize(base, None, columns, paired=False),
        )
        if weighted:
            row["weighted"] = u.old.summarize(base, data["population"][mask], columns, paired=False)
            row["individual"] = u.old.summarize(
                {k: v[mask] for k, v in reference.items()}, None, columns, paired=False
            )
        link = {}
        for i, (muted, linked) in enumerate(q.MUTED.items()):
            delta = (reference[linked] - reference[muted])[mask]
            change = changes[i, mask]
            key_movement = change[:, 3].astype(bool)
            if np.any(delta[~key_movement] != 0):
                raise ValueError("changed outcome without labor movement")
            sample = dict(zip(AUDIT, change.sum(0).round(6).tolist(), strict=True))
            sample["delta"] = dict(zip(columns, delta.mean(0).round(8).tolist(), strict=True))
            for k in ("first_people", "first_food", "people", "trades"):
                diff = delta[:, c.J[k]]
                sample[k] = [int((diff > 1e-7).sum()), int((diff < -1e-7).sum())]
            link[linked] = sample
        row["link"] = link
        result[key] = row
    return result


def run(path, out):
    _, data, executed = u.inspect(path, q.METHODS, path.parent / "common")
    data.update(changes(path))
    source = {k: out / f"{k}.npz" for k in ("union", "crew")}
    doc = dict(
        groups=join(data, r.arrays(source["union"]), r.arrays(source["crew"])),
        execution=executed,
        source={k: c.checksum(x) for k, x in source.items()},
        sha256={x.name: c.checksum(x) for x in sorted(path.glob("direct-*.gz"))},
    )
    with (out / "crew-direct.npz").open("xb") as file:
        np.savez_compressed(file, **data)
    r.write(out / "crew-direct.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    run(args.path, args.out)
