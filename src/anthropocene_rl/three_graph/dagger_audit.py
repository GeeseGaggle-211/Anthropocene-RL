"""Audit roll-ins before using a wave. Check parent scores and coverage without fitting."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import dagger_guard as g
from . import dagger_visits as v

b, c, d, a = g.b, g.c, g.d, g.b.a
M = a.M


def trajectory(panel, entries, split, source, wave, *, feedback=False):
    x = panel.b
    completed = 0
    log = {}
    refused = []
    counts = Counter()
    for e in entries:
        key = e["key"]
        town = "-Towns-" in key
        if d.partition(key) != split or (key, 1) in log or not e["log"]:
            raise ValueError("invalid source")
        for step, row in enumerate(e["log"], 1):
            if step != row["turn"] or row["group"] != a.block(key, wave, step):
                raise ValueError("broken roll-in")
            log[key, step] = row
            actors = {int(i): j for i, j in row["actors"].items()}
            scheduled = b.active(key, step, list(actors), None, wave)
            if not town and (scheduled[:2] if feedback else scheduled) != row["owners"]:
                raise ValueError("unplanned focal controller")
            if v.balanced(key, source) and set(actors.values()) - {
                a.town_slots(split, wave, step)[key]
            }:
                raise ValueError("old town scheduling")
            if step > 1 and not town:
                previous = log[key, step - 1]
                if sorted(actors) != previous["after"] or previous["error"]:
                    raise ValueError("missing decision after roster change")
            for i in row["owners"]:
                if i not in actors:
                    raise ValueError("missing chosen action")
            counts["decisions"] += len(actors)
            counts["queries"] += len(row["owners"])
            counts["frames"] += 1
            counts["replayed"] += int(bool(row["owners"]) and not row["error"])
            counts["splits"] += len(row.get("children", []))
            if row["error"]:
                if step != len(e["log"]):
                    raise ValueError("continued after rejection")
                refused.append(dict(key=key, turn=step, actual=True, reason=row["error"]))
            for event in row["events"]:
                refused.append(dict(key=key, turn=step, actual=False, **event))
        completed += int(len(e["log"]) == (4 if town else 5) and not e["log"][-1]["error"])
    if any(e["reason"] not in ("invalid_order", "invalid_hunter", "rejected") for e in refused):
        raise ValueError("unexpected error while collecting")
    ordered = [(key, step, i) for (key, step), decision in log.items() for i in decision["owners"]]
    if len(ordered) != panel.rows:
        raise ValueError("incomplete query coverage")
    for j, (key, step, owner) in enumerate(ordered):
        record = log[key, step]
        if (
            x["key"][j],
            x["step"][j],
            x["owner"][j],
            x["group"][j],
            x["joint"][j],
            x["selected"][j],
        ) != (key, step, owner, record["group"], record["joint"], record["actors"][str(owner)]):
            raise ValueError("trajectory to input mismatch")
        if step <= 1 or tuple(x["names"][j, :7]) != a.CORE:
            raise ValueError("not an own-policy visit")
    return dict(starts=len(entries), completed=completed, **counts, errors=refused)


def verify(panel, source, policy, *, width=M):
    x = panel.b
    if (
        panel.arms != width
        or not np.array_equal(np.isfinite(x["y"][..., 0]), x["length"][:, :, None] >= np.array(d.H))
        or not np.array_equal(np.isfinite(x["years"]), np.isfinite(x["y"][..., 0]))
    ):
        raise ValueError("unexpected label schedule")
    if np.isfinite(x["y"][:, :, 2:]).any():
        raise ValueError("future leakage")
    if not np.isfinite(x["y"][:, :, 0, 0]).all() and not (x["length"] == 0).any():
        raise ValueError("lost population")
    np.testing.assert_allclose(
        np.sinh(x["state"][:, d.r.IX["village"], 1]), x["opening"][:, 0], rtol=1e-6
    )
    if policy is None:
        if source != b.SCRIPTS or x["scores"].shape != (panel.rows, 0):
            raise ValueError("expected scripted collector")
        return {}
    if not np.array_equal(x["selected"], x["scores"].argmax(1)):
        raise ValueError("behavior was not greedy")
    forecasts = []
    for i in range(0, panel.rows, 8):
        take = slice(i, i + 8)
        inputs = d.m.assemble(x["state"][take], x["request"][take])
        forecasts.append(policy(inputs, panel.edges[take]))
    actual = np.concatenate(forecasts)
    saved = x["scores"]
    np.testing.assert_allclose(actual, saved, rtol=2e-5, atol=2e-5)
    return dict(
        worst=float(np.max(np.abs(actual - saved))),
        batchChanges=int(np.count_nonzero(actual.argmax(1) != x["selected"])),
    )


def aliases(panel):
    x = panel.b
    conflicts = []
    count = np.zeros((panel.rows, 3), dtype=int)
    for i, keys in enumerate(x["hashes"]):
        first = {}
        before = {}
        for j, k in enumerate(keys):
            q = x["request"][i, j]
            seen = q.tobytes()
            if k in first:
                prior = first[k]
                if (
                    x["labels"][i, prior] != x["labels"][i, j]
                    or not np.array_equal(q, x["request"][i, prior])
                    or not np.array_equal(x["y"][i, prior], x["y"][i, j], equal_nan=True)
                ):
                    raise ValueError("identical unilateral order has changed outcome")
                continue
            first[k] = j
            if seen in before:
                prior = before[seen]
                count[i, 0] += 1
                lhs, rhs = x["y"][i, [prior, j], 0, 0]
                if np.isfinite(lhs + rhs) and lhs != rhs:
                    count[i, 1] += 1
                    top = np.max(x["y"][i, :, 0, 0])
                    count[i, 2] += int(max(lhs, rhs) == top)
                    conflicts.append((i, int(prior), j))
            else:
                before[seen] = j
    return count, conflicts


def exposure(panel, mask):
    q = panel.b["request"][mask]
    valid = panel.valid()[mask]

    def count(name, fields):
        local = q[:, :, d.r.IX[name], fields]
        return int(((local != local[:, :1]).any(-1) & valid).sum())

    per_role = {k: count(k, slice(0, 1)) for k in d.r.ROLES}
    return dict(
        roles=per_role,
        valuation=int(
            (
                (q[:, :, :, 6:12] != q[:, :1, :, 6:12])[:, :, [d.r.IX[k] for k in d.r.ITEMS]].any(
                    (2, 3)
                )
                & valid
            ).sum()
        ),
        grounds=count("grounds", slice(0, 6)),
        herd=count("herd", slice(0, 8)),
        pasture=count("land", slice(0, 4)),
        institutions=count("civic", slice(0, 9)),
        expedition=count("village", slice(5, 6)),
    )


def coverage(panel, mask, alias):
    x = panel.b
    valid = panel.valid()[mask]
    pop = x["y"][mask, :, 0, 0]
    winner, complete = d.expert(pop, valid)
    moves = complete & ((valid & ~winner).any(1))
    picked = x["selected"][mask]
    ids = np.arange(len(picked))
    scheduled = x["scheduled"][mask]
    # Keep the scheduled script slot in the choice counts, but score its request.
    chosen_keys = x["hashes"][mask][ids, picked]
    first = (x["hashes"][mask] == chosen_keys[:, None]).argmax(1)
    hits = winner[ids, first]
    support = {}
    for h, k, tol in d.TASKS:
        opt, eligible = d.expert(x["y"][mask, :, h, d.t.INDEX[k]], valid, tol)
        active = eligible & (valid & ~opt).any(1)
        support[f"{k}-{d.H[h]}"] = dict(
            complete=int(eligible.sum()),
            active=int(active.sum()),
            onlyAdded=int((eligible & ~opt[:, :7].any(1)).sum()),
            anyAdded=int((active & opt[:, 7:].any(1)).sum()),
            hits=int((active & opt[ids, first]).sum()),
        )
    tied = winner.sum(1) > 1
    groups = defaultdict(Counter)
    last = x["length"][mask]
    for i, k in enumerate(x["group"][mask]):
        groups[k].update(
            rows=1,
            distinct=int(valid[i].sum()),
            complete=int(complete[i]),
            informative=int(moves[i]),
            new=int(valid[i, 7:].sum()),
            newStrictlyBetter=int(complete[i] and not winner[i, :7].any()),
        )
    return dict(
        n=int(mask.sum()),
        distinct=int(valid.sum()),
        second=int(((last >= 2) & valid).sum()),
        complete=int(complete.sum()),
        informative=int(moves.sum()),
        tied=int(tied.sum()),
        useful=int((complete & ~winner[:, 0]).sum()),
        activeHits=int((moves & hits).sum()),
        aliases=alias[mask].sum(0).tolist(),
        years=[float(v) for v in np.quantile(scheduled, [0, 0.5, 1])],
        groups=groups,
        exposure=exposure(panel, mask),
        targets=support,
        selected=Counter(x["names"][mask][ids, picked]),
        requests=Counter(x["names"][mask][valid]),
        exclusive=Counter(x["names"][mask][winner & ~tied[:, None]]),
    )


def run(path, out, split, source, wave):
    policy, weight = v.load_policy(path, source, wave)
    panel = d.visits(out, source, wave, split, weights=weight)
    entries = c.read(out / "visits" / split / f"{source}-{wave}.json.gz")["entries"]
    record = trajectory(panel, entries, split, source, wave)
    model = verify(panel, source, policy)
    alias, conflicts = aliases(panel)
    stats = {
        k: coverage(panel, mask, alias)
        for k, mask in (("towns", panel.town), ("maps", ~panel.town))
    }
    print(
        source,
        record["completed"],
        record["queries"],
        len(record["errors"]),
        stats["maps"]["informative"],
        stats["towns"]["informative"],
        model,
        flush=True,
    )
    return dict(data=panel.origin, logs=record, model=model, conflicts=conflicts, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("wave", type=int, choices=(0, *d.WAVES))
    parser.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    parser.add_argument("--split", choices=d.SPLITS, default="fit")
    args = parser.parse_args()
    d.f.setup()
    sources = b.sources(args.wave) if args.split == "fit" else [b.SCRIPTS]
    for name in sources:
        b.validate(name, args.wave, args.split)
    rows = {name: run(args.path, args.out, args.split, name, args.wave) for name in sources}
    c.dump(args.out / "support" / f"{args.split}-{args.wave}.json.gz", rows)


if __name__ == "__main__":
    main()
