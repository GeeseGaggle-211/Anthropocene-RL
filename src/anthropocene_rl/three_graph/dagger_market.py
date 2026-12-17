"""Counterfactual cattle bids on paired town histories. Never a main training source."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import dagger_audit as audit
from . import transition_cattle as cattle

a, b, c, d, v = audit.a, audit.b, audit.c, audit.d, audit.v
GRIDS = {
    "fit": ((100, 170, 230), (150, 190)),
    "dev": ((115, 168, 210), (155, 180)),
    "inspection": ((105, 173, 215), (160, 185)),
}
STYLES = ("ordinary", "cattle")
BIDS = ("bid-low", "bid-mid", "bid-high", "draft-low", "draft-mid", "draft-high")
DATES = [1, 3, 4, 3, 4]
CONTRASTS = (("bid-high", "bid-low"), ("bid-mid", "bid-low"), ("draft-high", "bid-high"))
TARGETS = ("animalsTraded", "herd", "traction", "food", "produced", "people")
VERSION = "cattle-prices-v1"


def towns(root, split):
    jobs = [job for job in b.jobs(root, split) if "-Towns-" in job[0]]
    ranked = sorted(jobs, key=lambda j: a.rotation(j[0], "initial-cattle-ask", 2**63))
    if len(ranked) != {"fit": 60, "dev": 12, "inspection": 36}[split]:
        raise ValueError("incomplete market fixtures")
    return [(job, i % 2) for i, job in enumerate(ranked)]


def offers(view, split):
    result = {}
    for i, name in enumerate(BIDS):
        order = cattle.policy(view, "buy-draft" if i >= 3 else "buy")
        order["plans"][0]["Intent"]["Livestock"]["MaximumFoodPerAnimal"] = GRIDS[split][0][i % 3]
        result[name] = order
    return result


def seller(view, split, position):
    order = cattle.policy(view, "peer")
    order["plans"][0]["Intent"]["Livestock"]["MinimumFoodPerAnimal"] = GRIDS[split][1][position]
    return order


def rollout(client, job, split, start, changed):
    key, info, addr, prior = job
    owner = info["focal"]
    root, initial = c.load_save(client, info, addr, prior)
    views = {i: client.observe(root, i) for i in root.players}
    (peer,) = [i for i in views if i != owner]
    samples, history = [], []
    for turn in range(1, 5):
        if set(views) != {owner, peer}:
            raise ValueError("broken two-town fixture")
        parents = c.book.founders(views)
        state = c.book.state(views, parents)
        slot = start ^ int(changed and turn >= 3)
        peer_order = seller(views[peer], split, slot)
        buyer = offers(views[owner], split)
        name = "draft-mid" if turn == 3 else "draft-high"
        orders = {owner: buyer[name], peer: peer_order}
        nonce = f"{VERSION}/{key}/{turn}"
        events = []
        if turn >= 3 or (turn == 1 and not changed):
            group = a.block(key, 1, turn)
            proposals = a.menu(views[owner], group) | buyer
            q = b.encode(client, root, owner, views[owner], proposals)
            q.selected = q.names.index(name)
            # For each *label* the second order follows the same public rule on both sides.
            # The next *visit* instead follows repeated submissions, fixed across curricula.
            rows, events, result, err = b.query_all(
                client,
                root,
                state,
                parents,
                orders,
                nonce,
                parents,
                (None, 0, turn + 1, info["index"]),
                {owner: q},
                (key, turn, dict(name=info["name"], group=group)),
            )
            samples.append(dict(**rows[0], changed=changed, ask=GRIDS[split][1][slot]))
        else:
            result, err = b.attempt(client, root, orders, nonce, state, parents)
        if err:
            raise ValueError(f"rejected market path {key} {turn}: {err}")
        row, root, views, after, _ = result
        history.append(
            dict(
                state=b.SIGN(b.canonical(row)),
                joint=b.SIGN(orders),
                buyer=b.SIGN(orders[owner]),
                events=events,
                delivered=after[owner].get("animalsTraded", 0),
                worked=after[owner].get("traction", 0),
                duration=row["duration"],
            )
        )
    return initial, history, samples


def committed(history):
    # The first-turn alternatives are queried once only. Their refusal log is not
    # part of the committed outcome repeated along both supplier histories.
    return [{k: v for k, v in row.items() if k != "events"} for row in history[:2]]


def collect(client, job, split, start):
    initial, steady, first = rollout(client, job, split, start, False)
    again, changed, second = rollout(client, job, split, start, True)
    if (
        initial != again
        or committed(steady) != committed(changed)
        or steady[2]["buyer"] != changed[2]["buyer"]
    ):
        raise ValueError("market surprise visible in advance")
    return dict(initial=initial, key=job[0], steady=steady, changed=changed), first + second


def shard(path, key):
    return path / "market" / "raw" / (key + ".npz")


def signature(job, split, start):
    return b.SIGN([VERSION, d.BUILD, job[0], job[1], split, start, GRIDS[split]])


def paired(q, z=None):
    x = q.b
    first = np.arange(0, q.rows, 5)
    if q.rows % 5 or not np.array_equal(x["step"], np.tile(DATES, len(first))):
        raise ValueError("unexpected town dates")
    if not np.array_equal(x["changed"], np.tile([0, 0, 0, 1, 1], len(first))):
        raise ValueError("different partner histories")
    if len(set(x["key"][first])) != len(first) or not np.array_equal(
        np.repeat(x["key"][first], 5), x["key"]
    ):
        raise ValueError("repeated market opening")
    for key in ("state", "opening", "request", "hashes", "owner", "scheduled"):
        np.testing.assert_equal(x[key][first + 1], x[key][first + 3])
    for j in first:
        np.testing.assert_equal(q.edges[j + 1].endpoints, q.edges[j + 3].endpoints)
        np.testing.assert_equal(q.edges[j + 1].recipients, q.edges[j + 3].recipients)
    if z is not None:
        np.testing.assert_allclose(z[first + 1], z[first + 3], atol=2e-5, rtol=2e-5)


def check(q, split, entries):
    x = q.b
    paired(q)
    if (
        q.arms != 19
        or not (x["names"][:, 13:] == BIDS).all()
        or not (x["names"][:, :7] == a.CORE).all()
    ):
        raise ValueError("changed cattle programs")
    fields = x["request"][:, 13:, :, : d.r.ORDER]
    # Only the requested price and use of traction differ within the new six.
    expected = np.broadcast_to(fields[:, :1], fields.shape).copy()
    expected[:, :, d.r.IX["herd"], 6] = np.arcsinh(np.tile(GRIDS[split][0], 2))
    expected[:, :, d.r.IX["herd"], 2] = np.arcsinh([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(fields, expected, rtol=1e-6, atol=0)
    np.testing.assert_equal(x["selected"], np.tile([18, 17, 18, 17, 18], len(entries)))
    for i, entry in enumerate(entries):
        key = entry["key"]
        fixed, flipped = entry["steady"], entry["changed"]
        if (
            d.partition(key) != split
            or committed(fixed) != committed(flipped)
            or fixed[2]["buyer"] != flipped[2]["buyer"]
        ):
            raise ValueError("unmatched history")
        schedule = np.asarray(GRIDS[split][1])[(i % 2) ^ np.array([0, 0, 0, 1, 1])]
        np.testing.assert_equal(x["ask"][i * 5 : i * 5 + 5], schedule)
        for j, record in enumerate([fixed[0], fixed[2], fixed[3], flipped[2], flipped[3]]):
            ix = i * 5 + j
            if (x["key"][ix], x["joint"][ix], x["hashes"][ix, x["selected"][ix]]) != (
                key,
                record["joint"],
                record["buyer"],
            ):
                raise ValueError("misfiled cattle query")
    audit.verify(q, b.SCRIPTS, None, width=19)
    aliases, conflicts = audit.aliases(q)
    return dict(
        aliases=aliases.sum(0).tolist(),
        conflicts=conflicts,
        failures=sum(
            len(r["events"]) for e in entries for k in ("steady", "changed") for r in e[k]
        ),
    )


def load(out, split):
    file = out / "market" / (split + ".npz")
    info = c.read(file.with_suffix(".json.gz"))
    sha = d.f.data.digest(file)
    if info["build"] != d.BUILD or info["version"] != VERSION or info["sha256"] != sha:
        raise ValueError("changed market collection")
    q = d.decode(d.read_array(file), sha, split)
    if b.canonical(check(q, split, info["entries"])) != info["audit"]:
        raise ValueError("inconsistent market audit")
    return q


def support(q):
    y = q.b["y"]
    names = list(q.b["names"][0])
    for plus, minus in CONTRASTS:
        i, j = names.index(plus), names.index(minus)
        for label in ("animalsTraded", "traction", "people"):
            delta = abs(y[:, i, :2, d.t.INDEX[label]] - y[:, j, :2, d.t.INDEX[label]])
            print(
                plus,
                minus,
                label,
                np.sum(delta >= (1e-6 if label == "traction" else 1), axis=0).tolist(),
            )


def publish(root, path, out, split):
    records, blocks = [], []
    for job, start in towns(root, split):
        file = shard(path, job[0])
        records.append(v.check(file, signature(job, split, start)))
        blocks.append(d.read_array(file))
    arrays = v.concatenate(blocks)
    q = d.decode(arrays, "", split)
    report = check(q, split, records)
    file = out / "market" / (split + ".npz")
    d.save_array(file, **arrays)
    c.dump(
        file.with_suffix(".json.gz"),
        dict(
            build=d.BUILD,
            version=VERSION,
            sha256=d.f.data.digest(file),
            entries=records,
            audit=report,
        ),
    )
    print(split, q.rows, q.valid().sum(), report)
    support(load(out, split))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("split", choices=d.SPLITS)
    p.add_argument("--probe", type=Path)
    p.add_argument("--publish", action="store_true")
    p.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    if (
        not 0 <= args.part < args.parts
        or (args.publish and args.parts != 1)
        or args.publish == bool(args.probe)
    ):
        p.error("invalid collection phase")
    d.f.setup()
    if args.publish:
        publish(args.root, args.path, args.out, args.split)
        return
    with c.w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as client:
        if client.build != d.BUILD:
            raise ValueError("wrong simulator")
        for job, start in towns(args.root, args.split)[args.part :: args.parts]:
            file = shard(args.path, job[0])
            stamp = signature(job, args.split, start)
            if not file.with_suffix(".json.gz").exists():
                info, rows = collect(client, job, args.split, start)
                v.write(file, dict(**info, split=args.split, config=stamp), rows)
            v.check(file, stamp)
            print(job[0], flush=True)


if __name__ == "__main__":
    main()
