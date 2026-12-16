"""Compare identical public programs before and after an observable supplier change."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np

from . import transition_refresh as evaluate
from . import transition_revisit as visit

f, d, t = evaluate.f, visit.d, evaluate.t
c, p, w = d.c, visit.p, visit.w
DATES = (2, 3, 4)
NAMES = ("hold", "cheap", "dear")
IX = t.INDEX["foodIn"]


def previous_trade(view):
    """A per-decision persistence control using exactly the buyer's own receipts."""
    received = sent = 0.0
    records = 0
    for entry in view.entities.values():
        if entry.kind != p.K.FLOW or entry.concept != "trade":
            continue
        if entry.provenance != "receipt":
            raise ValueError("unexpected trade source")
        fields = {field.name: field for field in entry.fields}
        if fields["requester"].value not in (0, 1):
            raise ValueError("unknown trade side")
        incoming, outgoing = (
            (fields["want"], fields["give"])
            if fields["requester"].value
            else (fields["give"], fields["want"])
        )
        if incoming.unit == "trade.Food":
            received += incoming.value
        if outgoing.unit == "trade.Food":
            sent += outgoing.value
        records += 1
    return received, sent, records


def orders(view, original):
    base = p.menu(view, ["suspend"])["suspend"]
    choices = {}
    for name in NAMES:
        candidate = copy.deepcopy(base)
        for now, past in zip(candidate["plans"], original[name]["plans"], strict=True):
            if now["Camp"] != past["Camp"]:
                raise ValueError("no enduring buyer")
            now["Intent"]["Labor"]["TradeValues"] = copy.deepcopy(
                past["Intent"]["Labor"]["TradeValues"]
            )
        choices[name] = candidate
    return choices


def at_boundary(client, root, views, entry, original, age, changed):
    key, initial, *_ = entry
    who = initial["focal"]
    local = orders(views[who], original)
    proposals = list(local.values())
    forecast, _ = c.f.estimates(proposals, lambda request: client.project(root, who, request))
    data, edges = f.r.Public(views[who]).encode(proposals, forecast)
    parents = c.book.founders(views)
    state = c.book.state(views, parents)
    opening = t.previous(state[who])
    saved = client.capture(root)
    peer = next(k for k in views if k != who)
    common = p.continue_policy(views[peer], peer=True, switched=changed)
    targets = []
    logs = []
    for name, request in local.items():
        fresh = client.restore(saved)
        packets = {who: request, peer: common}
        receipt = []
        current, homes = state, parents
        for h in range(2):
            row, fresh, after, current, homes = c.step(
                client, fresh, packets, f"{key}/reprice/{age}/{changed}/{name}/{h}", current, homes
            )
            receipt.append(row)
            if not h:
                packets = {
                    i: p.continue_policy(v, peer=homes[c.book.camp_id(v)] != who, switched=changed)
                    for i, v in after.items()
                }
        focal = [dict(row, state={str(who): row["state"][who]}) for row in receipt]
        targets.append(t.future(focal, who, root.days_per_year, False)[0][:2])
        logs.append(w.pc.signature(receipt))
    after = client.restore(saved)
    client.drop(saved)
    y = np.stack(targets)
    np.testing.assert_equal(y[:, 0, IX], np.repeat(y[0, 0, IX], len(proposals)))
    return dict(
        key=key,
        age=age,
        switched=changed,
        owner=who,
        log=logs,
        opening=opening,
        scheduled=root.turn_days / root.days_per_year,
        state=data[0, :, : f.r.STATIC],
        request=data[:, :, f.r.STATIC :],
        hashes=list(map(w.pc.signature, proposals)),
        y=y,
        edges=edges,
    ), after


def collect(path, client, entry, changed):
    key, initial, *_ = entry
    style, history = visit.history(path, entry, changed)
    root, signature = c.load_save(client, initial, None, None)
    base = c.read(path / "matched" / key / "base.json.gz")
    owner = initial["focal"]
    original = base["public"][str(owner)]["orders"]
    if signature != base["checkpoint"]:
        raise ValueError("changed checkpoint")
    views = {i: client.observe(root, i) for i in root.players}
    parents = c.book.founders(views)
    state = c.book.state(views, parents)
    result = []
    for age in range(1, max(DATES) + 1):
        action = {
            i: p.menu(v, [style])[style]
            if age == 1 and i == owner
            else p.continue_policy(v, peer=i != owner, switched=changed and age > 1)
            for i, v in views.items()
        }
        executed, root, views, state, parents = c.step(
            client, root, action, f"{key}/replay/{age}", state, parents
        )
        if w.pc.signature(executed) != w.pc.signature(history["log"][age - 1]):
            raise ValueError("different visit")
        if age in DATES:
            public = previous_trade(views[owner])
            ledger = executed["state"][owner]
            np.testing.assert_allclose(
                public,
                [ledger.get(k, 0) for k in ("foodIn", "foodOut", "trades")],
                rtol=1e-10,
                atol=1e-10,
            )
            row, root = at_boundary(client, root, views, entry, original, age, changed)
            row["previousTrade"] = public
            result.append(row)
    return result


def materialize(path, probe, out):
    rows = []
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for entry, changed in visit.jobs(path):
            if entry[1]["seed"] != c.visits.HELD:
                continue
            rows.extend(collect(path, client, entry, changed))
            if len(rows) % 36 == 0:
                print(len(rows), flush=True)
    if len(rows) != 216:
        raise ValueError("missing price histories")
    inputs = {k: np.stack([r[k] for r in rows]) for k in rows[0] if k != "edges"}
    inputs["edges"] = np.concatenate([r["edges"] for r in rows])
    inputs["offset"] = np.cumsum([0, *[len(r["edges"]) for r in rows]])
    np.savez_compressed(out / "fixed-quotes.npz", names=np.array(NAMES), **inputs)


def pairs(b, edges):
    for age in DATES:
        i = np.flatnonzero((b["age"] == age) & ~b["switched"])
        j = np.flatnonzero((b["age"] == age) & b["switched"])
        if len(i) != 36:
            raise ValueError("missing histories")
        np.testing.assert_equal(b["key"][i], b["key"][j])
        same = b["hashes"][i] == b["hashes"][j]
        same &= same[:, :1].copy()
        match = np.array(
            [
                np.array_equal(edges[left].endpoints, edges[right].endpoints)
                and np.array_equal(b["state"][left], b["state"][right])
                and np.array_equal(b["request"][left], b["request"][right])
                for left, right in zip(i, j, strict=True)
            ]
        )
        if age == 2 and not (match.all() and same.all()):
            raise ValueError("future switch visible too early")
        yield age, (i, j, same, match)


def stats(y, forecast, subsets):
    output = {}
    for age, (i, j, same, match) in subsets.items():
        rows = []
        for h in (0, 1):
            actual = y[j, :, h] - y[i, :, h]
            guessed = forecast[j, :, h] - forecast[i, :, h]
            residual = np.abs(y[:, :, h] - forecast[:, :, h])
            report = evaluate.score.detailed_effect
            rows.append(
                dict(
                    same=int(same.sum()),
                    identicalInput=int(match.sum()),
                    all=report(actual, guessed, 1),
                    fixed=report(actual[same], guessed[same], 1),
                    fixedStableMAE=evaluate.score.mean(residual[i][same]),
                    fixedSwitchMAE=evaluate.score.mean(residual[j][same]),
                    lowerBound=evaluate.score.mean(np.abs(actual[match]) * 0.5),
                )
            )
        output[age] = rows
    return output


def score(path, out):
    from .transition_cattle import topology

    file = out / "fixed-quotes.npz"
    with np.load(file, allow_pickle=False) as inputs:
        b = dict(inputs)
    train = evaluate.Rolling(out, False)
    x = f.m.assemble(b["state"], b["request"])
    edges = topology(b)
    subsets = dict(pairs(b, edges))
    y = b["y"][:, :, :, IX]
    if not np.isfinite(y).all():
        raise ValueError("unavailable trade totals")
    units = t.units(b["opening"], b["scheduled"], (1, 2), False)
    forecasts = {}
    results = {}
    for stage in ("decision", "revisit"):
        fit = train.previous if stage == "decision" else train.sha
        for run in [*evaluate.jobs(), *evaluate.predict.paired(False)]:
            if run.kind == evaluate.predict.MEAN:
                a, h = [
                    forecasts[stage + "-" + f.Run(k, run.curriculum, run.seed).name]
                    for k in ("graph", "transformer")
                ]
                z = (a + h) * 0.5
            else:
                net = evaluate.predict.Frozen(path / "fits" / stage, run, fit)
                np.testing.assert_equal(net.scale, train.reference)
                z = net.score(x, edges)[:, :, :2, IX]
            for i, j, _, match in subsets.values():
                np.testing.assert_allclose(z[i[match]], z[j[match]], rtol=1e-5, atol=1e-5)
                z[j[match]] = z[i[match]]
            forecasts[stage + "-" + run.name] = z
            raw = (
                np.maximum(0, np.sinh(np.clip(z * train.reference[:2, IX], -30.0, 30.0)))
                * units[:, None, :, IX]
            )
            results[stage + "-" + run.name] = stats(y, raw, subsets)
    results["zero"] = stats(y, np.zeros_like(y), subsets)
    prior = b["previousTrade"][:, 0, None, None] * np.asarray([1, 2])
    detailed = {
        age: (i, j, same, match & (b["previousTrade"][i, 0] == b["previousTrade"][j, 0]))
        for age, (i, j, same, match) in subsets.items()
    }
    results["lastReceipt"] = stats(y, np.broadcast_to(prior, y.shape), detailed)
    artifact = out / "fixed-quote-forecasts.npz"
    np.savez_compressed(artifact, **forecasts)
    c.dump(
        out / "fixed-quote-scores.json.gz",
        dict(
            inputs=d.digest(file),
            predictions=d.digest(artifact),
            scale=train.reference[:2, IX].tolist(),
            fits=[train.previous, train.sha],
            results=results,
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--probe", type=Path)
    a.add_argument("--score", action="store_true")
    args = a.parse_args()
    f.setup()
    if args.score:
        score(args.path, args.out)
    elif args.probe:
        materialize(args.path, args.probe, args.out)
    else:
        a.error("pass --probe or --score")
