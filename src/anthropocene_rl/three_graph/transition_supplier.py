"""Predeclared two-way supplier histories. All actions use the ordinary public contract."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import transition_quotes as fixed

d, t, f, visit = fixed.d, fixed.t, fixed.f, fixed.visit
c, p, w = d.c, d.p, d.w
GRIDS = ((0.42, 6.0), (0.66, 1.93))
EXTRA = tuple("fixed-" + k for k in fixed.NAMES)
FIT = d.TREATMENTS["varied"]
HELD = (*p.HELD, *EXTRA)
AGE = 3
ITEMS = f.r.ITEMS
CHANNELS = slice(21, 24)


def schedules(inspection):
    for grid in range(2 if inspection else 1):
        for start in (0, 1):
            for current in (0, 1):
                yield grid, start, current, False
                if inspection and current != start:
                    yield grid, start, current, True


def jobs(path, inspection):
    entries = [
        entry
        for entry in c.starts(path, "towns")
        if (entry[1]["seed"] == c.visits.HELD) == inspection
    ]
    if len(entries) != (36 if inspection else 72):
        raise ValueError("different supplier population")
    return entries


def filename(path, key, config):
    return path / "suppliers" / key / ("".join(str(int(x)) for x in config) + ".json.gz")


def exposure(view):
    """Per-item imports, exports and participations. No global trade records."""
    values = np.zeros((len(ITEMS), 3))
    for entry in view.entities.values():
        if entry.kind != p.K.FLOW or entry.concept != "trade":
            continue
        fields = {x.name: x for x in entry.fields}
        role = fields["requester"]
        if entry.provenance != "receipt" or role.unit != "bool" or role.value not in (0, 1):
            raise ValueError("invalid public trade receipt")
        sides = ("want", "give") if role.value else ("give", "want")
        for channel, side in enumerate(sides):
            quantity = fields[side]
            if not quantity.unit.startswith("trade.") or quantity.value < 0:
                raise ValueError("unexpected trade quantity")
            i = ITEMS.index(quantity.unit.removeprefix("trade."))
            values[i, channel] += quantity.value
            values[i, 2] += 1
    return values


def typed(state, receipt):
    if receipt.shape != (*state.shape[:-2], len(ITEMS), 3) or not np.isfinite(receipt).all():
        raise ValueError("invalid history")
    copy = state.copy()
    items = [f.r.IX[k] for k in ITEMS]
    if copy[..., items, CHANNELS].any():
        raise ValueError("occupied input fields")
    copy[..., items, CHANNELS] = np.arcsinh(receipt)
    return copy


def supplier(view, price):
    plan, stock = p.base(view)
    p.quotes(plan, stock, price)
    return plan


def prefix(path, client, job, config):
    key, initial, addr, arm = job
    grid, a, b, _ = config
    prices = GRIDS[grid]
    owner = initial["focal"]
    style = visit.HISTORIES[initial["index"] % len(visit.HISTORIES)]
    root, signature = c.load_save(client, initial, addr, arm)
    old = c.read(path / "matched" / key / "base.json.gz")
    if signature != old["checkpoint"]:
        raise ValueError("different town opening")
    views = {i: client.observe(root, i) for i in root.players}
    parents = c.book.founders(views)
    previous = c.book.state(views, parents)
    history = []
    for j in range(AGE):
        orders = {
            i: supplier(v, prices[a if j == 0 else b])
            if i != owner
            else p.menu(v, [style])[style]
            if not j
            else p.continue_policy(v)
            for i, v in views.items()
        }
        row, root, views, previous, parents = c.step(
            client, root, orders, f"{key}/supplier/{grid}/{a}/{b}/{j}", previous, parents
        )
        history.append(row)
        if owner not in views or len(views) != 2:
            raise ValueError("changed supplier population during warmup")
    if not grid and not a and (not b or initial["seed"] == c.visits.HELD):
        archive = visit.history(path, job, bool(b))[1]
        if w.pc.signature(history) != w.pc.signature(archive["log"][:AGE]):
            raise ValueError("historical order mismatch")
    return root, views, old, history


def branch(client, root, views, owner, first, price, nonce):
    parents = c.book.founders(views)
    before = c.book.state(views, parents)
    traces = []
    for j in range(max(c.HORIZONS)):
        if not root.players:
            break
        orders = (
            first
            if not j
            else {
                i: p.continue_policy(v)
                if parents[c.book.camp_id(v)] == owner
                else supplier(v, price)
                for i, v in views.items()
            }
        )
        try:
            row, root, views, before, parents = c.step(
                client, root, orders, f"{nonce}/{j}", before, parents
            )
        except c.DecisionError as exc:
            return dict(
                log=traces, error=dict(at=j + 1, message=str(exc), requests=w.pc.signature(orders))
            )
        traces.append(row)
    return dict(log=traces, error=None)


def collect(path, client, job, config):
    key, initial, *_ = job
    inspection = initial["seed"] == c.visits.HELD
    if config not in schedules(inspection):
        raise ValueError("unscheduled intervention")
    grid, a, b, back = config
    price = GRIDS[grid][a if back else b]
    owner = initial["focal"]
    root, views, old, history = prefix(path, client, job, config)
    peer = next(i for i in views if i != owner)
    other = supplier(views[peer], price)
    observation, view = c.fetch(client, root, owner)
    recent = exposure(view)
    ledger = history[-1]["state"][owner]
    np.testing.assert_allclose(
        recent[ITEMS.index("Food"), :2], [ledger.get(k, 0) for k in ("foodIn", "foodOut")]
    )
    np.testing.assert_equal(recent[:, 2].sum(), 2 * ledger.get("trades", 0))
    proposals = p.menu(view, p.HELD if inspection else FIT)
    if inspection:
        frozen = fixed.orders(view, old["public"][str(owner)]["orders"])
        proposals.update({"fixed-" + k: v for k, v in frozen.items()})
    if tuple(proposals) != (HELD if inspection else FIT):
        raise ValueError("unknown buyer menu")
    forecasts, queries = c.f.estimates(
        list(proposals.values()), lambda order: client.project(root, owner, order)
    )
    previous = c.book.state(views, c.book.founders(views))
    snap = client.capture(root)
    try:
        traces = {
            name: branch(
                client,
                client.restore(snap),
                views,
                owner,
                {owner: action, peer: other},
                price,
                f"{key}/{config}/trade/{name}",
            )
            for name, action in proposals.items()
        }
    finally:
        client.drop(snap)
    return dict(
        key=key,
        config=config,
        checkpoint=old["checkpoint"],
        owner=owner,
        peer=peer,
        price=price,
        history=w.pc.signature(history),
        observation=observation,
        orders=proposals,
        other=other,
        previews=forecasts,
        queries=queries,
        initial=previous[owner],
        year=root.days_per_year,
        scheduled=root.turn_days,
        turn=root.turn,
        start=root.days,
        traces=traces,
    )


def run(path, probe, inspection, part, parts):
    d.calendar.check_code()
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for job in jobs(path, inspection)[part::parts]:
            for config in schedules(inspection):
                file = filename(path, job[0], config)
                if file.exists():
                    continue
                when = time.monotonic()
                entry = collect(path, client, job, config)
                c.dump(file, entry)
                errors = [(k, x["error"]["at"]) for k, x in entry["traces"].items() if x["error"]]
                print(job[0], config, errors, round(time.monotonic() - when, 1), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--probe", type=Path, required=True)
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    a.add_argument("--inspection", action="store_true")
    args = a.parse_args()
    if not 0 <= args.part < args.parts:
        a.error("invalid partition")
    run(args.path, args.probe, args.inspection, args.part, args.parts)
