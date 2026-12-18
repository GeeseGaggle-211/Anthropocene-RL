"""Roll in with frozen policies, label unilateral alternatives, and replay the committed WEGO."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import dagger_data as d
from . import dagger_policies as a
from .transition_roll import canonical

c, m, p, r, t = d.c, d.m, d.p, d.r, d.t
SIGN = d.SIGN
VERSION = d.VERSION
SCRIPTS = "rotation"
SOURCES = (SCRIPTS, *(f"{k}-{s}" for s in d.f.SEEDS for k in d.KINDS))


ADDITIONAL = tuple(d.MIRROR + name for name in SOURCES[1:])


def sources(wave):
    return SOURCES + ADDITIONAL if wave in (2, 3) else SOURCES


def jobs(path, split):
    for key, record, addr, prior in c.starts(path):
        if prior in ("native", None) and d.partition(key) == split:
            yield key, record, addr, prior


def validate(source, wave, split):
    if split not in d.SPLITS or source not in sources(wave):
        raise ValueError("unregistered source")
    if split == "fit":
        if wave not in d.WAVES:
            raise ValueError("fit wave")
    elif source != SCRIPTS or wave != 0:
        raise ValueError("evaluation uses a fixed exogenous history")


def active(key, turn, players, focal, wave):
    if focal is not None:
        return [focal] if turn in (2, 4) and focal in players else []
    if turn not in (2, 3, 4, 5):
        return []
    return sorted(players, key=lambda i: a.rotation(key, f"owner/{wave}/{turn}/{i}", 2**63))[:4]


@dataclass
class Choice:
    names: list
    programs: list
    x: np.ndarray
    edge: np.ndarray
    hashes: list
    queries: int
    selected: int
    scores: list

    @property
    def chosen(self):
        return self.programs[self.selected]


def encode(client, root, owner, view, options):
    programs = list(options.values())
    bands, queries = c.f.estimates(programs, lambda plan: client.project(root, owner, plan))
    x, links = r.Public(view).encode(programs, bands)
    hashes = list(map(SIGN, programs))
    for j, key in enumerate(hashes):
        if not np.array_equal(x[j], x[hashes.index(key)]):
            raise ValueError("inconsistent encoding")
    return Choice(list(options), programs, x, links, hashes, queries, -1, [])


@torch.inference_mode()
def score(net, x, links):
    edges = m.batch_edges(links, x.shape[1]) if net.graph else None
    return net(torch.from_numpy(x), edges).numpy()


def elect(choices, predictor):
    if not choices:
        return
    rows = list(choices.values())
    x = np.stack([q.x for q in rows])
    features = m.assemble(x[:, 0, :, : r.STATIC], x[:, :, :, r.STATIC :])
    z = predictor(features, [m.local_edges(q.edge) for q in rows])
    if z.shape != x.shape[:2] or not np.isfinite(z).all():
        raise ValueError("invalid policy output")
    for q, values in zip(rows, z, strict=True):
        q.scores = values.tolist()
        q.selected = int(np.argmax(values))


def propose(
    client,
    root,
    views,
    predictor,
    key,
    group,
    wave,
    turn,
    origins,
    focal,
    index,
    query,
    fixed=False,
):
    """Complete all choices before any branch. Supplier action is never a model input."""
    orders, actors = {}, {}
    choices = {}
    for i, v in views.items():
        if focal is not None and origins[c.book.camp_id(v)] != focal:
            orders[i] = a.supplier(v, wave, turn, index, fixed)
            continue
        options = a.menu(v, group)
        if predictor is None:
            j = a.script(v, options, wave, key, turn)
            orders[i] = list(options.values())[j]
            actors[i] = j
            if i in query:
                q = encode(client, root, i, v, options)
                q.selected = j
                choices[i] = q
        else:
            choices[i] = encode(client, root, i, v, options)
    if predictor is not None:
        elect(choices, predictor)
        for i, q in choices.items():
            actors[i] = q.selected
            orders[i] = q.chosen
    if set(orders) != set(root.players) or set(query) - choices.keys():
        raise ValueError("incomplete joint or unobserved teacher query")
    return {i: orders[i] for i in root.players}, actors, {i: choices[i] for i in query}


def lineage(origins, row):
    updated = origins.copy()
    for parent, child, _ in row["children"]:
        if child in updated:
            raise ValueError("reused daughter")
        updated[child] = origins[parent]
    return updated


def second(views, origins, focal, wave, turn, index):
    return {
        i: a.supplier(v, wave, turn, index)
        if focal is not None and origins[c.book.camp_id(v)] != focal
        else p.continue_policy(v)
        for i, v in views.items()
    }


class Refusal(Exception):
    """Only a refusal at submission can be censored."""


class Submission:
    def __init__(self, client):
        self.client = client

    def step(self, *args, **options):
        try:
            return self.client.step(*args, **options)
        except c.DecisionError as exc:
            if str(exc) not in ("invalid_order", "invalid_hunter", "rejected"):
                raise
            raise Refusal(str(exc)) from exc

    def __getattr__(self, name):
        return getattr(self.client, name)


def attempt(client, root, orders, nonce, state, parents):
    try:
        return c.step(Submission(client), root, orders, nonce, state, parents), None
    except Refusal as exc:
        return None, str(exc)


def branch(client, snap, state, parents, orders, nonce, origins, market):
    root = client.restore(snap)
    log = []
    result, err = attempt(client, root, orders, nonce + "/1", state, parents)
    if result is not None:
        row, root, views, state, parents = result
        log.append(canonical(row))
        if root.players:
            requests = second(views, lineage(origins, row), *market)
            result, err = attempt(client, root, requests, nonce + "/2", state, parents)
            if result is not None:
                log.append(canonical(result[0]))
    return log, err


def sample(q, owner, key, i, info, start, opening, joint, paths):
    ys, years, signs, counts = [], [], [], []
    for path, _err in paths:
        y, clock = t.future(path, owner, start.days_per_year, False)
        ys.append(y)
        years.append(clock)
        signs.append(SIGN(path))
        counts.append(len(path))
    first = paths[q.selected][0]
    if first and first[0]["requests"] != joint:
        raise ValueError("label for a different joint")
    return dict(
        key=key,
        world=info["name"],
        owner=owner,
        step=i,
        turn=start.turn,
        date=start.days / start.days_per_year,
        scheduled=start.turn_days / start.days_per_year,
        opening=t.previous(opening),
        group=info["group"],
        selected=q.selected,
        queries=q.queries,
        scores=q.scores,
        names=q.names,
        hashes=q.hashes,
        joint=joint,
        labels=signs,
        length=counts,
        state=q.x[0, :, : r.STATIC],
        request=q.x[:, :, r.STATIC :],
        y=np.stack(ys),
        years=np.stack(years),
        edge=q.edge,
    )


def query_all(client, root, state, parents, orders, nonce, origins, market, choices, context):
    """One snapshot per boundary. Share the exact original two-step path across queried players."""
    rows, events = [], []
    joint = SIGN(orders)
    snap = client.capture(root)
    try:
        base = branch(client, snap, state, parents, orders, nonce + "/chosen", origins, market)
        if base[1]:
            events.append(dict(owner=None, slot=None, success=len(base[0]), reason=base[1]))
        for owner, q in choices.items():
            if SIGN(orders[owner]) != q.hashes[q.selected]:
                raise ValueError("changed chosen order")
            cache = {q.hashes[q.selected]: base}
            for j, (h, program) in enumerate(zip(q.hashes, q.programs, strict=True)):
                if h in cache:
                    continue
                substitute = orders | {owner: program}
                log, err = branch(
                    client,
                    snap,
                    state,
                    parents,
                    substitute,
                    f"{nonce}/{owner}/{j}",
                    origins,
                    market,
                )
                if err:
                    events.append(dict(owner=owner, slot=j, success=len(log), reason=err))
                cache[h] = (log, err)
            rows.append(
                sample(q, owner, *context, root, state[owner], joint, [cache[h] for h in q.hashes])
            )
        if SIGN(orders) != joint:
            raise ValueError("changed original joint")
        restored = client.restore(snap)
        result, err = attempt(client, restored, orders, nonce + "/commit", state, parents)
        if (result is None and (base[0] or base[1] != err)) or (
            result is not None and (not base[0] or canonical(result[0]) != base[0][0])
        ):
            raise ValueError("chosen WEGO replay mismatch")
        return rows, events, result, err
    finally:
        client.drop(snap)


def collect(client, job, wave, predictor, *, feedback=False, extend=None):
    key, info, addr, prior = job
    focal = info["focal"]
    root, initial = c.load_save(client, info, addr, prior)
    views = {i: client.observe(root, i) for i in root.players}
    origins = c.book.founders(views)
    visits, history = [], []
    for turn in range(1, 6 if focal is None else 5):
        if not root.players:
            break
        # Each current decision maker, including an older daughter, starts a new estimand.
        parents = c.book.founders(views)
        state = c.book.state(views, parents)
        owners = active(key, turn, root.players, focal, wave)
        if feedback:
            if wave or predictor is None:
                raise ValueError("unexpected feedback controller")
            owners = owners[:2]
        group = a.block(key, wave, turn)
        orders, actors, choices = propose(
            client,
            root,
            views,
            predictor,
            key,
            group,
            wave,
            turn,
            origins,
            focal,
            info["index"],
            owners,
        )
        if extend is not None:
            if predictor is not None or wave or d.partition(key) != "dev":
                raise ValueError("expansion only on scripted development visits")
            choices = {i: extend(client, root, i, views[i], q) for i, q in choices.items()}
        nonce = f"agg/{key}/{wave}/{turn}"
        record = dict(
            turn=turn, group=group, actors=actors, owners=owners, joint=SIGN(orders), events=[]
        )
        if owners:
            rows, events, result, err = query_all(
                client,
                root,
                state,
                parents,
                orders,
                nonce,
                origins,
                (focal, wave, turn + 1, info["index"]),
                choices,
                (key, turn, dict(name=info["name"], group=group)),
            )
            visits.extend(rows)
            record["events"] = events
        else:
            result, err = attempt(client, root, orders, nonce, state, parents)
        history.append(record)
        record["error"] = err
        if result is None:
            break
        row, root, views, *_ = result
        record.update(
            log=SIGN(canonical(row)),
            audit=row["audit"],
            children=row["children"],
            duration=row["duration"],
            after=row["after"],
        )
        if feedback:
            record["checkpoint"] = client.save(root).native.split(":")[2]
        origins = lineage(origins, row)
    return dict(key=key, initial=initial, log=history, rows=len(visits)), visits
