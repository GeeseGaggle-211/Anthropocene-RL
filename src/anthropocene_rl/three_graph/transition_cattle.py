"""A controlled cattle exchange opportunity with independent sale, bid and draft requests."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np

from . import transition_refresh as refresh

f = refresh.f
t = f.t
d = f.data
c = d.c
w = c.w
p = c.p
OPTIONS = ("hold", "low", "buy", "sell", "traction", "buy-draft", "sell-draft")


def policy(view, option):
    if option not in (*OPTIONS, "peer"):
        raise ValueError("unknown cattle terms")
    role = option == "peer"
    request = p.choose(view, p.base(view), "supplier" if role else "hold", 0.1)
    result = copy.deepcopy(request)
    if len(result["plans"]) != 1 or not any(
        x.family == "livestock" and view.entities[x.target].concept == "cattle"
        for x in view.candidates
    ):
        raise ValueError("no public cattle option")
    trade = result["plans"][0]["Intent"]["Livestock"]
    trade.update(
        Species="cattle",
        Automatic=False,
        TargetAnimals=25 if role else 80,
        Buy=option in ("low", "buy", "buy-draft", "peer"),
        Sell=option in ("sell", "sell-draft", "peer"),
        UseTraction=option in ("traction", "buy-draft", "sell-draft"),
        MinimumFoodPerAnimal=165 if role else 155,
        MaximumFoodPerAnimal=195 if role else 45 if option == "low" else 205,
        MaximumSalePercent=25 if role else 30,
    )
    return result


def capture(path, client, entry):
    key, initial, *_ = entry
    owner = initial["focal"]
    root, signature = c.load_save(client, initial, None, None)
    if len(root.players) != 2 or owner not in root.players:
        raise ValueError("town pair expected")
    who = next(i for i in root.players if i != owner)
    pairs = {}
    raw, actor = c.fetch(client, root, owner)
    other = client.observe(root, who)
    views = {owner: actor, who: other}
    orders = {k: policy(actor, k) for k in OPTIONS}
    peer = policy(other, "peer")
    pairs[owner] = orders
    pairs[who] = {k: peer for k in OPTIONS}
    estimates, n = c.f.estimates(
        list(orders.values()), lambda plan: client.project(root, owner, plan)
    )
    public = {
        owner: dict(
            observation=raw,
            orders=orders,
            outlook=dict(zip(OPTIONS, estimates, strict=True)),
            queries=n,
        )
    }
    parents = c.book.founders(views)
    base = dict(
        key=key,
        year=root.days_per_year,
        start=root.days,
        turn=root.turn,
        scheduled=root.turn_days,
        checkpoint=signature,
        founders=parents,
        state=c.book.state(views, parents),
        labels={owner: {k: k for k in OPTIONS}},
    )
    config = w.pc.signature(dict(base=base, public=public, orders=pairs))
    snap = client.capture(root)
    trials = {}
    for k in OPTIONS:
        trial = c.rollout(
            client, client.restore(snap), views, pairs, key + "/cattle", k, owner, False
        )
        trials[k] = dict(**trial, config=config)
    client.drop(snap)
    c.dump(
        path / "cattle" / (key + ".json.gz"),
        dict(base=dict(**base, config=config, public=public), peer={who: peer}, trials=trials),
    )


def unpack(path, entry):
    key, initial, *_ = entry
    owner = str(initial["focal"])
    x = c.read(path / "cattle" / (key + ".json.gz"))
    other = next(iter(x["peer"]))
    base = x["base"]
    if base["checkpoint"] != initial["checkpoint"].split(":")[2] or base["key"] != key:
        raise ValueError("wrong livestock opening")
    observations, signatures = d.fields(base, OPTIONS, {int(other): x["peer"][other]})
    details = observations[owner]
    traces = []
    audit = {}
    for slot in OPTIONS:
        trial = x["trials"][slot]
        d.confirm(base, trial, signatures[slot])
        for step in trial["log"]:
            here, there = (step["state"][i] for i in (owner, other))
            if here.get("animalsTraded", 0) != there.get("animalsTraded", 0):
                raise ValueError("unbalanced delivery receipts")
        traces.append(t.future(trial["log"], owner, base["year"], False))
        audit[slot] = d.trace(trial, base["year"])
    state = details["x"]
    y, years = (np.stack(k) for k in zip(*traces, strict=True))
    group = dict(
        key=key,
        world=initial["name"],
        owner=int(owner),
        switched=False,
        opening=t.previous(base["state"][owner]),
        scheduled=base["scheduled"] / base["year"],
        date=base["start"] / base["year"],
        branch=np.arange(len(OPTIONS)),
        hashes=np.array([bytes.fromhex(z) for z in details["hashes"]], dtype="S32"),
        edges=details["edge"],
        state=state[0, :, : f.r.STATIC],
        request=state[:, :, f.r.STATIC :],
        y=y,
        years=years,
    )
    # OpportunityWorld starts the other town with one cattle herd. A peer that
    # already meets its target need not buy. Do not encode these private counts.
    peer_start = base["state"][other].get("herd", 0)
    by_option = [x["trials"][slot]["log"][0]["state"][other].get("herd", 0) for slot in OPTIONS]
    for name in ("animalsTraded", "traction"):
        np.testing.assert_allclose(
            y[:, 0, t.INDEX[name]], y[0, 0, t.INDEX[name]], atol=1e-10, rtol=1e-10
        )
    return group, dict(
        key=key, config=base["config"], report=audit, peerStart=peer_start, peerAfterFirst=by_option
    )


def collect(path, out, probe, inspection):
    groups = []
    audits = []
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for entry in c.starts(path, "towns"):
            if (entry[1]["seed"] == c.visits.HELD) != inspection:
                continue
            key = entry[0]
            if not (path / "cattle" / (key + ".json.gz")).exists():
                capture(path, client, entry)
            example, account = unpack(path, entry)
            groups.append(example)
            audits.append(account)
            if len(groups) % 6 == 0:
                print(key, len(groups), flush=True)
    raw = d.arrays(groups, inspection, False)
    raw["names"] = np.array(OPTIONS)
    stem = "cattle-" + ("inspection" if inspection else "fit")
    file = out / (stem + ".npz")
    np.savez_compressed(file, **raw)
    c.dump(out / (stem + ".json.gz"), dict(sha256=d.digest(file), openings=audits))
    print(stem, len(groups), file.stat().st_size, flush=True)


def load(out, inspection):
    stem = "cattle-" + ("inspection" if inspection else "fit")
    file = out / (stem + ".npz")
    sha = d.digest(file)
    if sha != c.read(out / (stem + ".json.gz"))["sha256"]:
        raise ValueError("changed cattle data")
    with np.load(file, allow_pickle=False) as inputs:
        data = dict(inputs)
    if (
        tuple(data["names"]) != OPTIONS
        or tuple(data["targets"]) != t.TARGETS
        or bool(data["inspection"]) != inspection
    ):
        raise ValueError("unmatched cattle panel")
    return data, sha


def topology(b):
    return [
        f.m.local_edges(b["edges"][i:j])
        for i, j in zip(b["offset"][:-1], b["offset"][1:], strict=True)
    ]


class Enriched(f.Panel):
    def __init__(self, out):
        super().__init__(out, False, False)
        self.reference = t.standardizer(self.deltas())
        self.previous = self.sha
        self.original = self.n
        x, digest = load(out, False)
        b = self.data
        indices = np.flatnonzero(self.town)
        if len(indices) != 72 or not np.array_equal(x["key"], b["key"][indices]):
            raise ValueError("changed populations")
        np.testing.assert_equal(x["state"], b["state"][indices])
        self.edges.extend(topology(x))
        b["offset"] = np.concatenate((b["offset"], len(b["edges"]) + x["offset"][1:]))
        b["edges"] = np.concatenate((b["edges"], x["edges"]))
        slots = f.Panel.slots(self, "varied")
        for k in ("request", "hashes", "branch", "y", "years"):
            b[k] = np.concatenate((b[k][:, slots], x[k]))
        for k in ("key", "world", "owner", "switched", "opening", "scheduled", "date", "state"):
            b[k] = np.concatenate((b[k], x[k]))
        self.n = len(b["key"])
        self.town = np.concatenate([self.town, np.ones(72, dtype=bool)])
        self.units = t.units(b["opening"], b["scheduled"], self.horizons, False)
        self.sha = w.pc.signature([self.previous, digest, "half-cattle-v1"])
        self.names = tuple(f.data.TREATMENTS["varied"])

    def slots(self, curriculum):
        if curriculum != "varied":
            raise ValueError("only the fixed varied treatment is extended")
        # Slots 1-6 have different meanings in each menu. No slot label is an input.
        return list(range(len(OPTIONS)))

    def supervision(self, curriculum):
        self.slots(curriculum)
        return (self.deltas() / self.reference).astype(np.float32), self.reference


def jobs():
    return [run for run in refresh.jobs() if run.curriculum == "varied"]


def train(path, out, part, parts):
    panel = Enriched(out)
    for run in jobs()[part::parts]:
        fit = f.fit if run.kind in f.m.ARCHES else refresh.ctl.fit
        fit(panel, path / "fits" / "cattle", run)


def events(raw, predicted, k):
    ix = t.INDEX[k]
    y = raw[:, :, ix]
    actual = predicted[:, :, ix]
    valid = np.isfinite(y)
    limit = 0.5 if k == "animalsTraded" else 1e-7
    active = valid & (y >= limit)
    called = actual >= limit
    quiet = valid & ~active
    return dict(
        valid=int(valid.sum()),
        active=int(active.sum()),
        detected=int((called & active).sum()),
        false=int((called & quiet).sum()),
        mae=refresh.score.mean(np.abs(y - actual)),
        positiveMae=refresh.score.mean(np.abs(y - actual)[active]),
        zeroMae=refresh.score.mean(np.abs(y - actual)[quiet]),
        mean=refresh.score.mean(y),
        prediction=refresh.score.mean(actual[valid]),
        byAction=[int(arr.sum()) for arr in active.T],
        detectedByAction=(called & active).sum(0).tolist(),
        falseByAction=(called & quiet).sum(0).tolist(),
        actionMeans=[refresh.score.mean(q) for q in actual.T],
    )


def evaluate(path, out):
    panel = Enriched(out)
    x, digest = load(out, True)
    scale = panel.reference
    units = t.units(x["opening"], x["scheduled"], x["horizons"], False)
    raw = x["y"]
    actual = t.changes(raw, x["opening"], units) / scale
    proposal = f.m.assemble(x["state"], x["request"])
    links = topology(x)
    maps = f.Panel(out, False, True)
    mask = ~maps.town
    targets = maps.deltas() / scale
    scores = {}
    metadata = {}
    numbers = {}
    for label in ("decision", "cattle"):
        entries = {}
        members = {}
        means = [run for run in refresh.predict.paired(False) if run.curriculum == "varied"]
        for run in [*jobs(), *means]:
            if run.kind == refresh.predict.MEAN:
                a, b = (members[(k, run.seed)] for k in ("graph", "transformer"))
                z, transfer = ((x + y) * 0.5 for x, y in zip(a, b, strict=True))
            else:
                model = refresh.predict.Frozen(
                    path / "fits" / label, run, panel.sha if label == "cattle" else panel.previous
                )
                if label == "cattle":
                    metadata[run.name] = model.meta
                np.testing.assert_equal(model.scale, scale)
                z = model.score(proposal, links)
                if label == "cattle":
                    transfer = refresh.predict.batch(model, maps)[mask]
                else:
                    with np.load(
                        path / "predictions" / "decision" / (run.name + ".npz"), allow_pickle=False
                    ) as archive:
                        if (
                            archive["fit"] != model.meta["sha256"]
                            or archive["inspection"] != maps.sha
                        ):
                            raise ValueError("unpaired map outcomes")
                        transfer = archive["z"][mask]
                if run.kind in ("graph", "transformer"):
                    members[run.kind, run.seed] = z, transfer
            native = t.invert(z, x["opening"], units, scale)
            numbers[label + "-" + run.name] = z
            table = []
            for j in range(len(x["horizons"])):
                y = raw[:, :, j]
                prediction = native[:, :, j]
                entry = refresh.score.stats(actual[:, :, j], z[:, :, j], y, prediction)
                for name in ("animalsTraded", "traction"):
                    entry[name] = events(y, prediction, name)
                    ix = t.INDEX[name]
                    entry[name]["effect"] = refresh.score.detailed_effect(
                        refresh.score.diff(y[:, :, ix]),
                        refresh.score.diff(prediction[:, :, ix]),
                        1.0 if name == "animalsTraded" else 1e-7,
                    )
                entry["mapState"] = refresh.score.mean(
                    np.abs(targets[mask, :, j] - transfer[:, :, j])
                )
                entry["mapEffect"] = refresh.score.mean(
                    np.abs(
                        refresh.score.diff(targets[mask, :, j])
                        - refresh.score.diff(transfer[:, :, j])
                    )
                )
                table.append(entry)
            entries[run.name] = table
        scores[label] = entries
    archive = out / "cattle-forecasts.npz"
    np.savez_compressed(archive, **numbers)
    c.dump(
        out / "cattle-scores.json.gz",
        dict(
            sha256=d.digest(archive),
            fit=panel.sha,
            inspection=digest,
            actions=OPTIONS,
            results=scores,
            metadata=metadata,
            scale=scale.tolist(),
        ),
    )
    print(len(numbers), "controlled livestock forecasts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--mode", choices=("collect", "train", "score"), required=True)
    parser.add_argument("--inspection", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    f.setup()
    d.calendar.check_code()
    if args.mode == "collect":
        if args.probe is None:
            parser.error("provide TransitionProbe for native collection")
        collect(args.path, args.out, args.probe, args.inspection)
    elif args.mode == "train":
        train(args.path, args.out, args.part, args.parts)
    else:
        evaluate(args.path, args.out)
