"""Direct vs ranked orders in the union of procedural and specialized economies."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import anchored_report as old
from . import opportunity_report as r
from . import union_probe as m
from .landscape_report import checksum

PRIMARY = ("first_people", "first_food", "people", "non_slaughter", "trades", "innovation", "sites")
J = old.J
TOP = [J[k] for k in PRIMARY]


def coverage(items):
    rows = Counter()
    executed = Counter()
    outcome = Counter()
    active = Counter()
    programs = 0
    for q, raw in items:
        programs += len(q.y)
        rows.update(q.counts)
        for request in raw["execution"]:
            executed.update(request)
        for label in raw.get("outcomes", [])[1:]:
            outcome.update(label)
            active.update(k for k, v in label.items() if v > 1e-7)
    return dict(
        programs=programs,
        public_and_requested=dict(rows),
        execution=dict(executed),
        totals=dict(outcome),
        positive=dict(active),
    )


def inspect(path, methods=m.METHODS, source=None):
    rows, meta, policies, outcomes, side, details = [], [], [], [], [], []
    records = {}
    for shape in m.INSPECT:
        prior = list(m.panel(source or path, shape))
        direct = list(m.panel(path, shape, direct=True))
        records[shape] = dict(explore=coverage(prior), fresh=coverage(direct))
        for (q, menu), (x, chosen) in zip(prior, direct, strict=True):
            if (
                q.view != x.view
                or menu["native"] != chosen["native"]
                or menu["view_hash"] != chosen["view_hash"]
            ):
                raise ValueError("unequal native state")
            traces = chosen["traces"]
            n = menu["native"]["initial"]
            indices = [traces[k]["index"] for k in methods]
            if set(indices) != set(range(len(x.y))) or set(traces) != set(methods):
                raise ValueError("incomplete alternatives")
            if not all(t["draws"] >= 0 and np.isfinite(t["logp"]) for t in traces.values()):
                raise ValueError("invalid sampled likelihood")
            before = m.p.c.staff(q.view)
            existing = {
                m.p.c.pc.signature(k): v
                for k, v in zip(menu["requests"], menu["labels"], strict=True)
            }
            for action, y in zip(chosen["requests"], chosen["labels"], strict=True):
                known = existing.get(m.p.c.pc.signature(action))
                if known is not None and known != y:
                    raise ValueError("same request with different result")
                side.append(old.behavior(q.view, before, action, n))
            rows.append(q)
            meta.append(
                (
                    shape,
                    menu.get("panel", shape),
                    q.t,
                    menu["owner"],
                    n,
                    len(x.y),
                    menu.get("offered", ""),
                    menu.get("species", ""),
                )
            )
            policies.append(indices)
            outcomes.append(x.y.numpy())
            details.append([[traces[k]["logp"], traces[k]["draws"]] for k in methods])
    keys = ("panel", "regime", "time", "owner", "population", "counts", "offered", "species")
    data = {k: np.array(v) for k, v in zip(keys, zip(*meta, strict=True), strict=True)}
    data.update(
        # Model registries can be ordered mappings. Persist the same ordered
        # keys used to read traces, never a scalar array of a Python dict.
        methods=np.asarray(tuple(methods)),
        fields=np.array(m.p.ld.FIELDS),
        side=np.array(old.SIDE),
        primary=np.array(PRIMARY),
        native=torch.stack([x.native for x in rows]).numpy(),
        truth=torch.cat([x.y for x in rows]).numpy(),
        sizes=np.array([len(x.y) for x in rows]),
        indices=np.array(policies, dtype=np.int16).T,
        outputs=np.concatenate(outcomes),
        behavior=np.array(side),
        traces=np.array(details),
    )
    return rows, data, records


@torch.inference_mode()
def predict(path, course, rows):
    samples, spec, _ = m.setup(path, course)
    names = {}
    net = m.load_models(path, course, spec)
    reg = m.p.d.Registry(spec["names"])
    batch = [b for b, _ in m.p.ld.batches(rows, reg, spec["columns"], spec["acts"])]
    controls = old.Controls([(b, y) for b, y, _, _ in samples], spec)
    for kind, z in controls.predict(batch).items():
        names[course + "_" + kind] = z[:, TOP]
    for tag, actor in net.items():
        results = [actor.predict(b) for b in batch]
        for j, label in enumerate(("absolute", "cost")):
            names[course + "_" + tag[:-9] + "_" + label + "_" + tag[-2:]] = torch.cat(
                [v[j][:, TOP] for v in results]
            )
    support = {}
    for tag, subset in (("towns", rows[: m.u.COUNT[83]]), ("maps", rows[m.u.COUNT[83] :])):
        known = set(spec["names"])
        registry = m.p.d.Registry.fit(x.view for x in subset)
        missing = sorted(set(registry.names) - known)
        columns = sorted(set().union(*(x.public for x in subset)) - set(spec["columns"]))
        actions = sorted(set().union(*(a for x in subset for a in x.flat)) - set(spec["acts"]))
        support[tag] = dict(semantics=missing, states=columns, actions=actions)
    profile = Counter(m.p.c.PROFILES[t.profile] for _, _, _, teachers in samples for t in teachers)
    log = {}
    for tag in m.LEARNED:
        model, saved = m.p.restore(m.folder(path, course), tag)
        log[tag] = dict(
            history=saved["history"], parameters=sum(q.numel() for q in model.parameters())
        )
    return names, dict(
        training=log,
        teachers=dict(profile),
        support=support,
        openings=sum(profile.values()),
        programs=len(controls.y),
        semantics=len(spec["names"]),
    )


def validate(data):
    n = len(data["panel"])
    counts = data["counts"]
    sizes = data["sizes"]
    mcount = len(m.METHODS)
    scorers = list(data["scorers"])
    if (
        list(data["methods"]) != list(m.METHODS)
        or tuple(data["fields"]) != m.p.ld.FIELDS
        or list(data["side"]) != old.SIDE
        or tuple(data["primary"]) != PRIMARY
        or not len(scorers) == len(set(scorers))
        or data["indices"].shape != (mcount, n)
        or data["outputs"].shape != (counts.sum(), len(J))
        or data["behavior"].shape != (counts.sum(), len(old.SIDE))
        or data["native"].shape != (n, len(J))
        or data["truth"].shape != (sizes.sum(), len(J))
        or data["traces"].shape != (n, mcount, 2)
        or data["forecast"].shape != (len(scorers), sizes.sum(), len(PRIMARY))
        or not np.all(data["population"] > 0)
        or np.any(counts < 1)
        or np.any(sizes < 1)
        or (data["traces"][..., 1] < 0).any()
        or not all(
            np.isfinite(data[k]).all()
            for k in ("forecast", "outputs", "truth", "behavior", "native", "traces")
        )
    ):
        raise ValueError("invalid union")
    for j, count in enumerate(counts):
        if set(data["indices"][:, j]) != set(range(count)):
            raise ValueError("bad selected program")
    tuples = set(zip(data["panel"], data["time"], data["owner"], strict=True))
    if len(tuples) != n:
        raise ValueError("repeated decision")


def split(data):
    parts = {"all": np.ones(len(data["panel"]), bool)}
    parts["maps"] = data["panel"] != m.u.TOWN
    for shape in m.INSPECT:
        parts[shape] = data["panel"] == shape
    for label in np.unique(data["regime"]):
        parts[str(label)] = data["regime"] == label
    parts["mixed_herds"] = np.char.find(data["species"], "+") >= 0
    return {k: q for k, q in parts.items() if q.any()}


def tables(data):
    validate(data)
    sampled = data["outputs"].astype(float)
    actual = data["indices"] + data["counts"].cumsum() - data["counts"]
    draws = np.concatenate([sampled, data["behavior"]], 1)[actual]
    y = data["truth"].astype(float)
    forecasts = data["forecast"].astype(float)
    sizes = data["sizes"]
    starts = sizes.cumsum() - sizes
    uniform = np.add.reduceat(y, starts, axis=0) / sizes[:, None]
    top = np.maximum.reduceat(y[:, TOP], starts, axis=0)
    preferred = old.select(y, forecasts[:, :, :2], sizes)
    teacher = old.select(y, y[None, :, TOP[:2]], sizes)[0]
    # Score every physical quantity using its own forecast, once per
    # opening. Restrict the lexicographic tie break to the teacher test.
    regrets = []
    errors = []
    for j, field in enumerate(TOP):
        pred = forecasts[:, :, j]
        picked = []
        err = []
        for z, q in zip(
            np.split(pred, starts[1:], 1), np.split(y[:, field], starts[1:]), strict=True
        ):
            tie = z == z.max(1, keepdims=True)
            picked.append((tie @ q) / tie.sum(1))
            d = z - q
            err.append(np.abs(d - d.mean(1, keepdims=True)).mean(1))
        regrets.append(top[:, j] - np.stack(picked, 1))
        errors.append(np.stack(err, 1))
    ranks = np.concatenate((preferred, np.stack(regrets, -1), np.stack(errors, -1)), axis=2)
    menu_keys = [*J, *("regret_" + k for k in PRIMARY), *("centered_mae_" + k for k in PRIMARY)]

    def reduce(x, mask, names, columns, weighted=False):
        weights = data["population"][mask] if weighted else None
        source = dict(zip(names, x[:, mask], strict=True))
        z = old.summarize(source, weights, columns)
        return z

    direct_keys = [*J, *old.SIDE]
    parts = {}
    for k, keep in split(data).items():

        def means(a, keep=keep):
            return dict(zip(J, a[keep].mean(0).round(7).tolist(), strict=True))

        native = data["native"].astype(float)
        parts[k] = dict(
            count=int(keep.sum()),
            initial=int(data["population"][keep].sum()),
            unique=int(data["counts"][keep].sum()),
            native=means(native),
            uniform=means(uniform),
            teacher=means(teacher),
            available=dict(zip(PRIMARY, top[keep].mean(0).round(7).tolist(), strict=True)),
            active=dict(
                zip(
                    PRIMARY,
                    ((top[keep] - uniform[keep][:, TOP]) > 1e-6).sum(0).tolist(),
                    strict=True,
                )
            ),
            native_above=int(
                ((native[keep, J["first_people"]] - teacher[keep, J["first_people"]]) > 1e-6).sum()
            ),
            direct=reduce(draws, keep, data["methods"], direct_keys),
            ranked=reduce(ranks, keep, data["scorers"], menu_keys),
        )
        if k in ("maps", m.u.TOWN):
            parts[k]["weighted_direct"] = reduce(draws, keep, data["methods"], direct_keys, True)
            parts[k]["individual_direct"] = old.summarize(
                dict(zip(data["methods"], draws[:, keep], strict=True)),
                None,
                direct_keys,
                paired=False,
            )
            parts[k]["individual_ranked"] = old.summarize(
                dict(zip(data["scorers"], ranks[:, keep], strict=True)),
                None,
                menu_keys,
                paired=False,
            )
    return parts


def run(path, out):
    rows, data, executed = inspect(path)
    estimates, train = {}, {}
    for course in m.CURRICULA:
        scores, stats = predict(path, course, rows)
        estimates.update(scores)
        train[course] = stats
        print(course, stats["openings"], flush=True)
    data.update(
        scorers=np.array(list(estimates)), forecast=torch.stack(list(estimates.values())).numpy()
    )
    fit = {str(seed): coverage(list(m.u.towns(path, seed))) for seed in m.p.d.TRAINING}
    paths = [
        *path.glob("menu-*.gz"),
        *path.glob("direct-*.gz"),
        *folder_maps(path).glob("menu-*.gz"),
    ]
    doc = dict(
        tables=tables(data),
        training=train,
        inspection=executed,
        towns=fit,
        sha256={str(q.relative_to(path.parent)): checksum(q) for q in sorted(paths)},
    )
    with (out / "union.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    r.write(out / "union.json", doc)


def folder_maps(path):
    return m.folder(path, "maps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
