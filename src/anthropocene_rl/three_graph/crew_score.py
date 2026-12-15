"""Forecast transfer effects before publication and after fixing the remaining instructions."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import crew_probe as q
from . import landscape_controls as linear
from . import opportunity_report as r
from .landscape_report import LOWER, checksum

d = q.d
mix = d.mix
p = q.p
J = {k: j for j, k in enumerate(d.FIELDS)}
PRIMARY = (
    "first_food",
    "first_people",
    "people",
    "food",
    "non_slaughter",
    "industry",
    "sites",
    "fish",
    "gather",
    "products",
    "land",
    "innovation",
    "trades",
)
TOP = [J[k] for k in PRIMARY]


def restricted(row, cell):
    catalog = p.ld.Catalog(row.view)
    flat, links = zip(*(catalog.program(a, Counter()) for a in cell["requests"]), strict=True)
    y = torch.tensor([p.ld.target(y, row.view) for y in cell["labels"]])
    return replace(row, flat=flat, links=links, y=y)


def inspection(path):
    rows, metadata, order, roles, targets = [], [], [], [], {}
    start = 0
    for seed, shape in d.c.HELD:
        dataset = mix.panel(path.parent / "common", shape)
        for row, raw, cell, effect in d.cells(path, seed, shape, dataset):
            metadata.append(
                (
                    shape,
                    raw.get("panel", shape),
                    raw["t"],
                    raw["owner"],
                    cell.get("population", 0),
                    cell["shift"],
                    cell.get("fraction", 0),
                    cell.get("work", 0),
                    cell.get("donor", ""),
                    len(cell["roles"]),
                    len(cell["requests"]),
                )
            )
            if effect is None:
                continue
            rows.append(restricted(row, cell))
            targets[id(row.view)] = effect
            roles.extend(effect.roles)
            order.extend(start + np.asarray(cell["index"]).T)
            start += len(cell["requests"])
    keys = (
        "panel",
        "regime",
        "time",
        "owner",
        "camp_population",
        "shift",
        "fraction",
        "work",
        "donor",
        "sizes",
        "proposals",
    )
    data = {k: np.array(v) for k, v in zip(keys, zip(*metadata, strict=True), strict=True)}
    index = torch.tensor(np.array(order))
    y = torch.cat([x.y for x in rows])[index]
    data.update(roles=np.array(roles), truth=y.numpy(), fields=np.array(d.FIELDS))
    return rows, targets, index, data


def features(samples, spec, roles):
    x, labels, weights, code, local = [], [], [], [], []
    for b, _, _, _, layout, t in samples:
        if len(t.selected) == 0:
            continue
        role = [layout.keys[i][2] for i in t.selected.tolist()]
        code.extend([roles.get(k, 0) for k in role])
        views = torch.cat([b.state, b.common], 1)
        x.append(views[layout.owner[t.selected]])
        labels.append(t.value)
        weights.append(t.weight * len(b.graph.views))
        local.append(
            torch.cat([layout.count[t.selected].log1p(), layout.flat[t.selected].flatten(1)], 1)
        )
    code = torch.tensor(code)
    one_hot = torch.nn.functional.one_hot(code, len(roles) + 1).float()
    x = torch.cat(x)
    summary = linear.choose(x, spec["columns"], linear.QUANTITIES)
    cross = (one_hot[:, :, None] * summary[:, None, :]).flatten(1)
    return dict(
        code=code,
        simple=torch.cat([one_hot, cross], 1),
        local=torch.cat([one_hot, cross, torch.cat(local)], 1),
        tree=torch.cat([one_hot, x, torch.cat(local)], 1),
        y=torch.cat(labels),
        weight=torch.cat(weights),
    )


def regression(train, test):
    """Same public transfer target. Role effects, interactions and numerical neighbors."""
    from sklearn.ensemble import ExtraTreesRegressor

    labels = train["y"]
    weights = train["weight"]
    out = {"zero": torch.zeros_like(test["y"])}
    ids = train["code"]
    size = max(int(ids.max()), int(test["code"].max())) + 1
    sums = d.total(weights[:, None] * labels, ids, size)
    means = sums / d.total(weights[:, None], ids, size).clamp_min(1e-8)
    out["role"] = means[test["code"]]
    for kind, label in (("simple", "ridge"), ("local", "ridge_local")):
        active = train[kind].abs().amax(0) > 0
        sd = train[kind][:, active].std(0, correction=0).clamp_min(0.05).double()
        a = train[kind][:, active].double() / sd
        w = weights.double()[:, None]
        beta = torch.linalg.solve(
            a.T @ (a * w) + 0.1 * torch.eye(a.size(1), dtype=a.dtype), a.T @ (labels.double() * w)
        )
        out[label] = (test[kind][:, active].double() / sd @ beta).float()
    trees = ExtraTreesRegressor(
        n_estimators=48, min_samples_leaf=8, max_features=0.35, random_state=73, n_jobs=1
    )
    scale = labels.std(0, correction=0).clamp_min(0.005)
    trees.fit(train["tree"].numpy(), (labels / scale).numpy(), sample_weight=weights.numpy())
    out["trees"] = torch.from_numpy(trees.predict(test["tree"].numpy())).float() * scale
    return out


def fit_roles(samples):
    roles = {k for _, _, _, _, layout, _ in samples for _, _, k in layout.keys}
    return {k: i for i, k in enumerate(sorted(roles), 1)}


def batches(rows, spec, targets):
    g = p.d.Registry(spec["names"])
    result = []
    for b, y in p.ld.batches(rows, g, spec["columns"], spec["acts"]):
        layout = d.locate(b.graph)
        truth = d.targets(layout, [targets[id(v)] for v in b.graph.views])
        result.append((b, y, None, None, layout, truth))
    return result


@torch.inference_mode()
def forecast(path, fit, rows, targets, index):
    samples, spec, _ = fit
    held = batches(rows, spec, targets)
    roles = fit_roles(samples)
    training = features(samples, spec, roles)
    test = features(held, spec, roles)
    predictions = regression(training, test)
    idx = index.numpy()
    inspect = [b for b, *_ in held]
    legacy = {k: v for k, v in spec.items() if k != "crew"}
    controls = linear.Controls([(b, y) for b, y, *_ in samples], legacy)
    full = {name: z[idx] for name, z in controls.predict(inspect).items()}
    log = {}
    for k, model in mix.load_models(path.parent / "common", "pooled", legacy).items():
        results = [model.predict(b) for b in inspect]
        for j, kind in enumerate(("absolute", "cost")):
            full[k.replace("joint", kind)] = torch.cat([z[j] for z in results])[idx]
    for k in q.MODELS:
        model, record = q.load(path, k)
        if not mix.matches(record["spec"], spec):
            raise ValueError("different transfer fit")
        z = []
        for b, _, _, _, layout, t in held:
            z.append(model.effects(b, model.observe(b), layout)[t.selected] * model.scale)
        predictions[k] = torch.cat(z)
        log[k] = dict(
            history=record["history"],
            parameters=sum(param.numel() for param in model.parameters()),
            link=model.correction.weight.flatten().tolist(),
        )
        print(k, flush=True)
    meta = dict(
        roles=roles,
        training=log,
        scale=spec["crew"]["scale"].tolist(),
        jobs=len(training["y"]),
        programs=len(controls.y),
        train=round(float(training["weight"].sum())),
    )
    return dict(
        opening=np.array(list(predictions)),
        published=np.array(list(full)),
        estimates=torch.stack(list(predictions.values())).numpy(),
        controlled=torch.stack(list(full.values())).numpy(),
        target=test["y"].numpy(),
    ), meta


def validation(data):
    n = len(data["sizes"])
    jobs = data["sizes"].sum()
    actors = parse_names(data["opening"])
    rankers = parse_names(data["published"])
    if (
        tuple(data["fields"]) != d.FIELDS
        or not set(q.MODELS) <= set(actors)
        or np.any((data["shift"] > 0) != (data["sizes"] > 0))
        or np.any(data["shift"] > data["camp_population"])
        or np.any(data["shift"] < 0)
        or np.any(data["sizes"] == 1)
        or np.any(data["proposals"] != np.maximum(1, data["sizes"] * (1 + (data["work"] > 0))))
        or len(set(zip(data["panel"], data["time"], data["owner"], strict=True))) != n
    ):
        raise ValueError("invalid job menu")
    for key, dims in (
        ("truth", (jobs, 2)),
        ("target", (jobs,)),
        ("estimates", (len(actors), jobs)),
        ("controlled", (len(rankers), jobs, 2)),
    ):
        if data[key].shape != (*dims, len(J)) or not np.isfinite(data[key]).all():
            raise ValueError("bad " + key)
    if len(data["roles"]) != jobs or not np.all(data["estimates"][actors.index("zero")] == 0):
        raise ValueError("invalid null")
    i = 0
    for n, donor, work in zip(data["sizes"], data["donor"], data["work"], strict=True):
        if not n:
            continue
        chunk = slice(i, i + n)
        labels = data["truth"][chunk].astype(float)
        ids = data["roles"][chunk].tolist()
        if ids != sorted(set(ids)) or donor not in ids:
            raise ValueError("missing role")
        if not work:
            np.testing.assert_array_equal(labels[:, 0], labels[:, 1])
            np.testing.assert_array_equal(
                data["controlled"][:, chunk, 0], data["controlled"][:, chunk, 1]
            )
        diff = (labels - labels.mean(0)).mean(1)
        np.testing.assert_allclose(diff, data["target"][chunk], atol=1e-5, rtol=1e-5)
        i += n


def parse_names(names):
    out = list(names)
    if len(out) != len(set(out)):
        raise ValueError("duplicate methods")
    return out


def decision(y, z, fields=None):
    """One decision. Expected outcome at exact ties. Distinguish action access from fit quality."""
    sign = np.array([-1 if k in LOWER else 1 for k in fields]) if fields is not None else 1
    diff = (z - z.mean(1, keepdims=True)) - (y - y.mean(0, keepdims=True))
    y, z = y * sign, z * sign
    best = y.max(0)
    blind = y.mean(1).max(0)
    maximum = best.mean(0)
    arg = z.max(1, keepdims=True)
    ties = z == arg
    picked = (ties * y).sum(1) / ties.sum(1)
    gaps = best - picked
    hit = (ties & (best - y <= 1e-7)).sum(1) / ties.sum(1)
    oracle = np.stack(
        [
            maximum * sign,
            maximum - y.mean((0, 1)),
            maximum - blind,
            ((best - y.min(0)).max(0) > 1e-7).astype(float),
            (~((best - y <= 1e-7).all(1)).any(0)).astype(float),
        ]
    )
    details = np.stack(
        [
            gaps.mean(1),
            gaps[:, 0],
            gaps[:, 1],
            hit.mean(1),
            np.abs(diff).mean((1, 2)),
            np.abs(diff.mean(2)).mean(1),
        ],
        1,
    )
    return oracle, details, np.abs(diff.mean(2))


def parts(data):
    result = {
        "all": data["sizes"] > 0,
        "maps": data["panel"] != mix.u.TOWN,
        "work": data["work"] > 0,
        "no_work": data["work"] == 0,
    }
    for key in ("panel", "regime", "fraction"):
        for k in np.unique(data[key]):
            result[str(k)] = data[key] == k
    return {
        k: v & (data["sizes"] > 0) for k, v in result.items() if (v & (data["sizes"] > 0)).any()
    }


def summary(data):
    validation(data)
    names = [*("job_" + k for k in data["opening"]), *("program_" + k for k in data["published"])]
    oracle = []
    models = []
    by_job = []
    start = 0
    for n in data["sizes"]:
        if not n:
            continue
        ix = slice(start, start + n)
        truth = data["truth"][ix].astype(float)
        public = data["estimates"][:, ix]
        scored = data["controlled"][:, ix]
        series = np.concatenate((np.repeat(public[:, :, None, :], 2, axis=2), scored)).astype(float)
        ref, cost, error = decision(truth, series, d.FIELDS)
        oracle.append(ref)
        models.append(cost)
        by_job.append(error)
        start += n
    oracle = np.stack(oracle)
    models = np.stack(models, 1)
    errors = np.concatenate(by_job, 1)
    reference = ("best", "uniform_loss", "unknown_work_loss", "sensitive", "switch")
    columns = ("loss", "work_loss", "cancel_loss", "optimal", "mae", "mean_mae")
    result = {}
    for key, mask in parts(data).items():
        selected = mask[data["sizes"] > 0]
        metrics = r.pool_seeds(dict(zip(names, models[:, selected].mean(1), strict=True)))
        stats = oracle[selected].mean(0)
        row = dict(openings=int(selected.sum()), jobs=int(data["sizes"][mask].sum()))
        for k in d.FIELDS if key == "all" else PRIMARY[:5]:
            j = J[k]
            row[k] = dict(zip(reference, stats[:, j].round(8).tolist(), strict=True))
            row[k]["methods"] = {
                name: dict(zip(columns, z[:, j].round(8).tolist(), strict=True))
                for name, z in metrics.items()
            }
        result[key] = row
    jobs = {}
    for role in np.unique(data["roles"]):
        mask = data["roles"] == role
        means = r.pool_seeds(dict(zip(names, errors[:, mask].mean(1), strict=True)))
        jobs[role] = dict(
            n=int(mask.sum()),
            effect=data["target"][mask].astype(float).mean(0).round(8).tolist(),
            mae={name: z[TOP].round(8).tolist() for name, z in means.items()},
        )
    return dict(
        all_openings=len(data["sizes"]),
        eligible=int((data["shift"] > 0).sum()),
        treatments=int(data["proposals"].sum()),
        fields=d.FIELDS,
        primary=PRIMARY,
        roles=jobs,
        groups=result,
    )


def run(path, out):
    fit = d.setup(path)
    rows, targets, index, data = inspection(path)
    forecasts, meta = forecast(path, fit, rows, targets, index)
    data.update(forecasts)
    doc = summary(data)
    doc["fit"] = meta
    sources = sorted(
        [
            *path.glob("crew-*.gz"),
            *(path.parent / "common").glob("menu-*.gz"),
            *(path.parent / "anchor").glob("menu-*.gz"),
        ]
    )
    doc["sha256"] = {str(x.relative_to(path.parent)): checksum(x) for x in sources}
    with (out / "crew.npz").open("xb") as file:
        np.savez_compressed(file, **data)
    r.write(out / "crew.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
