"""Simple fitted controls with the same features, training masks and town weight."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from . import transition_fit as f

BASELINES = ("mean", "blind", "ridge", "trees")
TREES = 32


def controls():
    for condition in f.data.TREATMENTS:
        for kind in BASELINES:
            for seed in f.SEEDS if kind == "trees" else f.SEEDS[:1]:
                yield f.Run(kind, condition, seed)


def weights(town, count):
    if not town.any():
        return np.ones(len(town) * count)
    if town.all():
        raise ValueError("missing maps")
    frac = np.where(town, 0.25 / town.mean(), 0.75 / (~town).mean())
    return np.repeat(frac, count)


def prepare(x, kind):
    if kind in ("blind", "mean"):
        x = x[..., : f.r.STATIC]
    return x.reshape(x.shape[0] * x.shape[1], -1)


def estimate(x, y, w, kind, seed):
    # Masked future fields are never imputed. Endpoints with the same observed
    # sample set share a vector estimator and, for trees, the same splits.
    raw = prepare(x, kind)
    inputs = np.flatnonzero(raw.std(0) > 1e-5)
    a = raw[:, inputs]
    center = a.mean(0)
    spread = np.maximum(0.1, a.std(0))
    normalized = (a - center) / spread
    z = y.reshape(len(a), -1)
    groups = defaultdict(list)
    for k in range(z.shape[1]):
        groups[np.packbits(np.isfinite(z[:, k])).tobytes()].append(k)
    bundle = dict(
        inputs=inputs,
        center=center,
        spread=spread,
        out_shape=np.array(y.shape[2:]),
        kind=np.array(kind),
        size=np.array(len(groups)),
    )
    count = 0
    for j, cols in enumerate(groups.values()):
        observed = np.isfinite(z[:, cols[0]])
        selected = normalized[observed]
        goal = z[observed][:, cols]
        weight = w[observed]
        prefix = f"g{j}_"
        bundle[prefix + "targets"] = np.array(cols)
        if not observed.any():
            raise ValueError("unsupported training target")
        if kind == "mean":
            bundle[prefix + "mean"] = np.average(goal, axis=0, weights=weight)
            count += len(cols)
        elif kind in ("blind", "ridge"):
            reg = Ridge(alpha=100.0, solver="cholesky").fit(selected, goal, sample_weight=weight)
            bundle[prefix + "m"] = reg.coef_.reshape(len(cols), -1)
            bundle[prefix + "b"] = np.asarray(reg.intercept_).reshape(-1)
            count += reg.coef_.size + len(cols)
        elif kind == "trees":
            forest = ExtraTreesRegressor(
                n_estimators=TREES,
                max_features=32,
                min_samples_leaf=4,
                max_depth=15,
                n_jobs=1,
                random_state=seed,
            )
            forest.fit(selected, goal if goal.shape[1] > 1 else goal[:, 0], sample_weight=weight)
            # Store numeric arrays only. Public replay must not deserialize a pickle.
            for k, estimator in enumerate(forest.estimators_):
                tr = estimator.tree_
                name = prefix + str(k)
                bundle[name + "branches"] = np.stack(
                    [tr.feature, tr.children_left, tr.children_right], axis=-1
                ).astype(np.int32)
                bundle[name + "cut"] = tr.threshold
                bundle[name + "value"] = tr.value[:, :, 0].astype(np.float32)
                count += tr.node_count
            ref = forest.predict(selected[:80]).reshape(-1, len(cols))
            np.testing.assert_allclose(
                trees(bundle, prefix, selected[:80]), ref, rtol=1e-5, atol=1e-5
            )
        else:
            raise ValueError("unknown comparator")
    return bundle, count


def trees(bundle, prefix, x):
    number = len(x)
    output = 0
    row = np.arange(number)
    for k in range(TREES):
        name = prefix + str(k)
        node = bundle[name + "branches"]
        level = bundle[name + "cut"]
        at = np.zeros(number, dtype=int)
        for _ in range(15):
            col, left, right = node[at].T
            leaves = left < 0
            if leaves.all():
                break
            use = x[row, col.clip(min=0)] <= level[at]
            at = np.where(leaves, at, np.where(use, left, right))
        output = output + bundle[name + "value"][at]
    return output / TREES


def predict(bundle, x):
    kind = str(bundle["kind"])
    inputs = prepare(x, kind)[:, bundle["inputs"]]
    a = (inputs - bundle["center"]) / bundle["spread"]
    shape = bundle["out_shape"]
    z = np.zeros((len(a), int(np.prod(shape))), dtype=np.float32)
    for j in range(int(bundle["size"])):
        prefix = f"g{j}_"
        cols = bundle[prefix + "targets"]
        if kind == "mean":
            z[:, cols] = bundle[prefix + "mean"]
        elif kind == "trees":
            z[:, cols] = trees(bundle, prefix, a)
        else:
            z[:, cols] = a @ bundle[prefix + "m"].T + bundle[prefix + "b"]
    return z.reshape(*x.shape[:2], *shape)


def fit(panel, directory, run):
    if run not in controls() or panel.inspection:
        raise ValueError("unscheduled comparator")
    directory.mkdir(parents=True, exist_ok=True)
    if f.complete(directory, run, panel.sha):
        return
    x = panel.materialize(run.curriculum)
    y, scale = panel.supervision(run.curriculum)
    bundle, count = estimate(x, y, weights(panel.town, x.shape[1]), run.kind, run.seed)
    file = directory / (run.name + ".npz")
    np.savez_compressed(file, scale=scale, **bundle)
    f.finish(directory, run, panel, file, dict(parametersOrNodes=count))
    print(run.name, count, file.stat().st_size, flush=True)


if __name__ == "__main__":
    args = f.training_args()
    f.setup()
    train = f.Panel(args.out, args.calendar, False)
    for task in list(controls())[args.part :: args.parts]:
        fit(train, args.path / "fits" / f.study(args.calendar), task)
