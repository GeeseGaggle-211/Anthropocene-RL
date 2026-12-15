"""Value of priority with unequal quantities and additional economic jobs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import displacement_report as m
from . import opportunity_report as r
from . import order_book_probe as b
from . import priority_probe as p
from . import priority_transfer as t
from .landscape_report import checksum, matches
from .priority_switch import pair_integral

TOL = 1e-6
LARGE = 0.05


def batches(held, spec):
    return [
        x
        for x, _ in b.dual.batches(held, p.d.Registry(spec["names"]), spec["columns"], spec["acts"])
    ]


@torch.inference_mode()
def frozen(path, held):
    fit, spec, _ = p.setup(p.panel(path, p.ld.FIT))
    test = batches(held, spec)
    scores, _ = t.neural(path, spec, test)
    scores.update(t.baselines(fit, spec, test))
    other, _ = m.additional(path, b.dual.setup(b.dual.panel(path, p.ld.FIT)), held)
    scores.update({k: z for k, z in other.items() if "_removed_" not in k})
    return {"frozen_" + k: z for k, z in scores.items()}


@torch.inference_mode()
def additional(path, mode, held):
    fit, spec, _ = b.dual.setup(b.panel(path, p.ld.FIT, mode))
    test = batches(held, spec)
    controls = m.simple(fit, spec, test)
    if mode == "full":
        simple = t.baselines(fit, spec, test)
        controls.update({k: z for k, z in simple.items() if not k.startswith("linked_")})
    training = {}
    for arm, v in b.dual.VARIANTS:
        for seed in p.d.TRAINING:
            model, saved = p.net.restore(path, arm, v, seed, "book-" + mode, network=b.dual.Network)
            if not matches(saved["spec"], spec):
                raise ValueError("different book")
            training[saved["tag"]] = saved["history"]
            values = [model.predict(q) for q in test]
            for j, read in enumerate(("absolute", "cost")):
                controls[f"{arm}_{read}_{seed}"] = torch.cat([z[j] for z in values])
    return {mode + "_" + k: v for k, v in controls.items()}, training


def capture(held, forecasts):
    offset = 0
    owner = []
    pair = []
    groups = []
    rules = []
    for index, v in enumerate(held):
        for metadata, (_, _, ids) in zip(v.comparisons, v.triplets, strict=True):
            groups.append(metadata)
            owner.append(index)
            pair.append([offset + i for i in ids])
        rules.extend([[x[1], jobs[0][1]] for x, jobs in zip(v.features, v.rivals, strict=True)])
        offset += len(v.features)
    pair = np.asarray(pair)
    if not np.array_equal(np.sort(pair.ravel()), np.arange(offset)):
        raise ValueError("misaligned prices")
    y = torch.cat([row.y for row in held])[:, [0, -1]].numpy()
    scores = {k: x[:, [0, -1]].numpy() for k, x in forecasts.items()}
    scores.update(dict(zip(t.RULES, np.moveaxis(np.array(rules), 2, 0), strict=True)))
    predictions = np.stack(list(scores.values())).astype(float)
    return dict(
        cases=np.array(owner),
        panel=np.array([x.shape for x in held]),
        focus=np.array([x.goal for x in held]),
        owner=np.array([x.owner for x in held]),
        time=np.array([x.t for x in held]),
        policies=np.asarray(list(scores)),
        truth=y[pair],
        delta=predictions[:, pair[:, 1]] - predictions[:, pair[:, 0]],
        **{k: np.asarray([v[k] for v in groups]) for k in groups[0]},
    )


def predictions(source):
    n = len(source["cases"])
    y = source["truth"].astype(float)
    names = list(source["policies"])
    z = source["delta"].astype(float)
    if (
        y.shape != (n, 2, 2)
        or z.shape != (len(names), n, 2)
        or not np.isfinite(y).all()
        or not np.isfinite(z).all()
        or (y < 0).any()
        or (y > 1).any()
    ):
        raise ValueError("invalid completion")
    methods = dict(zip(names, z, strict=True))
    x = y[:, 1] - y[:, 0]
    methods["uniform"] = np.zeros_like(x)
    methods["always_front"] = np.ones_like(x)
    methods["always_back"] = -np.ones_like(x)
    methods["equal"] = np.column_stack((np.ones(n), -np.ones(n)))
    for k in ("units", "labor"):
        q = source[k]
        if q.shape != (n, 2) or not np.isfinite(q).all() or (q <= 0).any():
            raise ValueError("inadmissible physical estimate")
        methods[k] = np.column_stack((np.ones(n), -q[:, 0] / q[:, 1]))
    if len(methods) != len(names) + 6:
        raise ValueError("repeated policy")
    return list(methods), x, np.stack(list(methods.values()))


def table(names, metrics, pool=True):
    return t.tabulate(
        dict(zip(names, np.stack(list(metrics.values()), 1), strict=True)), metrics, pool=pool
    )


def levels(source, names, x, z):
    gap, error = pair_integral(x, z)
    net = x.mean(-1)
    guess = z.mean(-1)
    loss = np.maximum(net, 0) - (1 + np.sign(guess)) * 0.5 * net
    conflict = (x[:, 0] > LARGE) & (x[:, 1] < -LARGE)
    active = abs(x).max(1) > LARGE
    masks = dict(
        all=np.ones(len(x), bool),
        conflict=conflict,
        active=active,
        **{k: source["context"] == k for k in b.c.CONTEXTS},
        **{k: source["scale"] == k for k in b.c.SCALES},
        common=source["shared"],
        disjoint=~source["shared"],
        same_profession=source["crew"],
        different_profession=~source["crew"],
        fishing_and_herding=(
            np.isin(source["focus"][source["cases"]], ["HerdingTools", "FishingTools"])
            | np.isin(source["rival"], ["HerdingTools", "FishingTools"])
        ),
        capital=np.isin(source["focus"][source["cases"]], p.c.supply.CAPITAL),
        archipelagos=source["panel"][source["cases"]] == "Archipelagos",
    )
    summaries = {}
    for k, rows in masks.items():
        if not rows.any():
            continue
        a = abs(x[rows] - z[:, rows])
        metrics = dict(
            gap=gap[:, rows].mean(1),
            error=error[:, rows].mean(1),
            equal=loss[:, rows].mean(1),
            focal_mae=a[..., 0].mean(1),
            rival_mae=a[..., 1].mean(1),
        )
        section = dict(
            n=int(rows.sum()),
            openings=len(set(source["cases"][rows])),
            active=int(active[rows].sum()),
            conflicts=int(conflict[rows].sum()),
            mean=table(names, metrics),
        )
        if k in ("all", "conflict"):
            section["individual"] = table(names, metrics, False)
        summaries[k] = section
    return summaries


def align(source, column, first, second):
    """Pair one experimental axis only, including across ragged menus."""

    def index(value):
        ids = np.flatnonzero(source[column] == value)
        result = {
            tuple(
                source[k][i] for k in ("cases", "rival", "context", "magnitude") if k != column
            ): i
            for i in ids
        }
        if len(ids) != len(result):
            raise ValueError("duplicate matched decision")
        return result

    a, other = index(first), index(second)
    if not other or not set(other) <= set(a):
        raise ValueError("no matching alternative")
    if (
        len(a) != len(other)
        and (source["extra"][list(a[k] for k in a.keys() - other.keys())] != 0).any()
    ):
        raise ValueError("missing intervention")
    left = np.asarray([a[k] for k in other])
    right = np.asarray(list(other.values()))
    for k in ("scale", "extra", "shared", "crew"):
        np.testing.assert_array_equal(source[k][left], source[k][right])
    for k in ("units", "labor"):
        if column == "magnitude":
            np.testing.assert_array_equal(source[k][left, 0], source[k][right, 0])
            if not np.all(source[k][left, 1] < source[k][right, 1]):
                raise ValueError("different size direction")
        else:
            np.testing.assert_array_equal(source[k][left], source[k][right])
    return left, right


def size_switches(source, names, x, z):
    lo, hi = align(source, "magnitude", 0, 1)
    # Equal value for the two completed orders, not for a unit of output.
    truth = x[np.stack([lo, hi])].mean(-1)
    estimate = z[:, np.stack([lo, hi])].mean(-1)
    result = {}
    for threshold in (0.01, LARGE):
        active = abs(truth).min(0) > threshold
        flip = active & (truth[0] * truth[1] < 0)
        stable = active & ~flip
        both = (np.sign(estimate) == np.sign(truth)).all(1)
        error = np.maximum(truth, 0) - (1 + np.sign(estimate)) * 0.5 * truth
        metrics = dict(gap=error.mean((1, 2)))
        if flip.any():
            metrics["both"] = both[:, flip].mean(1)
            metrics["on_flip"] = error[:, :, flip].mean((1, 2))
        if stable.any():
            metrics["false_flip"] = (estimate[:, 0, stable] * estimate[:, 1, stable] < 0).mean(1)
        result[str(threshold)] = dict(
            pairs=len(lo),
            active=int(active.sum()),
            reversals=int(flip.sum()),
            roots=len(set(source["cases"][lo[flip]])),
            mean=table(names, metrics),
            individual=table(names, metrics, False),
        )
    return result


def disruption(source, names, x, z, context):
    left, right = align(source, "context", "bare", context)
    y = source["truth"].astype(float)
    same = abs(y[left] - y[right]).max((1, 2)) <= TOL
    real = x[right] - x[left]
    estimate = z[:, right] - z[:, left]
    effect = abs(real).max(-1) > LARGE
    called = abs(estimate).max(-1) > LARGE
    metrics = dict(mae=abs(real - estimate).mean((1, 2)))
    if effect.any():
        metrics["detected"] = called[:, effect].mean(1)
        metrics["large_mae"] = abs(real[effect] - estimate[:, effect]).mean((1, 2))
    if (~effect).any():
        metrics["false_alarm"] = called[:, ~effect].mean(1)
    if same.any():
        metrics["stable_drift"] = abs(estimate[:, same]).max(-1).mean(1)
        metrics["stable_jump"] = called[:, same].mean(1)
        a, b2 = left[same], right[same]
        before, _ = pair_integral(x[a], z[:, a])
        after, _ = pair_integral(x[a], z[:, b2])
        metrics["harm"] = np.maximum(0, after - before).mean(1)
        metrics["change"] = (after - before).mean(1)
    return dict(
        pairs=len(left),
        same=int(same.sum()),
        material=int(effect.sum()),
        roots=len(set(source["cases"][left[effect]])),
        mean=table(names, metrics),
        individual=table(names, metrics, False),
    )


def report(raw):
    names, x, z = predictions(raw)
    return dict(
        levels=levels(raw, names, x, z),
        switches=size_switches(raw, names, x, z),
        **{k: disruption(raw, names, x, z, k) for k in b.c.CONTEXTS[1:]},
    )


def run(path, out):
    data, training, fit_count = None, {}, {}
    for mode in b.MODES:
        print(mode, flush=True)
        held = b.panel(path, p.ld.HELD, mode)
        results, logs = additional(path, mode, held)
        training.update(logs)
        if mode == "full":
            print("frozen", flush=True)
            results.update(frozen(path, held))
        packed = capture(held, results)
        if data is None:
            data = packed
        else:
            for k in packed.keys() - {"policies", "delta"}:
                np.testing.assert_array_equal(packed[k], data[k])
            # Analytic rules are computed once from the full order.
            for k in ("policies", "delta"):
                data[k] = np.concatenate((data[k], packed[k][: -len(t.RULES)]))
    hashes = {}
    for seed, shape in p.ld.FIT + p.ld.HELD:
        file = path / f"order-book-{seed}-{shape}.gz"
        hashes[file.name] = checksum(file)
        if (seed, shape) in p.ld.FIT:
            fit = b.panel(path, [(seed, shape)], "full")
            fit_count[file.name] = [len(fit), sum(len(v.y) for v in fit)]
    doc = dict(sha256=hashes, training=training, fit=fit_count, **report(data))
    with (out / "order-book.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    r.write(out / "order-book.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
