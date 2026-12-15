"""Recover the cost of a discovery and test public technology selectors."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import opportunity_baselines as base
from . import opportunity_probe as p
from . import opportunity_report as r
from . import practice_data as data
from . import practice_probe as net
from .landscape_controls import fit_ridge
from .landscape_report import checksum, matches

S = len(data.SKILLS)
C = len(data.ITEMS)
J = {k: i for i, k in enumerate(data.FIELDS)}
# Same marginal cost for a unit of the chosen good as in the two-town price test.
COSTS = np.asarray(r.CHARGES)


def physical(cases):
    return dict(
        keys=np.asarray([q.key for q in cases]),
        gaps=np.array([q.gap for q in cases]),
        native=torch.stack([q.native for q in cases]).numpy(),
        truth=torch.stack([q.y for q in cases]).numpy(),
        distinct=np.array([len(set(tuple(p) for p in q.row.x)) for q in cases]),
        fields=np.array(data.FIELDS),
    )


def value(q):
    return q[..., J["received"], None] - COSTS * q[..., J["paid"], None]


def best(scores, start=0):
    return scores[:, start:].argmax(1).astype(np.uint8) + start


def choose(guess, raw, absolute):
    y = raw["truth"]
    z = guess.numpy().reshape(y.shape).astype(float)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite scores")
    learned = z[..., data.LEARN]
    earned = z[..., data.CREDIT]
    residual = z - y
    first_error = residual[..., data.LEARN]
    err = abs(first_error - first_error.mean(1, keepdims=True)).mean(1)
    terms = value(z).reshape(len(y), -1, 3, len(COSTS)).argmax(2)
    # On absolute forecasts, test the native threshold without calibration.
    # Among predicted discoveries prefer food, otherwise favor predicted practice.
    # The relative scores have no intercept, so no threshold is applied to them.
    if absolute:
        gap = np.log1p(raw["gaps"])[:, None, :]
        rule = (earned >= gap) & (gap > 0)
        feasible = (learned >= 0.5) & (gap > 0)

        def serve(passing, score):
            food = z[..., J["production"], None]
            order = np.where(passing, food, -np.inf)
            return best(np.where(passing.any(1, keepdims=True), order, score))

        with_rule = serve(rule, earned)
        with_direct = serve(feasible, learned)
        wrong = np.stack([(a != y[..., data.LEARN]).mean(1) for a in (rule, feasible)], 1)
    else:
        with_rule = with_direct = np.full((len(z), S), 255, dtype=np.uint8)
        wrong = np.full((len(z), 2, S), np.nan)
    return dict(
        first=best(learned),
        final=best(z[..., data.FINAL]),
        irregular=best(learned, 19 * 3),
        practice=best(earned),
        count=best(learned.sum(-1)),
        food=best(z[..., J["production"]]),
        rule=with_rule,
        direct=with_direct,
        errors=err.astype(np.float32),
        wrong=wrong.astype(np.float32),
        bid=terms.astype(np.uint8),
    )


def simple(train, spec, test, *, trees=True, allow_unseen=False):
    train_input = base.matrices(b for b, _, _ in train)
    y = torch.cat([z for _, z, _ in train])
    model = base.Controls(train_input, y, spec["columns"], trees=trees)
    scores = model.predict([b for b, _, _ in test], allow_unseen=allow_unseen)

    # Give the same role products to a linear comparator. Its target consists
    # only of contrasts, so no absolute threshold is applied.
    def design(panel):
        return torch.cat([torch.cat([b.x, x.flatten(1)], 1) for b, _, x in panel])

    s, _, o = train_input
    beta = fit_ridge(design(train), p.center(y, o, len(s)), o)
    scores["linked_ridge"] = design(test) @ beta
    return scores


def selector(y, i):
    # Gather an action index for every [predictor, opening, target].
    return np.take_along_axis(y[None], i[:, :, None, ...], axis=2).squeeze(2)


def view(x):
    return r.summarize(np.asarray(x))


def table(names, metrics):
    # Different objectives can be actionable in different openings. For
    # costs conditional on success keep every success in either initialization.
    groups = {}
    for i, name in enumerate(names):
        key = name[:-3] if name.endswith(("_73", "_79")) else name
        groups.setdefault(key, []).append(i)
    return {
        k: {name: view(values[ix]) for name, values in metrics.items()} for k, ix in groups.items()
    }


def summarize(raw):
    y = raw["truth"].astype(float)
    native = raw["native"].astype(float)
    n = len(y)
    if tuple(raw["fields"]) != data.FIELDS or y.shape != (data.HELD * 12, data.N, len(data.FIELDS)):
        raise ValueError("different practice trial")
    names = raw["names"].tolist()
    near = raw["keys"][:, 2].astype(bool)
    mixed = ~np.isin(raw["keys"][:, 1], [0, 31])
    if not np.array_equal(raw["keys"][:, 0], np.arange(n) // 12) or not np.array_equal(
        raw["keys"][:, 2:], np.array([[0, 0], [1, 0], [0, 1], [1, 1]] * (n // 4))
    ):
        raise ValueError("weather or practice pairing")
    if not np.array_equal(mixed, np.arange(n) % 12 >= 8):
        raise ValueError("different skill profiles")
    warm = raw["keys"][:, 3] == 0
    cold = ~warm
    for k in ("first", "final", "irregular", "practice", "count", "food", "bid", "rule", "direct"):
        a = raw[k]
        if not np.array_equal(a[:, warm], a[:, cold]):
            raise ValueError("publicly identical openings led to different choices")
        hi = 3 if k == "bid" else data.N
        lower = 57 if k == "irregular" else 0
        if k in ("rule", "direct"):
            if not (a[~raw["absolute"]] == 255).all():
                raise ValueError("threshold applied to an uncalibrated margin")
            a = a[raw["absolute"]]
        if np.any(a >= hi) or np.any(a < lower):
            raise ValueError("invalid action")
    first = y[..., data.LEARN]
    final = y[..., data.FINAL]
    if not (first <= final).all() or (first * (raw["gaps"] == 0)[:, None]).any():
        raise ValueError("inconsistent discovery flags")
    food = y[..., J["production"]]
    maximum = food.max(1)
    available = first.max(1)
    decisive = available > first.min(1)
    later = final.max(1) > final.min(1)
    irregular = first[:, 57:]
    interesting = irregular.max(1) > irregular.min(1)
    price = maximum[:, None] - np.where(first, food[:, :, None], -np.inf).max(1)
    hit = selector(first, raw["first"])
    follow = selector(final, raw["final"])
    obtained = selector(first, raw["practice"])
    irregular_hit = selector(first, raw["irregular"])
    costs = value(y).reshape(n, -1, 3, len(COSTS))
    actual = np.take_along_axis(costs[None], raw["bid"][:, :, :, None, :], 3).squeeze(3)
    missed = (costs.max(2) - actual).mean(2)
    earned = first.sum(2)
    selected = selector(earned, raw["count"])
    stayed = selector(food, raw["food"])
    # A target can be in reach before or after exchange. Keep each opportunity
    # as one pair of an opening with a skill, independent of its number of bids.
    groups = {}
    for label, mask in {
        "all": np.ones(n, dtype=bool),
        "familiar": ~mixed,
        "mixed": mixed,
        "near": near,
        "far": ~near,
    }.items():

        def on(opportunities, mask=mask):
            return opportunities & mask[:, None]

        want = on(decisive)
        metrics = {
            "food": maximum[mask] - stayed[:, mask],
            "count": earned[mask].max(1) - selected[:, mask],
            **{"price_" + str(z): missed[:, mask, j] for j, z in enumerate(COSTS)},
        }
        by_skill = {
            "hit": hit[:, want],
            "via_practice": obtained[:, want],
            "final": follow[:, on(later)],
            "irregular": irregular_hit[:, on(interesting)],
            "centered_mae": raw["errors"][:, want],
        }
        absolute = raw["absolute"]
        threshold = {}
        for tag in ("rule", "direct"):
            ids = raw[tag][absolute]
            won = selector(first, ids)
            harvest = selector(np.broadcast_to(food[:, :, None], first.shape), ids)
            threshold[tag] = won[:, want]
            threshold[tag + "_cost"] = np.where(won, maximum[:, None] - harvest, np.nan)[:, want]
            threshold[tag + "_error"] = raw["wrong"][absolute][:, :, int(tag == "direct")][
                :, on(raw["gaps"] > 0)
            ]
        groups[label] = dict(
            openings=int(mask.sum()),
            decisive=int(want.sum()),
            later=int(on(later).sum()),
            mixed_orders=int(on(interesting).sum()),
            available=int(available[mask].sum()),
            random_hit=view(first.mean(1)[want]),
            random_later=view(final.mean(1)[on(later)]),
            random_irregular=view(irregular.mean(1)[on(interesting)]),
            random_food=view(maximum[mask] - food[mask].mean(1)),
            random_count=view(earned[mask].max(1) - earned[mask].mean(1)),
            no_trade=[view(x) for x in (costs[mask].max(2) - costs[mask, :, 0]).mean(1).T],
            native_hit=view(native[:, data.LEARN][want]),
            native_later=view(native[:, data.FINAL][on(later)]),
            native_count=view(native[mask, data.LEARN].sum(-1)),
            max_count=view(earned[mask].max(-1)),
            native_food=view(native[mask, J["production"]]),
            max_food=view(maximum[mask]),
            positive_cost=int((price[want] > 0.01).sum()),
            mean_cost=view(price[want]),
            outcomes=table(names, metrics),
            learning=table(names, by_skill),
            threshold=table(raw["names"][absolute], threshold),
        )
    by_skill = {}
    for j, k in enumerate(data.SKILLS):
        act = decisive[:, j]
        future = later[:, j]
        changed = first[warm, :, j] != first[cold, :, j]
        both = raw["gaps"][warm, j] > 0
        by_skill[k] = dict(
            known=int((raw["gaps"][:, j] == 0).sum()),
            first=int(act.sum()),
            late=int(future.sum()),
            possible=int(available[:, j].sum()),
            mastery_disagreements=int(changed.sum()),
            susceptible=int(changed.any(-1).sum()),
            classification_floor=view(changed[both] * 0.5),
            random=view(first[act, :, j]),
            native=view(native[act, data.LEARN][:, j]),
            mean_cost=view(price[act, j]),
            max_cost=view(price[act, j].max(initial=0)),
            positive_cost=int((price[act, j] > 0.01).sum()),
            methods=table(
                names,
                dict(
                    hit=hit[:, act, j],
                    via_practice=obtained[:, act, j],
                    mae=raw["errors"][:, act, j],
                ),
            ),
        )
    services = {}
    for j, k in enumerate(data.ITEMS):
        fi = (4 + 2 * j) * 3
        source = y[:, fi]
        order = y[:, fi + 3]
        change = order[:, data.LEARN] - source[:, data.LEARN]
        services[k] = dict(
            output=int((order[:, J[k]] > 0).sum()),
            gained=change.clip(0).sum(0).astype(int).tolist(),
            lost=(-change).clip(0).sum(0).astype(int).tolist(),
        )
    cloth = y[:, 27, data.LEARN] - y[:, 54, data.LEARN]
    return dict(
        worlds=data.HELD,
        openings=n,
        proposals=n * data.N,
        distinct=int(raw["distinct"].sum()),
        groups=groups,
        skills=by_skill,
        matched_work=services,
        cloth_fishing=dict(
            gained=cloth.clip(0).sum(0).astype(int).tolist(),
            lost=(-cloth).clip(0).sum(0).astype(int).tolist(),
        ),
        received=int((y[..., J["received"]] > 0).sum()),
        by_init={
            k: dict(
                food=view(maximum - stayed[i]),
                hit=view(hit[i][decisive]),
                mixed=view(hit[i][decisive & mixed[:, None]]),
            )
            for i, k in enumerate(names)
            if k.endswith(("_73", "_79"))
        },
    )


def inspect_actions(examples, spec):
    registry = data.d.Registry(spec["registry"])
    batches = []
    for i in range(0, len(examples), 16):
        block = examples[i : i + 16]
        b = data.d.compile_batch([q.row for q in block], registry, spec["columns"])
        batches.append((b, torch.cat([q.y for q in block]), net.links(b, spec["columns"])))
    return batches


@torch.inference_mode()
def run(path, out):
    train, spec, _ = net.setup(data.read(path, p.SEEDS))
    held = data.read(path, [83])
    test = inspect_actions(held, spec)
    raw = physical(held)
    del held
    print("batches", len(test), flush=True)
    predictions = {}
    flags = []
    log = {}

    def add(name, z, absolute):
        predictions[name] = choose(z, raw, absolute)
        flags.append(absolute)

    for k, z in simple(train, spec, test).items():
        add(k, z, k not in ("linked_ridge", "trees"))
    del train
    for v in net.VARIANTS:
        for arm in p.ARMS:
            for seed in p.SEEDS:
                model, info = net.restore(path, arm, v, seed)
                if not matches(spec, info["spec"]):
                    raise ValueError("different training specification")
                scores = [model.predict(b, x) for b, _, x in test]
                a, b = (torch.cat(q) for q in zip(*scores, strict=True))
                label = f"{arm}_{v}"
                add(f"{label}_shared_{seed}", a, True)
                add(f"{label}_{seed}", b, False)
                log[f"{label}_{seed}"] = dict(
                    history=info["history"], parameters=sum(t.numel() for t in model.parameters())
                )
                print(label, seed, flush=True)
    raw.update(names=np.array(list(predictions)), absolute=np.array(flags))
    for k in next(iter(predictions.values())):
        raw[k] = np.stack([q[k] for q in predictions.values()])
    report = summarize(raw)
    report.update(
        original=data.original(path),
        training=log,
        sha256={str(seed): checksum(path / f"{seed}.jsonl.gz") for seed in (*p.SEEDS, 83)},
    )
    with (out / "practice.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / "practice.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
