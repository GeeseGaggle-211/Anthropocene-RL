"""Reliance on old explicit exchange records at a fixed physical decision."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from . import supplier_probe as m


def exchange(trace, keep):
    """Replace only paid and received. There are two contiguous sides per start."""
    n, w = trace.shape
    if n % 2 or w % 4 or keep < 0 or keep > w // 4:
        raise ValueError("invalid receipt shape")
    x = trace.reshape(-1, 2, w // 4, 4)
    if not torch.equal(x[:, 0, :, :2], x[:, 1, :, :2]):
        raise ValueError("changed quote history")
    result = x.clone()
    end = w // 4 - keep
    result[:, :, :end, 2:] = x.flip(1)[:, :, :end, 2:]
    return result.reshape_as(trace)


def altered(b, keep):
    tape = exchange(b.common[:, -8:], keep)
    return replace(b, common=torch.cat([b.common[:, :-8], tape], dim=1))


@torch.inference_mode()
def counterfactual(model, batches):
    # For t, keep the true batch and its two events. In t-1 keep only
    # the latest event. At t-2 and earlier exchange all receipt quantities.
    # Each altered prefix thus advances once, with no lookahead.
    full = partial = None
    levels, costs = [], []
    for t, b in enumerate(batches):
        value, cost, _ = model(b, partial)
        levels.append(value.reshape(b.graph.size, 24, -1))
        costs.append(cost.reshape(b.graph.size, 24, -1))
        if t + 1 < len(batches):
            _, _, partial = model(altered(b, 1), full)
            if t + 2 < len(batches):
                _, _, full = model(altered(b, 0), full)
    return torch.stack(levels, 1) * model.scale + model.means, m.demean(
        torch.stack(costs, 1)
    ) * model.costs


@torch.inference_mode()
def direct(model, batches):
    """Slow prefix replay for testing. No simultaneous branches or historical caches."""
    pairs = []
    for t in range(len(batches)):
        prefix = [altered(b, min(2, max(0, 2 - (t - j)))) for j, b in enumerate(batches[: t + 1])]
        pairs.append(tuple(v[:, -1] for v in model.predict(prefix)))
    return tuple(torch.stack(rows, dim=1) for rows in zip(*pairs, strict=True))


def past_price(a, window, default, *, swap=False):
    tape = a["trace"].copy()
    if swap:
        tape[..., :-2, 2:] = tape[:, ::-1, :, :-2, 2:].copy()
    tape = tape[..., -window:, :]
    valid = (tape[..., 0] == 1) & (tape[..., 2] > 1.0e-7)
    last = (np.arange(1, window + 1) * valid).max(-1)
    pos = np.maximum(0, last - 1)
    event = np.take_along_axis(tape, pos[..., None, None], axis=-2).squeeze(-2)
    nearest = np.abs(a["bids"][..., 1:] - 4 * event[..., 1, None]).argmin(-1) + 1
    predicted = 10 * (event[..., 2] - 0.75 * event[..., 3])
    return np.where(last == 0, default, np.where(predicted > 0, nearest, 0))


def scripts(a):
    for window in (2, m.data.STEPS):
        for default in (0, 2):
            for swap in (False, True):
                name = f"return_{window}_{default}" + ("_swap" if swap else "")
                z = past_price(a, window, default, swap=swap)
                yield name, np.broadcast_to(z[..., None], (*z.shape, 8))


def compare(a, keys, price, values, via):
    """Averaged price loss for identical contemporaneous actions and physical receipts."""
    # Each question has one steady and one changing counterparty trajectory.
    t = np.arange(m.data.STEPS)[None, :]
    post = t > a["change"][:, None]
    tape = a["trace"]
    different = (tape[:, 0, :, :, 2:] != tape[:, 1, :, :, 2:]).any(-1)
    any_old = different[:, :, :-2].any(-1)
    recent = different[:, :, -2:].any(-1)
    jobs = a["jobs"][:, 0] == a["jobs"][:, 1]
    terms = a["terms"][:, 0] == a["terms"][:, 1]
    strict = jobs & terms[..., None]
    all_jobs = np.broadcast_to(post[..., None], strict.shape)
    tracked = all_jobs & any_old[..., None]
    masks = dict(
        later=all_jobs,
        changed_prefix=tracked,
        unchanged=all_jobs & ~any_old[..., None],
        recent_and_old=tracked & recent[..., None],
        older_only=tracked & ~recent[..., None],
        changed_matched_terms=tracked & strict,
        changed_same_work=tracked & jobs,
        early=tracked & (a["change"] == 2)[:, None, None],
        late=tracked & (a["change"] == 5)[:, None, None],
        eighth=tracked & (t == 7)[..., None],
    )
    short = values.max(-1, keepdims=True) - values
    ok = short <= 1e-6
    conflicts = ~(ok[:, 0] & ok[:, 1]).any(-1)
    masks["older_conflict"] = masks["older_only"] & conflicts
    masks["changed_conflict"] = tracked & conflicts
    pairs = [(k.removesuffix("_swap"), k) for k in price if k.endswith("_swap")]
    if {k for k, v in pairs} - set(price):
        raise ValueError("unpaired history intervention")

    def loss(name):
        return np.take_along_axis(short, price[name][..., None], -1).squeeze(-1)

    results = {}
    for label, mask in masks.items():
        active = mask.any((1, 2))
        record = dict(
            openings=int(active.sum()),
            comparisons=int(mask.sum()),
            incompatible=int((conflicts & mask).sum()),
            dates=int(mask.any(2).sum()),
            methods={},
        )
        results[label] = record
        if not mask.any():
            continue
        at = np.broadcast_to(mask[:, None], values.shape[:-1])
        for x, y in pairs:
            delta = loss(y) - loss(x)
            paired = delta.mean(1)
            by_root = (paired * mask).sum((1, 2))[active] / mask.sum((1, 2))[active]
            # A negative difference means that replacing the old tape helped.
            changed = price[x] != price[y]
            if (changed & ~any_old[:, None, :, None]).any():
                raise ValueError("response with identical old receipts")
            if ("_internal_" in x or x.startswith("return_2_")) and changed.any():
                raise ValueError("observational control moved")
            record["methods"][str(x)] = dict(
                original=via(loss(x)[at]),
                swapped=via(loss(y)[at]),
                change=via(delta[at]),
                changed=int(changed[at].sum()),
                both_correct=via((loss(x) <= 1e-6).all(1)[mask]),
                swapped_correct=via((loss(y) <= 1e-6).all(1)[mask]),
                root_change=via(by_root),
                better_roots=int((by_root < -1e-6).sum()),
                worse_roots=int((by_root > 1e-6).sum()),
            )
    # Non-swapped methods have no input dependency on the older explicit tape.
    no_prior = [str(k) for k in keys if "_current" in k or "_recent" in k or "_reset_" in k]
    return dict(masks=results, unaffected_by_construction=no_prior)


@torch.inference_mode()
def replay(model, batches, tag, original):
    # Use the first paired chunk for a direct (quadratic) prefix test. Include
    # current and recent modes as controls even though they have no carry.
    check = [b for b, _, _ in batches[0]]
    slow = direct(model, check)
    checks = counterfactual(model, check)
    for a, b in zip(slow, checks, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    if model.mode in ("current", "recent"):
        for j, k in enumerate(("levels", "cost")):
            np.testing.assert_array_equal(original[tag + "_" + k][: len(slow[j])], slow[j].numpy())
        return {}
    changed = [checks, *[counterfactual(model, [b for b, _, _ in chunk]) for chunk in batches[1:]]]
    records = {}
    for j, k in enumerate(("levels", "cost")):
        key = tag + "_" + k
        records[key + "_swap"] = torch.cat([x[j] for x in changed]).numpy()
        if model.mode == "internal":
            np.testing.assert_array_equal(original[key], records[key + "_swap"])
    return records


def assert_unchanged(a, estimates):
    tape = a["trace"]
    same = (tape[:, 0, :, :-2, 2:] == tape[:, 1, :, :-2, 2:]).all((-1, -2))
    keep = np.broadcast_to(same[:, None], a["action"].shape).reshape(-1, m.data.STEPS)
    for k, x in estimates.items():
        if k.endswith("_swap"):
            baseline = estimates[k.removesuffix("_swap")]
            np.testing.assert_array_equal(x[keep], baseline[keep])
