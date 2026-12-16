"""Where does information about a cattle bid survive? Diagnostic linear probes only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from . import transition_bids as experiment

market = experiment.market
c, d, f, t = market.c, market.d, market.f, market.t
m = f.m
predict = market.refresh.predict
IX = experiment.IX
STEP = 1
LOW, HIGH = (market.OPTIONS.index(k) for k in ("low", "buy"))


def affine(net, x, topology):
    """Capture only public features available at inference. Verify the exact response."""
    pieces = []
    coefficients = []
    intercept = 0.0
    handles = []

    def add(module, row, local):
        def before(layer, args):
            v = args[0]
            pieces.append(v[:, IX] if local else v)

        nonlocal intercept
        handles.append(module.register_forward_pre_hook(before))
        coefficients.append(module.weight[row])
        intercept += float(module.bias[row])

    with torch.inference_mode():
        add(net.global_regions, IX * net.h + STEP, False)
        if net.kind != "flat":
            add(net.responses[-1], STEP, True)
        try:
            edges = m.batch_edges(topology, x.shape[1]) if net.graph else None
            y = net(torch.from_numpy(x), edges)[:, :, STEP, IX]
        finally:
            for handle in handles:
                handle.remove()
        z = torch.cat(pieces, dim=1)
        torch.testing.assert_close(
            z @ torch.cat(coefficients) + intercept, y.flatten(), rtol=1e-5, atol=5e-6
        )
        return z.numpy().reshape(*x.shape[:2], -1), y.numpy()


def ridge(x, y, other):
    """One fixed diagnostic regression. No tuning and no normalization on other."""
    if x.shape[:2] != y.shape or x.ndim != 3 or other.ndim != 3 or x.shape[-1] != other.shape[-1]:
        raise ValueError("unpaired diagnostic")
    train = x.reshape(-1, x.shape[-1]).astype(np.float64)
    selected = train.std(0) > 1e-5
    if not selected.any():
        return [np.full(u.shape[:2], float(y.mean())) for u in (x, other)]
    a = train[:, selected]
    origin = a.mean(0)
    unit = np.maximum(0.1, a.std(0))
    model = Ridge(alpha=100.0, solver="cholesky").fit((a - origin) / unit, y.flatten())
    return [
        model.predict((u.reshape(-1, u.shape[-1])[:, selected] - origin) / unit).reshape(
            u.shape[:2]
        )
        for u in (x, other)
    ]


def exposure(panel):
    outcomes = panel.data["y"]
    valid = np.isfinite(outcomes)
    present = valid[:, :, :, IX]
    confirmed = present & (outcomes[:, :, :, IX] >= 0.5)
    paired = valid[:, 1:] & valid[:, :1]
    changed = confirmed[:, 1:] & present[:, :1]
    details = {}
    if confirmed[:, 0].any():
        raise ValueError("reference delivered unexpected livestock")
    for seed in f.SEEDS:
        menus = panel.samples(seed)
        details[seed] = dict(
            menus=menus.size,
            withCattle=int((menus >= panel.original).sum()),
            cells=int(valid[menus].sum()),
            positive=int(confirmed[menus].sum()),
            contrasts=int(paired[menus].sum()),
            changed=int(changed[menus].sum()),
            second=int(present[menus][:, :, :, STEP].sum()),
            positiveSecond=int(confirmed[menus][:, :, :, STEP].sum()),
        )
    return details


def read(out):
    source = c.read(out / "bid-inspection.json.gz")
    train, _ = market.load(out, False)
    held, digest = market.load(out, True)
    file = out / "bid-inspection.npz"
    if digest != source["source"] or d.digest(file) != source["sha256"]:
        raise ValueError("unmatched quote intervention")
    with np.load(file, allow_pickle=False) as bundle:
        offers = dict(bundle)
    np.testing.assert_equal(offers["key"], held["key"])
    np.testing.assert_equal(offers["bids"], experiment.BIDS)
    np.testing.assert_equal(offers["asks"], experiment.ASKS)
    slab = out / "bid-floor.npz"
    info = c.read(out / "bid-floor.json.gz")
    if digest != info["source"] or d.digest(slab) != info["sha256"]:
        raise ValueError("unmatched floor control")
    with np.load(slab, allow_pickle=False) as bundle:
        floor = dict(bundle)
    np.testing.assert_equal(floor["key"], held["key"])
    np.testing.assert_equal(floor["bids"], experiment.FLOOR_BIDS)
    np.testing.assert_equal(floor["asks"], [140])
    for bid in (141, 164):
        for field in ("request", "y"):
            main = offers[field][:, experiment.BIDS.index(bid)]
            control = floor[field][:, experiment.FLOOR_BIDS.index(bid)]
            np.testing.assert_equal(main[:, :1] if field == "y" else main, control)
    training = m.assemble(train["state"], train["request"])
    testing = m.assemble(
        held["state"],
        np.concatenate((held["request"], offers["request"], floor["request"]), axis=1),
    )
    return train, held, offers, floor, training, testing


def rates(y, estimate):
    y, q = np.broadcast_arrays(y, estimate)
    if not np.isfinite(q).all():
        raise ValueError("nonfinite forecast")
    valid = np.isfinite(y)
    if not valid.any():
        return dict(n=0)
    actual = y[valid]
    guessed = q[valid]
    return dict(
        n=int(valid.sum()),
        actual=float(actual.mean()),
        forecast=float(guessed.mean()),
        positive=int((actual >= 0.5).sum()),
        detected=int(((actual >= 0.5) & (guessed >= 0.5)).sum()),
        false=int(((actual < 0.5) & (guessed >= 0.5)).sum()),
        mae=float(np.mean(np.abs(actual - guessed))),
    )


def endpoints(y, estimate):
    return dict(
        all=rates(y, estimate),
        high=rates(y[:, HIGH], estimate[:, HIGH]),
        low=rates(y[:, LOW], estimate[:, LOW]),
        higher=int((estimate[:, HIGH] - estimate[:, LOW] > 1e-7).sum()),
    )


def quotes(y, estimate):
    # One estimate per buyer and bid, broadcast to the unknown seller alternatives.
    bids = experiment.BIDS
    hidden = estimate[:, :, None]
    result = dict(all=rates(y, hidden), inner=rates(y[:, 1:-1], hidden[:, 1:-1]))
    for j, ask in enumerate(experiment.ASKS):
        a, b = (bids.index(k) for k in (ask - 1, ask))
        step = y[:, b, j] - y[:, a, j]
        gain = estimate[:, b] - estimate[:, a]
        result[ask] = dict(
            all=rates(y[:, :, j], estimate),
            inner=rates(y[:, 1:-1, j], estimate[:, 1:-1]),
            change=rates(step, gain),
            both=int(
                (
                    (y[:, b, j] > 0)
                    & (y[:, a, j] == 0)
                    & (estimate[:, b] >= 0.5)
                    & (estimate[:, a] < 0.5)
                ).sum()
            ),
        )
    return result


def crossing(y, estimate):
    a, b = (experiment.FLOOR_BIDS.index(k) for k in (149, 150))
    return dict(
        below=rates(y[:, a], estimate[:, a]),
        at=rates(y[:, b], estimate[:, b]),
        change=rates(y[:, b] - y[:, a], estimate[:, b] - estimate[:, a]),
        both=int(
            (
                (y[:, a] == 0) & (y[:, b] > 0) & (estimate[:, a] < 0.5) & (estimate[:, b] >= 0.5)
            ).sum()
        ),
    )


def bounds(y):
    valid = np.isfinite(y).all(-1)
    complete = y[valid]
    med = np.median(complete, axis=1)[:, None]
    expected = complete >= 0.5
    return dict(
        groups=len(complete),
        conflicts=int((expected.any(1) & ~expected.all(1)).sum()),
        floor=rates(complete, med),
    )


def run(path, out):
    f.setup()
    panel = market.Enriched(out)
    train, held, offers, floor, x, q = read(out)
    scale = panel.reference
    data = c.read(out / "cattle-scores.json.gz")
    np.testing.assert_equal(scale, np.array(data["scale"]))
    rms = float(scale[STEP, IX])
    if any(
        (t.units(b["opening"], b["scheduled"], b["horizons"], False)[:, STEP, IX] != 1).any()
        or b["opening"][:, IX].any()
        for b in (train, held)
    ):
        raise ValueError("changed animal units")
    train_y, held_y = (b["y"][:, :, STEP, IX] for b in (train, held))
    train_goal = np.arcsinh(train_y) / rms
    if not np.isfinite(train_goal).all():
        raise ValueError("missing fit label")
    edges = [market.topology(b) for b in (train, held)]
    observed = {}
    forecasts = {}
    offset = len(market.OPTIONS)
    end = offset + len(experiment.BIDS)

    def save(key, a, b):
        fit, test = (
            np.maximum(0, np.sinh(np.clip(v.astype(np.float64) * rms, -30.0, 30.0))) for v in (a, b)
        )
        observed[key] = dict(
            fit=endpoints(train_y, fit),
            inspection=endpoints(held_y, test[:, :offset]),
            quotes=quotes(offers["y"], test[:, offset:end]),
            floor=crossing(floor["y"][:, :, 0], test[:, end:]),
        )
        forecasts[key] = np.concatenate((fit.flatten(), test.flatten()))

    for label, limit in (("state", f.r.STATIC), ("raw", m.CHANNELS)):
        save(
            label,
            *ridge(
                x[..., :limit].reshape(*x.shape[:2], -1),
                train_goal,
                q[..., :limit].reshape(*q.shape[:2], -1),
            ),
        )
    if d.digest(out / "cattle-forecasts.npz") != data["sha256"] or data["fit"] != panel.sha:
        raise ValueError("changed cattle comparison")
    with np.load(out / "cattle-forecasts.npz", allow_pickle=False) as prev:
        for stage in ("initial", "decision", "cattle"):
            for spec in market.jobs():
                key = stage + "-" + spec.name
                if stage == "initial":
                    if spec.kind not in m.ARCHES:
                        continue
                    torch.manual_seed(spec.seed)
                    net = m.Network(spec.kind, len(panel.horizons)).eval()
                else:
                    model = predict.Frozen(
                        path / "fits" / stage,
                        spec,
                        panel.sha if stage == "cattle" else panel.previous,
                    )
                    net = model.net
                if net is None:
                    a, b = [
                        model.score(u, v)[:, :, STEP, IX]
                        for u, v in zip((x, q), edges, strict=True)
                    ]
                else:
                    (left, a), (right, b) = [
                        affine(net, u, v) for u, v in zip((x, q), edges, strict=True)
                    ]
                    save(key + "-linear", *ridge(left, train_goal, right))
                    save(key + "-scalar", *ridge(a[..., None], train_goal, b[..., None]))
                if stage != "initial":
                    np.testing.assert_allclose(
                        b[:, :offset], prev[key][:, :, STEP, IX], rtol=1e-5, atol=3e-5
                    )
                save(key, a, b)
            print(stage, len(observed), flush=True)
    table = out / "bid-forecasts.npz"
    np.savez_compressed(table, **forecasts)
    c.dump(
        out / "bid-scores.json.gz",
        dict(
            source=d.digest(out / "bid-inspection.npz"),
            floor=d.digest(out / "bid-floor.npz"),
            forecasts=d.digest(table),
            shapes=[x.shape[:2], q.shape[:2]],
            rms=rms,
            exposure=exposure(panel),
            publicLimits=bounds(offers["y"]),
            innerLimits=bounds(offers["y"][:, 1:-1]),
            results=observed,
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    args = a.parse_args()
    run(args.path, args.out)
