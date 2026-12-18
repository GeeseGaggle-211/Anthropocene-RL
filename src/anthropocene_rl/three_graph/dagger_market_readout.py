"""Linear probes of livestock effects using actual, frozen last-layer features."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from . import dagger_market_fit as fit

d, c, f, market = fit.d, fit.c, fit.f, fit.market
forest = fit.control.control
TARGETS = market.TARGETS
IX = [d.t.INDEX[key] for key in TARGETS]
N = len(market.BIDS)
START = 13
VERSION = "cattle-readout-v1"


def models(guard):
    yield "terms", "ridge", 73
    yield "products", "ridge", 73
    for seed in d.f.SEEDS:
        yield "raw", "trees", seed
        for kind in d.KINDS:
            yield "random", kind, seed
            yield fit.BASE, kind, seed
            for heavy in (False, True) if guard else (False,):
                for style in market.STYLES:
                    yield style + ("75" if heavy else ""), kind, seed


def exposure(out, ledger):
    """Count effects receiving supervision on the actual incoming draws, before clipping."""
    base = d.old("fit")
    rms = d.scale(base)
    old = d.Library([base], rms)
    for style in market.STYLES:
        panel = fit.training(out, style)
        right = d.Library([panel], rms)
        for seed in d.f.SEEDS:
            rng = np.random.default_rng(seed)
            x, y = (p.draw(rng, f.UPDATES, 8) for p in (old, right))
            drawn = d.SIGN([x.tolist(), y.tolist()])
            if any(ledger[f"{style}-{kind}-{seed}"]["draw"] != drawn for kind in d.KINDS):
                raise ValueError("different incoming draws")
            z = right.y.numpy()[y]
            effect = z[:, :, 1:] - z[:, :, :1]
            count = np.isfinite(effect).sum((1, 2, 3, 4))
            channel = effect[:, :, :, 1, d.t.INDEX["animalsTraded"]]
            active = (np.isfinite(channel) & (channel != 0)).sum((1, 2))
            yield dict(
                style=style,
                seed=seed,
                draw=drawn,
                cells=int(count.sum()),
                observed=int(np.isfinite(channel).sum()),
                active=int(active.sum()),
                saturatedAtZero=int((np.abs(channel) > 1).sum()),
                meanShare=float(np.mean(active / count)),
                blankBatches=int((active == 0).sum()),
            )


def load(path, style, kind, seed):
    if kind not in d.KINDS:
        return None, None
    if style == fit.BASE:
        model, _, info = f.restore(path, f.Run(kind, seed, fit.BASE, 0))
        return model, info["sha256"]
    torch.manual_seed(seed)
    net = d.m.Network(kind, len(d.H))
    if style == "random":
        digest = hashlib.sha256()
        for item in net.state_dict().values():
            digest.update(item.numpy().tobytes())
        return net.eval(), digest.hexdigest()
    key = f"{style}-{kind}-{seed}"
    info = fit.read(path, key)
    data = d.read_array(fit.location(path, key)[0])
    data.pop("scale")
    net.load_state_dict({k: torch.from_numpy(v) for k, v in data.items()})
    return net.eval(), info["sha256"]


@torch.inference_mode()
def last(model, x, edges):
    """Observe the projection inputs. Check the existing forecasts can be reconstructed."""
    inputs = {}
    layers = [model.global_regions]
    if model.kind != "flat":
        layers.append(model.responses[-1])

    def save(layer, args):
        inputs[layer] = args[0]

    handles = [layer.register_forward_pre_hook(save) for layer in layers]
    try:
        links = d.m.batch_edges(edges, x.shape[1]) if model.graph else None
        actual = model(torch.from_numpy(x), links)
    finally:
        for h in handles:
            h.remove()
    n, k = x.shape[:2]
    hidden = inputs[layers[0]]
    pred = layers[0](hidden).view(-1, d.t.D, len(d.H))
    local = None
    if len(layers) > 1:
        z = inputs[layers[1]]
        pred = pred + layers[1](z)
        local = z[:, IX].view(n, k, len(IX), -1).numpy()
    torch.testing.assert_close(
        actual, pred.transpose(1, 2).reshape_as(actual), rtol=1e-6, atol=1e-6
    )
    return hidden.view(n, k, -1).numpy(), local


def delta(x):
    return x - x[:, :1]


def features(model, style, q):
    req = q.b["request"]
    terms = req[:, START:, d.r.IX["herd"]][:, :, [6, 2]]
    if terms.shape != (q.rows, N, 2):
        raise ValueError("wrong bid shape")
    if model is None:
        if style == "terms":
            return delta(terms), None
        state = q.b["state"].reshape(q.rows, 1, -1)
        if style == "raw":
            return np.concatenate(
                [terms, np.broadcast_to(state, (q.rows, N, state.shape[-1]))], -1
            ), None
        if style != "products":
            raise ValueError("unknown control")
        basis = np.concatenate([np.ones((q.rows, 1, 1)), state], -1)
        return (delta(terms)[..., None] * basis[:, :, None]).reshape(q.rows, N, -1), None
    layers = []
    for lo in range(0, q.rows, 16):
        rows = slice(lo, lo + 16)
        # Keep continuity when building displacements. It is not the low bid.
        x = d.m.assemble(q.b["state"][rows], req[rows][:, [0, *range(START, START + N)]])
        layers.append(last(model, x[:, 1:].copy(), q.edges[rows]))
    a = delta(np.concatenate([p[0] for p in layers], 0)).astype(np.float64)
    z = (
        None
        if model.kind == "flat"
        else delta(np.concatenate([p[1] for p in layers], 0)).astype(np.float64)
    )
    return a, z


def design(data, j):
    a, z = data
    return a if z is None else np.concatenate([a, z[:, :, j]], -1)


def linear(x, y):
    if not np.all(x[:, 0] == 0) or not np.all(y[:, 0] == 0):
        raise ValueError("unanchored design")
    data = x[:, 1:].reshape(-1, x.shape[-1]).astype(np.float64)
    spread = np.sqrt(np.mean(data**2, axis=0))
    keep = spread > 0
    w = np.zeros((data.shape[1], 2))
    if keep.any():
        model = Ridge(alpha=100.0, fit_intercept=False, solver="cholesky")
        model.fit(data[:, keep] / spread[keep], y[:, 1:].reshape(-1, 2))
        w[keep] = model.coef_.T / spread[keep, None]
    return dict(w=w)


def fit_probes(q, data, kind, seed):
    q.check("fit")
    y = delta(np.take(q.b["y"][:, START:, :2], IX, -1))
    if not np.isfinite(y).all():
        raise ValueError("missing target in development of readouts")
    train = np.repeat(np.arange(q.rows), 1 + (q.b["step"] == 1))
    params = {}
    for j, key in enumerate(TARGETS):
        x = design(data, j)[train]
        goal = y[train, :, :, j]
        if kind == "trees":
            # Include the low identity (zero) and subtract its fitted value at prediction time.
            values = forest.estimate(x, goal, np.ones(len(train) * N), kind, seed)[0]
        else:
            values = linear(x, goal)
        params.update({key + "/" + k: v for k, v in values.items()})
    return params


def apply(data, params, kind):
    outcomes = []
    for j, key in enumerate(TARGETS):
        prefix = key + "/"
        w = {k.removeprefix(prefix): v for k, v in params.items() if k.startswith(prefix)}
        x = design(data, j)
        estimate = delta(forest.predict(w, x)) if kind == "trees" else x @ w["w"]
        outcomes.append(estimate)
    z = np.stack(outcomes, -1)
    names = list(market.BIDS)
    return np.stack([z[:, names.index(a)] - z[:, names.index(b)] for a, b in market.CONTRASTS], 1)


def run(path, out, inspection):
    folder = out / "market/readout"
    ledger = c.read(out / "market/fits.json.gz")
    guard = bool(c.read(out / "market/guard.json.gz")["alarms"])
    folder.mkdir(exist_ok=True, parents=True)
    split = ("inspection",) if inspection else ("fit", "dev")
    panels = {s: market.load(out, s) for s in split}
    prior = c.read(folder / "models.json.gz") if inspection else {}
    rows = {}
    results = {s: [] for s in split}
    for style, kind, seed in models(guard):
        name = f"{style}-{kind}-{seed}"
        model, source = load(path, style, kind, seed)
        if name in ledger and ledger[name]["sha256"] != source:
            raise ValueError("different frozen weights")
        file = path / "market/readout" / (name + ".npz")
        if inspection:
            info = prior[name]
            if source != info["source"] or info["sha256"] != d.f.data.digest(file):
                raise ValueError("changed readout")
            params = d.read_array(file)
        for k, q in panels.items():
            data = features(model, style, q)
            if k == "fit":
                params = fit_probes(q, data, kind, seed)
                d.save_array(file, **params)
                info = dict(
                    source=source, sha256=d.f.data.digest(file), origin=q.origin, version=VERSION
                )
            values = apply(data, params, kind)
            market.paired(q, values)
            idx = fit.repeated(q)
            if idx:
                np.testing.assert_allclose(
                    values[idx], values[np.array(idx) - 2], rtol=2e-5, atol=2e-5
                )
            results[k].append(values)
        rows[name] = info
        print(name, flush=True)
    if not inspection:
        c.dump(folder / "models.json.gz", rows)
        fit.tables.write(folder / "exposure.csv", exposure(out, ledger))
    elif rows != prior:
        raise ValueError("changed readout panel")
    for k, q in panels.items():
        scores = np.stack(results[k])
        d.save_array(
            folder / (k + ".npz"),
            runs=list(rows),
            delta=scores,
            origin=q.origin,
            weights=[r["sha256"] for r in rows.values()],
        )
        fit.tables.write(folder / (k + ".csv"), fit.score_rows(q, rows, scores))


def verify(out, final=True):
    folder = out / "market/readout"
    ledger = c.read(out / "market/fits.json.gz")
    rows = c.read(folder / "models.json.gz")
    guard = bool(c.read(out / "market/guard.json.gz")["alarms"])
    base = market.load(out, "fit")
    if list(rows) != [f"{style}-{kind}-{seed}" for style, kind, seed in models(guard)]:
        raise ValueError("different representation controls")
    for key, meta in rows.items():
        if (meta["origin"], meta["version"]) != (base.origin, VERSION):
            raise ValueError("different fit input")
        if key in ledger and ledger[key]["sha256"] != meta["source"]:
            raise ValueError("changed readout input")
    fit.tables.verify_rows(folder / "exposure.csv", exposure(out, ledger))
    for split in d.SPLITS if final else ("fit", "dev"):
        q = market.load(out, split)
        scores = d.read_array(folder / (split + ".npz"))
        if (
            list(scores["runs"]) != list(rows)
            or str(scores["origin"]) != q.origin
            or list(scores["weights"]) != [r["sha256"] for r in rows.values()]
        ):
            raise ValueError("changed readout ledger")
        for pred in scores["delta"]:
            market.paired(q, pred)
            for i in fit.repeated(q):
                np.testing.assert_allclose(pred[i], pred[i - 2], rtol=2e-5, atol=2e-5)
        fit.tables.verify_rows(folder / (split + ".csv"), fit.score_rows(q, rows, scores["delta"]))
        print("verified representation check", split, len(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("mode", choices=("fit", "verify", "inspection"))
    p.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    args = p.parse_args()
    d.f.setup()
    if args.mode == "verify":
        verify(args.out, False)
    else:
        run(args.path, args.out, args.mode == "inspection")


if __name__ == "__main__":
    main()
