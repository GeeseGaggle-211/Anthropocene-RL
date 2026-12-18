"""Linear readouts of frozen counterfactual forecasts for previously unscored services."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import transition_craft_fit as factor
from . import transition_services as data

f, d, c, t, w = data.f, data.d, data.c, data.t, data.w
predict = factor.predict
ctl = predict.ctl
CONTROL = "public"
RANDOM = "random"
STAGES = (factor.PREVIOUS, factor.MIX, RANDOM, CONTROL)
PUBLIC = ("mean", "blind", "bands", "no-preview", "ridge", "trees")


def units(people, scheduled):
    """Only opening population and scheduled time set these scales."""
    n = np.maximum(np.asarray(people, dtype=np.float64), 1)
    scale = np.ones((len(n), len(c.HORIZONS), len(data.FIELDS)))
    scale[:, :, : len(data.FLOWS)] = (n * scheduled / 100)[:, None, None] * np.asarray(c.HORIZONS)[
        None, :, None
    ]
    scale[:, :, data.IX["exposure"]] = 0.01
    if not np.isfinite(scale).all() or scale.min() <= 0:
        raise ValueError("invalid units")
    return scale[:, None]


def invert(z, scale):
    y = np.maximum(0, np.sinh(np.clip(z.astype(np.float64), -30, 30)) * scale)
    for k in ("housing", "clothing"):
        ix = data.IX[k]
        y[..., ix] = np.minimum(y[..., ix], 1)
    return y


class Panel:
    def __init__(self, out, held):
        self.base = f.Panel(out, False, held)
        self.payload, checksum = data.study.load(out, self.base)
        i = self.payload["index"]
        self.states = self.base.data["state"][i]
        self.orders = self.payload["request"]
        self.links = [self.base.edges[j] for j in i]
        self.units = units(
            self.base.data["opening"][i, t.INDEX["people"]], self.base.data["scheduled"][i]
        )
        self.y, self.bands, self.sha = data.load(out, held, self.payload, checksum)
        self.factors = checksum
        self.held = held
        if self.orders.shape[:2] != self.y.shape[:2] or self.orders.shape[1] != 7 + int(held):
            raise ValueError("wrong service panel")

    def public(self, kind):
        x = f.m.assemble(self.states, self.orders, outlook=kind != "no-preview")
        if kind == "bands":
            body = self.orders[..., f.r.ORDER :]
            return np.concatenate([body, body - body[:, :1]], axis=-1)
        return x


def specifications():
    for name in PUBLIC:
        for seed in f.SEEDS if name == "trees" else f.SEEDS[:1]:
            yield CONTROL, f.Run(name, "common", seed)
    for seed in f.SEEDS:
        for kind in f.m.ARCHES:
            yield RANDOM, f.Run(kind, "common", seed)
    for stage, run in factor.methods():
        if run.kind != "mean":
            yield stage, run
    for stage in (factor.PREVIOUS, factor.MIX):
        for run in predict.paired(False):
            if run.variant == "full" and (stage == factor.PREVIOUS or run.curriculum == "varied"):
                yield stage, run


def path_for(path, stage, run):
    return path / "service-probes" / stage / (run.name + ".npz")


def response_features(z):
    if not np.isfinite(z).all() or z.shape[2:] != (len(c.HORIZONS), t.D):
        raise ValueError("invalid public prediction")
    return np.concatenate([z, z - z[:, :1]], axis=-1)


def inputs(path, stage, run, train, test, source):
    if stage == CONTROL:
        return train.public(run.kind), test.public(run.kind), []
    if run.kind == predict.MEAN:
        parts = [
            inputs(path, stage, f.Run(name, run.curriculum, run.seed), train, test, source)
            for name in ("graph", "transformer")
        ]
        return (
            (parts[0][0] + parts[1][0]) / 2,
            (parts[0][1] + parts[1][1]) / 2,
            parts[0][2] + parts[1][2],
        )
    if stage == RANDOM:
        torch.manual_seed(run.seed)
        net = f.m.Network(run.kind, len(c.HORIZONS)).eval()

        class Random:
            @torch.no_grad()
            def score(self, x, links):
                edges = f.m.batch_edges(links, x.shape[1]) if net.graph else None
                return net(torch.from_numpy(x), edges).numpy()

        obj = Random()
        weights = []
    else:
        obj = predict.Frozen(path / "fits" / stage, run, source[stage])
        weights = [obj.meta["sha256"]]

    def from_public(panel, limit=None):
        return factor.shared.predict_batch(
            obj, panel.states[:limit], panel.orders[:limit], panel.links[:limit]
        )

    earlier = from_public(train)
    if stage == RANDOM:
        later = from_public(test)
    else:
        # Use the exact original held columns, labelled by the same fit and source.
        file = path / "predictions" / factor.MIX / (stage + "-" + run.name + ".npz")
        with np.load(file, allow_pickle=False) as b:
            if b["weights"] != weights[0] or b["source"] != test.factors:
                raise ValueError("different forecast archive")
            later = b["z"][:, factor.FACTOR]
        np.testing.assert_allclose(from_public(test, 8), later[:8], atol=3e-5, rtol=1e-5)
    return response_features(earlier), response_features(later), weights


def code():
    return w.pc.signature(
        [f.training_code(), d.digest(Path(data.__file__)), d.digest(Path(__file__))]
    )


def signature(train, test, source, stage, run):
    return w.pc.signature([train.sha, test.sha, source, code(), stage, run.name])


def regression_features(x, method):
    # sklearn trees compare float32 feature values with double-precision
    # thresholds. Match the original tree control at both fit and replay.
    dtype = np.float32 if method == "trees" else np.float64
    return np.asarray(x, dtype=dtype)


def stage_fit(path, out, part, parts):
    f.setup()
    train, test = Panel(out, False), Panel(out, True)
    source = {factor.PREVIOUS: train.base.sha, factor.MIX: factor.Panel(out).sha}
    goal = np.arcsinh(train.y / train.units)
    support = np.isfinite(goal).sum((0, 1))
    if np.any(support <= 0):
        raise ValueError("missing fit field")
    coeff = np.ones(np.prod(goal.shape[:2]))
    for stage, run in list(specifications())[part::parts]:
        dest = path_for(path, stage, run)
        dest.parent.mkdir(exist_ok=True, parents=True)
        config = signature(train, test, source, stage, run)
        if dest.exists():
            with np.load(dest, allow_pickle=False) as old:
                if old["config"] == config:
                    continue
        a, b, weights = inputs(path, stage, run, train, test, source)
        method = (
            run.kind if stage == CONTROL and run.kind in ("mean", "blind", "trees") else "ridge"
        )
        model, count = ctl.estimate(regression_features(a, method), goal, coeff, method, run.seed)
        z = ctl.predict(model, regression_features(b, method))
        if not np.isfinite(z).all() or z.shape != test.y.shape:
            raise ValueError("bad readout")
        np.savez_compressed(
            dest, config=config, z=z, weights=np.asarray(weights, dtype="U64"), params=count
        )
        print(stage, run.name, count, flush=True)
        del a, b, z, model


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    args = a.parse_args()
    if not 0 <= args.part < args.parts:
        a.error("invalid split")
    stage_fit(args.path, args.out, args.part, args.parts)
