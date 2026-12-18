"""Hold every training draw and input constant while changing future civic commitments."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_renewal_data as data

c, d, f, t = data.c, data.d, data.f, data.t
prior = data.prior
predict = prior.predict
ONCE = prior.EDIT
RENEW = "renewed"
TARGETS = (ONCE, RENEW)
FORECASTS = "renewal-predictions"


def verify(before, after):
    if before.sha != after.original:
        raise ValueError("changed original fit")
    for k in set(before.data) - {"y", "years"}:
        np.testing.assert_equal(before.data[k], after.data[k])
    x, y = before.supervision("varied"), after.supervision("varied")
    if x[0].shape != y[0].shape:
        raise ValueError("different training budget")
    np.testing.assert_equal(x[1], y[1])
    for seed in f.SEEDS:
        np.testing.assert_equal(before.samples(seed), after.samples(seed))


def learn(path, out, part, parts):
    after = data.Renewed(out)
    verify(prior.Mixed(out, True), after)
    for job in prior.fits(True)[part::parts]:
        fit = f.fit if job.kind in f.m.ARCHES else predict.ctl.fit
        fit(after, path / "fits" / data.TAG, job)


def infer(path, out):
    train = data.Renewed(out)
    test, extra, _, meta = data.load(out, True)
    idx = extra["index"]
    edges = [test.edges[k] for k in idx]
    forecasts = {}
    fits = {}
    for group, folder, digest in (
        (ONCE, data.panel.prefix(True), train.original),
        (RENEW, data.TAG, train.sha),
    ):
        for job in prior.fits(True):
            name = prior.label(group, job)
            net = predict.Frozen(path / "fits" / folder, job, digest)
            np.testing.assert_equal(net.scale, train.scale)
            z = prior.predict_batch(net, test.data["state"][idx], extra["request"], edges)
            if z.shape != extra["y"].shape or not np.isfinite(z).all():
                raise ValueError("invalid prediction")
            for j, row in enumerate(extra["hashes"]):
                _, first, ix = np.unique(row, return_index=True, return_inverse=True)
                np.testing.assert_allclose(z[j], z[j, first[ix]], atol=3e-5, rtol=1e-5)
                z[j] = z[j, first[ix]]
            forecasts[name] = z
            fits[name] = net.meta
            print(name, z.shape, flush=True)
        for seed in f.SEEDS:
            pair = [forecasts[f.Run(k, group, seed).name] for k in ("graph", "transformer")]
            forecasts[f.Run(predict.MEAN, group, seed).name] = 0.5 * (pair[0] + pair[1])
    dest = out / (FORECASTS + ".npz")
    np.savez_compressed(dest, **forecasts)
    c.dump(
        out / (FORECASTS + ".json.gz"),
        dict(
            sha256=d.digest(dest),
            source=meta["source"],
            fits=fits,
            inputs=[train.original, train.sha],
        ),
    )


def load_forecasts(out, train, meta):
    file = out / (FORECASTS + ".npz")
    detail = c.read(out / (FORECASTS + ".json.gz"))
    if (
        detail["sha256"] != d.digest(file)
        or detail["source"] != meta["source"]
        or detail["inputs"] != [train.original, train.sha]
    ):
        raise ValueError("unmatched forecasts")
    with np.load(file, allow_pickle=False) as labels:
        values = dict(labels)
    for group, source in zip(TARGETS, detail["inputs"], strict=True):
        for job in prior.fits(True):
            name = prior.label(group, job)
            info = detail["fits"][name]
            if name not in values or info["data"] != source or info["run"] != vars(job):
                raise ValueError("different model")
        for seed in f.SEEDS:
            pair = [values[f.Run(k, group, seed).name] for k in ("graph", "transformer")]
            np.testing.assert_equal(
                values[f.Run(predict.MEAN, group, seed).name], 0.5 * (pair[0] + pair[1])
            )
    return values, detail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--infer", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts or (args.infer and args.parts != 1):
        parser.error("invalid shard")
    f.setup()
    if args.infer:
        infer(args.path, args.out)
    else:
        learn(args.path, args.out, args.part, args.parts)
