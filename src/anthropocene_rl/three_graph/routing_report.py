"""Role-specific connections, matched product controls and frozen link interventions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import compression_report as cr
from . import opportunity_data as d
from . import opportunity_probe as p
from . import opportunity_report as r
from . import routing_probe as net
from . import transfer_data as t
from . import transfer_report as tr
from .landscape_report import checksum, matches


def support(train, spec):
    meta = net.table(spec["columns"])
    check = net.Binder(spec, "economic")
    coords = [check.inputs(b) for b, _, _ in train]
    varying, controls = [torch.cat(q).std(0) > 1e-6 for q in zip(*coords, strict=True)]
    meta["variable_in_fit"] = [
        name for name, keep in zip(meta["variables"], varying, strict=True) if keep
    ]
    meta["controls"] = {
        k: [d.ACTION_NAMES[i] for i in indices if controls[i]]
        for k, indices in zip(d.FOOD_JOBS, check.indices, strict=True)
    }
    meta["varying_links"] = {
        v: dict(
            zip(
                d.FOOD_JOBS,
                net.adjacency(spec["columns"], v)[1][:, varying].sum(1).tolist(),
                strict=True,
            )
        )
        for v in net.VARIANTS
    }
    return meta


def products(binder, b):
    """All permitted linear interactions between variables available to each local module."""
    v, u = binder.inputs(b)
    blocks = [b.x]
    for row, columns in zip(binder.links, binder.indices, strict=True):
        local = v[:, row][b.owner]
        blocks.append((local[:, :, None] * u[:, None, columns]).flatten(1))
    return torch.cat(blocks, 1)


def ridge(binder, train):
    """Same ridge solution as landscape_controls, streaming fixed-size menus in double."""
    gram, cross, count, sums = 0, 0, 0, 0
    for b, y, _ in train:
        n = b.graph.size
        x = p.center(products(binder, b), b.owner, n).double()
        target = p.center(y, b.owner, n).double()
        wt = 1 / torch.bincount(b.owner, minlength=n)[b.owner, None].double()
        gram = gram + x.T @ (x * wt)
        cross = cross + x.T @ (target * wt)
        count += len(x)
        # Raw variance for the feature scales uses unweighted, centered rows.
        sums = sums + torch.stack([x.sum(0), x.square().sum(0)])
    sd = ((sums[1] - sums[0].square() / count) / (count - 1)).clamp_min(0.05**2).sqrt()
    # Rescale the penalty instead of building a second standardized design.
    return torch.linalg.solve(gram + 0.1 * torch.diag(sd.square()), cross).float()


@torch.inference_mode()
def forecasts(model, batches, *, perturb):
    registered = model.measured.links
    if perturb:
        original = registered.clone()
        alt = net.adjacency(model.measured.columns, "shuffled")[1]
        if not torch.equal(original, net.adjacency(model.measured.columns, "economic")[1]):
            raise ValueError("only trained economic links may be intervened on")
    group = {}
    for b, _, x in batches:
        a, m = model.predict(b, x)
        group.setdefault("shared", []).append(a)
        group.setdefault("cost", []).append(m)
        if perturb:
            try:
                registered.copy_(alt)
                unchanged, alt_m = model.predict(b, x)
                if not torch.equal(a, unchanged):
                    raise ValueError("changing links affected the shared forecast")
                group.setdefault("postfit", []).append(alt_m)
            finally:
                registered.copy_(original)
    return {k: torch.cat(v) for k, v in group.items()}


def reports(raw, key, out):
    c, cross = cr.choices_report(raw, key, out)
    if raw["cube_policies"].tolist() != raw["cross_names"].tolist():
        raise ValueError("different methods forecast the test sets")
    # Average within a native pair before comparing methods. The 16 skill states,
    # two lake settings, and multiple proposals are all related observations.
    ref = r.arrays(out / f"transfer-{key}.npz")
    food = ref["truth"].astype(float)[..., 0].mean(-1)
    losses = tr.regret(food, raw["cube_score"].argmax(-1)).mean(axis=(2, 3))
    names = raw["cube_policies"].tolist()
    panel = {"cube": dict(zip(names, losses, strict=True))}
    ix = 0
    for label in cr.PANELS:
        data = r.arrays(out / f"{label}.npz")
        end = ix + len(data["sizes"])
        cols = {
            k[6:]: v[:, ix:end]
            for k, v in raw.items()
            if k.startswith("cross_") and k != "cross_names"
        }
        values, _ = cr.irregular_scores(cols, data)
        panel[label] = dict(zip(names, values["mixed"], strict=True))
        ix = end

    def stats(contrast):
        return dict(
            mean=round(float(contrast.mean()), 6),
            wins=int((contrast < -tr.EPS).sum()),
            losses=int((contrast > tr.EPS).sum()),
            roots=len(contrast),
        )

    diff = {}
    for label, group in panel.items():
        diff[label] = {}
        for k in (*p.ARMS, "role_ridge"):
            scores = r.pool_seeds(group)
            diff[label][k] = {
                control: stats(scores[f"{k}_economic"] - scores[f"{k}_{control}"])
                for control in ("shuffled", "dense", "postfit")
                if f"{k}_{control}" in scores
            }
    return dict(cube=c, cross=cross, economic_minus_control=diff)


@torch.inference_mode()
def run(path, out, aided):
    key = "band" if aided else "public"
    held = t.read(path, [83])
    train, spec, _ = net.prepared(t.read(path, p.SEEDS), aided)
    test = t.build(held, aided, d.Registry(spec["registry"]), spec["columns"])
    extra, sizes, hashes = cr.irregular(path, out, aided, spec)
    old = r.arrays(out / f"transfer-{key}.npz")
    for field, x in tr.physical(held).items():
        if not np.array_equal(old[field], x):
            raise ValueError("test panel changed")
    del held
    hashes.update({f"{s}.jsonl": checksum(path / f"{s}.jsonl") for s in (*p.SEEDS, 83)})
    cube, cross, meta = {}, {}, {}

    def keep(name, pred, other):
        if name in cube:
            raise ValueError("duplicate row")
        cube[name] = tr.compact(pred)
        cross[name] = cr.choices(other, sizes)

    for v in net.VARIANTS:
        binder = net.Binder(spec, v)
        w = ridge(binder, train)

        def control(inputs, binder=binder, w=w):
            return torch.cat([products(binder, b) @ w for b, _, _ in inputs])

        keep(f"role_ridge_{v}", control(test), control(extra))
        print(key, v, "control", len(w), flush=True)
        for arm in p.ARMS:
            for seed in p.SEEDS:
                m, payload = net.load(path, aided, arm, v, seed)
                if not matches(spec, payload["spec"]):
                    raise ValueError("fit normalization changed")
                name = f"{arm}_{v}_{seed}"
                meta[name] = dict(
                    parameters=sum(q.numel() for q in m.parameters()), history=payload["history"]
                )
                pred = forecasts(m, test, perturb=v == "economic")
                other = forecasts(m, extra, perturb=v == "economic")
                for k in pred:
                    tag = v if k == "cost" else f"{v}_shared" if k == "shared" else k
                    keep(f"{arm}_{tag}_{seed}", pred[k], other[k])
                print(key, name, flush=True)
    raw = dict(aided=np.array(aided))
    for prefix, q in (("cube", cube), ("cross", cross)):
        raw.update({prefix + "_" + name: a for name, a in cr.archive(q).items()})
    raw["cube_policies"] = raw.pop("cube_names")
    report = reports(raw, key, out)
    report.update(training=meta, sha256=hashes, assignment=support(train, spec))
    with (out / f"routing-{key}.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / f"routing-{key}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    parser.add_argument("--view", choices=("public", "band", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for aided, key in ((False, "public"), (True, "band")):
        if args.view in (key, "all"):
            run(args.path, args.out, aided)
