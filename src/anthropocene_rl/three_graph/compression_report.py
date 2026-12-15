"""Retain evidence for latent interventions and out-of-design action transfer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import compression_probe as net
from . import opportunity_data as d
from . import opportunity_probe as p
from . import opportunity_report as r
from . import representation_probe as rp
from . import transfer_data as t
from . import transfer_probe as original
from . import transfer_report as tr
from .landscape_controls import fit_ridge
from .landscape_report import checksum, matches
from .opportunity_baselines import Controls, matrices

PANELS = ("mix", "fusion", "frontier")
CUES = ["Food", "Cloth"]
COSTS = (*r.CHARGES, *r.HELD)


def record(row, cue, aided):
    if (
        cue["i"] != row["index"]
        or cue["view"] != row["view"]
        or cue["tokens"] != [q["tokens"] for q in row["branches"]]
        or not 0 <= cue["band"] <= 4
    ):
        raise ValueError("different irregular scene or proposed interventions")
    result = t.facility(d.decode(row))
    tile = result.view.entities[f"tile:{cue['tile']}"]
    if tile.provenance != "visible" or not d.measures(tile).get("aquatic"):
        raise ValueError("capacity cue is not bound to a visible water tile")
    return t.aid(result, cue["band"]) if aided else result


def irregular(path, out, aided, spec):
    roots = []
    hashes = {}
    for panel in PANELS:
        src = path.parent / f"83-{panel}.jsonl"
        cue = path / f"cue-{panel}.jsonl"
        hashes.update({q.name: checksum(q) for q in (src, cue)})
        with src.open() as f, cue.open() as g:
            rows = [
                record(a, b, aided)
                for a, b in zip(map(json.loads, f), map(json.loads, g), strict=True)
            ]
        sizes = np.array([len(x.labels) for x in rows])
        y = p.outcomes(torch.cat([x.labels for x in rows])).numpy()
        ref = r.arrays(out / f"{panel}.npz")
        if not np.array_equal(sizes, ref["sizes"]) or not np.array_equal(y, ref["truth"]):
            raise ValueError("different held outcome panel")
        roots.extend(rows)
    queries = []
    for b in r.blocks(roots, spec):
        x = t.interactions(torch.cat([b.state, b.common], 1), b.x, b.owner, spec["columns"])
        queries.append((b, None, x))
    return queries, [len(q.x) for q in roots], hashes


def choices(pred, sizes):
    """Store decisions only. The original three panels contain all realized outcomes."""
    z = pred.detach().cpu().numpy().astype(float)
    if not np.isfinite(z).all() or z.shape != (sum(sizes), len(t.FIELDS)):
        raise ValueError("bad prediction")
    cuts = np.cumsum(sizes)[:-1]
    menus = np.split(z[:, 0], cuts)
    if min(sizes) < 15 or max(sizes) > 255:
        raise ValueError("review stored index or menu assumptions")
    grid = np.stack([q[:12].reshape(4, 3, -1) for q in np.split(z, cuts)])
    value = grid[..., 5, None] - grid[..., 6, None] * np.array(COSTS) + 0.25 * grid[..., 7, None]
    return dict(
        mixed=np.stack([np.argsort(-u[12:], kind="stable")[:3] + 12 for u in menus]).astype(
            np.uint8
        ),
        all=np.stack([np.argsort(-u, kind="stable")[:3] for u in menus]).astype(np.uint8),
        shifts=grid[..., 0].argmax(1).astype(np.uint8),
        offers=value.argmax(2).astype(np.uint8),
    )


def irregular_scores(archive, raw):
    y = raw["truth"].astype(float)
    sizes = raw["sizes"]
    slices = np.split(y, np.cumsum(sizes)[:-1])
    z = np.stack([q[:12].reshape(4, 3, -1) for q in slices])
    offers = r.price(z, COSTS)
    grid = z[..., 0].transpose(0, 2, 1)
    price = tr.regret(offers.transpose(0, 1, 3, 2), archive["offers"])
    vals = dict(
        labor=tr.regret(grid, archive["shifts"]).mean(-1),
        price=price[..., : len(r.CHARGES)].mean((-2, -1)),
        novel_charge=price[..., len(r.CHARGES) :].mean((-2, -1)),
    )
    for k, skip in (("all", 0), ("mixed", 12)):
        ix = archive[k]
        if (
            (ix < skip).any()
            or (ix >= sizes[None, :, None]).any()
            or (np.diff(np.sort(ix, axis=2), axis=2) == 0).any()
        ):
            raise ValueError("invalid stored shortlist")
        chosen = y[(ix + np.r_[0, np.cumsum(sizes)[:-1]][None, :, None]), 0]
        bound = np.array([q[skip:, 0].max() for q in slices])
        vals[k] = bound[None, :] - chosen[:, :, 0]
        vals[k + "_top3"] = bound[None, :] - chosen.max(-1)
        vals[k + "_wins"] = vals[k] <= tr.EPS
        vals[k + "_tail"] = vals[k] > 50.0
    comparable = np.isin(raw["markets"], [d.GOODS.index(k) for k in CUES])
    return vals, comparable


def cross_report(archive, raw, policies):
    values, seen = irregular_scores(archive, raw)
    by_name = dict(zip(policies, np.stack(list(values.values()), axis=2), strict=True))

    def means(traces, subset):
        return {
            name: {k: round(float(z), 6) for k, z in zip(values, s[subset].mean(0), strict=True)}
            for name, s in traces.items()
        }

    combined = r.pool_seeds(by_name)
    return dict(
        states=len(seen),
        seen=int(seen.sum()),
        individual=means(by_name, slice(None)),
        mean=means(combined, slice(None)),
        in_market=means(combined, seen),
        new_market=means(combined, ~seen),
    )


def controls(train, spec, held):
    inputs = matrices(b for b, _, _ in train)
    s, _, o = inputs
    y = torch.cat([y for _, y, _ in train])
    scores = Controls(inputs, y, spec["columns"]).predict(
        [b for b, _, _ in held], allow_unseen=True
    )
    beta = fit_ridge(tr.design(train), p.center(y, o, len(s)), o)
    scores["exposure_ridge"] = tr.design(held) @ beta
    return scores


def archive(dct):
    return dict(
        names=np.array(list(dct)),
        **{k: np.stack([q[k] for q in dct.values()]) for k in next(iter(dct.values()))},
    )


def choices_report(raw, key, out):
    """Recompute results from numerical evidence only, including the earlier held labels."""
    reference = r.arrays(out / f"transfer-{key}.npz")
    if not np.array_equal(raw["aided"], reference["aided"]):
        raise ValueError("wrong public projection")
    c = tr.evaluation(
        {**reference, **{k: raw["cube_" + k] for k in ("score", "early", "bids", "policies")}}
    )

    def select(prefix):
        return {k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix)}

    cross = {}
    start = 0
    q = select("cross_")
    for panel in PANELS:
        original_panel = r.arrays(out / f"{panel}.npz")
        end = start + len(original_panel["sizes"])
        part = {k: v[:, start:end] for k, v in q.items() if k != "names"}
        cross[panel] = cross_report(part, original_panel, q["names"].tolist())
        start = end
    if start != q["shifts"].shape[1]:
        raise ValueError("extra choices")
    return c, cross


def reports(raw, key, out):
    c, cross = choices_report(raw, key, out)
    states = rp.report({k[6:]: v for k, v in raw.items() if k.startswith("state_")})
    if key == "public":
        for state in states.values():
            for metrics in state.values():
                del metrics["capacity"]
    return dict(cube=c, states=states, cross=cross)


@torch.inference_mode()
def forecasts(model, train, test, extra, facts):
    vectors = []

    def keep(module, inputs, output):
        vectors.append(output)

    hook = model.state.register_forward_hook(keep)
    try:
        for b, _, _ in train:
            model.encode(b)
        preds = [model.predict(b, x) for b, _, x in test]
    finally:
        hook.remove()
    state = torch.cat(vectors)
    if len(state) != len(facts):
        raise ValueError("wrong number of state encodings")
    n = len(train) * t.STATES
    readout = dict(
        prediction=rp.recover(state[:n], facts[:n], state[n:]).numpy(),
        signal=rp.sensitivity(state[n:]).numpy(),
    )
    other = [model.predict(b, x) for b, _, x in extra]

    def stack(batches):
        return [torch.cat(u) for u in zip(*batches, strict=True)]

    return stack(preds), stack(other), readout


def run(path, out, aided):
    key = "band" if aided else "public"
    held = t.read(path, [83])
    train, spec, _ = t.setup(t.read(path, p.SEEDS), aided)
    test = t.build(held, aided, d.Registry(spec["registry"]), spec["columns"])
    extra, sizes, hashes = irregular(path, out, aided, spec)
    old = r.arrays(out / f"transfer-{key}.npz")
    for field, x in tr.physical(held).items():
        if not np.array_equal(old[field], x):
            raise ValueError("cube outcomes changed")
    facts = torch.cat([rp.facts(b, spec["columns"]) for b, _, _ in train + test])
    cross = {name: choices(z, sizes) for name, z in controls(train, spec, extra).items()}
    cube, states, meta = {}, {}, {}
    print("controls", key, flush=True)
    for v in (*original.VARIANTS, *net.TREATMENTS):
        for arm in p.ARMS:
            for seed in p.SEEDS:
                m, record0 = net.load(path, aided, arm, v, seed)
                if not matches(spec, record0["spec"]):
                    raise ValueError("fit normalization changed")
                name = f"{arm}_{v}_{seed}"
                pred, other, states[name] = forecasts(m, train, test, extra, facts)
                meta[name] = dict(
                    parameters=sum(z.numel() for z in m.parameters()), history=record0["history"]
                )
                for k, z, other_z in zip(
                    (f"{arm}_{v}_shared_{seed}", name), pred, other, strict=True
                ):
                    stat = tr.compact(z)
                    if v in original.VARIANTS:
                        loc = old["policies"].tolist().index(k)
                        if any(not np.array_equal(old[field][loc], y) for field, y in stat.items()):
                            raise ValueError(f"original predictions changed for {k}")
                    else:
                        cube[k] = stat
                    cross[k] = choices(other_z, sizes)
                print(key, name, flush=True)
    compact = archive(cube)
    compact["policies"] = compact.pop("names")
    readouts = archive(states)
    readouts["truth"] = facts[len(train) * t.STATES :].numpy()
    raw = {"aided": np.array(aided)}
    for k, v in (("cube", compact), ("state", readouts), ("cross", archive(cross))):
        raw.update({k + "_" + field: array for field, array in v.items()})
    report = reports(raw, key, out)
    report.update(training=meta, sha256=hashes)
    with (out / f"compression-{key}.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / f"compression-{key}.json", report)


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
