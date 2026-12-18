"""Do semantic node summaries preserve learnable economic opportunity costs?"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import compression_report as cr
from . import node_readout as net
from . import opportunity_probe as p
from . import opportunity_report as r
from . import transfer_data as t
from . import transfer_report as tr
from .landscape_report import checksum, matches


def controls(raw, key, out):
    """Use every original control and paired/exposure model on the identical openings."""
    base = r.arrays(out / f"transfer-{key}.npz")
    add = r.arrays(out / f"compression-{key}.npz")
    old = [k for k in base["policies"] if "_ordinary_" not in k]
    which = [base["policies"].tolist().index(k) for k in old]
    extra = [add["cross_names"].tolist().index(k) for k in old]
    result = {"aided": raw["aided"]}
    if not np.array_equal(add["aided"], raw["aided"]) or not np.array_equal(
        base["aided"], raw["aided"]
    ):
        raise ValueError("different information treatments")
    if set(old) & set(raw["cube_policies"]) or not np.array_equal(
        raw["cross_names"], raw["cube_policies"]
    ):
        raise ValueError("misaligned held methods")
    for k, v in raw.items():
        if k.startswith("cube_"):
            result[k] = np.concatenate([base[k[5:]][which], v])
        if k.startswith("cross_"):
            result[k] = np.concatenate([add[k][extra], v])
    return result


def contrast(traces):
    """Average the two initializations inside each dependent opening."""
    scores = r.pool_seeds(traces)
    comparisons = {}
    for arm in p.ARMS:

        def effect(i, j, scores=scores):
            z = scores[i] - scores[j]
            return dict(
                mean=r.summarize(z),
                better=int((z < -tr.EPS).sum()),
                worse=int((z > tr.EPS).sum()),
                roots=len(z),
            )

        for where in net.LOCATIONS[arm]:
            prefix = f"{arm}_{where}"
            comparisons[prefix] = {
                k: effect(prefix + "_separate", alt)
                for k, alt in (
                    ("pooled", prefix + "_pooled"),
                    ("postfit", prefix + "_postfit"),
                    ("original", arm + "_paired"),
                    ("ridge", "exposure_ridge"),
                    ("shared", prefix + "_separate_shared"),
                )
            }
        if arm != "flat":
            comparisons[arm + "_early_minus_late"] = effect(
                arm + "_early_separate", arm + "_late_separate"
            )
    return comparisons


def reports(raw, key, out):
    all_rows = controls(raw, key, out)
    cube, cross = cr.choices_report(all_rows, key, out)
    names = all_rows["cube_policies"].tolist()
    base = r.arrays(out / f"transfer-{key}.npz")
    y = base["truth"][..., 0].astype(float).mean(-1)
    loss = tr.regret(y, all_rows["cube_score"].argmax(-1)).mean((2, 3))
    compare = {"cube": contrast(dict(zip(names, loss, strict=True)))}
    receipts = r.arrays(out / "harvest.npz")
    complete = {}
    for panel in cr.PANELS:
        mask = receipts["panels"] == panel
        original = r.arrays(out / f"{panel}.npz")
        picks = all_rows["cross_mixed"][:, mask]
        sizes = original["sizes"]
        np.testing.assert_array_equal(sizes, receipts["sizes"][mask])
        start = sizes.cumsum() - sizes
        if (picks < 12).any() or (picks >= sizes[None, :, None]).any():
            raise ValueError("invalid catalog index")
        selected = start[None, :, None] + picks
        valid = np.arange(sizes.sum()) - np.repeat(start, sizes) >= 12
        z = receipts["truth"][np.repeat(mask, receipts["sizes"])].astype(float)
        f = receipts["fields"].tolist()
        np.testing.assert_allclose(
            z[:, f.index("local")], original["truth"][:, 0], rtol=1e-6, atol=1e-5
        )
        for item, food in (
            ("original", original["truth"][:, 0]),
            ("complete", z[:, f.index("complete")]),
        ):
            choices = food[selected]
            opt = np.maximum.reduceat(np.where(valid, food, -np.inf), start)
            gap = opt - choices[..., 0]
            label = f"{panel}_{item}"
            compare[label] = contrast(dict(zip(names, gap, strict=True)))
            if item == "complete":
                metrics = np.stack([gap, opt - choices.max(-1), gap > 50], axis=-1)
                scores = r.pool_seeds(dict(zip(names, metrics, strict=True)))
                complete[panel] = {
                    name: {
                        k: r.summarize(v)
                        for k, v in zip(("one", "three", "large"), rows.T, strict=True)
                    }
                    for name, rows in scores.items()
                }
    return dict(cube=cube, cross=cross, complete=complete, paired=compare)


def forecasts(model, batches, *, intervention):
    result = {}
    for b, _, layout in batches:
        a, c = model.predict(b, layout)
        result.setdefault("shared", []).append(a)
        result.setdefault("cost", []).append(c)
        if intervention:
            registered = model.measured.blend
            if not torch.equal(registered, net.blend(False)):
                raise ValueError("already pooled")
            try:
                registered.copy_(net.blend(True))
                shared, z = model.predict(b, layout)
                if not torch.equal(shared, a):
                    raise ValueError("changed shared forecast")
                result.setdefault("postfit", []).append(z)
            finally:
                registered.copy_(net.blend(False))
    return {k: torch.cat(v) for k, v in result.items()}


@torch.inference_mode()
def run(path, out, aided):
    key = "band" if aided else "public"
    train, spec, _ = net.prepare(t.read(path, p.SEEDS), aided)
    del train
    held = t.read(path, [83])
    original = r.arrays(out / f"transfer-{key}.npz")
    for field, v in tr.physical(held).items():
        np.testing.assert_array_equal(v, original[field])
    test = net.attach(t.build(held, aided, t.d.Registry(spec["registry"]), spec["columns"]), spec)
    del held
    extra, sizes, hashes = cr.irregular(path, out, aided, spec)
    extra = net.attach(extra, spec)
    hashes.update({f"{s}.jsonl": checksum(path / f"{s}.jsonl") for s in (*p.SEEDS, 83)})
    cube, cross, training = {}, {}, {}
    for arm in p.ARMS:
        for v in net.variants(arm):
            for seed in p.SEEDS:
                model, payload = net.load(path, aided, arm, v, seed)
                if not matches(spec, payload["spec"]):
                    raise ValueError("changed schema")
                tag = f"{arm}_{v}_{seed}"
                training[tag] = dict(
                    parameters=sum(q.numel() for q in model.parameters()), trace=payload["history"]
                )
                pred = forecasts(model, test, intervention=v.endswith("separate"))
                unseen = forecasts(model, extra, intervention=v.endswith("separate"))
                for k in pred:
                    name = (
                        v
                        if k == "cost"
                        else v + "_shared"
                        if k == "shared"
                        else v.split("_")[0] + "_postfit"
                    )
                    method = f"{arm}_{name}_{seed}"
                    if method in cube:
                        raise ValueError("duplicate method")
                    cube[method] = tr.compact(pred[k])
                    cross[method] = cr.choices(unseen[k], sizes)
                print(key, tag, flush=True)
    raw = dict(aided=np.array(aided))
    for prefix, q in (("cube", cube), ("cross", cross)):
        raw.update({prefix + "_" + k: v for k, v in cr.archive(q).items()})
    raw["cube_policies"] = raw.pop("cube_names")
    doc = reports(raw, key, out)
    doc.update(training=training, sha256=hashes)
    with (out / f"nodes-{key}.npz").open("xb") as f:
        np.savez_compressed(f, **raw)
    r.write(out / f"nodes-{key}.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--view", choices=("public", "band"), required=True)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out, args.view == "band")
