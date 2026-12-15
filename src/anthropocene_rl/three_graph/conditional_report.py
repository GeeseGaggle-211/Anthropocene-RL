"""Measure the conditional lesson using identical menus and uniformly broken top ties."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import conditional_probe as c
from . import movement_report as prior

m = c.m
KEY = c.KEY
NAMES = ("uniform", "rule", *c.METHODS)
POLICY = np.array(["_policy_" in k for k in NAMES])
COST = np.array(["_cost_" in k for k in NAMES])


def matrices(path, raw):
    blocks = []
    for split in c.x.SPLITS:
        data = m.data.read(path / KEY, split)
        if (
            tuple(data["names"]) != c.METHODS
            or tuple(data["fields"]) != c.FIELDS
            or not np.array_equal(data["digest"], raw[split + "_digest"])
        ):
            raise ValueError("inconsistent alternative or objective")
        rule = c.x.reference(raw[split + "_rule"])
        rule[:, 4] = 0
        blocks.append(np.concatenate([np.zeros_like(rule)[None], rule[None], data["score"]]))
    return np.concatenate(blocks, 1)


def outcomes(raw):
    return np.vstack([raw[k + "_truth"][:, c.INDEX] for k in c.x.SPLITS])


def layout(raw):
    sizes, original = m.layout(raw)
    neural = {
        k: original[m.NAMES.index("extra/projected/" + k.split("/")[1])]
        for k in np.asarray(NAMES)[POLICY]
    }
    controls = {k: original[m.NAMES.index("extra/projected/" + k)] for k in c.x.SIMPLE}
    return sizes, m.precision.identities(NAMES, sizes, neural, controls)


def verify_inputs(path, raw):
    # The additional two questions can change the output scales. They
    # must not change the feature normalization used to detect ties.
    for arm in c.p.ARMS:
        for seed in c.p.SEEDS:
            tag = f"{arm}_linked_{seed}"
            before = c.p.restore(c.x.folder(path, "extra", "projected"), tag, raw["source"])[0]
            for mode in c.PATHS:
                after = c.p.restore(
                    path / KEY / mode, tag, raw["source"], goals=c.QUESTIONS, targets=c.targets
                )[0]
                if any(
                    not np.array_equal(getattr(before, k), getattr(after, k)) for k in ("avg", "sd")
                ):
                    raise ValueError("different normalized actor inputs")


def compress(raw, score):
    y = outcomes(raw)
    if score.shape != (len(NAMES), len(y), len(c.INDEX)) or not np.isfinite(score).all():
        raise ValueError("invalid independent questions")
    top, means, mae = [], [], []
    for cell in m.cases(raw):
        idx = cell.rows
        z = score[:, idx] * m.SIGN
        top.append(z == z.max(1, keepdims=True))
        logit = z[POLICY]
        weight = np.exp(logit - logit.max(1, keepdims=True))
        means.append((weight * y[idx]).sum(1) / weight.sum(1))
        err = score[:, idx][~POLICY] - y[idx]
        mae.append(np.abs(err - err.mean(1, keepdims=True)).mean(1))
    return dict(
        names=np.array(NAMES),
        fields=np.array(c.FIELDS),
        top=np.packbits(np.concatenate(top, axis=1), axis=1),
        expected=np.stack(means),
        error=np.stack(mae).astype(np.float32),
    )


def check(traces, cases, raw):
    if tuple(traces["names"]) != NAMES or tuple(traces["fields"]) != c.FIELDS:
        raise ValueError("changed output mapping")
    info = json.loads(str(traces["manifest"]))
    if (
        info["streams"] != list(c.p.SEEDS)
        or info["openings"] != 640
        or info["programs"] != 27170
        or info["encoders"] != raw["source"].tolist()
        or len(info["fits"]) != 12
        or len({(r["width"], r["parameters"]) for r in info["fits"].values()}) != 1
    ):
        raise ValueError("unmatched supervised comparisons")
    n = sum(len(z.rows) for z in cases)
    if (
        traces["top"].shape != (len(NAMES), (n + 7) // 8, len(c.INDEX))
        or traces["error"].shape != (len(cases), int((~POLICY).sum()), len(c.INDEX))
        or traces["expected"].shape != (len(cases), int(POLICY.sum()), len(c.INDEX))
        or not np.isfinite(traces["expected"]).all()
        or not np.isfinite(traces["error"]).all()
        or np.any(traces["error"] < 0)
    ):
        raise ValueError("invalid return traces")
    mask = np.unpackbits(traces["top"], axis=1)
    if not mask[0, :n].all() or mask[:, n:].any() or not mask[1, :n][:, [0, 2, 3, 4]].all():
        raise ValueError("invalid tie sets")
    return mask[:, :n]


def terms(traces, raw, cases):
    mask = check(traces, cases, raw)
    y = outcomes(raw)
    offset = 0
    movements = []
    for i, cell in enumerate(cases):
        truth = y[cell.rows]
        end = offset + len(truth)
        attained, mass = prior.selected(mask[:, offset:end], truth)
        scope = traces["expected"][i]
        if np.any(scope < truth.min(0) - 1e-7) or np.any(scope > truth.max(0) + 1e-7):
            raise ValueError("probability estimate outside the observed menu")
        chosen = mass.transpose(0, 2, 1) @ truth
        paired = mass[2 + len(c.x.SIMPLE) :]
        a, b = np.split(paired, 2)
        movements.append(
            dict(
                best=(truth * m.SIGN).max(0) * m.SIGN,
                spread=np.ptp(truth, 0),
                achieved=attained,
                native=raw["native"][cell.opening, list(c.INDEX)],
                utility=chosen,
                top_variation=np.abs(a - b).sum(1) / 2,
            )
        )
        offset = end
    return dict(
        **{k: np.stack([v[k] for v in movements]) for k in movements[0]},
        mae=traces["error"],
        sample=traces["expected"],
    )


def report(traces, raw):
    cases = list(m.cases(raw))
    stats = terms(traces, raw, cases)
    precision = m.precision.check(traces, cases, outcomes(raw), layout(raw)[1], POLICY, m.SIGN)
    roles = np.array([z.task for z in cases])
    seen = np.array([z.opening for z in cases])
    enabled = np.array([int(json.loads(q).get("economy", -1)) for q in raw["groups"]])[seen]
    maps = np.isin(raw["panel"][seen], m.data.m.ld.SHAPES)
    sections = {}
    for task in sorted(set(roles)):
        panels = dict(
            all=roles == task,
            unserved=enabled == 0,
            enabled=enabled == 1,
            Archipelagos=raw["panel"][seen] == "Archipelagos",
        )
        if task in ("original", "wide"):
            panels.update(towns=~maps, later=maps & (enabled < 0), maps=maps)
        sections[task] = {}
        for tag, members in panels.items():
            idx = np.flatnonzero((roles == task) & members)
            if not len(idx):
                continue
            weight = prior.weights(seen[idx])
            output = dict(
                openings=len(set(seen[idx])),
                decisions=len(idx),
                changing=(stats["spread"][idx] > 1e-7).sum(0).tolist(),
            )
            for k, val in stats.items():
                if tag != "all" and k in ("top_variation", "utility"):
                    continue
                output[k] = np.tensordot(weight, val[idx], axes=1).round(8).tolist()
            sections[task][tag] = output
    return dict(
        fields=list(c.FIELDS),
        methods=list(NAMES),
        policies=np.array(NAMES)[POLICY].tolist(),
        forecasters=np.array(NAMES)[~POLICY].tolist(),
        fitting=json.loads(str(traces["manifest"]))["fitting"],
        precision=precision,
        groups=sections,
    )


def replay(out):
    raw = m.data.read(out, m.KEY)
    traces = m.data.read(out, KEY)
    if str(traces["source"]) != c.x.r.checksum(out / (m.KEY + ".npz")):
        raise ValueError("different experiment menus")
    return dict(
        **report(traces, raw),
        source={name: c.x.r.checksum(out / (name + ".npz")) for name in (m.KEY, KEY)},
    )


def publish(path, out):
    raw = m.data.read(out, m.KEY)
    verify_inputs(path, raw)
    sizes, groups = layout(raw)
    traces = m.precision.paired(matrices(path, raw), groups, sizes, lambda z: compress(raw, z))
    manifest = (path / KEY / "fit.json").read_text()
    for key, z in json.loads(manifest)["fits"].items():
        if c.x.r.checksum(path / KEY / (key + ".pt")) != z["sha256"]:
            raise ValueError("changed fit")
    m.data.save(
        out,
        KEY,
        dict(
            **traces,
            source=np.array(c.x.r.checksum(out / (m.KEY + ".npz"))),
            manifest=np.array(manifest),
        ),
    )
    c.x.r.r.write(out / (KEY + ".json"), replay(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=c.x.r.r.OUTPUT)
    args = parser.parse_args()
    publish(args.path, args.out)
