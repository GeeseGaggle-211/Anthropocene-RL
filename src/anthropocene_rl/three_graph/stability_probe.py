"""Reorder and repack public states. Preserve each draw and forecast for comparison."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from . import landscape_report as lr
from . import redraw_probe as repeated

m = repeated.u
p = m.p
c = p.c
a = p.a
pc = m.play.pc
WIDTH = 8
PERTURB = ("rows", "reverse", "mixed", "alone")
METHODS = repeated.METHODS
SCORES = (
    *pc.SIMPLE,
    *(
        f"{arm}_{head}_{s}"
        for arm in a.base.ARMS
        for s in p.d.TRAINING
        for head in ("level", "cost")
    ),
)
TOL = 1e-5


@dataclass
class Entry:
    shape: str
    tick: int
    owner: int
    query: object
    programs: list
    truth: np.ndarray
    behavior: dict


def read(path):
    for shape in m.INSPECT:
        with gzip.open(path / f"drafts-{shape}.gz", "rt") as live:
            for (row, raw), prev in zip(m.panel(path, shape), map(json.loads, live), strict=True):
                if any(raw[k] != prev[k] for k in ("view_hash", "t", "owner")):
                    raise ValueError("changed public opening")
                behavior = {}
                for tag in METHODS:
                    trace = prev["traces"][repeated.source(tag)]
                    behavior[tag] = (pc.signature(prev["requests"][trace["index"]]), trace)
                yield Entry(
                    shape,
                    raw["t"],
                    raw["owner"],
                    row.view,
                    raw["requests"],
                    row.y.numpy(),
                    behavior,
                )


def rearrange(v):
    return replace(
        v,
        entities=dict(reversed(list(v.entities.items()))),
        edges=v.edges[::-1],
        candidates=v.candidates[::-1],
    )


def inputs(items, spec, flip):
    """Each ordering is bound afresh. No label, action chosen or outcome is passed."""
    direct = []
    forecast = []
    for item in items:
        view = rearrange(item.query) if flip else item.query
        public, common, groups, _ = p.ld.public_view(view)
        d = p.d.Example(view, public, common, groups, [], [], None, None, None, Counter())
        direct.append(d)
        catalog = p.ld.Catalog(view)
        programs = [catalog.program(body, Counter()) for body in item.programs]
        plans = [[z.get(k, 0.0) for k in spec["acts"]] for z, _ in programs]
        links = [links for _, links in programs]
        forecast.append(
            p.d.Example(view, public, common, groups, plans, links, None, None, None, Counter())
        )

    def compile_rows(rows):
        return p.d.compile_batch(rows, p.d.Registry(spec["names"]), spec["columns"])

    return compile_rows(direct), compile_rows(forecast)


@dataclass
class Rule:
    scores: torch.Tensor
    profile: int
    label: object
    body: dict
    logp: float


@dataclass
class Result:
    rules: dict
    forecast: dict
    context: torch.Tensor


def learned(view, g, i, tag, scores, key):
    draw = []
    request, prob, count = a.sample(view, g, i, scores, key, capture=draw.append)
    (target,) = draw
    if len(target.raw) + len(target.extra) != count or not torch.isfinite(prob):
        raise ValueError("invalid action likelihood")
    x, y = g.action_offsets[i : i + 2]
    return Rule(scores[x:y].clone(), -1, target, request, float(prob))


def classifier(view, g, index, key):
    scores = c.logits(view, profile=index)
    trace = c.lc.decode(view, g, 0, scores, key)
    return Rule(
        scores,
        index,
        a.Target(index, trace.draws, ()),
        c.lc.body(view, trace, index),
        float(trace.log_prob),
    )


def bind(scores, old, new):
    if old.candidates == new.candidates:
        return scores
    ids = {c: i for i, c in enumerate(new.candidates)}
    if len(ids) != len(old.candidates):
        raise ValueError("different candidates")
    return scores[[ids[k] for k in old.candidates]]


def delta(x, z):
    if x.shape != z.shape or not torch.isfinite(x).all() or not torch.isfinite(z).all():
        raise ValueError("changed support or nonfinite score")
    if not x.numel():
        return 0.0
    return float(((x - z).abs() / x.abs().clamp_min(1.0)).max())


def values(before, after):
    """Discrete edits include dictionary keys, ordering and integer apportionment."""
    if isinstance(before, dict) and isinstance(after, dict):
        if set(before) != set(after):
            return True, 0.0
        pairs = [values(v, after[k]) for k, v in before.items()]
    elif isinstance(before, (list, tuple)) and isinstance(after, (list, tuple)):
        if len(before) != len(after):
            return True, 0.0
        pairs = [values(i, j) for i, j in zip(before, after, strict=True)]
    elif isinstance(before, float) and isinstance(after, float):
        return False, abs(after - before) / max(1.0, abs(before))
    else:
        return type(before) is not type(after) or before != after, 0.0
    return any(flag for flag, _ in pairs), max((f for _, f in pairs), default=0.0)


def save_trace(item, tag, x):
    raw = (*x.label.raw, *x.label.extra)
    return dict(
        tag=tag,
        profile=x.profile,
        logp=x.logp,
        key=a.key(item.shape, item.tick, item.owner, int(tag[-2:])).hex(),
        support=pc.signature([(d.slot, d.support) for d in raw]),
        sample=[d.sample for d in raw],
        request=pc.signature(x.body),
    )


def assess(old, now, b, index, logits):
    x, y = old.body, now.body
    structural, change = values(x, y)
    profile = old.profile != now.profile
    distance = delta(old.scores, logits)
    sameprob = True
    difference = 0.0
    trace = old.label
    if not profile:
        # Condition the alternative on the exact preimages in the
        # reference. No probability is assigned to a rounded result.
        v = b.graph.views[index]
        if old.profile >= 0:
            g = c.lc.pack([v], c.lc.Registry.fit([v]))
            q = c.lc.decode(v, g, 0, now.scores, b"", trace.raw)
            replay, prob = c.lc.body(v, q, old.profile), float(q.log_prob)
        else:
            g = b.graph
            scores = g.action_offsets
            all_logits = now.scores.new_zeros((len(g.candidates), a.WIDTH))
            all_logits[scores[index] : scores[index + 1]] = now.scores
            replay, prob, _ = a.sample(v, g, index, all_logits, b"", trace)
            prob = float(prob)
        if replay != x or not math.isfinite(prob):
            raise ValueError("changed common latent interpretation")
        difference = abs(prob - old.logp) / max(1.0, abs(old.logp))
    else:
        sameprob = False
    return [distance, x != y, structural, change, profile, sameprob, difference]


@torch.no_grad()
def evaluate(items, estimators, mode, reference=None):
    spec, models, commands, ranks = estimators
    direct, b = inputs(items, spec, mode == "rows")
    g = direct.graph
    z = torch.cat([direct.state, direct.common], 1)
    profiles = commands.predict(z)
    heads = ranks.predict([b])
    prior = torch.cat([c.logits(v) for v in g.views])
    neural = {}
    for name, net in models.items():
        neural[name] = net.logits(direct, net.observe(direct), prior)
        arm, _, seed = p.MODELS[name]
        heads[f"{arm}_level_{seed}"], heads[f"{arm}_cost_{seed}"] = net.predict(b)
    if set(heads) != set(SCORES):
        raise ValueError("missing economic predictor")
    neural.update({f"previous_{s}": prior for s in p.d.TRAINING})
    equal = torch.cat([c.logits(v, anchored=False) for v in g.views])
    neural.update({f"equal_{s}": equal for s in p.d.TRAINING})
    entries = []
    for i, (v, item) in enumerate(zip(g.views, items, strict=True)):
        small = c.lc.pack([v], c.lc.Registry.fit([v]))
        memo = {}
        policies = {}
        for tag in METHODS:
            s = int(tag[-2:])
            key = a.key(item.shape, item.tick, item.owner, s)
            if tag in neural:
                row = learned(v, g, i, tag, neural[tag], key)
            else:
                profile = int(profiles[tag[:-3]][i])
                if (s, profile) not in memo:
                    memo[s, profile] = classifier(v, small, profile, key)
                row = memo[s, profile]
            policies[tag] = row
        forecast = {k: y[b.owner == i].clone() for k, y in heads.items()}
        packet = Result(policies, forecast, z[i].clone())
        encoded = [save_trace(item, k, row) for k, row in policies.items()]
        if reference is None:
            for trace in encoded:
                prior_hash, stats = item.behavior[trace["tag"]]
                if (
                    trace["request"] != prior_hash
                    or len(trace["sample"]) != stats["draws"]
                    or trace["logp"] != stats["logp"]
                    or trace["profile"] != stats.get("profile", -1)
                ):
                    raise ValueError("changed reference proposal")
            entries.append((packet, encoded))
        else:
            before = reference[id(item)]
            indicators = []
            for tag, row in policies.items():
                prev = before.rules[tag]
                aligned = bind(row.scores, item.query, v)
                indicators.append(assess(prev, row, direct, i, aligned))
            effects = compare_forecast(item.truth, before.forecast, forecast)
            entries.append(((delta(before.context, packet.context), indicators, effects), encoded))
    return entries


def compare_forecast(y, old, new):
    sign = np.asarray([-1 if field in lr.LOWER else 1 for field in p.ld.FIELDS])
    before = torch.stack([old[k] for k in SCORES]).double().numpy() * sign
    after = torch.stack([new[k] for k in SCORES]).double().numpy() * sign
    if (
        before.shape != after.shape
        or before.shape[1:] != y.shape
        or not np.isfinite(before + after).all()
    ):
        raise ValueError("incompatible costs")
    err = (abs(after - before) / np.maximum(1, abs(before))).max(1)
    a, b = (x == x.max(1, keepdims=True) for x in (before, after))

    def outcome(tied):
        return (y[None, :, :] * sign * tied).sum(1) / tied.sum(1)

    return np.stack([err, (a != b).any(1), outcome(a) - outcome(b)], axis=-1)


def prepare(source):
    train, spec, _ = m.setup(source, "pooled")
    controls = pc.ProposalControls(train, spec)
    predictors = lr.Controls([(b, y) for b, y, _, _ in train], spec)
    actors = m.load_models(source, "pooled", spec)
    return spec, actors, controls, predictors


ACTION = ("logits", "not_exact", "discrete", "quantity", "profile", "can_replay", "likelihood")
FORECAST = ("distance", "winner", "loss_change")


def run_block(rows, estimators, archive):
    """Each mixed batch has one position from each of eight original batches."""
    n = len(rows)
    span = math.isqrt(n)
    if span * span != n or len({id(t) for t in rows}) != n:
        raise ValueError("expected distinct entries in square block")
    batches = [rows[j : j + span] for j in range(0, n, span)]
    reference = {}

    def store(items, mode):
        answer = evaluate(items, estimators, mode, None if mode == "reference" else reference)
        for t, (response, entry) in zip(items, answer, strict=True):
            record = dict(mode=mode, shape=t.shape, owner=t.owner, t=t.tick, trace=entry)
            archive.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
            yield id(t), response

    for group in batches:
        reference.update(store(group, "reference"))

    result = []
    for mode, blocks in (
        ("rows", batches),
        ("reverse", [g[::-1] for g in batches]),
        ("mixed", list(zip(*batches, strict=True))),
        ("alone", [[v] for v in rows]),
    ):
        records = {k: t for block in blocks for k, t in store(block, mode)}
        if set(records) != set(reference):
            raise ValueError("incomplete transformations")
        result.append([records[id(t)] for t in rows])
        print("checked", mode, len(records), flush=True)
    context, actions, heads = ([np.asarray([q[j] for q in x]) for x in result] for j in range(3))
    return dict(
        panel=np.array([z.shape for z in rows]),
        time=np.array([z.tick for z in rows]),
        owner=np.array([z.owner for z in rows]),
        sizes=np.array(
            [
                [
                    len(z.query.entities),
                    len(z.query.edges),
                    len(z.query.candidates),
                    len(z.programs),
                ]
                for z in rows
            ]
        ),
        context=np.stack(context, 1),
        actions=np.stack(actions, 1),
        forecasts=np.stack(heads, 1),
    )


def run(path, blocks):
    source = path.parent / "common"
    estimators = prepare(source)
    records = list(read(source))
    if len(records) != 384:
        raise ValueError("missing public query")
    for j in blocks:
        out = path / f"block-{j}.npz"
        if out.exists():
            raise FileExistsError(out)
        rows = [
            records[k * WIDTH + i] for k in range(j, len(records) // WIDTH, 6) for i in range(WIDTH)
        ]
        if len(rows) != WIDTH**2:
            raise ValueError("misaligned sample")
        with gzip.open(path / f"draws-{j}.gz", "xt", compresslevel=1) as g:
            packet = run_block(rows, estimators, g)
        with out.open("xb") as file:
            np.savez_compressed(
                file,
                **packet,
                methods=np.array(METHODS),
                modes=np.array(PERTURB),
                action=np.array(ACTION),
                scorers=np.array(SCORES),
                metrics=np.array(FORECAST),
                fields=np.array(p.ld.FIELDS),
            )
        print("verified", j, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--blocks", nargs="+", type=int, choices=range(6), default=range(6))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.blocks)
