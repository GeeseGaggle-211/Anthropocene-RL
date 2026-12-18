"""How much does a technology change the return on reallocating the same crew?"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import opportunity_data as d
from . import opportunity_probe as p
from . import opportunity_report as r

VARIANTS = 23
STARTS = 96
ROLES = d.FOOD_JOBS


# Probe the relevant transfer and all four choices. The additional seven
# opening states are controls with missing complementary inputs.
def pairs():
    for i, skill in enumerate(("Dairying", "Netmaking", "Weir", "Plough")):
        low = [j for j in range(16) if not (j >> i & 1)]
        yield skill, low, [j + (1 << i) for j in low], (1, 2, 2, 0)[i]
    yield "Netmaking without equipment", [16], [17], 2
    yield "Dairying without animals", [18], [19], 1
    yield "Plough without farm tools", [20], [21], 0
    yield "Fish Weirs without a structure", [22], [11], 2


def fresh(file):
    with file.open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            if (row["index"], row["variant"]) != divmod(i, VARIANTS):
                raise ValueError("unexpected intervention order")
            item = d.decode(row)
            if not i % VARIANTS:
                original = item.x
            if item.x != original or len(item.x) != 12:
                raise ValueError("unequal requested actions")
            yield item


def freeze(path):
    file = path / "skills.jsonl"
    spec, controls, _ = r.read_controls(path)
    models, _ = r.models_at(path, spec)
    predictions = []
    truth, native = [], []
    for start, block in enumerate(stream(fresh(file), 4 * VARIANTS)):
        batch = r.blocks(block, spec)
        guess = controls.predict(batch)
        guess.update(r.forecasts(batch, models))
        predictions.append({k: v[:, 0].numpy() for k, v in guess.items()})
        truth.extend([p.outcomes(q.labels).numpy() for q in block])
        native.extend([p.outcomes(q.native).numpy() for q in block])
        if start % 5 == 0:
            print(start, len(truth), flush=True)
    if len(truth) != STARTS * VARIANTS:
        raise ValueError("incomplete paired experiment")
    keys = list(predictions[0])
    local = np.stack([np.concatenate([v[k] for v in predictions]) for k in keys])
    if not np.isfinite(local).all():
        raise ValueError("nonfinite scores")
    return dict(
        local=local.reshape(len(keys), STARTS, VARIANTS, 4, 3),
        policies=np.array(keys),
        truth=np.stack(truth).reshape(STARTS, VARIANTS, 4, 3, -1),
        native=np.stack(native).reshape(STARTS, VARIANTS, -1),
        fields=np.array(p.MEASURES),
    )


def stream(rows, n):
    from itertools import islice

    while items := list(islice(rows, n)):
        yield items


def report(raw):
    y = raw["truth"][..., 0].astype(float)
    scores = raw["local"].astype(float)
    names = raw["policies"].tolist()
    if scores.shape[1:] != y.shape or y.shape[1:] != (VARIANTS, 4, 3):
        raise ValueError("not paired")

    def aggregate(values, mask=None):
        traces = r.pool_seeds(dict(zip(names, values, strict=True)))
        return {k: r.summarize(v if mask is None else v[mask]) for k, v in traces.items()}

    def cost(pred, x):
        i = pred.argmax(axis=-2, keepdims=True)
        return x.max(-2) - np.take_along_axis(np.broadcast_to(x, pred.shape), i, -2).squeeze(-2)

    result = dict(
        roots=len(y),
        states=y.size // 12,
        actions=y.size,
        comparison=dict(
            oracle=r.summarize(y.max(-2)),
            native=r.summarize(raw["native"][:, :, 0]),
            uniform=r.summarize(y),
            regret=aggregate(cost(scores, y)),
        ),
        pairs={},
    )
    for name, low, high, j in pairs():
        reference = 0 if j != 0 else 1
        lo, hi = y[:, low], y[:, high]

        def margin(z, j=j, reference=reference):
            return z[..., j, :] - z[..., reference, :]

        actual = margin(hi) - margin(lo)
        pred = margin(scores[:, :, high]) - margin(scores[:, :, low])
        err = np.abs(pred - actual)
        # A change between tied maxima has no economic content. Require
        # both transfers of the chosen staffing decision to lose production.
        regret_low = cost(lo, hi)
        regret_high = cost(hi, lo)
        changes = (regret_low > 1.0e-4) & (regret_high > 1.0e-4)
        substantial = np.abs(actual) > 1.0
        hits = np.sign(pred) == np.sign(actual)
        result["pairs"][name] = dict(
            shift=ROLES[j],
            reference=ROLES[reference],
            effects=actual.size,
            nonzero=int((np.abs(actual) > 1.0e-4).sum()),
            material=int(substantial.sum()),
            changed=int(changes.sum()),
            effect=r.summarize(actual),
            no_interaction_mae=r.summarize(np.abs(actual)),
            reused_job_loss=r.summarize(regret_low[changes]),
            switching_loss=aggregate(cost(scores[:, :, high], hi), changes),
            mae=aggregate(err),
            mae_material=aggregate(err, substantial),
            sign_material=aggregate(hits.astype(float), substantial),
        )
    return result


def export(path, out):
    raw = freeze(path)
    stats = report(raw)
    with (path / "skills.jsonl").open("rb") as f:
        stats["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    out.mkdir(exist_ok=True, parents=True)
    r.write(out / "skills.json", stats)
    with (out / "skills.npz").open("xb") as f:
        np.savez_compressed(f, **raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    export(args.path, args.out)
