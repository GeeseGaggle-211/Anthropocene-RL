"""Two-turn mechanical controls after exchanging only the posted valuation schedules."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_cross as cross
from . import transition_score as scoring

predict, f, t, d = scoring.predict, scoring.f, scoring.t, scoring.d
N, H, c, r = cross.N, cross.H, d.c, f.r
FIELDS = ("people", "produced", "foodIn")
IX = [t.INDEX[k] for k in FIELDS]
Q = cross.SLOTS


def price_slots(original):
    if original.shape[1:] != (N, r.N, r.ORDER + r.BANDS):
        raise ValueError("wrong panel")
    mask = np.zeros(original.shape[2:], dtype=bool)
    mask[[r.IX[k] for k in r.ITEMS], 6:12] = True
    mask[r.IX["market"], :3] = True
    return mask


def mix(original):
    """Lossless reconstruction, checked against actual public previews at every combination."""
    mask = price_slots(original)
    grid = np.where(mask, original[:, None], original[:, :, None])
    return grid.reshape(len(original), N * N, *grid.shape[-2:])


def panels(path, panel, entries):
    b = panel.data
    for entry in entries:
        key = entry[0]
        folder = path / "cross" / key
        manifest = c.read(folder / "audit.json.gz")
        file = folder / "panel.npz"
        if (
            manifest["key"] != key
            or manifest["sha256"] != d.digest(file)
            or len(manifest["traces"]) != N * N
        ):
            raise ValueError("bad grid")
        take = np.flatnonzero((b["key"] == key) & ~b["switched"])
        with np.load(file, allow_pickle=False) as values:
            owner = values["owner"]
            j = take[np.argsort(b["owner"][take])][np.argsort(np.argsort(owner))]
            np.testing.assert_equal(b["owner"][j], owner)
            np.testing.assert_equal(b["state"][j], values["state"])
            x = b["request"][j, :N]
            np.testing.assert_equal(mix(x), values["request"])
            np.testing.assert_equal(b["branch"][j, :N], np.argsort(values["position"], axis=1))
            hashes = values["hashes"]
            np.testing.assert_equal(hashes[:, cross.CONTROL], b["hashes"][j, :N])
            y = values["y"]
            np.testing.assert_equal(y[:, Q, Q], b["y"][j, :N, :H])
            yield manifest, j, hashes, y[..., IX]


def materialize(path, out):
    panel = f.Panel(out, False, True)
    archive = list(panels(path, panel, cross.jobs(path)))
    notes, indices, signatures, values = zip(*archive, strict=True)
    j = np.concatenate(indices)
    np.testing.assert_equal(np.sort(j), np.flatnonzero(~panel.data["switched"]))
    file = out / "cross-panel.npz"
    np.savez_compressed(
        file,
        index=j,
        hashes=np.concatenate(signatures),
        y=np.concatenate(values),
        fields=FIELDS,
        names=cross.PROGRAMS,
    )
    c.dump(
        out / "cross-panel.json.gz", dict(source=panel.sha, sha256=d.digest(file), openings=notes)
    )


def load(panel, out):
    metadata = c.read(out / "cross-panel.json.gz")
    file = out / "cross-panel.npz"
    if metadata["source"] != panel.sha or metadata["sha256"] != d.digest(file):
        raise ValueError("changed intervention panel")
    with np.load(file, allow_pickle=False) as archive:
        b = dict(archive)
    np.testing.assert_equal(b["fields"], FIELDS)
    np.testing.assert_equal(b["names"], cross.PROGRAMS)
    j = b["index"]
    np.testing.assert_equal(np.sort(j), np.flatnonzero(~panel.data["switched"]))
    np.testing.assert_equal(b["y"][:, Q, Q], panel.data["y"][j, :N, :H][..., IX])
    np.testing.assert_equal(b["hashes"][:, cross.CONTROL], panel.data["hashes"][j, :N])
    return b, metadata["sha256"]


def forecast(model, panel, indices):
    result = []
    b = panel.data
    for start in range(0, len(indices), 4):
        j = indices[start : start + 4]
        x = f.m.assemble(b["state"][j], mix(b["request"][j, :N]))
        y = model.score(x, [panel.edges[i] for i in j])
        result.append(y[:, :, :H, IX])
    return np.concatenate(result).reshape(len(indices), N, N, H, len(FIELDS))


def same_terms(original):
    prices = original[:, :, price_slots(original)]
    return np.all(prices[:, :, None] == prices[:, None], axis=-1)


def checks(z, original, same):
    # Every copy of the original public order gets its historical forecast.
    # CPU matrix blocking can otherwise create a tiny effect even for an exact duplicate.
    previous = np.broadcast_to(original[:, :, None], z.shape)
    np.testing.assert_allclose(z[same], previous[same], rtol=1e-5, atol=3e-5)
    z[same] = previous[same]
    return z


def predict_all(path, out):
    f.setup()
    panel = f.Panel(out, False, True)
    b, checksum = load(panel, out)
    fit = c.read(out / "decision-fit.json.gz")["sha256"]
    labels = c.read(out / "decision-scores.json.gz")
    j = b["index"]
    same = same_terms(panel.data["request"][j, :N])
    outputs = {}
    for run, previous, rms in predict.results(path, panel):
        if run.variant != "full":
            continue
        original = previous[j, :N, :H][..., IX]
        if run.kind == "persistence":
            z = np.zeros((len(j), N, N, H, len(IX)), dtype=original.dtype)
        elif run.kind == predict.MEAN:
            a, both = (
                outputs[f.Run(k, run.curriculum, run.seed).name] for k in ("graph", "transformer")
            )
            z = 0.5 * (a + both)
        else:
            frozen = predict.Frozen(path / "fits" / "decision", run, fit)
            if frozen.meta["sha256"] != labels["metadata"][run.name]["sha256"]:
                raise ValueError("wrong weights")
            np.testing.assert_equal(frozen.scale, rms)
            z = forecast(frozen, panel, j)
        outputs[run.name] = checks(z, original, same)
        print(run.name, flush=True)
    np.savez_compressed(out / "cross-forecasts.npz", source=checksum, scale=rms[:H, IX], **outputs)


def price_differences(grid):
    all_else = ~np.eye(N, dtype=bool)
    return (grid - grid[:, Q, Q][:, :, None])[:, all_else]


def summary(y, z, amount):
    registered = z[:, Q, Q, 0]
    common = z[:, :, 0, 0]
    # Compare the two chosen programs against a single payoff table. This
    # separates a ranking change from later effects of the new terms themselves.
    a, b = registered.argmax(1), common.argmax(1)
    row = np.arange(len(y))
    delta = y[row, b, b, 0] - y[row, a, a, 0]
    valid = np.isfinite(delta)
    result = dict(
        original=scoring.ranking(y[:, Q, Q, 0], registered),
        neutral=scoring.ranking(y[:, :, 0, 0], common),
        choiceChanged=int((a != b).sum()),
        atOriginalTerms=dict(
            observed=int(valid.sum()),
            gains=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            absolute=scoring.mean(abs(delta)),
            signed=scoring.mean(delta),
        ),
        observations=len(y),
    )
    for i, field in enumerate(FIELDS):
        truth = y[..., i]
        estimate = amount[..., i]
        a = price_differences(truth)
        e = price_differences(estimate)
        active = np.abs(a) >= t.MATERIAL[field]
        result[field] = dict(
            price=scoring.detailed_effect(a, e, t.MATERIAL[field]),
            activeError=scoring.mean(np.abs(a - e)[active]),
            activeMagnitude=scoring.mean(np.abs(a)[active]),
            program=scoring.detailed_effect(
                scoring.diff(truth[:, Q, Q]), scoring.diff(estimate[:, Q, Q]), t.MATERIAL[field]
            ),
            commonTerms=scoring.detailed_effect(
                scoring.diff(truth[:, :, 0]), scoring.diff(estimate[:, :, 0]), t.MATERIAL[field]
            ),
        )
    return result


def score(out):
    panel = f.Panel(out, False, True)
    b, checksum = load(panel, out)
    j = b["index"]
    groups = {"maps": ~panel.town[j], "towns": panel.town[j]}
    scale = panel.units[j, :H][:, :, IX]
    origin = np.arcsinh(panel.data["opening"][j][:, None, IX] / scale)
    file = out / "cross-forecasts.npz"
    results = {}
    with np.load(file, allow_pickle=False) as estimates:
        if estimates["source"] != checksum:
            raise ValueError("unmatched predictions")
        for key in estimates.files:
            if key in ("source", "scale"):
                continue
            z = estimates[key]
            amounts = np.maximum(
                0,
                np.sinh(np.clip(z * estimates["scale"] + origin[:, None, None], -30, 30))
                * scale[:, None, None],
            )
            if not np.isfinite(amounts).all():
                raise ValueError("nonfinite predicted counts")
            results[key] = {
                tag: [
                    summary(b["y"][keep, :, :, h], z[keep, :, :, h], amounts[keep, :, :, h])
                    for h in range(H)
                ]
                for tag, keep in groups.items()
            }
    if set(results) != {
        key for key in c.read(out / "decision-scores.json.gz")["results"] if "-full-" in key
    }:
        raise ValueError("missing model comparison")
    hashes = b["hashes"].reshape(len(j), N, N)
    coverage = {}
    for tag, keep in groups.items():
        q = hashes[keep]
        coverage[tag] = dict(
            owners=int(keep.sum()),
            changedSchedules=int((q != q[:, Q, Q][:, :, None]).sum()),
            uniqueRequests=sum(len(np.unique(x)) for x in q),
        )
    c.dump(
        out / "cross-scores.json.gz",
        dict(grid=checksum, forecasts=d.digest(file), coverage=coverage, results=results),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--mode", required=True, choices=("materialize", "predict", "score"))
    args = a.parse_args()
    if args.mode == "materialize":
        materialize(args.path, args.out)
    elif args.mode == "predict":
        predict_all(args.path, args.out)
    else:
        score(args.out)
