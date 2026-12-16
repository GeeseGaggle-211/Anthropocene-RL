"""Score the housing priority and input ceiling experiment at frozen weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_craft_report as craft
from . import transition_housing as h

study, s, rev = craft.study, craft.score, craft.reversals
c, d, f, r, t, w = h.c, h.d, h.f, h.r, h.t, h.w
GAPS = dict(people=1, Housing=1, housing=0.005, welfare=0.005, HousingMaterial=1)
KEY = "housing"


def pack(path, key, base, expected):
    source = path / KEY / (key + ".json.gz")
    item = c.read(source)
    if item["source"] != expected or tuple(item["branches"]) != h.NAMES:
        raise ValueError("wrong factorial reference")
    origin = c.read(path / "matched" / key / "base.json.gz")
    entries = item["actors"]
    notes = {}
    for label, branch in item["branches"].items():
        submitted = {int(i): value["orders"][label] for i, value in entries.items()}
        sig = w.pc.signature(submitted)
        d.confirm(origin, branch, sig)
        notes[label] = dict(
            request=sig,
            log=w.pc.signature(branch["log"]),
            steps=len(branch["log"]),
            error=branch["error"],
        )

    indices = np.flatnonzero(base.data["key"] == key)
    if set(map(int, entries)) != set(base.data["owner"][indices]):
        raise ValueError("different active roster")
    rows = []
    book = list(item["branches"].values())
    for i in indices:
        owner = str(base.data["owner"][i])
        view = c.Observation.decode(origin["public"][owner]["observation"])
        info = entries[owner]
        options = h.alternatives(info["orders"][h.SOURCE], info["outlook"][h.SOURCE])
        if options != info["orders"] or tuple(info["outlook"]) != h.NAMES:
            raise ValueError("non-factor edit")
        x, edges = r.Public(view).encode(list(options.values()), list(info["outlook"].values()))
        start, end = base.data["offset"][i : i + 2]
        np.testing.assert_equal(edges, base.data["edges"][start:end])
        np.testing.assert_equal(x[0, :, : r.STATIC], base.data["state"][i])
        forecasts = np.array(h.services.bands(info, h.NAMES))
        ix = [h.services.BANDS.index(k) for k in h.GOODS]
        y, years = (
            np.stack(q)
            for q in zip(
                *[t.future(v["log"], owner, origin["year"], False) for v in book], strict=True
            )
        )
        first = np.asarray([v["first"].get(owner, [np.nan] * len(h.GOODS)) for v in book])
        hashes = np.asarray(
            [bytes.fromhex(w.pc.signature(o)) for o in options.values()], dtype="S32"
        )
        rows.append(
            dict(
                index=i,
                request=x[:, :, r.STATIC :],
                hashes=hashes,
                y=y,
                years=years,
                output=first,
                bands=forecasts[:, ix],
            )
        )
    return rows, dict(key=key, source=expected, sha256=d.digest(source), trials=notes)


def materialize(path, out):
    base = f.Panel(out, False, True)
    panel, digest = h.data.load(out, base)
    inputs = c.read(out / "crafts-inspection.json.gz")
    records, audit = [], []
    for entry in inputs["openings"]:
        added, note = pack(path, entry["key"], base, entry["source"])
        records.extend(added)
        audit.append(note)
    file = out / "housing.npz"
    b = {k: np.stack([x[k] for x in records]) for k in records[0]}
    validate(b, panel)
    np.savez_compressed(file, names=h.NAMES, goods=h.GOODS, **b)
    c.dump(out / "housing.json.gz", dict(sha256=d.digest(file), source=digest, openings=audit))
    print(
        len(records),
        "openings",
        sum(bool(v["error"]) for g in audit for v in g["trials"].values()),
        "refusals",
    )


def validate(b, panel):
    np.testing.assert_equal(b["index"], panel["index"])
    for k in ("y", "years", "hashes", "request"):
        np.testing.assert_equal(b[k][:, 0], panel[k][:, -1])
    for i, j in h.COMPARISONS.values():
        same = b["hashes"][:, i] == b["hashes"][:, j]
        np.testing.assert_equal(b["request"][same, i], b["request"][same, j])
        np.testing.assert_equal(b["bands"][same, i], b["bands"][same, j])


def load(out):
    base = f.Panel(out, False, True)
    panel, source = h.data.load(out, base)
    file = out / "housing.npz"
    meta = c.read(out / "housing.json.gz")
    if meta["source"] != source or meta["sha256"] != d.digest(file):
        raise ValueError("changed housing data")
    with np.load(file, allow_pickle=False) as archive:
        b = dict(archive)
    np.testing.assert_equal(b["names"], h.NAMES)
    np.testing.assert_equal(b["goods"], h.GOODS)
    validate(b, panel)
    return base, b, meta["sha256"], source


def predict(path, out):
    base, b, digest, source = load(out)
    ix = b["index"]
    states = base.data["state"][ix]
    # The feature reference is always the public continuity order. The
    # experiment compares the four housing options against the full program.
    requests = np.concatenate([base.data["request"][ix, :1], b["request"]], axis=1)
    edges = [base.edges[i] for i in ix]
    train = study.Panel(out)
    folder = path / "predictions" / KEY
    folder.mkdir(exist_ok=True, parents=True)
    for stage, run in study.methods():
        name = stage + "-" + run.name
        frozen = study.predict.Frozen(
            path / "fits" / stage, run, train.sha if stage == study.MIX else train.original
        )
        np.testing.assert_equal(frozen.scale, train.reference)
        full = study.shared.predict_batch(frozen, states, requests, edges)
        z = full[:, 1:]
        with np.load(path / "predictions" / study.MIX / (name + ".npz"), allow_pickle=False) as old:
            if old["source"] != source or old["weights"] != frozen.meta["sha256"]:
                raise ValueError("different production forecasts")
            np.testing.assert_allclose(full[:, :2], old["z"][:, [0, -1]], rtol=1e-5, atol=3e-5)
        np.savez(folder / (name + ".npz"), z=z, source=digest, weights=frozen.meta["sha256"])
        print(name, flush=True)


def direct(b):
    result = {}
    for idx, name in enumerate(h.GOODS):
        y = b["output"][..., idx]
        lo, hi = b["bands"][:, :, idx].transpose(2, 0, 1)
        mid = (lo + hi) * 0.5
        grades = {}
        for j, k in enumerate(h.NAMES):
            ok = np.isfinite(y[:, j]) & np.isfinite(mid[:, j])
            grades[k] = dict(
                observed=int(np.isfinite(y[:, j]).sum()),
                paired=int(ok.sum()),
                output=s.mean(y[:, j]),
                midpoint=s.mean(mid[ok, j]),
                mae=s.mean(abs(mid[:, j] - y[:, j])),
                coverage=s.mean(((y >= lo) & (y <= hi))[ok, j]),
                positive=int((y[:, j] > 0).sum()),
            )
        result[name] = grades
    return result


def compare(b, z, estimate):
    out = {}
    for name, (i, j) in h.COMPARISONS.items():
        changed = b["hashes"][:, i] != b["hashes"][:, j]
        out[name] = {}
        for label, mask in [("all", np.ones(len(changed), bool)), ("changed", changed)]:
            if not mask.any():
                continue
            delta = b["y"][mask, i] - b["y"][mask, j]
            prediction = estimate[mask, i] - estimate[mask, j]
            ranked = z[mask, i] - z[mask, j]
            rows = []
            for index in range(len(c.HORIZONS)):
                item = dict(openings=int(mask.sum()))
                for field, gap in GAPS.items():
                    ix = t.INDEX[field]
                    y = delta[:, index, ix]
                    a = prediction[:, index, ix]
                    item[field] = dict(
                        **s.detailed_effect(y, a, gap),
                        signed=s.mean(y),
                        forecast=s.mean(a[np.isfinite(y)]),
                    )
                rows.append(item)
            pos = t.INDEX["people"]
            ranking = rev.metrics(delta[:, :, pos], ranked[:, :, pos], 1)
            out[name][label] = [
                dict(**x, populationPair=y) for x, y in zip(rows, ranking, strict=True)
            ]
    return out


def rules(b):
    """Evaluate each script as written, without choosing the best after observing its outcomes."""
    n = len(b["index"])
    jobs = np.eye(len(h.NAMES))
    scores = {k: np.broadcast_to(jobs[i], (n, len(h.NAMES))) for i, k in enumerate(h.NAMES)}
    # All four bands or none. An owner without a preview retains its full order.
    assembly = b["bands"][:, :, h.GOODS.index(h.BUILD)].mean(-1)
    scores["mostAssembly"] = np.where(np.isfinite(assembly).all(1, keepdims=True), assembly, 0)
    return {
        k: [s.ranking(b["y"][:, :, j, t.INDEX["people"]], rank) for j in range(len(c.HORIZONS))]
        for k, rank in scores.items()
    }


def score(path, out):
    base, b, digest, _ = load(out)
    train = study.Panel(out)
    ix = b["index"]
    opening = base.data["opening"][ix]
    units = base.units[ix]
    rms = train.reference
    numeric = t.changes(b["y"], opening, units) / rms
    columns = [t.INDEX[k] for k in GAPS]
    fits, results, saved = {}, {}, {}
    for key, z in craft.predictions(path, train, digest, fits, folder=KEY):
        physical = t.invert(z, opening, units, rms)
        saved[key] = z[..., columns]
        menu = [
            s.stats(numeric[:, :, i], z[:, :, i], b["y"][:, :, i], physical[:, :, i])
            for i in range(len(c.HORIZONS))
        ]
        results[key] = dict(menu=menu, pairs=compare(b, z, physical))
    file = out / "housing-predictions.npz"
    np.savez_compressed(file, targets=list(GAPS), **saved)
    c.dump(
        out / "housing-scores.json.gz",
        dict(
            inspection=digest,
            predictions=d.digest(file),
            weights={k: x["sha256"] for k, x in fits.items()},
            scale=rms.tolist(),
            forecasts=direct(b),
            rules=rules(b),
            results=results,
        ),
    )
    print(len(results), "forecasters")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--mode", choices=("materialize", "predict", "score"), required=True)
    args = a.parse_args()
    f.setup()
    {"materialize": materialize, "predict": predict, "score": score}[args.mode](args.path, args.out)
