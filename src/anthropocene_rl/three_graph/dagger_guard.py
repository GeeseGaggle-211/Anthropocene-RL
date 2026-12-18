"""Monitor all development checkpoints. A pause cannot choose a policy or modify the main run."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import dagger_collect as b
from . import dagger_fit as fit
from . import dagger_metrics as metrics

d, c = b.d, b.c
FLOORS = {"effect": 0.001, "regret100": 0.05}
PANELS = ("old", "cross")
DOMAINS = ("maps", "towns")
RATIO = 0.05


def predict(predictor, panel):
    values = []
    for lo in range(0, panel.rows, 8):
        take = slice(lo, lo + 8)
        x = d.m.assemble(panel.b["state"][take], panel.b["request"][take])
        values.append(predictor(x, panel.edges[take]))
    z = np.concatenate(values)
    if z.shape != panel.b["y"].shape or not np.isfinite(z).all():
        raise ValueError("wrong forecast")
    return z


def alerts(now, old):
    messages = []
    for source in PANELS:
        for domain in DOMAINS:
            current = now[source][domain]["1"]
            previous = old[source][domain]["1"]
            if any(current[k] != previous[k] for k in ("n", "stateN", "effectN")):
                raise ValueError("development coverage changed")
            for name, floor in FLOORS.items():
                a, v = previous[name], current[name]
                if v > a + max(floor, a * RATIO):
                    messages.append(
                        dict(panel=source, domain=domain, metric=name, before=a, after=v)
                    )
    return messages


def name(wave, retain):
    return ("retention" if retain else "wave") + f"-{wave}"


def references(out):
    source = d.f.Panel(d.f.DEFAULT_OUT, False, False)
    base = d.old("fit", source=source)
    scale = d.scale(base)
    panels = dict(
        train=base, old=d.old("dev", source=source), cross=d.visits(out, b.SCRIPTS, 0, "dev")
    )
    inputs = {k: q.origin for k, q in panels.items()}
    return panels, scale, inputs


def evaluate(path, out, wave, retain, part, parts):
    panels, scale, inputs = references(out)
    directory = path / "guard"
    for run in fit.runs(wave, retain)[part::parts]:
        file = directory / (run.name + ".json.gz")
        model, rms, info = fit.restore(path, run)
        np.testing.assert_equal(rms, scale)
        stamp = dict(
            inputs=inputs,
            weight=info["sha256"],
            parent=info["parent"],
            draw=info["draw"],
            old=info["old"],
            new=info["new"],
        )
        if file.exists() and "sha256" in c.read(file):
            row = c.read(file)
            if row["stamp"] != stamp or row["sha256"] != d.f.data.digest(file.with_suffix(".npz")):
                raise ValueError("stale evaluation")
            continue
        stats, arrays = {}, {}

        def infer(x, links, model=model):
            return b.score(model, x, links)

        for label, panel in panels.items():
            z = predict(infer, panel)
            stats[label] = metrics.summarize(panel, scale, z)
            if label != "train":
                for k, x in metrics.trace(panel, scale, z).items():
                    arrays[f"{label}_{k}"] = x
        d.save_array(file.with_suffix(".npz"), **arrays)
        c.dump(
            file, dict(stats=stats, stamp=stamp, sha256=d.f.data.digest(file.with_suffix(".npz")))
        )
        print("scored", run.name, flush=True)


def paired(reports, primary, wave, retain):
    pairs = (
        ((d.RETAIN, "dagger"),)
        if retain
        else (
            ("visited", "dagger"),
            ("scripts", "expert"),
            ("dose", "dagger"),
            ("mechanisms", "dagger"),
        )
    )
    if wave >= 2:
        pairs += ((d.OWN_RETAIN, "own"),) if retain else (("relabel", "own"),)
    for kind in d.KINDS:
        for seed in d.f.SEEDS:
            for a, other in pairs:
                left = reports[fit.Run(kind, seed, a, wave).name]["stamp"]
                right = primary[fit.Run(kind, seed, other, wave).name]["stamp"]
                if any(left[k] != right[k] for k in ("draw", "old", "new")):
                    raise ValueError("yoked replay batches differ")
                if retain and left["parent"] != right["parent"]:
                    raise ValueError("retention check did not start from the same model")
            if wave == 2 and not retain:
                for a, other in (("own", "visited"), ("relabel", "dagger")):
                    left = reports[fit.Run(kind, seed, a, wave).name]["stamp"]
                    right = reports[fit.Run(kind, seed, other, wave).name]["stamp"]
                    if left["parent"] != right["parent"] or left["new"][:1] != right["new"][:1]:
                        raise ValueError("different first wave at the collector fork")


def report(path, out, wave, retain):
    _, _, digest = references(out)
    reports = {}
    ledger = []
    previous = c.read(out / "monitor" / (name(wave - 1, False) + ".json.gz")) if wave else None
    for run in fit.runs(wave, retain):
        file = path / "guard" / (run.name + ".json.gz")
        score = c.read(file)
        actual = fit.restore(path, run)[2]
        stamp = score["stamp"]
        if (
            score["sha256"] != d.f.data.digest(file.with_suffix(".npz"))
            or stamp["weight"] != actual["sha256"]
            or any(stamp[k] != actual[k] for k in ("draw", "old", "new", "parent"))
        ):
            raise ValueError("stale guard predictions")
        if digest != score["stamp"]["inputs"]:
            raise ValueError("inconsistent observations")
        if previous:
            before = previous["records"][run.parent.name]
            if (
                before["stamp"]["weight"] != score["stamp"]["parent"]
                or before["stamp"]["inputs"] != digest
            ):
                raise ValueError("wrong previous checkpoint or changed panel")
            events = alerts(score["stats"], before["stats"])
            for e in events:
                ledger.append(dict(run=run.name, **e))
        reports[run.name] = score
    if wave:
        parallel = (
            c.read(out / "monitor" / f"wave-{wave}.json.gz")["records"] if retain else reports
        )
        paired(reports, parallel, wave, retain)
    root = out / "monitor" / name(wave, retain)
    runs = list(reports)
    arrays = [d.read_array(path / "guard" / (run + ".json.npz")) for run in runs]
    d.save_array(
        root.with_suffix(".npz"),
        runs=runs,
        **{k: np.stack([a[k] for a in arrays]) for k in arrays[0]},
    )
    c.dump(
        root.with_suffix(".json.gz"),
        dict(
            wave=wave,
            retain=retain,
            records=reports,
            sha256=d.f.data.digest(root.with_suffix(".npz")),
            alarms=ledger,
            floors=FLOORS,
            relative=RATIO,
        ),
    )
    print(len(reports), "fits", len(ledger), "alarms on", len({e["run"] for e in ledger}), "fits")
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("wave", type=int, choices=(0, *d.WAVES))
    parser.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    parser.add_argument("--retain", action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if (
        not 0 <= args.part < args.parts
        or (args.retain and not args.wave)
        or (args.publish and args.parts != 1)
    ):
        parser.error("invalid guard settings")
    d.f.setup()
    if args.publish:
        report(args.path, args.out, args.wave, args.retain)
    else:
        evaluate(args.path, args.out, args.wave, args.retain, args.part, args.parts)


if __name__ == "__main__":
    main()
