"""Bind numerical evidence, optimizer traces, model digests and host inputs to source files."""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

from . import dagger_inspect as ins
from . import transition_manifest as prior

d, c, f = ins.d, ins.c, ins.f
FILENAME = "manifest.json"


def sources():
    yield from Path(__file__).parent.resolve().glob("dagger_*.py")
    yield from (prior.ROOT / "tests").glob("test_dagger*.py")
    yield prior.ROOT / "docs/THREE_GRAPH_DAGGER.md"
    yield prior.EVIDENCE / prior.FILE


def digest(out):
    files = (
        x
        for x in out.rglob("*")
        if x.is_file() and x.suffix in (".gz", ".npz", ".csv", ".json") and x.name != FILENAME
    )
    return dict(
        code=prior.hashes(prior.ROOT, sources()),
        data=prior.hashes(out, files),
        host=d.BUILD,
        simulator="0f021ff6fd07cb8116f4e0afaa704ad0ffe7efa2",
        prior="1bf20e2178a8a2c9b9a31da88bd666fe7458b44a",
    )


def fits(path, out):
    neural = {}
    simple = {}
    for wave in (0, *d.WAVES):
        report = c.read(out / f"monitor/wave-{wave}.json.gz")
        both = (False, True) if report["alarms"] else (False,)
        for retain in both:
            for run in f.runs(wave, retain):
                info = f.restore(path, run)[2]
                if info["parent"] != (neural[run.parent.name]["sha256"] if wave else None):
                    raise ValueError("changed fit parents")
                neural[run.name] = info
    for stage in ins.ctrl.STAGES:
        panels, _ = ins.ctrl.records(out, stage)
        for job in ins.ctrl.runs(stage):
            info = ins.ctrl.load(path, job)[1]
            if info["sources"] != [q.origin for q in panels]:
                raise ValueError("wrong comparator cohort")
            simple[job.name] = info
    c.dump(out / "fits.json.gz", dict(neural=neural, simple=simple))


def check(out, path=None):
    prior.run(prior.EVIDENCE, False)
    if path:
        fits(path, out)
    observed = digest(out)
    file = out / FILENAME
    if path:
        environment = dict(
            python=platform.python_version(),
            packages={
                k: version(k) for k in ("numpy", "torch", "scikit-learn", "scipy", "pytest", "ruff")
            },
        )
        file.write_text(
            json.dumps(dict(**observed, environment=environment), indent=2, sort_keys=True) + "\n"
        )
    else:
        baseline = json.loads(file.read_text())
        for k, values in observed.items():
            if values != baseline[k]:
                if isinstance(values, dict):
                    names = [
                        s
                        for s in (values.keys() | baseline[k].keys())
                        if values.get(s) != baseline[k].get(s)
                    ]
                    raise ValueError("changed " + k + " files " + str(sorted(names)))
                raise ValueError("changed " + k)
    print(len(observed["code"]), "bound sources and", len(observed["data"]), "evidence files")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    p.add_argument("--write-from", type=Path)
    args = p.parse_args()
    d.f.setup()
    check(args.out, args.write_from)


if __name__ == "__main__":
    main()
