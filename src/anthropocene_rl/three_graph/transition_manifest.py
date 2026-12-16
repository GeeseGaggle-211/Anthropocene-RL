"""Record the diagnostic code and evidence digests. Never requires checkpoint files."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "evidence/three-graph-elder/opportunity/transitions"
FILE = "manifest.json"


def hashes(root, files):
    records = {}
    for file in sorted(files):
        data = file.read_bytes()
        if file.suffix in (".py", ".cs", ".csproj", ".json", ".csv"):
            data = data.replace(b"\r\n", b"\n")
        records[file.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
    return records


def source_files():
    d = Path(__file__).parent.resolve()
    yield from d.glob("transition_*.py")
    yield d / "model.py"
    for folder in ("TransitionProbe", "ContinuationTrace", "FissionTrace", "CapitalProbe"):
        for extension in ("*.cs", "*.csproj"):
            yield from (ROOT / "tools" / folder).glob(extension)


def capture(out):
    files = (
        file
        for file in out.iterdir()
        if file.is_file() and file.name != FILE and file.suffix in (".csv", ".json", ".npz", ".gz")
    )
    return dict(code=hashes(ROOT, source_files()), files=hashes(out, files))


def run(out, write):
    current = capture(out)
    file = out / FILE
    if write:
        current.update(
            python=platform.python_version(),
            packages={k: version(k) for k in ("numpy", "torch", "scikit-learn", "scipy")},
        )
        file.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
    else:
        expected = json.loads(file.read_text())
        changed = []
        for section, results in current.items():
            prior = expected[section]
            changed.extend(
                k for k in sorted(results.keys() | prior.keys()) if results.get(k) != prior.get(k)
            )
        if changed:
            raise ValueError("files differ from published diagnostic\n" + "\n".join(changed))
    print(len(current["files"]), "evidence files and", len(current["code"]), "source files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EVIDENCE)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    run(args.out, args.write)
