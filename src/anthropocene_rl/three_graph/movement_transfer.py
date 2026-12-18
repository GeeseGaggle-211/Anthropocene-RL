"""Score movement forecasters against already frozen mixed-economy openings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import forecast_unilateral as one
from . import movement_choices as x

p, d = x.p, x.d
data = p.data
op = one.op
KEY = "movement-transfer"


def inputs(path, out):
    table, _ = op.read(out)
    actors, spec = d.controllers(path)
    native = one.reference(out)
    blocks = []
    indices = []
    for a, b in zip(table[::2], table[1::2], strict=True):
        origin = op.indices(a)[0]
        frame = one.state(path, a, b, native[origin])
        for root in (a, b):
            examples = []
            for cell in root["cells"]:
                v = one.rivals.Observation.decode(frame["views"][str(cell["owner"])])
                if v.turn != origin[1] + 1 or d.q.c.staff(v) != cell["staff"]:
                    raise ValueError("misaligned public forecast")
                examples.append((v, cell["orders"], cell["forecasts"]))
                indices.append(cell["slots"])
            for first in range(0, len(examples), p.p.BATCH):
                blocks.append(data.materialize(examples[first : first + p.p.BATCH], actors, spec))
        print("public", *origin, len(indices), flush=True)
    raw = dict(
        **data.joined(blocks),
        slots=np.array(indices),
        source=d.source(path),
        stream=np.full(len(indices), 83),
    )
    if len(raw["sizes"]) != 386 or int(raw["sizes"].sum()) != 8994:
        raise ValueError("missing repeated openings")
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=x.r.r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data.save(args.path, "opening", inputs(args.path, args.out))
