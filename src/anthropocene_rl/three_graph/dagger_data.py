"""Partitions, immutable supervised panels and target masks for local DAgger probes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import transition_fit as f

c, m, p, r, t = f.data.c, f.m, f.p, f.r, f.t
SIGN = c.w.pc.signature
BUILD = "491ddb76902b4533af378e3ce6774395"
VERSION = "visits-v1"
DEFAULT_OUT = f.DEFAULT_OUT.parent / "dagger"
H = c.HORIZONS
WAVES = (1, 2, 3)
PRIMARY = ("refresh", "scripts", "expert", "visited", "dagger")
SHADOW = ("dose", "mechanisms")
ARMS = PRIMARY + SHADOW
TASKS = (
    (0, "people", 0.0),
    (1, "people", 1.0),
    (1, "foodIn", 1.0),
    (1, "produced", 1.0),
    (1, "herd", 1.0),
    (1, "harvest", 1.0),
    (1, "coverage", 0.005),
    (1, "housing", 0.005),
)
RETAIN = "retain"
OTHER_SOURCE = ("own", "relabel")
OWN_RETAIN = "own75"
MIRROR = "own-"
KINDS = m.ARCHES
BASE = ("varied", "narrow")
SPLITS = ("fit", "dev", "inspection")
DEV_TOWNS = {73: (0, 4, 8, 27, 31, 35), 79: (9, 13, 17, 18, 22, 26)}


def arms(wave, retain=False):
    if not wave:
        return () if retain else BASE
    initial = (RETAIN,) if retain else ARMS
    additions = (OWN_RETAIN,) if retain else OTHER_SOURCE
    return initial if wave == 1 else initial + additions


def all_arms(wave, retain=True):
    return arms(wave) + (arms(wave, True) if retain else ())


def shared_origin(source, wave):
    """Both learner collectors start from the identical public policy in wave one."""
    return source.removeprefix(MIRROR) if wave == 1 else source


def partition(key):
    seed, shape, index, *history = key.split("-")
    seed, index = int(seed), int(index)
    if shape == "Towns":
        valid = index in range(36) and not history
        dev = index in DEV_TOWNS.get(seed, ())
    else:
        valid = (
            (seed, shape) in c.visits.locations()
            and index in c.visits.DATES
            and len(history) == 1
            and history[0] in c.visits.HISTORIES
        )
        dev = seed == 79 and shape == "Pangaea"
    if not valid or seed not in (*f.SEEDS, c.visits.HELD):
        raise ValueError("unknown fixture " + key)
    return "inspection" if seed == c.visits.HELD else "dev" if dev else "fit"


def unique(keys):
    """First exact request per owner. Keep distinct orders with identical compressed inputs."""
    mask = np.ones(keys.shape, bool)
    for j in range(1, keys.shape[1]):
        mask[:, j] = (keys[:, :j] != keys[:, j : j + 1]).all(1)
    return mask


@dataclass
class Panel:
    b: dict
    edges: list
    origin: str
    unilateral: bool

    @property
    def rows(self):
        return len(self.b["key"])

    @property
    def town(self):
        return np.char.find(self.b["key"], "-Towns-") >= 0

    @property
    def arms(self):
        return self.b["y"].shape[1]

    @property
    def units(self):
        return t.units(self.b["opening"], self.b["scheduled"], H, False)

    def deltas(self):
        return t.changes(self.b["y"], self.b["opening"], self.units)

    def valid(self):
        if self.unilateral:
            return unique(self.b["hashes"])
        # Equal local requests in old menus may have different simultaneous peers.
        return np.ones(self.b["hashes"].shape, bool)

    def check(self, split):
        b = self.b
        if (
            not self.rows
            or len(self.edges) != self.rows
            or b["state"].shape != (self.rows, r.N, r.STATIC)
            or b["request"].shape != (self.rows, self.arms, r.N, r.ORDER + r.BANDS)
            or b["y"].shape != (self.rows, self.arms, len(H), t.D)
            or b["hashes"].shape != (self.rows, self.arms)
            or b["opening"].shape != (self.rows, t.D)
            or not np.isfinite(b["opening"]).all()
            or not np.isfinite(b["state"]).all()
            or not np.isfinite(b["request"]).all()
            or np.isinf(b["y"]).any()
            or set(map(partition, set(b["key"]))) != {split}
            or not (b["scheduled"] > 0).all()
        ):
            raise ValueError("invalid panel or split")
        return self


def old(split, curriculum="varied", source=None):
    if split not in SPLITS:
        raise ValueError(split)
    final = split == "inspection"
    if source is None:
        source = f.Panel(f.DEFAULT_OUT, False, final)
    if source.physical or source.inspection != final:
        raise ValueError("wrong reference study")
    idx = np.flatnonzero([partition(k) == split for k in source.data["key"]])
    slots = list(range(len(source.names))) if curriculum == "all" else source.slots(curriculum)
    b = {
        name: source.data[name][idx]
        for name in ("key", "world", "owner", "state", "opening", "scheduled", "date", "switched")
    }
    for name in ("request", "hashes", "y", "years"):
        b[name] = source.data[name][np.ix_(idx, slots)]
    b["names"] = np.tile(np.array(source.names)[slots], (len(idx), 1))
    origin = SIGN([source.sha, split, idx.tolist(), slots])
    return Panel(b, [source.edges[i] for i in idx], origin, False).check(split)


def scale(panel):
    if panel.unilateral:
        raise ValueError("fit only on archived continuity")
    panel.check("fit")
    delta = panel.deltas()
    if not np.isfinite(delta[:, 0]).any(0).all():
        raise ValueError("missing training scale")
    return t.standardizer(delta)


def save_array(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def read_array(path):
    with np.load(path, allow_pickle=False) as raw:
        return {k: raw[k] for k in raw}


def decode(b, origin, split):
    if (
        b["offset"][0] != 0
        or b["offset"][-1] != len(b["edges"])
        or not (np.diff(b["offset"]) > 0).all()
    ):
        raise ValueError("invalid edge groups")
    groups = [
        m.local_edges(b["edges"][i:j])
        for i, j in zip(b["offset"][:-1], b["offset"][1:], strict=True)
    ]
    return Panel(b, groups, origin, True).check(split)


def visits(out, source, wave, split="fit", *, weights=None):
    directory = out / "visits" / split
    file = directory / f"{source}-{wave}.npz"
    sha = f.data.digest(file)
    index = c.read(file.with_suffix(".json.gz"))
    if (source == "rotation") != (weights is None) or (
        index["weights"],
        index["build"],
        index["version"],
    ) != (weights, BUILD, VERSION):
        raise ValueError("incorrect generating policy or host")
    if (index["sha256"], index["source"], index["wave"], index["split"]) != (
        sha,
        source,
        wave,
        split,
    ):
        raise ValueError("unbound expert data")
    return decode(read_array(file), sha, split)


def expert(pop, valid, tolerance=0.0):
    # Use exact physical counts for ties, even if network targets round together.
    if not valid[:, 0].all():
        raise ValueError("missing reference")
    complete = (np.isfinite(pop) | ~valid).all(1)
    objective = np.where(valid & np.isfinite(pop), pop, -np.inf)
    top = objective.max(1, keepdims=True)
    close = objective == top if not tolerance else objective > top - tolerance
    winners = close & valid & complete[:, None]
    return winners, complete


class Library:
    """Whole menus. Indexing and normalization happen outside the neural forward pass."""

    def __init__(self, panels, rms):
        sets = []
        self.ranges = []
        self.edges = []
        self.provenance = []
        for panel in panels:
            panel.check("fit")
            b = panel.b
            self.provenance.append(panel.origin)
            self.ranges.append(
                [np.flatnonzero(panel.town == town) + len(self.edges) for town in (False, True)]
            )
            self.edges.extend(panel.edges)
            valid = panel.valid()
            z = (panel.deltas() / rms).astype(np.float32)
            z[~valid] = np.nan
            targets = [expert(b["y"][:, :, h, t.INDEX[k]], valid, eps) for h, k, eps in TASKS]
            winner, complete = (np.stack(q, axis=1) for q in zip(*targets, strict=True))
            if not panel.unilateral:
                winner[:] = False
                complete[:] = False
            sets.append((m.assemble(b["state"], b["request"]), z, valid, winner, complete))
        self.x, self.y, self.valid, self.winner, self.complete = (
            torch.from_numpy(np.concatenate(parts)) for parts in zip(*sets, strict=True)
        )

    def draw(self, rng, steps, n):
        if n % 4:
            raise ValueError("requires map/town stratification")
        pieces = []
        for j, size in enumerate([3 * n // 4, n // 4]):
            u = rng.random((steps, size))
            # Draw the same amount of randomness even when there is only one library.
            v = (rng.random(u.shape) * len(self.ranges)).astype(int)
            parts = np.stack([rows[j][(u * len(rows[j])).astype(int)] for rows in self.ranges])
            pieces.append(np.take_along_axis(parts, v[None], 0)[0])
        return np.column_stack(pieces)
