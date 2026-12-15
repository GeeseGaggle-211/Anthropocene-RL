"""Frozen decision inputs and paired receipts for marginal agricultural opportunities."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import gradient_probe as g
from . import herd_data as h
from . import herd_probe as model
from . import opportunity_data as d
from . import opportunity_report as r
from .field_visibility import cultivated
from .landscape_report import checksum

SEEDS = model.p.SEEDS
ARMS = model.p.ARMS
N = h.N
STRIDE = 2 * 3 * 2
BLOCK = 12
FOODS = ("Food", "PlantFood", "AnimalFood", "AquaticFood")
ITEMS = (
    *FOODS,
    "Stone",
    "Clay",
    "Wood",
    "HandTools",
    "Pots",
    "Cloth",
    "FarmTools",
    "Housing",
    "Tools",
    "AnimalFabric",
    "LightHousing",
    "HerdingTools",
    "HousingMaterial",
    "FishingTools",
    "CanalConstruction",
    "CanalMaintenance",
    "CivicConstruction",
    "CivicMaintenance",
    "SanitationConstruction",
    "SanitationMaintenance",
    "KilnConstruction",
    "WeirConstruction",
    "CopperTools",
    "ToolService",
    "Clothing",
    "Shelter",
)
# Directly measured state. No information about available potential is reconstructed here.
PUBLIC = (
    "fields/productivity",
    "fields/food",
    "fields/biomass",
    "fields/cultivation",
    "pasture/productivity",
    "pasture/food",
    "pasture/biomass",
    "village/population",
    "stock/FarmTools",
    "stock/HerdingTools",
    "stock/FishingTools",
    "herd/count",
    "technology/Dairying/mastered",
    "technology/Netmaking/mastered",
    *("rule/" + name for name in h.RULES),
)
ACTION = (
    *d.FOOD_JOBS,
    "expand",
    "breed",
    "away",
    "pasture_biomass",
    "cull",
    "buy",
    "sell",
    "traction",
    "bid",
    "idle",
)
FIRST = ("complete", "plants", "livestock", "active_fishing", "other", "missing", "slaughter")


def key(arm, seed):
    return f"{arm}_{seed}"


def measured(steps):
    first = steps[0]
    sources = [
        first["land"] + first["crop"],
        first["products"],
        first["fishing"],
        first["lake"] + first["marine"] + first["hunt"] + first["forage"],
    ]
    total = first["gross"] - first["slaughter"]
    if not math.isclose(sum(sources), total, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("incomplete first harvest")
    return [total, *sources, first["missing"], first["slaughter"]]


def receipts(raw):
    q, steps = raw["source"], raw["periods"]
    y = [q["native"], *(b["y"] for b in q["branches"])]
    records = np.array(
        [g.f.h.outcomes(dict(y=z, periods=s)) for z, s in zip(y, steps, strict=True)],
        dtype=np.float32,
    )
    return records[1:], records[0], np.array([measured(s) for s in steps[1:]], dtype=np.float32)


def audit_pair(a, q, *, nearby=False):
    f = a["field"]
    if nearby:
        index = max(0, min(15, math.floor(16 * math.log(f, 750))))
        factor = 750 ** ((1 if index % 2 == 0 else -1) / 16)
    else:
        half = math.sqrt(750)
        factor = half if f < half else 1 / half
    if not math.isclose(q["field"], f * factor, rel_tol=1e-6):
        raise ValueError("incorrect sister field")
    if any(
        a[k] != q[k] for k in ("index", "species", "dairy", "grass", "site", "q", "good", "rules")
    ):
        raise ValueError("different paired environment")
    if g.orders(a) != g.orders(q):
        raise ValueError("changed sister requests")


def forecasts(public, q):
    if (
        set(public) != {"good", "view", "offers"}
        or public["good"] != q["good"]
        or public["view"] != q["view"]
    ):
        raise ValueError("different public state")
    offers = public["offers"]
    if len(offers) != N or any(
        a["tokens"] != b["tokens"] for a, b in zip(offers, q["branches"], strict=True)
    ):
        raise ValueError("unmatched outlook query")
    bands = []
    for offer in offers:
        reply = offer["estimate"]
        if (
            set(offer) != {"tokens", "estimate"}
            or set(reply) != {"Camp", "items"}
            or set(reply["items"]) != set(ITEMS)
        ):
            raise ValueError("outlook schema")
        bands.append([reply["items"][k] for k in ITEMS])
    x = np.asarray(bands, dtype=np.float32)
    if (
        x.shape != (N, len(ITEMS), 8)
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (x[..., 1::2] < x[..., ::2]).any()
    ):
        raise ValueError("invalid outlook bands")
    return x


def land(view):
    cross = np.zeros((5, 5), dtype=np.float32)
    for tile in cultivated(view):
        f, p = (tile[k]["Value"] for k in ("food", "productivity"))
        if f not in range(5) or p not in range(5):
            raise ValueError("different visible bands")
        cross[int(f), int(p)] += 1
    return np.log1p(np.concatenate((cross.sum(0), cross.sum(1), cross.ravel())))


def encoders(path):
    models = {}
    spec = None
    for arm in ARMS:
        for seed in SEEDS:
            net, payload = model.load(path.parent / "herds", arm, "traits", seed)
            other = payload["spec"]
            if spec is not None and any(
                spec[k] != other[k] for k in ("registry", "columns", "action", "rules")
            ):
                raise ValueError("different public vocabularies")
            spec = other
            models[key(arm, seed)] = net
    return models, spec


@torch.inference_mode()
def features(models, spec, rows):
    # Rows passed to the neural encoder have no labels and no physical keys.
    b = d.compile_batch([q.row for q, _, _ in rows], d.Registry(spec["registry"]), spec["columns"])
    if any(q.rules != spec["rules"] or q.row.labels is not None for q, _, _ in rows):
        raise ValueError("different public rules or labeled inputs")
    m = len(rows)
    compact = np.stack(
        [
            np.concatenate((fields, [q.row.public.get(k, 0) for k in PUBLIC]))
            for q, fields, _ in rows
        ]
    ).astype(np.float32)
    raw = np.stack([bands for _, _, bands in rows])
    mid = (raw[..., ::2] + raw[..., 1::2]) * 0.5
    result = dict(
        state=torch.cat([b.state, b.common], 1).numpy(),
        action=b.x.numpy().reshape(m, N, -1),
        compact=compact,
        outlook=np.log1p(mid).reshape(m, N, -1),
        projected=mid[:, :, : len(FOODS), 0],
    )
    for name, net in models.items():
        state, plan = net.encode(b)
        result[name] = torch.cat([state[b.owner], plan], 1).reshape(m, N, 128).numpy()
    if any(not np.isfinite(x).all() for x in result.values()):
        raise ValueError("nonfinite public feature")
    return result


def blocks(path, seed, count, *, sample=False, nearby=False):
    held = seed == 83
    if nearby and seed not in SEEDS:
        raise ValueError("nearby comparisons are training only")
    directory = "gradient" if held else "herds"
    replay = path.parent / directory / f"{seed}.jsonl.gz"
    file = path / (("test-" if sample else "") + f"{seed}.gz")
    with gzip.open(replay) as old, gzip.open(file) as stream:
        for root in range(count):
            pairs = []
            for j in range(math.prod(g.WIDTH) if held else STRIDE):
                public = json.loads(next(stream))
                raw = json.loads(next(old) if held else next(stream))
                q = raw["source"]
                if q["index"] != root:
                    raise ValueError("root identity")
                if not held:
                    if q["species"] != h.SINGLE[j % 6 // 2] or q["dairy"] != bool(j % 2):
                        raise ValueError("species panel")
                    if j < 6:
                        original = json.loads(next(old))
                        if nearby:
                            audit_pair(original, q, nearby=True)
                        elif original != q:
                            raise ValueError("unmatched original fit case")
                        pairs.append(q)
                    else:
                        audit_pair(pairs[j - 6], q)
                yield q, forecasts(public, q), receipts(raw)
            if root % 8 == 7:
                print("replayed", seed, root + 1, flush=True)
        if stream.read(1) or (not sample and old.read(1)):
            raise ValueError("extra observation")


def run(path, seed, out, *, sample=False, extra_inspection=None, nearby=False):
    if extra_inspection is not None and (seed != 83 or sample):
        raise ValueError("extra openings are for inspection only")
    if nearby and (extra_inspection is not None or seed not in SEEDS):
        raise ValueError("invalid field collection")
    models, spec = encoders(path)
    held = seed == 83
    size = 1 if sample else (g.STARTS if held else h.TRAIN)
    folder = path / (("test-" if sample else "grid-") + str(seed))
    folder.mkdir()
    keys, seen, panel, labels, buffer = {}, {}, [], [], []
    index = 0

    def flush():
        nonlocal index
        with (folder / f"block-{index:04}.npz").open("xb") as f:
            np.savez_compressed(f, **features(models, spec, buffer))
        buffer.clear()
        index += 1

    rows = (
        blocks(path, seed, size, sample=sample, nearby=nearby)
        if extra_inspection is None
        else extra_inspection
    )
    for q, bands, y in rows:
        query = g.public_key(q)
        digest = hashlib.sha256(bands.tobytes()).hexdigest()
        if query not in keys:
            keys[query] = len(keys)
            seen[query] = digest
            buffer.append((h.decode(q), land(q["view"]), bands))
            if len(buffer) == BLOCK:
                flush()
        elif seen[query] != digest:
            raise ValueError("public aliases have different forecasts")
        panel.append(keys[query])
        labels.append(y)
    if buffer:
        flush()
    truth, native, first = map(np.stack, zip(*labels, strict=True))
    if extra_inspection is not None:
        if not len(panel):
            raise ValueError("no inspection data")
    elif held:
        earlier = r.arrays(out / "crossover.npz")
        expected = earlier["group"][:size].ravel()
        np.testing.assert_array_equal(panel, expected)
        np.testing.assert_array_equal(list(keys), earlier["keys"][: len(keys)])
        np.testing.assert_array_equal(truth, earlier["truth"][:size].reshape(truth.shape))
        np.testing.assert_array_equal(native, earlier["native"][:size].reshape(native.shape))
    else:
        if len(panel) != size * STRIDE:
            raise ValueError("unpaired group")
    source = path / (("test-" if sample else "") + f"{seed}.gz")
    with (folder / "summary.npz").open("xb") as f:
        np.savez_compressed(
            f,
            keys=np.array(list(keys)),
            forecasts=np.array(list(seen.values())),
            groups=np.array(panel),
            truth=truth,
            native=native,
            first=first,
            first_columns=FIRST,
            sha=checksum(source),
            blocks=index,
            columns=spec["columns"],
            items=ITEMS,
        )
    print("checked", len(labels), len(keys), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=(*SEEDS, 83))
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.seed, args.out, sample=args.sample)
