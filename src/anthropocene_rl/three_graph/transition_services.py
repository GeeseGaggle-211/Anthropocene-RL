"""Recover household services and realized production from the original factorial branches."""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import transition_craft_data as study
from . import transition_production as work

f, d, c, w, t, p = study.f, study.d, study.c, study.w, study.t, study.p
crafts = study.crafts
RAW = ("Stone", "Clay", "Wood")
GOODS = ("HandTools", "Cloth", "HousingMaterial", "Housing")
LABOR = ("extractionYears", "productionYears")
RATIOS = ("clothing", "housing", "exposure")
FLOWS = (*RAW, *GOODS, *LABOR)
FIELDS = (*FLOWS, *RATIOS)
BANDS = (*RAW, *GOODS)
IX = {k: j for j, k in enumerate(FIELDS)}
GAPS = {k: 0.0001 if k == "exposure" else 0.005 if k in RATIOS else 1.0 for k in FIELDS}


def observed(views, parents):
    """Group public receipts by founder. Omit each incomplete endpoint independently."""
    groups = defaultdict(dict)
    for player, view in views.items():
        groups[parents[c.book.camp_id(view)]][player] = view
    for founder in set(parents.values()):
        a = groups[founder]
        flows = work.flows(a)
        quantities = [flows["amount/extraction." + k] for k in RAW]
        quantities.extend(flows["output/production." + k] for k in GOODS)
        quantities.extend(flows[k] for k in LABOR)
        readings = work.game.readouts(a)
        n = readings["residents"]
        endpoint = [
            readings["totals"][k] / n if n and readings["weights"][k] == n else np.nan
            for k in RATIOS
        ]
        yield founder, n, np.asarray(quantities), endpoint


def trajectory(client, root, views, orders, key, label, previous):
    owners = tuple(views)
    lookup = {owner: i for i, owner in enumerate(owners)}
    parents = c.book.founders(views)
    state = c.book.state(views, parents)
    totals = np.zeros((len(owners), len(FLOWS)))
    valid = np.ones(len(owners), bool)
    values = np.full((len(owners), len(c.HORIZONS), len(FIELDS)), np.nan)
    missing = Counter()
    opening = set(parents)
    for step, logged in enumerate(previous["log"], 1):
        if step > 1:
            orders = {owner: p.continue_policy(v) for owner, v in views.items()}
        row, root, views, state, parents = c.step(
            client, root, orders, f"{key}/crafts/{label}/False/{step - 1}", state, parents
        )
        if w.pc.signature(row) != w.pc.signature(logged):
            raise ValueError("factor trajectory differs")
        after = set(c.book.founders(views))
        lost = {parents[x] for x in opening - after}
        opening = after
        for owner, residents, q, endpoint in observed(views, parents):
            i = lookup[owner]
            if state[owner]["people"] != residents:
                raise ValueError("missing residents")
            if owner in lost or not t.present(state[owner]):
                valid[i] = False
                missing["departed" if owner in lost else "food"] += 1
            totals[i] += q
            if step in c.HORIZONS:
                h = c.HORIZONS.index(step)
                if valid[i]:
                    values[i, h, : len(FLOWS)] = totals[i]
                values[i, h, len(FLOWS) :] = endpoint
    if previous["error"] is None and root.players and len(previous["log"]) != max(c.HORIZONS):
        raise ValueError("missing successful step")
    return values, missing


def collect(client, path, job, held):
    key, initial, addr, arm = job
    root, checkpoint = c.load_save(client, initial, addr, arm)
    source = path / "crafts" / key
    dest = path / "services" / key
    base = c.read(path / "matched" / key / "base.json.gz")
    setup = c.read(source / "metadata.json.gz")
    digest = setup.pop("digest")
    names = crafts.schedule(held)
    if (
        digest != w.pc.signature(setup)
        or checkpoint != base["checkpoint"]
        or setup["base"] != base["config"]
        or tuple(setup["names"]) != names
    ):
        raise ValueError("different start or menu")
    views = {i: client.observe(root, i) for i in root.players}
    # Regenerate the typed orders. JSON would turn integer party keys into strings.
    programs = {i: crafts.programs(v, p.base(v)[0], held) for i, v in views.items()}
    if any(
        w.pc.signature(q) != w.pc.signature(setup["actors"][str(i)]["orders"])
        for i, q in programs.items()
    ):
        raise ValueError("changed public request")
    destination = dest / "observed.npz"
    snap = client.capture(root)
    hashes, rows, notes = [], [], []
    try:
        for label in names:
            old = c.read(source / c.file_name(label))
            orders = {i: programs[i][label] for i in views}
            d.confirm(base, old, w.pc.signature(orders))
            if old["menu"] != digest:
                raise ValueError("wrong factor menu")
            value, missed = trajectory(client, client.restore(snap), views, orders, key, label, old)
            hashes.append([bytes.fromhex(w.pc.signature(x)) for x in orders.values()])
            rows.append(value)
            notes.append(
                dict(
                    name=label,
                    log=w.pc.signature(old["log"]),
                    steps=len(old["log"]),
                    error=old["error"],
                    missing=missed,
                )
            )
    finally:
        client.drop(snap)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        owner=list(views),
        names=names,
        fields=FIELDS,
        hashes=np.asarray(hashes, dtype="S32").T,
        y=np.stack(rows, axis=1),
    )
    c.dump(
        dest / "observed.json.gz",
        dict(checkpoint=checkpoint, menu=digest, sha256=d.digest(destination), notes=notes),
    )
    return sum(x["steps"] for x in notes)


def run(path, probe, held, part, parts):
    d.calendar.check_code()
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for job in crafts.jobs(path, held)[part::parts]:
            if (path / "services" / job[0] / "observed.json.gz").exists():
                continue
            start = time.monotonic()
            count = collect(client, path, job, held)
            print(job[0], count, round(time.monotonic() - start, 1), flush=True)


def bands(camp, labels):
    forecasts = []
    for label in labels:
        if not camp["outlook"][label]:
            if camp["orders"][label]["plans"]:
                raise ValueError("missing active projection")
            forecasts.append([[np.nan, np.nan] for _ in BANDS])
            continue
        (home,) = camp["outlook"][label]
        forecasts.append(
            [
                home["items"][name][:2] if name in home["items"] else [np.nan, np.nan]
                for name in BANDS
            ]
        )
    return forecasts


def name(held):
    return "services-" + ("inspection" if held else "fit")


def materialize(path, out, held):
    original = f.Panel(out, False, held)
    b, signature = study.load(out, original)
    i = b["index"]
    y = np.full((*b["y"].shape[:-1], len(FIELDS)), np.nan)
    outlook = np.full((*b["y"].shape[:2], len(BANDS), 2), np.nan)
    seen = np.zeros(len(i), bool)
    inputs = {}
    original_menus = {
        entry["key"]: entry["source"]
        for entry in c.read(out / (study.name(held) + ".json.gz"))["openings"]
    }
    for key in np.unique(original.data["key"][i]):
        folder = path / "services" / key
        src = folder / "observed.npz"
        meta = c.read(folder / "observed.json.gz")
        start = c.read(path / "crafts" / key / "metadata.json.gz")
        claimed = start.pop("digest")
        if meta["sha256"] != d.digest(src) or not (
            meta["menu"] == claimed == original_menus[key] == w.pc.signature(start)
        ):
            raise ValueError("different exposure")
        inputs[str(key)] = meta
        with np.load(src, allow_pickle=False) as archive:
            np.testing.assert_equal(archive["fields"], FIELDS)
            np.testing.assert_equal(archive["names"], b["names"])
            lookup = {k: j for j, k in enumerate(archive["owner"])}
            index = np.flatnonzero(original.data["key"][i] == key)
            owners = original.data["owner"][i[index]]
            j = [lookup[owner] for owner in owners]
            if len(j) != len(lookup):
                raise ValueError("different production roster")
            np.testing.assert_equal(b["hashes"][index], archive["hashes"][j])
            y[index] = archive["y"][j]
            outlook[index] = [bands(start["actors"][str(owner)], b["names"]) for owner in owners]
            seen[index] = True
    if not seen.all():
        raise ValueError("missing production record")
    np.testing.assert_allclose(
        b["y"][..., t.INDEX["housing"]], y[..., IX["housing"]], rtol=1e-7, atol=1e-8, equal_nan=True
    )
    file = out / (name(held) + ".npz")
    np.savez_compressed(
        file, y=y, outlook=outlook, index=i, names=b["names"], fields=FIELDS, bands=BANDS
    )
    c.dump(
        out / (name(held) + ".json.gz"),
        dict(openings=inputs, source=signature, sha256=d.digest(file)),
    )
    print(len(y), name(held), np.isfinite(y).sum(), "observed labels")


def load(out, held, base, signature):
    file = out / (name(held) + ".npz")
    meta = c.read(out / (name(held) + ".json.gz"))
    if meta["source"] != signature or meta["sha256"] != d.digest(file):
        raise ValueError("different service panel")
    with np.load(file, allow_pickle=False) as archive:
        np.testing.assert_equal(archive["index"], base["index"])
        np.testing.assert_equal(archive["names"], base["names"])
        np.testing.assert_equal(archive["fields"], FIELDS)
        np.testing.assert_equal(archive["bands"], BANDS)
        return archive["y"], archive["outlook"], meta["sha256"]


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--probe", type=Path)
    a.add_argument("--inspection", action="store_true")
    a.add_argument("--materialize", action="store_true")
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    args = a.parse_args()
    if args.materialize:
        materialize(args.path, args.out, args.inspection)
    elif not args.probe or not 0 <= args.part < args.parts:
        a.error("expected probe and valid partition")
    else:
        run(args.path, args.probe, args.inspection, args.part, args.parts)
