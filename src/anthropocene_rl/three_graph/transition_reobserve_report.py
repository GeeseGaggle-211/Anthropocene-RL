"""Score the last turn twice, once locally and once aggregated to its opening families."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import transition_drift as drift
from . import transition_reobserve as play

c, f, d, t, score = drift.c, drift.f, drift.d, drift.t, drift.report
YEARS = play.cal.YEARS
PEOPLE = t.INDEX["people"]


def combine(path, out):
    episodes = []
    notes = []
    for job, slot in play.jobs(path):
        with np.load(play.filename(path, job, slot), allow_pickle=False) as file:
            note = json.loads(str(file["info"]))
            old = c.read(path / "calendar" / job[0] / c.file_name(slot))
            if (
                note["key"] != job[0]
                or note["slot"] != slot
                or note["source"] != play.signature(old)
                or note["steps"] != len(old["log"])
            ):
                raise ValueError("stale historical branch")
            episodes.append({k: file[k] for k in file if k != "info"})
            notes.append(note)
    b = {k: np.concatenate([q[k] for q in episodes]) for k in episodes[0] if k != "offset"}
    b["offset"] = np.cumsum(np.r_[0, np.concatenate([np.diff(q["offset"]) for q in episodes])])
    validate(b, notes)
    dest = out / "reobserve.npz"
    np.savez_compressed(dest, **b)
    c.dump(out / "reobserve.json.gz", dict(sha256=d.digest(dest), histories=notes))


def validate(b, notes):
    if len(notes) != 48 or len({(q["key"], q["slot"]) for q in notes}) != 48:
        raise ValueError("missing calendar paths")
    owner = b["owner"]
    if (
        len(b["offset"]) != len(owner) + 1
        or b["offset"][0] != 0
        or b["offset"][-1] != len(b["edges"])
    ):
        raise ValueError("unmatched topology")
    if not np.isfinite(b["state"]).all() or not np.isfinite(b["request"]).all():
        raise ValueError("incomplete actor records")
    prior = b["hashes"][:, 0] == b["hashes"][:, 1]
    np.testing.assert_equal(b["request"][prior, 0], b["request"][prior, 1])
    n = 0
    for item in notes:
        for year, step in zip(YEARS, item["log"], strict=True):
            take = slice(n, n + len(step["owners"]))
            n = take.stop
            np.testing.assert_equal(owner[take], step["owners"])
            if not (
                step["threshold"] == year
                and all(b["threshold"][take] == year)
                and all(b["step"][take] == step["step"])
                and all(b["key"][take] == item["key"])
                and all(b["slot"][take] == item["slot"])
                and all(b["years"][take] == step["scheduled"] / item["year"])
                and all(
                    play.due(item["start"], step["start"], step[z], item["year"], year)
                    for z in ("scheduled", "duration")
                )
            ):
                raise ValueError("misaligned dated decision")
            observed = np.isfinite(b["y"][take, :, PEOPLE])
            if not observed[:, 1].all() or not np.all(observed[:, 0] == (step["refusal"] is None)):
                raise ValueError("inconsistent counterfactual mask")
    if n != len(owner):
        raise ValueError("stray observation")


def positions(b, primary):
    # The calendar panel is in the LOCAL order of each founder. Replay paths have
    # physical profile names. Identical option names need not describe the same path.
    index = np.flatnonzero(np.char.endswith(primary["key"], "-native"))
    where = {(primary["key"][i], primary["owner"][i]): j for j, i in enumerate(index)}
    if len(where) != len(index):
        raise ValueError("duplicate founder")
    names = list(primary["names"])
    inverse = np.argsort(primary["branch"][index], axis=1)
    coord = np.array(
        [
            (where[key, i], names.index(slot), YEARS.index(year))
            for key, i, slot, year in zip(
                b["key"], b["founder"], b["slot"], b["threshold"], strict=True
            )
        ]
    )
    return index, (coord[:, 0], inverse[coord[:, 0], coord[:, 1]], coord[:, 2])


def aggregate(shape, coord, people):
    total = np.zeros(shape, dtype=float)
    np.add.at(total, coord, people)
    return total


def founders(y, pred):
    if not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("incomplete lineage comparison")
    return [
        dict(
            mae=score.mean(np.abs(y[:, :, h] - pred[:, :, h])),
            effect=score.detailed_effect(score.diff(y[:, :, h]), score.diff(pred[:, :, h]), 1.0),
        )
        for h in range(len(YEARS))
    ]


def latest(b, z, local, estimate):
    rows = []
    for year in YEARS:
        take = b["threshold"] == year
        y = b["y"][take]
        pred = estimate[take]
        err = np.abs(local[take, 1] - z[take, 1])
        effects = np.abs(score.diff(local[take]) - score.diff(z[take]))
        people = y[:, 1, PEOPLE] - y[:, 0, PEOPLE]
        gap = pred[:, 1, PEOPLE] - pred[:, 0, PEOPLE]
        same = b["hashes"][take, 0] == b["hashes"][take, 1]
        rows.append(
            dict(
                owners=len(y),
                identical=int(same.sum()),
                state=score.mean(err),
                stateN=int(np.isfinite(err).sum()),
                effect=score.mean(effects),
                effectN=int(np.isfinite(effects).sum()),
                people=score.mean(np.abs(y[:, 1, PEOPLE] - pred[:, 1, PEOPLE])),
                peopleEffect=score.detailed_effect(people, gap, 1.0),
                same=score.detailed_effect(people[same], gap[same], 1.0),
                changed=score.detailed_effect(people[~same], gap[~same], 1.0),
                fields={
                    k: dict(state=score.mean(err[:, j]), effect=score.mean(effects[:, :, j]))
                    for j, k in enumerate(t.TARGETS)
                },
            )
        )
    return rows


def evaluate(path, out):
    bfile = out / "reobserve.npz"
    source = c.read(out / "reobserve.json.gz")
    if d.digest(bfile) != source["sha256"]:
        raise ValueError("changed public panel")
    with np.load(bfile, allow_pickle=False) as file:
        b = dict(file)
    validate(b, source["histories"])
    edges = [
        f.m.local_edges(b["edges"][a:j])
        for a, j in zip(b["offset"][:-1], b["offset"][1:], strict=True)
    ]
    primary = f.Panel(out, True, True)
    initial = primary.data
    idx, coord = positions(b, initial)
    people = initial["y"][idx, :, :, PEOPLE]
    np.testing.assert_equal(people, aggregate(people.shape, coord, b["y"][:, 1, PEOPLE]))
    table = c.read(out / "calendar-scores.json.gz")
    direct = out / "calendar-people.npz"
    if d.digest(direct) != table["population"] or primary.sha != table["inputs"][1]:
        raise ValueError("unpaired calendar comparison")
    book = c.read(out / "decision-scores.json.gz")
    units = t.units(b["opening"], b["years"], (1,), False)
    scale = np.asarray(book["scale"])[:1]
    local = t.changes(b["y"][:, :, None], b["opening"], units)[:, :, 0] / scale[0]
    reports, forecasts = {}, {}
    with np.load(direct, allow_pickle=False) as predictions:
        for key, z in drift.rule_models(path, book, b, edges):
            forecast = t.invert(z[:, :, None], b["opening"], units, scale)[:, :, 0]
            forecasts[key] = forecast[:, :, PEOPLE]
            history = aggregate(people.shape, coord, forecasts[key][:, 1])
            full = np.zeros_like(initial["y"][idx])
            full[..., PEOPLE] = predictions[key][idx]
            old = t.invert(
                full, initial["opening"][idx], primary.units[idx], np.asarray(table["scale"])
            )[..., PEOPLE]
            reports[key] = dict(
                last=latest(b, z, local, forecast),
                updated=founders(people, history),
                original=founders(people, old),
            )
            for h, stats in enumerate(reports[key]["original"]):
                expected = table["results"][key]["values"][h]["native"]
                np.testing.assert_allclose(stats["mae"], expected["people"])
                np.testing.assert_allclose(
                    stats["effect"]["error"], expected["peopleEffect"]["error"]
                )
            print(key, len(history), len(forecast), flush=True)
    file = out / "reobserve-people.npz"
    np.savez_compressed(file, **forecasts)
    c.dump(
        out / "reobserve-scores.json.gz",
        dict(
            inputs=[source["sha256"], primary.sha, book["inputs"][0]],
            original=table["population"],
            estimates=d.digest(file),
            years=YEARS,
            results=reports,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--archive", action="store_true", help="Use published public records")
    args = parser.parse_args()
    f.setup()
    if not args.archive:
        combine(args.path, args.out)
    evaluate(args.path, args.out)
