"""Measure sensitivity to subsequent native play without changing a first-step forecast."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_handoff as trial
from . import transition_score as score

c, p, d, a, h = trial.c, trial.p, trial.d, trial.a, trial.h
YEARS = trial.cal.YEARS
IX = h.f.t.INDEX["people"]


def index(rows):
    result = {}
    for episode in rows:
        trial.verify(episode)
        for label in episode["aliases"]:
            pair = (episode["key"], label)
            if pair in result:
                raise ValueError("duplicate intervention")
            result[pair] = episode
    return result


def at(episode, threshold):
    return a.summarize(episode["steps"], episode["start"], episode["year"], threshold)


def alias(name, horizon):
    if name in p.HELD:
        return (trial.FIXED if name in p.STYLES else trial.PROFILE) + name
    return trial.SELECTED + name + "/" + str(horizon)


def same_first(episode, source, step):
    if (
        any(episode[k] != source[k] for k in ("key", "checkpoint", "start", "year"))
        or episode["initial"] != source.get("people", source.get("initial"))
        or any(step.get(k) != v for k, v in episode["steps"][0].items())
    ):
        raise ValueError("handoff changed the opening or first settlement")


def verify_sources(episodes, out):
    anchor = c.read(out / "calendar-anchors.json.gz")
    controls = out / "calendar-distance.json.gz"
    paths = out / "calendar-paths.json.gz"
    inspection = out / "calendar-inspection.json.gz"
    scores = c.read(controls)
    if (
        anchor["distance"] != d.digest(controls)
        or scores["paths"] != d.digest(paths)
        or scores["forecasts"] != d.digest(out / "calendar-people.npz")
        or scores["inspection"] != c.read(inspection)["sha256"]
    ):
        raise ValueError("handoff sources refer to different archives")
    linked = {}
    for q in c.read(paths):
        key = q["key"], alias(q["policy"], q["distance"])
        record = episodes[key]
        if key in linked or q["submissions"] != record["steps"][0]["requests"]:
            raise ValueError("different selected intervention")
        same_first(record, q, q["continuation"]["steps"][0])
        linked[key] = q["distance"]
    for q in anchor["trajectories"]:
        if q["program"] in p.STYLES:
            key = q["key"], trial.FIXED + q["program"]
            same_first(episodes[key], q, q["steps"][0])
            linked[key] = max(YEARS)
        elif q["program"] in p.HELD:
            same_first(episodes[q["key"], trial.PROFILE + q["program"]], q, q["steps"][0])
    for q in c.read(inspection)["openings"]:
        if q["key"] not in anchor["keys"]:
            continue
        for name in p.HELD:
            key = q["key"], trial.PROFILE + name
            episode = episodes[key]
            prior = q["branches"][name.replace("/", "-")]
            if (
                episode["checkpoint"] != q["checkpoint"]
                or [episode["steps"][0]["requests"]] != prior["signatures"]
            ):
                raise ValueError("different original joint profile")
            linked[key] = max(YEARS)
    if linked != {key: v["aliases"][key[1]] for key, v in episodes.items()}:
        raise ValueError("missing intervention or mismatched horizon")
    return anchor


def comparisons(episodes, anchors):
    keys = anchors["keys"]
    ref = anchors["results"]
    programs = (*p.HELD, *h.POLICIES)
    reports = {k: {} for k in (*programs, "uniform")}
    for horizon in YEARS:
        date = str(horizon)
        actual = {
            k: [at(episodes[key, alias(k, horizon)], horizon) for key in keys] for k in programs
        }
        actual["uniform"] = [a.average([actual[k][i] for k in p.HELD]) for i in range(len(keys))]
        for tag, worlds in actual.items():
            controls = {k: actual[k] for k in (*p.HELD, "uniform")}
            controls.update(native=ref["native"][date]["worlds"], common=ref[tag][date]["worlds"])
            reports[tag][date] = dict(
                worlds=worlds, versus={k: a.stats(worlds, r) for k, r in controls.items()}
            )
    return reports


def destinations(episodes, out, b):
    """Decode the submitted mode from the public request, independent of later outcomes."""
    originals = {
        (q["key"], alias(q["policy"], q["distance"])): q
        for q in c.read(out / "calendar-paths.json.gz")
    }
    index = {(k, int(i)): j for j, (k, i) in enumerate(zip(b["key"], b["owner"], strict=True))}
    labels = list(b["names"])
    away = b["request"][:, :, h.f.r.IX["land"], 0] > 0
    results = []
    for (key, label), episode in episodes.items():
        first = episode["steps"][0]
        rows = np.asarray([index[key, i] for i in first["active"]])
        role, tag = label.split("/", 1)
        if role == "selected":
            q = originals[key, label]
            if q["active"] != first["active"]:
                raise ValueError("different selected owner sequence")
            slots = np.asarray(q["continuation"]["steps"][0]["slots"])
            group = q["policy"].split("-")[0]
        elif role == "profile":
            slots = np.argsort(b["branch"][rows], axis=1)[:, labels.index(tag)]
            group = role
        elif role == "fixed":
            slots = np.full(len(rows), labels.index(tag))
            group = role
        else:
            raise ValueError("unknown handoff control")
        past = slots == labels.index("pastoral")
        site = away[rows, slots]
        if (site & ~past).any():
            raise ValueError("unexpected pasture destination mode")
        results.append(
            dict(
                key=key,
                label=label,
                group=group,
                requests=first["requests"],
                owners=len(rows),
                pastoral=int(past.sum()),
                away=int(site.sum()),
                refusal=episode["error"] is not None,
            )
        )
    return results


def population(episodes, b):
    # Local map options have different physical profile assignments by founder.
    indices = np.flatnonzero(np.char.endswith(b["key"], "-native"))
    y = np.full((len(indices), len(p.HELD), len(YEARS)), np.nan)
    for j, i in enumerate(indices):
        for slot, profile in enumerate(b["branch"][i]):
            episode = episodes[b["key"][i], trial.PROFILE + b["names"][profile]]
            owner = str(b["owner"][i])
            if episode["initial"][owner] != b["opening"][i, IX]:
                raise ValueError("changed opening population")
            for m, horizon in enumerate(YEARS):
                last = trial.cal.crossing(episode["steps"], episode["year"], horizon)
                if last is not None:
                    y[j, slot, m] = episode["steps"][last - 1]["people"][owner]
    return indices, y


def switches(old, new):
    x = score.diff(old)
    y = score.diff(new)
    observed = np.isfinite(x) & np.isfinite(y)
    changed = observed & (np.abs(x) >= 1) & (np.abs(y) >= 1)
    return dict(
        n=int(observed.sum()),
        both=int(changed.sum()),
        originalOnly=int((observed & (x != 0) & (y == 0)).sum()),
        nativeOnly=int((observed & (x == 0) & (y != 0)).sum()),
        reversals=int((changed & (np.sign(x) != np.sign(y))).sum()),
        shift=score.mean(np.abs(x - y)),
        originalMagnitude=score.mean(np.abs(x[observed])),
        nativeMagnitude=score.mean(np.abs(y[observed])),
    )


def paired(old, new, estimate, rank):
    # Compare on common labels. Ranking selects without any access to completion.
    valid = np.isfinite(old) & np.isfinite(new)

    def stats(y):
        y = np.where(valid, y, np.nan)
        return dict(
            people=score.mean(np.abs(y - estimate)),
            effect=score.detailed_effect(score.diff(y), score.diff(estimate), 1.0),
            rank=score.ranking(y, rank),
        )

    return dict(common=stats(old), native=stats(new))


def evaluate(episodes, out):
    panel = h.f.Panel(out, True, True)
    records = c.read(out / "calendar-scores.json.gz")
    file = out / "calendar-people.npz"
    if panel.sha != records["inputs"][1] or d.digest(file) != records["population"]:
        raise ValueError("changed predictors")
    i, y = population(episodes, panel.data)
    old = panel.data["y"][i, :, :, IX]
    reports = {}
    with np.load(file, allow_pickle=False) as values:
        for k in values.files:
            z = np.zeros_like(panel.data["y"][i])
            z[..., IX] = values[k][i]
            estimate = h.f.t.invert(
                z, panel.data["opening"][i], panel.units[i], np.asarray(records["scale"])
            )[..., IX]
            reports[k] = [
                paired(old[:, :, j], y[:, :, j], estimate[:, :, j], z[:, :, j, IX])
                for j in range(len(YEARS))
            ]
    return dict(
        source=panel.sha,
        destinations=destinations(episodes, out, panel.data),
        forecasts=records["population"],
        changes=[switches(old[:, :, j], y[:, :, j]) for j in range(len(YEARS))],
        predictors=reports,
    )


def collect(path, out):
    trials = []
    for job in a.jobs(path):
        base, cases = trial.profiles(path, out, job)
        for digest, info in cases.items():
            trials.append(trial.checked(path, base, digest, info))
    return trials


def run(path, out, archive):
    file = out / "calendar-handoff.json.gz"
    if not archive:
        c.dump(file, collect(path, out))
    rows = c.read(file)
    episodes = index(rows)
    if len(episodes) != 192:
        raise ValueError("missing comparisons")
    anchor = out / "calendar-anchors.json.gz"
    data = comparisons(episodes, verify_sources(episodes, out))
    measured = evaluate(episodes, out)
    c.dump(
        out / "calendar-handoff-scores.json.gz",
        dict(
            anchors=d.digest(anchor),
            selected=d.digest(out / "calendar-paths.json.gz"),
            paths=d.digest(file),
            results=data,
            **measured,
        ),
    )
    print(
        len(episodes),
        len(rows),
        sum(len(row["steps"]) for row in rows),
        sum(row["error"] is not None for row in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=h.f.DEFAULT_OUT)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    run(args.path, args.out, args.archive)
