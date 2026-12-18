"""Change only the post-intervention policy and keep the exact first joint order."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from . import transition_anchors as a

c, p, d, h, cal, signature = a.c, a.p, a.d, a.h, a.cal, a.signature
PROFILE = "profile/"
FIXED = "fixed/"
SELECTED = "selected/"


def profiles(path, out, job):
    base = c.read(path / "matched" / job[0] / "base.json.gz")
    key = base["key"]
    if key != job[0]:
        raise ValueError("wrong start")
    cases = {}

    def include(name, order, step, goal):
        digest = signature(order)
        if digest != step["requests"]:
            raise ValueError("changed submission")
        old = cases.setdefault(
            digest, dict(first=step["identity"], goal=goal, aliases={}, order=order)
        )
        if old["first"] != step["identity"] or name in old["aliases"]:
            raise ValueError("conflicting first outcomes")
        old["aliases"][name] = goal
        old["goal"] = max(old["goal"], goal)

    for slot in p.HELD:
        old = c.read(path / "calendar" / key / c.file_name(slot))
        if old["config"] != base["config"] or old["code"] != cal.CODE or old["arm"] != slot:
            raise ValueError("wrong physical profile")
        include(
            PROFILE + slot, cal.committed(base, slot), h.compact(old["log"][0], {}), max(cal.YEARS)
        )
    for slot in p.STYLES:
        old = a.checked(path, base, slot)
        include(FIXED + slot, a.first(base, slot), h.compact(old["log"][0], {}), max(cal.YEARS))
    for sample in c.read(out / "calendar-paths.json.gz"):
        if sample["key"] != key:
            continue
        if sample["checkpoint"] != base["checkpoint"] or sample["distance"] not in cal.YEARS:
            raise ValueError("changed chosen intervention")
        first = sample["continuation"]["steps"][0]
        select = {
            str(i): {"submitted": p.HELD[slot]}
            for i, slot in zip(sample["active"], first["slots"], strict=True)
        }
        order = cal.committed(dict(base, labels=select), "submitted")
        include(
            SELECTED + sample["policy"] + "/" + str(sample["distance"]),
            order,
            first,
            sample["distance"],
        )
    if sum(len(v["aliases"]) for v in cases.values()) != 64:
        raise ValueError("incomplete transfer check")
    return base, cases


def simulate(client, root, base, info):
    state = {int(k): v for k, v in base["state"].items()}
    parents = {int(k): v for k, v in base["founders"].items()}
    steps = []
    error = None
    nonce = base["key"] + "/handoff/" + info["first"]
    for j in range(cal.CAP):
        if not root.players or h.elapsed(
            base["start"], root.days, base["year"], j, info["goal"], True
        ):
            break
        order = None if j else info["order"]
        try:
            row, root, _, state, parents = c.step(
                client, root, order, f"{nonce}/{j}", state, parents
            )
        except c.DecisionError as exc:
            if not j:
                raise
            error = dict(at=j + 1, message=str(exc), active=list(root.players), start=root.days)
            break
        steps.append(h.compact(row, {}))
        if not j and steps[0]["identity"] != info["first"]:
            raise ValueError("changed first settlement")
    return dict(
        key=base["key"],
        checkpoint=base["checkpoint"],
        year=base["year"],
        start=base["start"],
        initial={i: s.get("people", 0) for i, s in base["state"].items()},
        aliases=info["aliases"],
        goal=info["goal"],
        steps=steps,
        error=error,
    )


def verify(trial):
    day = trial["start"]
    people = sum(trial["initial"].values())
    owners = sorted(map(int, trial["initial"]))
    for j, q in enumerate(trial["steps"]):
        if (
            q["start"] != day
            or q["duration"] <= 0
            or sorted(q["active"]) != owners
            or set(q["people"]) != set(trial["initial"])
            or h.elapsed(trial["start"], day, trial["year"], j, trial["goal"], True)
        ):
            raise ValueError("discontinuous handoff")
        if j and (
            q["turn"] != trial["steps"][j - 1]["turn"] + 1 or q["requests"] != signature(None)
        ):
            raise ValueError("changed future policy")
        people += q["flows"]["births"] - q["flows"]["deaths"]
        if people != sum(q["people"].values()):
            raise ValueError("population accounting")
        owners = sorted(q["after"])
        day += q["duration"]
    stop = trial["error"]
    if stop:
        if (
            stop["at"] != len(trial["steps"]) + 1
            or stop["start"] != day
            or sorted(stop["active"]) != owners
        ):
            raise ValueError("wrong refusal boundary")
    elif owners and day - trial["start"] < trial["year"] * trial["goal"]:
        raise ValueError("short handoff")


def checked(path, base, digest, info):
    trial = c.read(path / "handoff" / base["key"] / (digest + ".json.gz"))
    step = trial["steps"][0]
    if (
        trial["checkpoint"] != base["checkpoint"]
        or trial["key"] != base["key"]
        or step["requests"] != digest
        or step["identity"] != info["first"]
        or trial["goal"] != info["goal"]
        or trial["aliases"] != info["aliases"]
        or trial["year"] != base["year"]
        or trial["start"] != base["start"]
    ):
        raise ValueError("not the original opening")
    verify(trial)
    return trial


def collect(path, out, probe, part, parts):
    cal.check_code()
    with c.w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for job in a.jobs(path):
            base, cases = profiles(path, out, job)
            root, checkpoint = c.load_save(client, *job[1:])
            if checkpoint != base["checkpoint"]:
                raise ValueError("unexpected save")
            save = client.capture(root)
            for digest in list(cases)[part::parts]:
                info = cases[digest]
                dest = path / "handoff" / job[0] / (digest + ".json.gz")
                start = time.monotonic()
                if not dest.exists():
                    c.dump(dest, simulate(client, client.restore(save), base, info))
                trial = checked(path, base, digest, info)
                print(
                    job[0],
                    len(cases),
                    next(iter(info["aliases"])),
                    len(trial["steps"]),
                    trial["error"],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            client.drop(save)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=h.f.DEFAULT_OUT)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    collect(args.path, args.out, args.probe, args.part, args.parts)
