"""Forensic replay of the two linked coastal losses in the second development monitor."""

from __future__ import annotations

import argparse
import copy
from collections import Counter
from pathlib import Path

import numpy as np

from . import dagger_tables as tables
from . import dagger_union as u

a, b, c, d = u.a, u.b, u.c, u.d
KEY = "79-Pangaea-51-native"
OWNER = 14
ROWS = [34, 37]
NAME = "dagger-graph-79-2"
ORDER = ("hold", "tools", "stewards", "coastal-shift", "farmers", "farmers-tools")
CREWS = a.p.q.crews


def assigned(program):
    (plan,) = program["plans"]
    return Counter({v["Role"]: v["Population"] for v in plan["Intent"]["Assignments"]})


def contrasts(hold, coastal):
    """Separate tool requests, then vary only the donor for the same fishing staff."""
    initial = assigned(hold)
    end = assigned(coastal)
    moved = initial["Steward"] - end["Steward"]
    if moved <= 0 or (initial - end) != {"Steward": moved} or (end - initial) != {"Fisher": moved}:
        raise ValueError("different transfer")
    tools = copy.deepcopy(hold)
    tools["plans"][0]["Work"] = copy.deepcopy(coastal["plans"][0]["Work"])
    without = copy.deepcopy(coastal)
    without["plans"][0]["Work"] = copy.deepcopy(hold["plans"][0]["Work"])
    staff = CREWS.intervention(hold, 0, "Steward", "Fisher", moved, False)
    staff["plans"][0]["Grounds"] = copy.deepcopy(coastal["plans"][0]["Grounds"])
    if staff != without:
        raise ValueError("other decision changed")
    result = [hold, tools, without, coastal]
    for base in (without, coastal):
        alt = CREWS.intervention(base, 0, "Farmer", "Steward", moved, False)
        same = copy.deepcopy(alt)
        same["plans"][0]["Intent"]["Assignments"] = base["plans"][0]["Intent"]["Assignments"]
        if (
            same != base
            or initial - assigned(alt) != {"Farmer": moved}
            or assigned(alt) - initial != {"Fisher": moved}
        ):
            raise ValueError("different non-assignment fields or crew")
        result.append(alt)
    return dict(zip(ORDER, result, strict=True))


def selection(out, panel):
    ix = np.flatnonzero((panel.b["key"] == KEY) & (panel.b["owner"] == OWNER))
    data = d.read_array(out / "monitor/wave-2.npz")
    z = data["cross_population"][list(data["runs"]).index(NAME), ix, :, 0]
    if (
        ix.tolist() != ROWS
        or panel.b["step"][ix].tolist() != [2, 3]
        or not (panel.b["names"][ix, 10] == "coastal-shift").all()
        or not (z.argmax(1) == 10).all()
    ):
        raise ValueError("different development losses")
    return {int(panel.b["turn"][i]): i for i in ROWS}


def collect(client, root, out):
    panel, _ = u.previous(out)
    turns = selection(out, panel)
    (job,) = [j for j in b.jobs(root, "dev") if j[0] == KEY]
    orders = []

    def add(host, start, owner, view, choice):
        if owner != OWNER or start.turn not in turns:
            return choice
        cases = contrasts(choice.programs[0], choice.programs[10])
        orders.append(cases)
        options = dict(zip(choice.names, choice.programs, strict=True)) | cases
        full = b.encode(host, start, owner, view, options)
        full.selected = choice.selected
        if full.hashes[: a.M] != choice.hashes:
            raise ValueError("different original requests")
        return full

    record, rows = b.collect(client, job, 0, None, extend=add)
    samples = [r for r in rows if r["owner"] == OWNER]
    if client.build != d.BUILD or len(samples) != 2:
        raise ValueError("different host or owner")
    for row in rows:
        (i,) = np.flatnonzero(
            (panel.b["key"] == KEY)
            & (panel.b["owner"] == row["owner"])
            & (panel.b["turn"] == row["turn"])
        )
        np.testing.assert_equal(np.array(row["labels"][: a.M]), panel.b["labels"][i])
    u.v.write(
        out / "union/coastal.npz",
        dict(**record, build=client.build, split="dev", origin=panel.origin, orders=orders),
        samples,
    )


def table(panel, original, record):
    x = panel.b
    for i, j in enumerate(ROWS):
        for key in (
            "state",
            "key",
            "owner",
            "step",
            "turn",
            "joint",
            "selected",
            "opening",
            "scheduled",
        ):
            np.testing.assert_equal(x[key][i], original.b[key][j])
        for key in u.SLOTS:
            np.testing.assert_equal(x[key][i, : a.M], original.b[key][j])
        programs = record["orders"][i]
        regenerated = contrasts(programs["hold"], programs["coastal-shift"])
        if programs != regenerated:
            raise ValueError("changed staffing audit")
        for name, program in programs.items():
            k = list(x["names"][i]).index(name)
            if x["hashes"][i, k] != b.SIGN(program):
                raise ValueError("changed request digest")
            jobs = assigned(program)
            if sum(jobs.values()) != x["opening"][i, 0]:
                raise ValueError("labor mismatch")
            y = x["y"][i, k, 0]
            yield dict(
                row=j,
                step=int(x["step"][i]),
                strategy=name,
                start=float(x["opening"][i, 0]),
                years=float(x["years"][i, k, 0]),
                stewards=jobs["Steward"],
                farmers=jobs["Farmer"],
                fishers=jobs["Fisher"],
                work=len(program["plans"][0]["Work"]),
                **{
                    key: float(y[d.t.INDEX[key]]) if np.isfinite(y[d.t.INDEX[key]]) else None
                    for key in (
                        "people",
                        "births",
                        "deaths",
                        "splits",
                        "coverage",
                        "harvest",
                        "food",
                        "produced",
                        "welfare",
                    )
                },
            )


def verify(out, write=False):
    original, history = u.previous(out)
    selection(out, original)
    (ref,) = [entry for entry in history if entry["key"] == KEY]
    file = out / "union/coastal.npz"
    record = c.read(file.with_suffix(".json.gz"))
    if (
        record["build"] != d.BUILD
        or record["origin"] != original.origin
        or record["sha256"] != d.f.data.digest(file)
        or u.replay(record) != u.replay(ref)
    ):
        raise ValueError("wrong paired history")
    q = d.decode(d.read_array(file), record["sha256"], "dev")
    u.audit.verify(q, b.SCRIPTS, None, width=a.M + 4)
    u.audit.aliases(q)
    csv = file.with_suffix(".csv")
    rows = list(table(q, original, record))
    if write:
        tables.write(csv, rows)
    tables.verify_rows(csv, rows)
    print(
        "verified staffing audit",
        len(rows),
        "orders, refusals",
        sum(len(row["events"]) for row in record["log"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    p.add_argument("--probe", type=Path)
    args = p.parse_args()
    d.f.setup()
    d.f.data.calendar.check_code()
    if args.probe:
        with c.w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as host:
            collect(host, args.root, args.out)
    verify(args.out, args.probe is not None)


if __name__ == "__main__":
    main()
