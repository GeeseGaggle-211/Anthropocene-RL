"""Reconcile native decisions with fission reports and the published renewal experiments."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from . import transition_fission_trace as trace
from . import transition_renewal_data as data

r, c, t = trace.renewal, trace.c, data.t
DEFAULT = data.f.DEFAULT_OUT
SLOTS = trace.SLOTS
ROLES = {"L": (2, "Encourage"), "H": (1, "Discourage")}
CHECKS = ("opening", "100", "300", "600")
FILE = "renewal-fission.json.gz"


def load(files):
    result = {}
    for file in files:
        with file.open() as source:
            for line in source:
                record = json.loads(line)
                nonce = record["Nonce"]
                if nonce in result:
                    raise ValueError("duplicate offline step")
                result[nonce] = record
    return result


def evaluated(row):
    return row["Stage"].startswith(("committed-", "reject-")) or row["Stage"] in (
        "dropped-spacing",
        "not-proposed",
    )


def validate(line, slot, prior):
    camps = line["Camps"]
    code, name = ROLES[slot[-1]]
    rules = line["Rules"]
    if (
        not rules["Physical"]
        or rules["Policies"][code]["Name"] != name
        or rules["Policies"][code]["Code"] != code
        or prior["turn"] != line["Turn"]
    ):
        raise ValueError("wrong turn or policy")
    for q in camps.values():
        if evaluated(q):
            passed = q["MoverChange"] + 1e-12 >= q["Threshold"]
            if passed != q["MoverPass"] or (q["Stage"] == "reject-mover") == passed:
                raise ValueError("wrong mover gate")
    audit = [(v["ParentCamp"], v["DaughterCamp"]) for v in line["Reports"]]
    if sorted(audit) != sorted((a, b) for a, b, _ in prior["children"]):
        raise ValueError("different fissions")
    committed = {int(k) for k, v in camps.items() if v["Stage"].startswith("committed-")}
    if len(committed) != len(audit) or committed != {j for j, _ in audit}:
        raise ValueError("split count and commit stage disagree")
    for v in line["Reports"]:
        a = camps[str(v["ParentCamp"])]
        if (
            v["Policy"] != code
            or "committed-" + v["Trigger"] != a["Stage"]
            or v["Daughter"] != a["Daughter"]
            or v["Daughter"] < rules["FissionMinimumDaughter"]
            or 2 * v["Daughter"] >= v["ParentBefore"]
        ):
            raise ValueError("wrong policy, group size or trigger")


def tally(line):
    row = Counter()
    for q in line["Camps"].values():
        row["visits"] += 1
        row["stage/" + q["Stage"]] += 1
        if evaluated(q):
            row["evaluated"] += 1
            row["moverPass"] += int(q["MoverPass"])
            row["moverSum"] += q["MoverChange"]
            row["thresholdSum"] += q["Threshold"]
            row["daughterSum"] += q["Daughter"]
    for v in line["Reports"]:
        row["committed"] += 1
        row["parentBefore"] += v["ParentBefore"]
        row["moved"] += v["Daughter"]
    return row


def compare(low, high):
    """Same opening, different fission policy. The selected destination may also change."""
    counts = Counter()
    for key in sorted(low.keys() | high.keys(), key=int):
        a, b = low.get(key), high.get(key)
        counts["union"] += 1
        if a is None or b is None:
            continue
        counts["overlap"] += 1
        if not evaluated(a) or not evaluated(b):
            continue
        counts["paired"] += 1
        for k in ("Daughter", "Threshold", "MoverChange"):
            counts[k + "/high"] += b[k]
            counts[k + "/low"] += a[k]
            counts[k + "/rises"] += int(b[k] > a[k] + 1e-12)
            counts[k + "/falls"] += int(b[k] < a[k] - 1e-12)
        for label, x, y in (("low", a, b), ("high", b, a)):
            counts[label + "/pass"] += int(x["MoverPass"])
            counts[label + "/otherThreshold"] += int(x["MoverChange"] + 1e-12 >= y["Threshold"])
    return counts


def history(path, records, job, source, rules):
    key = job[0]
    base, profiles, folder = r.sources(path, job)
    if source["key"] != key or source["checkpoint"] != base["checkpoint"]:
        raise ValueError("wrong initial state")
    first = {}
    by_program = {}
    for slot in SLOTS:
        book = r.checked(path, base, folder, slot, profiles[slot])
        meta = source["branches"][slot]
        if data.receipt(book, base["year"]) != meta or meta["error"] is not None:
            raise ValueError("trajectory differs from renewal")
        stops = (1, *meta["stepsTo"])
        if sorted(set(stops)) != list(stops) or stops[-1] != len(book["log"]):
            raise ValueError("duration error")
        counts = Counter()
        views = {}
        for i, row in enumerate(book["log"]):
            note = records.pop(f"{key}/{slot}/renew/{i}")
            validate(note, slot, row)
            if rules != note["Rules"]:
                raise ValueError("configuration changed")
            if i == 0:
                first[slot] = note["Camps"]
            counts.update(tally(note))
            if i + 1 in stops:
                views[CHECKS[stops.index(i + 1)]] = dict(counts)
        if counts["committed"] != meta["children"]:
            raise ValueError("missing reports")
        by_program[slot] = views
    pairs = {s[:2]: compare(first[s], first[s[:2] + "H"]) for s in SLOTS if s.endswith("L")}
    return dict(key=key, programs=by_program, pairs=pairs)


def summarize(out, doc):
    # Verify from the published outcome arrays independently of the diagnostic log.
    panel, prior, observed, meta = data.load(out, True)
    if doc["renewal"] != meta["sha256"] or len(doc["worlds"]) != len(meta["openings"]):
        raise ValueError("wrong archive")
    by_key = {q["key"]: q for q in doc["worlds"]}
    if set(by_key) != {x["key"] for x in meta["openings"]}:
        raise ValueError("world mismatch")
    worlds = panel.data["key"][observed["index"]]
    for key, case in by_key.items():
        for slot in SLOTS:
            j = list(prior["names"]).index(slot)
            for h, period in enumerate(CHECKS[1:]):
                x = case["programs"][slot][period]
                stage = {
                    k.removeprefix("stage/"): v for k, v in x.items() if k.startswith("stage/")
                }
                totals = observed["y"][worlds == key, j, h, t.INDEX["splits"]].sum()
                if (
                    sum(stage.values()) != x["visits"]
                    or totals != x.get("committed", 0)
                    or totals != sum(n for k, n in stage.items() if k.startswith("committed-"))
                ):
                    raise ValueError("split ledger does not close")


def rows(doc):
    for case in doc["worlds"]:
        for slot in SLOTS:
            for period in CHECKS:
                x = Counter(case["programs"][slot][period])
                yield dict(
                    world=case["key"],
                    background=slot[:2],
                    policy=ROLES[slot[-1]][1],
                    through=period,
                    visits=x["visits"],
                    evaluated=x["evaluated"],
                    failedMover=x["stage/reject-mover"],
                    committed=x["committed"],
                    crowding=x["stage/committed-Crowding"],
                    distress=x["stage/committed-Distress"],
                    peopleMoved=x["moved"],
                    parentPopulation=x["parentBefore"],
                )


def run(out, path=None, logs=None):
    if logs:
        records = load(logs)
        rules = next(iter(records.values()))["Rules"]
        meta = c.read(out / "renewal-inspection.json.gz")
        episodes = {x["key"]: x for x in meta["openings"]}
        worlds = [history(path, records, job, episodes[job[0]], rules) for job in trace.jobs(path)]
        if records:
            raise ValueError("unexpected trace records")
        doc = dict(renewal=meta["sha256"], rules=rules, worlds=worlds)
        summarize(out, doc)
        c.dump(out / FILE, doc)
    else:
        doc = c.read(out / FILE)
        summarize(out, doc)
    with (out / "renewal-fission.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(next(rows(doc))), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows(doc))
    print(len(doc["worlds"]), "worlds,", len(SLOTS), "policy settings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--logs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if bool(args.path) != bool(args.logs):
        parser.error("specify both original histories and offline observations or neither")
    run(args.out, args.path, args.logs)
