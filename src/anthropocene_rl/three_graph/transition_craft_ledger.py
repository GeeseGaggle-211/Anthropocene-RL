"""Report public services, issued work, completed work and fully executed program choices."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import transition_craft_play as play
from . import transition_live_report as baseline
from . import transition_tables as tables

live, f, c, w, study = play.live, play.f, play.c, play.w, play.study


def expected(group, policy, ledger, models, positions, scores):
    stage = play.source(group)
    condition, method = policy.split("-", 1)
    kinds = ("graph", "transformer") if method == study.predict.MEAN else (method,)
    members = [
        stage + "-" + x.name
        for x in study.predict.runs(False)
        if x.curriculum == condition and x.variant == "full" and x.kind in kinds
    ]
    if ledger["weights"] != [models[k]["sha256"] for k in members]:
        raise ValueError("different craft voters")
    values = np.mean([scores[k][:, :, 0] for k in members], axis=0)
    if group == "trained16":
        values = values[:, : study.PRIMARY]
    if not ledger["log"]:
        return 0.0
    row = ledger["log"][0]
    target = np.stack([values[positions[owner]] for owner in row["active"]])
    recorded = np.asarray(row["firstScores"])
    np.testing.assert_allclose(target, recorded, rtol=1e-4, atol=2e-5)
    np.testing.assert_equal(target.argmax(1), row["slots"])
    return float(np.abs(target - recorded).max())


def check(ledger, reference):
    people = ledger["opening"]["residents"]
    key = ledger["key"]
    rows = ledger["log"]
    group = ledger["group"]
    if ledger["checkpoint"] != reference["checkpoint"] or people != sum(
        g.get("people", 0) for g in reference["initial"].values()
    ):
        raise ValueError("wrong opening")
    day = ledger["start"]
    owners = reference["log"][0]["active"]
    if ledger["year"] != reference["year"] or day != reference["log"][0]["start"]:
        raise ValueError("different calendar")
    if len(rows) > live.H or (ledger["error"] and ledger["error"]["at"] != len(rows) + 1):
        raise ValueError("missing settlement")
    choices = Counter()
    audit = Counter()
    total = Counter()
    for j, step in enumerate(rows):
        if step["active"] != owners or step["start"] != day or step["duration"] <= 0:
            raise ValueError("out of order settlement")
        economy = step["summary"]
        people += economy["births"] - economy["deaths"]
        if economy["people"] != people or people != step["observed"]["residents"]:
            raise ValueError("population discrepancy")
        if group == "primary":
            historical = reference["log"][j]
            if (
                w.pc.signature({k: v for k, v in historical.items() if k != "choice"})
                != step["hash"]
                or historical["choice"].get("slots") != step["slots"]
            ):
                raise ValueError("unpaired public replay")
        audit.update(step["audit"])
        total.update(economy)
        if step["slots"] is not None:
            labels = play.p.HELD if group in ("primary", "trained16") else play.crafts.UNION
            if len(step["slots"]) != len(owners) or any(
                q < 0 or q >= len(labels) for q in step["slots"]
            ):
                raise ValueError("wrong menu")
            choices.update(labels[q] for q in step["slots"])
        elif group not in ("primary", "script"):
            raise ValueError("no selector decision")
        day += step["duration"]
        owners = step["after"]
    return dict(
        key=key,
        policy=ledger["policy"],
        group=group,
        initial=ledger["opening"]["residents"],
        final=people,
        complete=len(rows) == live.H,
        welfare=total["welfareYears"] / total["yearsLived"] if total["yearsLived"] else None,
        calendar=(day - ledger["start"]) / ledger["year"],
        audit=audit,
        choices=choices,
        births=total["births"],
        deaths=total["deaths"],
        yearsLived=total["yearsLived"],
        slots=sum(choices.values()),
        extra=sum(choices[x] for x in play.crafts.NAMES[1:]),
        triple=choices["all-three"],
    )


def metrics(record, summary):
    for index, row in enumerate(record["log"]):
        state = row["observed"]
        counts = state["weights"]
        yield dict(
            key=record["key"],
            group=record["group"],
            policy=record["policy"],
            step=index + 1,
            initial=summary["initial"],
            complete=summary["complete"],
            **row["summary"],
            **{"observed_" + k: counts.get(k, 0) for k in play.HEALTH},
            **{
                k: state["totals"].get(k, 0) / counts[k] if counts.get(k) else None
                for k in play.HEALTH
            },
        )


def archive(path, out):
    before = c.read(out / "live-ledgers.json.gz")
    prior = json.loads((out / "live.json").read_text())
    if prior["sha256"] != study.d.digest(out / "live-ledgers.json.gz"):
        raise ValueError("unverified primary population")
    inputs = c.read(out / "crafts-scores.json.gz")
    file = out / "crafts-people.npz"
    if inputs["population"] != study.d.digest(file) or tuple(inputs["slots"]) != play.crafts.UNION:
        raise ValueError("different menus")
    panel = f.Panel(out, False, True)
    extra, checksum = study.data.load(out, panel)
    if checksum != inputs["inspection"]:
        raise ValueError("different openings")
    keys = panel.data["key"][extra["index"]]
    owner = panel.data["owner"][extra["index"]]
    records = []
    progress = []
    summary = {}
    pairs = {}
    initial = {}
    with np.load(file, allow_pickle=False) as predictors:
        for group in play.GROUPS:
            for policy in play.policies(group):
                name = group + "/" + policy
                table = summary[name] = {}
                for job in live.jobs(path):
                    key = job[0]
                    item = c.read(play.locations(path, key, group, policy))
                    if (group, policy, key) != (item["group"], item["policy"], item["key"]):
                        raise ValueError("different controller")
                    if initial.setdefault(key, item["opening"]) != item["opening"]:
                        raise ValueError("different prior services")
                    target = policy if group == "primary" else "native"
                    point = check(item, before[key + "/" + target])
                    if group == "primary":
                        previous = prior["worlds"][policy][key]
                        for k in ("initial", "final", "calendar", "welfare"):
                            np.testing.assert_allclose(point[k], previous[k])
                    elif group == "script":
                        old = c.read(path / "crafts" / key / c.file_name(policy))["log"]
                        if old and (
                            not item["log"] or item["log"][0]["hash"] != w.pc.signature(old[0])
                        ):
                            raise ValueError("different first decision")
                    else:
                        lookup = {int(owner[i]): i for i in np.flatnonzero(keys == key)}
                        point["gap"] = expected(
                            group, policy, item, inputs["metadata"], lookup, predictors
                        )
                    records.append(item)
                    progress.extend(metrics(item, point))
                    table[key] = point
    for tag, values in summary.items():
        group, policy = tag.split("/", 1)
        compare = ["primary/native", "primary/hold"]
        if group in ("expanded", "trained", "trained16"):
            compare.append("primary/" + policy)
        if group == "trained":
            compare.extend(["trained16/" + policy, "expanded/" + policy])
        pairs[tag] = {ref: baseline.compare(values, summary[ref]) for ref in compare}
    if len(records) != 9 * sum(len(play.policies(g)) for g in play.GROUPS):
        raise ValueError("missing controller")
    artifact = out / "crafts-ledgers.json.gz"
    c.dump(artifact, records)
    c.dump(
        out / "crafts-play.json.gz",
        dict(
            population=inputs["population"],
            inputs=checksum,
            primary=prior["sha256"],
            ledgers=study.d.digest(artifact),
            comparisons=pairs,
            worlds=summary,
        ),
    )
    tables.table(out / "crafts-services.csv", progress)
    print(
        len(records),
        "paths",
        sum(not x["complete"] for grp in summary.values() for x in grp.values()),
        "incomplete",
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    args = a.parse_args()
    archive(args.path, args.out)
