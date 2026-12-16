"""Account for proposed interventions and actual receipts by opening and local style."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from . import transition_data as d

c = d.c
p = c.p


def workforce(program):
    jobs = Counter()
    for plan in program["plans"]:
        for x in plan["Intent"]["Assignments"]:
            jobs[x["Role"]] += x["Population"]
    return jobs


def inspect(public, slot):
    baseline = public["orders"]["hold"]
    offer = public["orders"][slot]
    x = Counter(owners=1)
    x["changed"] = int(w.pc.signature(offer) != w.pc.signature(baseline))
    x["previewChanged"] = int(
        w.pc.signature(public["outlook"][slot]) != w.pc.signature(public["outlook"]["hold"])
    )
    x["plans"] = len(offer["plans"])
    x["people"] = sum(workforce(offer).values())
    a, b = workforce(offer), workforce(baseline)
    diff = a - b
    movement = sum(diff.values())
    if movement != sum((b - a).values()):
        raise ValueError("labor budget")
    x["moved"] = movement
    x["reassign"] = int(movement > 0)
    x.update({"gain/" + k: n for k, n in diff.items()})
    for plan in offer["plans"]:
        intent = plan["Intent"]
        trades = intent["Labor"]["TradeValues"]
        x["bids"] += len(trades)
        x["price"] += int(bool(trades))
        x["fishSites"] += len(plan["Grounds"])
        x["sources"] += len(plan["Extraction"])
        x["away"] += int(intent.get("Pasture", {}).get("Mode") == "Destination")
        x["expedition"] += int(intent.get("Expedition", {}).get("Mode") == "Target")
        for name in ("Buy", "Sell", "UseTraction"):
            x[name] += int(intent.get("Livestock", {}).get(name, False))
        for work in plan["Work"]:
            x["work/" + work["Good"]] += 1
    for row in offer["orders"]:
        x["order/" + row["Kind"]] += 1
    return x


w = c.w


def collect(folder, seed, is_town):
    base = c.read(folder / "base.json.gz")
    held = seed == c.visits.HELD
    local = p.HELD if held else p.FIT
    accounts = {}
    for slot in local:
        count = Counter()
        for info in base["public"].values():
            count.update(inspect(info, slot))
        accounts[slot] = count
    groups = {}
    arms = {
        "hold": ("hold",),
        "varied": p.STYLES,
        **({"probes": p.PROBES} if held else {"narrow": p.REPEAT}),
    }
    for name, choices in arms.items():
        counts = Counter()
        for slot in choices:
            branch = c.read(folder / c.file_name(slot))
            if branch["config"] != base["config"]:
                raise ValueError("different intervention")
            counts["trials"] += 1
            for j, row in enumerate(branch["log"]):
                if j == 0:
                    counts.update(row["audit"])
                    counts["owners"] += len(row["active"])
                    counts["requests"] += row["trade"]["Requisitions"]
                    counts["tradeAgreements"] += (
                        sum(x.get("trades", 0) for x in row["state"].values()) // 2
                    )
                    for k in (
                        "animalsTraded",
                        "dairy",
                        "harvest",
                        "pasture",
                        "traction",
                        "delivery",
                        "expedition",
                    ):
                        counts["receipts/" + k] += sum(
                            x.get(k, 0) > 0 for x in row["state"].values()
                        )
                counts["steps"] += 1
                counts["allOwners"] += len(row["active"])
                counts["allPlans"] += row["audit"].get("plans", 0)
                for record in row["state"].values():
                    counts["allObservedAnimalDeliveries"] += int(record.get("animalsTraded", 0) > 0)
                    counts["allMissingReceipts"] += int(not d.targets.present(record))
                    counts["founderSteps"] += 1
        groups[name] = counts
    counts = {}
    for name, choices in arms.items():
        options = ["hold", *choices] if name != "hold" else ["hold"]
        unique = []
        for v in base["public"].values():
            unique.append(len({w.pc.signature(v["orders"][k]) for k in options}))
        counts[name] = dict(
            distinct=sum(unique),
            total=len(unique) * len(options),
            groups=len(unique),
            minimum=min(unique),
            allSame=sum(n == 1 for n in unique),
        )
    return dict(town=is_town, seed=seed, doses=accounts, realized=groups, unique=counts)


def report(path, out, inspection):
    names = {"maps": Counter(), "towns": Counter()}
    rows = {}
    for key, initial, addr, _ in d.splits(path, inspection, False):
        item = collect(path / "matched" / key, initial["seed"], addr is None)
        rows[key] = item
        names["towns" if item["town"] else "maps"].update(item["realized"]["varied"])
    label = "inspection" if inspection else "fit"
    c.dump(out / ("coverage-" + label + ".json.gz"), rows)
    print(label, len(rows), [int(x["owners"]) for x in names.values()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=c.f.r.r.OUTPUT / "transitions")
    parser.add_argument("--inspection", action="store_true")
    args = parser.parse_args()
    report(args.path, args.out, args.inspection)
