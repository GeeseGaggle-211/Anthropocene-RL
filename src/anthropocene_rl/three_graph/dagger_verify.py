"""Recount comparisons using only the two learner evidence folders and numeric arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import dagger_coast as coast
from . import dagger_feedback as replay
from . import dagger_gradients as gradients
from . import dagger_market_fit as market
from . import dagger_market_readout as readout
from . import dagger_union_eval as union

ins, live, audit = replay.ins, replay.live, replay.audit
b, c, d, f, g, m = ins.b, ins.c, ins.d, ins.f, ins.g, ins.m


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_pairs(panel, trace, i, stats, groups):
    labels = panel.b["y"]
    valid = panel.valid()
    for k, mask in groups.items():
        if not mask.any():
            continue
        for step, record in stats[k].items():
            h = d.H.index(int(step))
            z = trace["population"][i, :, :, h][mask]
            goal = labels[mask, :, h]
            result = m.decisions(goal[:, :, 0], panel.b["opening"][mask, 0], valid[mask], z)
            require(result == {key: record[key] for key in result}, "wrong menu outcome")
            active = np.isfinite(goal) & valid[mask, :, None]
            for task, eligible in (("state", active), ("effect", active[:, 1:] & active[:, :1])):
                count = int(eligible.sum())
                require(count == record[task + "N"], "incorrect target mask")
                if count:
                    value = trace[task + "Sum"][i, :, h][mask].sum() / count
                    np.testing.assert_allclose(value, record[task], rtol=1e-7, atol=1e-10)


def read_visit(out, split, wave, name, weight, report):
    panel = d.visits(out, name, wave, split, weights=weight)
    require(panel.origin == report["data"], "wrong visit data")
    index = c.read(out / "visits" / split / f"{name}-{wave}.json.gz")
    trace = audit.trajectory(panel, index["entries"], split, name, wave)
    require(trace == report["logs"], "different replay coverage")
    if name == b.SCRIPTS:
        audit.verify(panel, name, None)
    else:
        scores = panel.b["scores"]
        require(
            np.isfinite(scores).all() and np.array_equal(scores.argmax(1), panel.b["selected"]),
            "different generating action",
        )
    aliases, conflicts = audit.aliases(panel)
    require(b.canonical(conflicts) == report["conflicts"], "changed aliases")
    for domain, mask in (("maps", ~panel.town), ("towns", panel.town)):
        counts = audit.coverage(panel, mask, aliases)
        require(counts == report[domain], "different exposure")
    return panel


def monitor(out, wave, retain, panels, previous, visits, primary=None):
    prefix = out / "monitor" / g.name(wave, retain)
    doc = c.read(prefix.with_suffix(".json.gz"))
    require(doc["sha256"] == d.f.data.digest(prefix.with_suffix(".npz")), "changed monitor file")
    bundle = d.read_array(prefix.with_suffix(".npz"))
    runs = f.runs(wave, retain)
    require(
        list(bundle["runs"]) == list(doc["records"]) == [q.name for q in runs],
        "different treatments",
    )
    alerts = []
    expected_inputs = {k: q.origin for k, q in panels.items() if k != "all" and k != "narrow"}
    for i, q in enumerate(runs):
        record = doc["records"][q.name]
        stamp = record["stamp"]
        require(stamp["inputs"] == expected_inputs, "wrong inputs")
        if wave:
            old = previous[q.parent.name]
            require(stamp["parent"] == old["stamp"]["weight"], "wrong parent")
            alerts.extend(dict(run=q.name, **a) for a in g.alerts(record["stats"], old["stats"]))
            sources = visits[q.source] if q.source else [panels["all"].origin]
            require(stamp["new"] == sources, "wrong aggregate")
        else:
            require(not stamp["new"] and stamp["parent"] is None, "unexpected initialization")
        expected = panels["narrow" if q.arm == "narrow" else "train"].origin
        require(stamp["old"] == [expected], "incorrect historical data")
        for name in g.PANELS:
            panel = panels[name]
            trace = {
                k.removeprefix(name + "_"): v for k, v in bundle.items() if k.startswith(name + "_")
            }
            verify_pairs(
                panel, trace, i, record["stats"][name], {"maps": ~panel.town, "towns": panel.town}
            )
    if wave:
        g.paired(doc["records"], primary or doc["records"], wave, retain)
    require(
        alerts == doc["alarms"] and doc["floors"] == g.FLOORS and doc["relative"] == g.RATIO,
        "changed alarm ledger",
    )
    return doc


def history(out, through):
    reference = d.f.Panel(d.f.DEFAULT_OUT, False, False)
    support = c.read(out / "support/dev-0.json.gz")
    panels = {
        k: d.old("fit", a, reference)
        for k, a in (("train", "varied"), ("narrow", "narrow"), ("all", "all"))
    }
    panels["old"] = d.old("dev", source=reference)
    panels["cross"] = read_visit(out, "dev", 0, b.SCRIPTS, None, support[b.SCRIPTS])
    visits = {k: [] for k in b.SOURCES}
    previous = None
    models = {}
    for wave in range(through + 1):
        if wave:
            support = c.read(out / f"support/fit-{wave}.json.gz")
            require(list(support) == list(b.sources(wave)), "different set of collectors")
            for source in b.sources(wave):
                if source not in visits:
                    visits[source] = visits[d.shared_origin(source, 1)][:1]
                parent = f.generator(source, wave)
                expected = previous[parent.name]["stamp"]["weight"] if parent else None
                panel = read_visit(out, "fit", wave, source, expected, support[source])
                visits[source].append(panel.origin)
        report = monitor(out, wave, False, panels, previous, visits)
        records = report["records"]
        models.update(records)
        if report["alarms"]:
            sibling = monitor(out, wave, True, panels, previous, visits, records)
            models.update(sibling["records"])
        if wave:
            incoming = c.read(out / f"monitor/visits-{wave}.json.gz")
            for source in b.SOURCES[1:]:
                parent = f.generator(source, wave)
                here = records[f"dagger-{source}-{wave}"]["stamp"]
                expected = {k: visits[k][-1] for k in f.incoming(source, wave)}
                require(incoming[source]["sources"] == expected, "changed transfer cohort")
                for key, rec in incoming[source]["checks"].items():
                    require(models[key]["stamp"]["weight"] == rec["weight"], "changed scorer")
                gradients.validate(
                    incoming[source]["gradients"], previous[parent.name]["stamp"]["weight"], here
                )
        previous = records
        print("verified monitoring through wave", wave, "with", len(report["alarms"]), "alarms")
    return models


def verify_mechanics(records, bundle):
    panels = ins.econ.panels()
    for i, (name, row) in enumerate(records.items()):
        scores = {k: v[i] for k, v in bundle.items() if k.startswith("mechanics_")}
        if name == "reference-zero-0-0":
            require(all(not a.any() for a in scores.values()), "invalid constant control")
        expected = ins.econ.measure(panels, scores, ins.contrast)
        require(expected == row["mechanics"], "wrong intervention scores")


def inspect(out):
    panel_map = ins.panels(out)
    record = c.read(out / "inspection.json.gz")
    bundle = ins.read_traces(out, record)
    for label, panel in panel_map.items():
        trace = {
            k.removeprefix(label + "_"): v for k, v in bundle.items() if k.startswith(label + "_")
        }
        domains = ins.groups(label, panel)
        for i, row in enumerate(record["records"].values()):
            require(row["inputs"][label] == panel.origin, "different evaluation roots")
            verify_pairs(panel, trace, i, row[label]["metrics"], domains)
    verify_mechanics(record["records"], bundle)
    return record["records"]


def check_play(out, records):
    document = c.read(out / "live.json.gz")
    endpoints = document["ends"]
    for name, reported in endpoints.items():
        archive = c.read(out / "play" / (name + ".json.gz"))
        weights = records[name]["weights"] if name not in live.RULES else []
        require(set(archive) == set(reported), "incomplete live ledger")
        for k, x in archive.items():
            require(x["weights"] == weights and x["name"] == name, "incorrect selector")
            require(live.endpoint(x) == reported[k], "incorrect live endpoint")
            if x["fixed"]:
                live.check_pair(archive[live.label(x["key"], False)], x)
    for group in document["comparisons"].values():
        for name, by_mask in group["results"].items():
            valid = [k for k in group["starts"] if endpoints[name][k]["complete"]]
            shared = [
                k for k in group["starts"] if all(v[k]["complete"] for v in endpoints.values())
            ]
            paired = [k for k in valid if endpoints["native"][k]["complete"]]
            require(shared == group["common"], "wrong matched histories")
            for k, items in (
                ("complete", valid),
                ("common", shared),
                ("paired", paired),
                ("native", paired),
            ):
                selector = "native" if k == "native" else name
                require(
                    live.summary([endpoints[selector][i] for i in items]) == by_mask[k],
                    "incorrect live comparison",
                )


def feedback(out, records):
    for anchor in live.anchors():
        home = out / "feedback"
        panel = replay.panel(out, anchor, records[anchor.name]["weights"])
        report = c.read(home / (anchor.name + ".json.gz"))
        episodes = c.read(out / "play" / (anchor.name + ".json.gz"))
        for entry in report["entries"]:
            replay.agree(entry, episodes[live.label(entry["key"], False)])
        scores = c.read(home / (anchor.name + "-scores.json.gz"))
        file = home / (anchor.name + "-choices.npz")
        require(
            scores["sha256"] == d.f.data.digest(file) and scores["source"] == panel.origin,
            "unmatched responses",
        )
        bundle = d.read_array(file)
        require(list(bundle["runs"]) == list(scores["records"]), "incomplete feedback ledger")
        for i, (name, row) in enumerate(scores["records"].items()):
            require(records[name]["weights"] == row["weights"], "different learned selector")
            z = bundle["score"][i]
            if name == anchor.name:
                np.testing.assert_allclose(z, panel.b["scores"], atol=2e-5, rtol=2e-5)
            for domain, mask in (("maps", ~panel.town), ("towns", panel.town)):
                metrics = m.decisions(
                    panel.b["y"][mask, :, 0, 0],
                    panel.b["opening"][mask, 0],
                    panel.valid()[mask],
                    z[mask],
                )
                actual = row["results"][domain]["1"]
                require(metrics == {k: actual[k] for k in metrics}, "changed feedback regret")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    parser.add_argument("--through", type=int, choices=(0, *d.WAVES))
    args = parser.parse_args()
    models = history(args.out, ins.FINAL if args.through is None else args.through)
    if args.through is None:
        controls = c.read(args.out / "fits.json.gz")
        require(set(controls["neural"]) == set(models), "missing model")
        for key, run in models.items():
            require(controls["neural"][key]["sha256"] == run["stamp"]["weight"], "wrong model")
        for wave in d.WAVES:
            for source, record in c.read(args.out / f"monitor/visits-{wave}.json.gz").items():
                run = f"dagger-{source}-{wave}"
                norm = controls["neural"][run]["trace"][0][-1]
                stamp = models[run]["stamp"]
                gradients.validate(record["gradients"], stamp["parent"], stamp, norm)
        market.verify(args.out, check=verify_pairs)
        readout.verify(args.out)
        results = inspect(args.out)
        union.verify(args.out, results)
        coast.verify(args.out)
        for job in ins.tickets((args.out / "monitor" / f"retention-{ins.FINAL}.json.gz").exists()):
            weights = []
            for member in job.members:
                k = "neural" if isinstance(member, f.Run) else "simple"
                weights.append(controls[k][member.name]["sha256"])
            require(results[job.name]["weights"] == weights, "incorrect predictor")
        check_play(args.out, results)
        feedback(args.out, results)
        print("verified common menus, matches to native play and held-out trajectory feedback")


if __name__ == "__main__":
    main()
