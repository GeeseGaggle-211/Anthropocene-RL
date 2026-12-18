"""Six consecutive WEGO decisions on restored map histories and paired supplier histories."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

from . import dagger_inspect as ins
from . import dagger_visits as v

b, c, d = v.b, v.c, v.d
a, p = b.a, b.p
STEPS = 6
RULES = ("native", "hold", "steady/2", b.SCRIPTS, *p.STYLES)
VERSION = "repeated-cross-v1"


def anchors():
    return [
        job
        for job in ins.tickets(False)
        if job.arm in ("varied", "dagger", "own") and job.kind in d.KINDS
    ]


def policies(retain):
    return {k: None for k in RULES} | {
        job.name: job for job in ins.tickets(retain) if job.kind not in ("blind", "mean", ins.ZERO)
    }


def scenarios(root, split):
    for job in b.jobs(root, split):
        for fixed in [False, True] if job[1]["focal"] is not None else [False]:
            yield job, fixed


def label(key, fixed):
    return key + ("-fixed" if fixed else "-changed") if "-Towns-" in key else key


def filename(path, name, key, fixed):
    return path / "play" / name / (label(key, fixed) + ".json.gz")


class NativeFocal:
    """The same explicit supplier plays opposite the native focal planner."""

    def __init__(self, client, peers):
        self.client = client
        self.peers = peers
        self.manual = {}

    def step(self, root, nonce, *, native):
        if set(native) != set(root.players):
            raise ValueError("unexpected native population")
        peers = self.peers
        result = self.client.step(
            root,
            nonce,
            native=tuple(i for i in root.players if i not in peers),
            orders={i: q["orders"] for i, q in peers.items()},
            plans={i: q["plans"] for i, q in peers.items() if q["plans"]},
            hunts={k: v for q in peers.values() for k, v in q["hunts"].items()},
        )
        self.manual = c.w.audit(peers, result)
        return result

    def __getattr__(self, name):
        return getattr(self.client, name)


def request(client, root, views, name, score, key, turn, origins, focal, index, fixed):
    if name == b.SCRIPTS or score is not None:
        orders, picks, _ = b.propose(
            client, root, views, score, key, a.CROSS, 0, turn, origins, focal, index, [], fixed
        )
        return client, orders, picks
    if name not in RULES:
        raise ValueError("missing predictor")
    peers = {
        i: a.supplier(view, 0, turn, index, fixed)
        for i, view in views.items()
        if focal is not None and origins[c.book.camp_id(view)] != focal
    }
    if name == "native":
        return NativeFocal(client, peers) if peers else client, None, {}
    orders = {
        i: peers[i] if i in peers else p.menu(view, [name])[name] for i, view in views.items()
    }
    return client, orders, {i: None for i in root.players if i not in peers}


def population(state, focal):
    return sum(values["people"] for i, values in state.items() if focal is None or i == focal)


def compress(row, state, focal, origins, views):
    record = Counter()
    covered = True
    for i, values in state.items():
        if focal is None or i == focal:
            record.update(values)
            covered = covered and d.t.present(values)
    tracked = (
        "people",
        "camps",
        "births",
        "deaths",
        "yearsLived",
        "welfareYears",
        "splits",
        "foodIn",
        "foodOut",
        "trades",
        "produced",
        "herd",
        "harvest",
        "delivery",
        "traction",
    )
    values = {k: record[k] for k in tracked}
    values.update(
        covered=covered,
        duration=row["duration"],
        trade=row["trade"],
        firstOrder=row["requests"],
        founders=len(set(origins[c.book.camp_id(x)] for x in views.values())),
        digest=b.SIGN(b.canonical(row)),
    )
    return values


def episode(client, job, name, score, fixed):
    key, info, addr, prior = job
    check_path = name in {task.name for task in anchors()}
    focal = info["focal"]
    root, digest = c.load_save(client, info, addr, prior)
    views = {i: client.observe(root, i) for i in root.players}
    origins = c.book.founders(views)
    state = c.book.state(views, origins)
    opening = population(state, focal)
    log = []
    error = None
    year = root.days_per_year
    for turn in range(1, STEPS + 1):
        if not root.players:
            break
        handle, orders, picks = request(
            client, root, views, name, score, key, turn, origins, focal, info["index"], fixed
        )
        chosen = {i: orders[i] for i in picks}
        trace = dict(
            actions=b.SIGN(chosen) if orders is not None else None,
            picks=picks,
            manual=len(chosen),
            players=list(root.players),
        )
        nonce = f"dagger-live/{key}/{turn}"
        result, err = b.attempt(handle, root, orders, nonce, state, origins)
        if result is None:
            error = dict(at=turn, why=err, **trace)
            break
        row, root, views, state, origins = result
        entry = compress(row, state, focal, origins, views)
        if check_path and turn <= (4 if focal is not None else 5):
            entry["checkpoint"] = client.save(root).native.split(":")[2]
        audit = handle.manual if isinstance(handle, NativeFocal) else row["audit"]
        log.append(dict(**trace, **entry, audit=audit))
    if error is None and len(log) < STEPS and (root.players or population(state, focal)):
        raise ValueError("incomplete without refusal")
    return dict(
        key=key,
        world=info["name"],
        name=name,
        fixed=fixed,
        checkpoint=digest,
        opening=opening,
        year=year,
        log=log,
        error=error,
    )


def bind(job, config, fixed):
    return b.SIGN([VERSION, v.identity(job, config), bool(fixed)])


def learner(path, job, rms):
    if job is None:
        return None, []
    predict, weights = ins.frozen(path, job, rms)

    def score(x, links):
        return predict(x, links)[:, :, 0, 0]

    return score, weights


def execute(client, root, path, split, available, part, parts):
    if client.build != d.BUILD:
        raise ValueError("different simulator")
    rms = d.scale(d.old("fit"))
    jobs = list(scenarios(root, split))
    for name in list(available)[part::parts]:
        start = time.monotonic()
        predict, weights = learner(path, available[name], rms)
        cfg = dict(source=name, weights=weights, split=split)
        n = 0
        for job, fixed in jobs:
            target = filename(path, name, job[0], fixed)
            sign = bind(job, cfg, fixed)
            if not target.exists():
                data = episode(client, job, name, predict, fixed)
                c.dump(target, dict(**data, weights=weights, configuration=sign))
            result = c.read(target)
            if result["configuration"] != sign:
                raise ValueError("changed play configuration")
            n += int(result["error"] is not None)
        print(name, len(jobs), n, round(time.monotonic() - start, 1), flush=True)


def check_pair(changed, fixed):
    if changed["checkpoint"] != fixed["checkpoint"] or changed["log"][:2] != fixed["log"][:2]:
        raise ValueError("unannounced change affected prefix")

    def third(arm):
        if len(arm["log"]) >= 3:
            return arm["log"][2]
        if arm["error"] and arm["error"]["at"] == 3:
            return arm["error"]
        return None

    a, b = third(changed), third(fixed)
    if (a is None) != (b is None):
        raise ValueError("different supplier exposure")
    if a is not None and (a["actions"] != b["actions"] or a["picks"] != b["picks"]):
        raise ValueError("learned choice depends on simultaneous supplier order")
    if any(len(arm["log"]) < 2 for arm in (fixed, changed)) and changed["error"] != fixed["error"]:
        raise ValueError("asymmetric supplier history")


def endpoint(record):
    log = record["log"]

    def cumulative(k):
        return sum(row[k] for row in log)

    start = record["opening"]
    last = log[-1] if log else {}
    exposure = cumulative("yearsLived")
    covered = bool(log) and all(row["covered"] for row in log)
    terminal = record["error"] is None and len(log) < STEPS
    if terminal and last.get("people", start) != 0:
        raise ValueError("early nonterminal history")
    return dict(
        complete=record["error"] is None,
        six=len(log) == STEPS,
        terminal=terminal,
        covered=covered,
        elapsed=cumulative("duration") / record["year"],
        history=record["key"],
        world=record["world"],
        opening=start,
        population=last.get("people", start),
        residents=last.get("people", start) / max(1, start),
        lived=exposure,
        welfareYears=cumulative("welfareYears"),
        welfare=cumulative("welfareYears") / exposure if exposure else None,
        splits=cumulative("splits"),
        imports=cumulative("foodIn"),
        exports=cumulative("foodOut"),
        trades=cumulative("trades"),
        gross=cumulative("produced") if covered else None,
        harvest=cumulative("harvest") if covered else None,
        herd=last.get("herd"),
        traction=cumulative("traction") if covered else None,
        delivery=cumulative("delivery") if covered else None,
        steps=len(log),
        manual=sum(r["manual"] for r in log),
        extra=sum(i is not None and i >= 7 for r in log for i in r["picks"].values()),
    )


def summary(rows):
    if not rows:
        return dict(n=0)

    def total(field):
        return sum(r[field] for r in rows) if all(r[field] is not None for r in rows) else None

    lived = total("lived")
    return dict(
        n=len(rows),
        end=total("population"),
        six=total("six"),
        terminal=total("terminal"),
        covered=total("covered"),
        extinct=sum(r["population"] == 0 for r in rows),
        start=total("opening"),
        pooled=total("population") / total("opening"),
        relative=total("residents") / len(rows),
        welfare=total("welfareYears") / lived if lived else None,
        exposure=lived,
        welfareN=sum(r["welfare"] is not None for r in rows),
        smallest=min(r["elapsed"] for r in rows),
        largest=max(r["elapsed"] for r in rows),
        **{
            k: total(k)
            for k in (
                "trades",
                "imports",
                "exports",
                "gross",
                "harvest",
                "herd",
                "traction",
                "delivery",
                "splits",
                "manual",
                "extra",
            )
        },
    )


def publish(path, root, out, available):
    endpoint_rows = {}
    snapshots = {}
    rms = d.scale(d.old("fit"))
    for name, controller in available.items():
        rows = {}
        aggregate = {}
        cfg = dict(source=name, split="inspection", weights=learner(path, controller, rms)[1])
        for job, fixed in scenarios(root, "inspection"):
            key = job[0]
            data = c.read(filename(path, name, key, fixed))
            if (
                data["configuration"] != bind(job, cfg, fixed)
                or data["name"] != name
                or data["fixed"] != fixed
                or data["key"] != key
                or snapshots.setdefault(key, data["checkpoint"]) != data["checkpoint"]
            ):
                raise ValueError("unmatched opening or selector")
            tag = label(key, fixed)
            rows[tag] = data
            aggregate[tag] = endpoint(data)
            if fixed:
                check_pair(rows[label(key, False)], data)
        c.dump(out / "play" / (name + ".json.gz"), rows)
        endpoint_rows[name] = aggregate
    groups = {
        "maps": lambda key: "-Towns-" not in key,
        "changed": lambda key: key.endswith("-changed"),
        "fixed": lambda key: key.endswith("-fixed"),
    }
    comparisons = {}
    for group, test in groups.items():
        keys = [k for k in endpoint_rows["native"] if test(k)]
        same = [key for key in keys if all(x[key]["complete"] for x in endpoint_rows.values())]
        by_policy = {}
        for name, stats in endpoint_rows.items():
            valid = [k for k in keys if stats[k]["complete"]]
            paired = [k for k in valid if endpoint_rows["native"][k]["complete"]]
            by_policy[name] = dict(
                complete=summary([stats[k] for k in valid]),
                common=summary([stats[k] for k in same]),
                paired=summary([stats[k] for k in paired]),
                native=summary([endpoint_rows["native"][k] for k in paired]),
            )
        comparisons[group] = dict(starts=keys, common=same, results=by_policy)
    c.dump(out / "live.json.gz", dict(comparisons=comparisons, ends=endpoint_rows))
    for name, x in comparisons.items():
        print(name, len(x["starts"]), len(x["common"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--no-retain", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if (
        not 0 <= args.part < args.parts
        or (args.publish and args.parts != 1)
        or (not args.publish and not args.probe)
    ):
        parser.error("invalid comparison shard")
    d.f.setup()
    options = policies(not args.no_retain)
    if args.publish:
        publish(args.path, args.root, args.out, options)
    else:
        with c.w.DecisionClient(["dotnet", str(args.probe)], privileged=True) as host:
            execute(host, args.root, args.path, "inspection", options, args.part, args.parts)


if __name__ == "__main__":
    main()
