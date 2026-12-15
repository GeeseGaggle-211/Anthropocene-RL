"""Repeated play with frozen policies on synchronized, native WEGO turns."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import Checkpoint, DecisionClient, DecisionError

from . import landscape_collect as lc
from . import landscape_data as ld
from . import landscape_probe as net
from . import opportunity_data as d
from . import proposal_collect as pc
from . import proposal_probe as a
from .landscape_controls import Controls
from .landscape_report import matches

AGES = (6, 21, 51)
STEPS = 6
DIRECT = [f"direct-{k}-{s}" for k in pc.METHODS for s in d.TRAINING]
MENU = [f"menu-{k}" for k in pc.SIMPLE] + [
    f"menu-{arm}_{v}-{seed}"
    for arm in a.base.ARMS
    for v in ("shared", "joint")
    for seed in d.TRAINING
]
METHODS = ["native", *DIRECT, *MENU]


def example(v, requests, spec):
    public, common, groups, counts = ld.public_view(v, allow_dormant=True)
    u, links = [], []
    catalog = ld.Catalog(v)
    for request in requests:
        flat, bindings = catalog.program(request, counts)
        u.append([flat.get(k, 0.0) for k in spec["acts"]])
        links.append(bindings)
    return d.Example(v, public, common, groups, u, links, None, None, None, counts)


def assignments(intent):
    return sorted((a["Role"], a["Population"]) for a in intent["Assignments"])


def audit(requests, tr):
    if set(tr.order_receipts) != set(requests) or set(tr.receipts) != set(requests):
        raise ValueError("missing manual controller")
    counts = Counter()
    for i, request in requests.items():
        orders = tr.order_receipts[i]
        if any(o["Automated"] for o in orders):
            raise ValueError("automated work")
        if Counter((x["Entity"], x["Kind"]) for x in orders) != Counter(
            (x["Entity"], x["Kind"]) for x in request["orders"]
        ):
            raise ValueError("changed order set")
        counts.update("order/" + o["Kind"] for o in orders)
        counts.update("hunt/" + h for h in request["hunts"].values())
        plans = {x["Camp"]: x for x in request["plans"]}
        if len(plans) != len(request["plans"]) or sorted(plans) != sorted(
            r["Camp"] for r in tr.receipts[i]
        ):
            raise ValueError("missing workforce")
        for r in tr.receipts[i]:
            plan = plans[r["Camp"]]
            jobs = assignments(plan["Intent"])
            if plan["Idle"] != r["Idle"] or jobs != assignments(r["Accepted"]):
                raise ValueError("changed labor")
            counts["plans"] += 1
            counts["idle"] += plan["Idle"]
            counts["gather"] += r["FoodGatherersBeforeExpedition"]
            for role, n in jobs:
                counts["labor/" + role] += n
            for job in r["Work"]:
                counts["work/" + job["Good"]] += 1
                counts["filled/" + job["Good"]] += int(job["Output"] > 0)
    return dict(counts)


def direct(b, method, model, keys, intervention=None):
    if method in pc.SIMPLE:
        stats = model.predict(torch.cat([b.state, b.common], 1))[method]
        for i, v in enumerate(b.graph.views):
            j = int(stats[i])
            g = lc.pack([v], d.Registry.fit([v]))
            logits = lc.profile_logits(v, v.candidates, j)
            extra = {} if intervention is None else intervention(v, logits)
            q = lc.decode(v, g, 0, logits, keys[i])
            yield (
                lc.body(v, q, j),
                dict(profile=j, logp=float(q.log_prob), draws=len(q.draws), **extra),
            )
        return
    start = torch.cat([a.prior(v) for v in b.graph.views])
    scores = start if method == "prior" else model.logits(b, model.observe(b), start)
    for i, v in enumerate(b.graph.views):
        lo, hi = b.graph.action_offsets[i : i + 2]
        extra = {} if intervention is None else intervention(v, scores[lo:hi])
        body, logp, n = a.sample(v, b.graph, i, scores, keys[i])
        if not torch.isfinite(logp):
            raise ValueError("nonfinite draws")
        yield body, dict(logp=float(logp), draws=n, **extra)


def menu(b, method, model, menus):
    if method in pc.SIMPLE:
        scores = model.predict([b])[method]
    else:
        scores = model.predict(b)[int(method.endswith("_joint"))]
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite predictions")
    for requests, z in zip(menus, scores[:, 0].split(list(map(len, menus))), strict=True):
        j = int(z.argmax())
        yield requests[j], dict(index=j, choices=len(requests), spread=float(z.max() - z.min()))


class Frozen:
    """Accept only public owner views and random-key coordinates during play."""

    def __init__(self, path, methods, intervention=None):
        self.intervention = intervention
        self.models = {}
        self.spec = None
        self.path = path
        self.methods = set(methods)
        # Reuse the exact reporting procedure, including the CPU reduction order.
        if any(m in self.methods for m in DIRECT if m.split("-")[1] in pc.SIMPLE):
            torch.set_num_threads(1)
            train, spec, _ = a.setup(path)
            self.models["direct"] = pc.ProposalControls(train, spec)
            self.register(spec)
            del train
        if any("menu-" + name in self.methods for name in pc.SIMPLE):
            torch.set_num_threads(2)
            train, spec, _ = net.specification(net.panel(path, ld.FIT))
            self.models["menu"] = Controls(train, spec)
            self.register(spec)
            del train
        torch.set_num_threads(1)
        for name in sorted(self.methods):
            if name == "native":
                continue
            mode, method, *s = name.split("-")
            if method in pc.SIMPLE:
                self.models[name] = self.models[mode]
            elif method == "prior":
                self.models[name] = None
            else:
                arm, v = method.split("_")
                loader = a.restore if mode == "direct" else net.restore
                model, raw = loader(path, arm, "detached" if v == "shared" else v, int(s[0]))
                self.register(raw["spec"])
                self.models[name] = model
        if self.spec is None and self.methods.intersection(DIRECT):
            self.register(a.restore(path, "graph", "detached", 73)[1]["spec"])

    def register(self, spec):
        if self.spec is None:
            self.spec = spec
            self.reg = d.Registry(spec["names"])
        elif not matches(
            {k: self.spec[k] for k in spec if k != "norms"},
            {k: v for k, v in spec.items() if k != "norms"},
        ):
            raise ValueError("incompatible observation or action schema")

    @torch.no_grad()
    def decide(self, name, views, shape, t):
        mode, method, *s = name.split("-")
        owners = list(views)
        model = self.models[name]
        requests = {}
        details = {}
        for start in range(0, len(views), 8):
            group = owners[start : start + 8]
            menus = [lc.proposals(views[i], 83, t, i) if mode == "menu" else [] for i in group]
            rows = [
                example(views[i], reqs, self.spec) for i, reqs in zip(group, menus, strict=True)
            ]
            b = d.compile_batch(rows, self.reg, self.spec["columns"])
            if mode == "menu":
                selected = menu(b, method, model, menus)
            else:
                keys = [a.key(shape, t, i, int(s[0])) for i in group]
                selected = direct(b, method, model, keys, self.intervention)
            for owner, (body, trace) in zip(group, selected, strict=True):
                if mode == "direct":
                    ld.Catalog(views[owner]).program(body, Counter())
                requests[owner] = body
                details[owner] = trace
        return requests, details


@contextmanager
def accountant(probe):
    with subprocess.Popen(
        ["dotnet", str(probe), "--wego", "account"],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:

        def evaluate(steps, checkpoint):
            print(steps, checkpoint, file=proc.stdin, flush=True)
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("missing settlement accounting")
            return json.loads(line)

        try:
            yield evaluate
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("accounting process failed")


def dispatch(client, root, nonce, requests):
    if set(requests) != set(root.players):
        raise ValueError("incomplete WEGO request")
    modes = [(k, v) for r in requests.values() for k, v in r["hunts"].items()]
    if len(dict(modes)) != len(modes):
        raise ValueError("multiple controllers of a party")
    return client.step(
        root,
        nonce,
        orders={i: q["orders"] for i, q in requests.items()},
        plans={i: q["plans"] for i, q in requests.items() if q["plans"]},
        hunts=dict(modes),
    )


def play(client, start, calc, policy, shape, age, name, steps=STEPS):
    root = client.restore(start)
    if root.turn != age + 1:
        raise ValueError("wrong initial turn")
    log, failure = [], None
    for step in range(steps):
        if not root.players:
            break
        nonce = f"{shape}/{age}/{name}/{step}"
        item = dict(t=root.turn, days=root.days, owners=list(root.players))
        try:
            if name == "native":
                tr = client.step(root, nonce, native=root.players)
            else:
                public = {i: client.observe(root, i) for i in root.players}
                if hasattr(policy, "decide_with_outlook"):
                    # Capture the current frame. A late query must fail as stale,
                    # never silently switch to the next turn.
                    def project(owner, plan, frame=root):
                        return client.project(frame, owner, plan)

                    requests, traces = policy.decide_with_outlook(
                        name, public, shape, root.turn - 1, project
                    )
                else:
                    requests, traces = policy.decide(name, public, shape, root.turn - 1)
                item.update(requests=pc.signature(requests), metadata=traces)
                tr = dispatch(client, root, nonce, requests)
                item["audit"] = audit(requests, tr)
        except DecisionError as exc:
            failure = dict(item, reason=str(exc))
            break
        item.update(after=list(tr.after.players), duration=tr.duration)
        log.append(item)
        root = tr.after
    checkpoint = client.save(root).native
    scores = calc(len(log), checkpoint)
    if (scores["closing"]["Turn"], scores["closing"]["Days"]) != (root.turn, root.days):
        raise ValueError("accounting from a different decision")
    for sent, received in zip(log, scores["intervals"], strict=True):
        if (sent["days"], sent["duration"]) != (received["StartDays"], received["Duration"]):
            raise ValueError("misaligned accounting")
    return dict(name=name, log=log, failure=failure, terminal=checkpoint.split(":")[2], **scores)


def roots(path, shape):
    with (path / f"{shape}.jsonl").open() as f:
        for line in f:
            x = json.loads(line)
            checkpoint = x.pop("checkpoint")
            yield dict(shape=shape, sha=checkpoint.split(":")[2], **x), checkpoint


def run(path, probe, shapes, ages, methods, steps, folder, *, intervention=None, factory=Frozen):
    out = path / folder
    out.mkdir(exist_ok=True)
    t0 = time.monotonic()
    policy = factory(path.parent / "live", methods, intervention)
    print("ready", round(time.monotonic() - t0, 1), flush=True)
    with (
        DecisionClient(["dotnet", str(probe)], privileged=True) as client,
        accountant(probe) as calc,
    ):
        for shape in shapes:
            seen = []
            for x, checkpoint in roots(path, shape):
                if x["t"] not in ages:
                    continue
                age = x["t"]
                seen.append(age)
                root = client.load(Checkpoint(client.build, checkpoint, ()))
                snap = client.capture(root)
                try:
                    for name in methods:
                        file = out / f"{shape}-{age}-{name}.json"
                        if file.exists():
                            prev = json.loads(file.read_text())
                            if (prev["origin"], prev["name"], prev["steps"], prev["build"]) != (
                                x,
                                name,
                                steps,
                                client.build,
                            ):
                                raise ValueError("only resume from compatible results")
                            continue
                        start = time.monotonic()
                        branch = play(client, snap, calc, policy, shape, age, name, steps)
                        raw = json.dumps(
                            dict(origin=x, build=client.build, steps=steps, **branch),
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        with file.open("x") as dest:
                            dest.write(raw + "\n")
                        print(
                            shape,
                            age,
                            name,
                            len(branch["log"]),
                            branch["closing"]["people"],
                            (branch["failure"] or {}).get("reason", "ok"),
                            round(time.monotonic() - start, 1),
                            flush=True,
                        )
                finally:
                    client.drop(snap)
            if sorted(seen) != sorted(ages):
                raise ValueError("missing or repeated origins")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", choices=ld.SHAPES, default=ld.SHAPES)
    parser.add_argument("--ages", nargs="+", type=int, choices=AGES, default=AGES)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--folder", default="runs")
    args = parser.parse_args()
    if args.steps != STEPS and args.folder == "runs":
        parser.error("short probes must go in a separate folder")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.probe, args.shapes, args.ages, args.methods, args.steps, args.folder)
