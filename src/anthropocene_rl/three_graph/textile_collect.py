"""Physical response to dropping one input order on a previously verified workforce menu."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from . import work_queries as w

c, d = w.c, w.d
TARGETS = ("Weaver", "Toolmaker", "Craftsperson")
TOOLS = "HandTools"
GOOD = "Cloth"


def cut(body, plan, good):
    z = copy.deepcopy(body)
    order = z["plans"][plan]
    items = order["Work"]
    order["Work"] = [item for item in items if item["Good"] != good]
    if len(order["Work"]) != len(items) - 1:
        raise ValueError("must drop one active item")
    return z


def planned(base):
    if not base["shift"]:
        return [], []
    i = base["plan"]
    choices = base["index"][0]
    home = base["donor"]
    roster = base["roles"]
    allowed = [k for k in (home, *TARGETS) if k in roster]
    roles = list(dict.fromkeys(allowed))
    full = [base["requests"][choices[roster.index(role)]] for role in roles]
    if not {TOOLS, GOOD} <= {j["Good"] for j in full[0]["plans"][i]["Work"]}:
        return [], []
    if any(x["plans"][i]["Work"] != full[0]["plans"][i]["Work"] for x in full):
        raise ValueError("different full work")
    return roles, full


def trial(base):
    roles, full = planned(base)
    if not roles:
        k = base["index"][0][base["roles"].index(base["donor"])] if base["shift"] else 0
        return dict(source=base["source"], roles=[], requests=[base["requests"][k]])
    i = base["plan"]
    requests = [full[0], *[cut(body, i, TOOLS) for body in full], cut(full[0], i, GOOD)]
    if len(set(map(c.p.signature, requests))) != len(requests):
        raise ValueError("repeated intervention")
    return dict(
        source=base["source"],
        camp=base["camp"],
        roles=roles,
        requests=requests,
        plan=i,
        shift=base["shift"],
    )


def menu(v, ref, raw, seed, shape):
    if (seed, shape) not in c.HELD:
        raise ValueError("new interventions only at inspection")
    return trial(c.propose(v, ref, raw, seed, shape))


def verify(programs, raw, result):
    k = programs["source"]
    if result["native"] != raw["native"] or any(
        result[name][0] != raw[name][k] for name in ("labels", "execution")
    ):
        raise ValueError("unchanged staffing did not replay")
    for request, y, e, details in zip(
        programs["requests"], result["labels"], result["execution"], result["funding"], strict=True
    ):
        d.receipt(request, y, e, details, programs.get("camp"))


def collect(path, probe, shape):
    c.collect(path, probe, 83, shape, proposer=menu, validator=verify, supplies=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument(
        "--shapes", nargs="+", choices=[m for _, m in c.HELD], default=[m for _, m in c.HELD]
    )
    args = parser.parse_args()
    for m in args.shapes:
        collect(args.path, args.probe, m)
