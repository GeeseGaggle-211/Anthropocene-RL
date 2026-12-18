"""Make new starting saves three decisions into each earlier frozen policy's own play."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from . import forecast_play as f

w = f.w
SHAPES = ("Continents", "Pangaea", "Archipelagos")
DATES = (6, 21, 51)
FIT = (73, 79)
HELD = 83
ARMS = ("graph", "flat", "combined")
HISTORIES = ("native", *ARMS)


def locations():
    for seed in (*FIT, HELD):
        for shape in SHAPES[: 3 if seed == HELD else 2]:
            yield seed, shape


def seeds(path, seed, name):
    if (seed, name) not in locations() and not (seed in (*FIT, HELD) and name == "Towns"):
        raise ValueError("unknown world")
    source = path / "roots" / f"{seed}-{name}.jsonl"
    starts = [json.loads(s) for s in source.read_text().splitlines()]
    towns = name == "Towns"
    if tuple(x["index"] for x in starts) != (tuple(range(36)) if towns else DATES):
        raise ValueError("missing starting date")
    for x in starts:
        if x["seed"] != seed or (not towns and x["name"] != name) or (x["focal"] is None) == towns:
            raise ValueError("misfiled start")
    return starts


def load(client, obj):
    code = obj["checkpoint"]
    if code.split(":")[1] != client.build:
        raise ValueError("changed native build")
    return client.load(w.Checkpoint(client.build, code, ()))


def controller(start, arm):
    seed, shape, age = (start[k] for k in ("seed", "name", "index"))
    if (seed, shape) not in locations():
        raise ValueError("no map")
    if arm == "native":
        return "native"
    if arm not in ARMS:
        raise ValueError("unknown prior")
    pos = SHAPES.index(shape) + DATES.index(age) + int(seed == 79)
    return f"sample_{arm}_linked-{FIT[pos % 2]}"


def address(path, start, arm):
    return path / "prefix" / f"{start['seed']}-{start['name']}-{start['index']}-{arm}.json"


def play(client, initial, policy, name):
    root = load(client, initial)
    if root.turn != initial["index"] + 1:
        raise ValueError("misaligned native prefix")
    shape = initial["name"]
    if initial["seed"] != HELD:
        shape += f"/fit/{initial['seed']}"
    log = []
    for _ in range(3):

        def project(owner, plan, frame=root):
            return client.project(frame, owner, plan)

        nonce = f"{name}/{shape}/{root.turn}"
        if name == "native":
            orders = {"native": list(root.players)}
            result = client.step(root, nonce, native=root.players)
            audit = {}
        else:
            views = {i: client.observe(root, i) for i in root.players}
            orders, _ = policy.decide_with_outlook(
                name, views, shape, root.turn - 1, project, proposal_seed=initial["seed"]
            )
            result = w.dispatch(client, root, nonce, orders)
            audit = w.audit(orders, result)
        log.append(
            dict(
                t=root.turn,
                days=root.days,
                owners=list(root.players),
                requests=w.pc.signature(orders),
                duration=result.duration,
                after=list(result.after.players),
                audit=audit,
            )
        )
        root = result.after
    return dict(
        initial=initial["checkpoint"].split(":")[2],
        name=name,
        log=log,
        checkpoint=client.save(root).native,
    )


def check(item, initial, name):
    code = initial["checkpoint"].split(":")
    if (
        item["initial"] != code[2]
        or item["name"] != name
        or len(item["log"]) != 3
        or item["checkpoint"].split(":")[1] != code[1]
    ):
        raise ValueError("unmatched history")
    for i, x in enumerate(item["log"]):
        if (
            x["t"] != initial["index"] + 1 + i
            or not x["owners"]
            or x["duration"] <= 0
            or len(bytes.fromhex(x["requests"])) != 32
        ):
            raise ValueError("bad learned decision")
        if i:
            prev = item["log"][i - 1]
            if prev["after"] != x["owners"] or prev["days"] + prev["duration"] != x["days"]:
                raise ValueError("non-contiguous prefix")


def visit(path, probe, seed, shape, out):
    (path / "prefix").mkdir(exist_ok=True)
    starts = seeds(path, seed, shape)
    names = {controller(x, a) for a in ARMS for x in starts}
    checks = json.loads((out / "preview.json").read_text())["sha256"]
    fit = path.parent / "reviewed"
    for name in names:
        _, arm, mode = name.split("_")
        file = f"{arm}_{mode.replace('-', '_')}.pt"
        if f.r.checksum(fit / file) != checks[file]:
            raise ValueError("changed prior")
    policy = f.Frozen(path, names, f.ANCHORED)
    with w.DecisionClient(["dotnet", str(probe)], privileged=True) as client:
        for initial in starts:
            for arm in HISTORIES:
                name = controller(initial, arm)
                dest = address(path, initial, arm)
                t0 = time.monotonic()
                if not dest.exists():
                    item = play(client, initial, policy, name)
                    check(item, initial, name)
                    with dest.open("x") as file:
                        json.dump(item, file, separators=(",", ":"), allow_nan=False)
                saved = json.loads(dest.read_text())
                check(saved, initial, name)
                root = load(client, saved)
                if root.turn != initial["index"] + 4 or root.players != tuple(
                    saved["log"][-1]["after"]
                ):
                    raise ValueError("wrong checkpoint")
                print(
                    seed,
                    shape,
                    initial["index"],
                    name,
                    len(root.players),
                    round(time.monotonic() - t0, 1),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=f.r.r.OUTPUT)
    parser.add_argument("--seed", type=int, choices=(*FIT, HELD), required=True)
    parser.add_argument("--shape", choices=SHAPES, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    visit(args.path, args.probe, args.seed, args.shape, args.out)
