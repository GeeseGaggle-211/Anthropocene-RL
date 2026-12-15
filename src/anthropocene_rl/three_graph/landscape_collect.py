"""Generate matched requests through the real decoder on procedural annual worlds."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import torch

from anthropocene_rl.decision_interface import EntityKind as K
from anthropocene_rl.decision_interface import Observation

from .decode import POLICIES, WORK, decode
from .graph import Registry, pack
from .model import CONTROLS

AGES = (0, 3, 7, 11, 18, 28, 42, 62)
SHAPES = ("Continents", "Pangaea", "Archipelagos")
PROFILES = (
    "Farmer",
    "Herder",
    "Fisher",
    "Gatherer",
    "Builder",
    "Steward",
    "Craftsperson",
    "hold",
    "Move",
    "Dispatch",
    "open",
    "extract",
)
PARTY = ("NoOp", "Move", "Hunt", "Fish", "Reintegrate", "Prospect")


def coordinate(name):
    return 3 * (1 + CONTROLS.index(name))


def profile_logits(v, candidates, i):
    profile = PROFILES[i]
    scores = torch.zeros((len(candidates), 3 * (1 + len(CONTROLS))))
    for j, c in enumerate(candidates):
        target = v.entities[c.target].concept
        subject = v.entities[c.subject]
        line = scores[j]
        n = subject.feature("population", "people")[0]
        if subject.kind == K.PARTY:
            line[0] = 5 * int(c.family == PARTY[i % len(PARTY)])
        elif c.family in POLICIES:
            line[0] = 2 * int(c.fields[0].value == i % 3)
        elif c.family in ("Move", "Dispatch", "Economy", "NoOp"):
            ordinary = profile if profile in ("Move", "Dispatch") else "Economy"
            line[0] = 6 * int(c.family == ordinary)
            if c.family == "Economy":
                # Conditional controls are offsets from the base row.
                line[3::3] = -line[0]
                for name, logit in (
                    ("keep-staff", 5 if profile == "hold" else -4),
                    ("idle", -3),
                    ("work", 1.7 if i in (4, 6, 10) else 0.45),
                    ("fish", 2),
                    ("extract", 2 if profile == "extract" else -0.5),
                    ("cull", -2),
                    ("send", 1 if profile == "extract" else -0.6),
                ):
                    line[coordinate(name)] += logit
                line[coordinate("herd-target") + 1] = math.log(max(2, n * 0.25))
        elif c.family == "assign":
            priority = target == profile or (
                profile == "extract" and target in ("Stonecutter", "Woodcutter", "ClayMiner")
            )
            line[1] = 3 if priority else (-3.5 if profile == "Gatherer" else -0.85)
        elif c.family in WORK:
            line[1] = max(1, n * v.scheduled_days / v.days_per_year * 0.15)
            if c.family == "CanalConstruction":
                line[1] = 0
            if profile == "Builder" and (c.family != "craft" or target.endswith("Construction")):
                line[0] = 2
        elif c.family == "value":
            line[0] = 1.5
            line[1] = 2 if target == "Food" else 0.5
            line[coordinate("quantity-scale") + 1] = math.log(max(2, n)) - line[1]
            line[coordinate("floor") + 1] = math.log(max(1, 0.05 * n)) - line[1]
        elif c.family == "livestock":
            line[0] = int(target == "cattle")
            for name in ("ask", "bid"):
                line[coordinate(name) + 1] = math.log(165)
            line[coordinate("animal-target") + 1] = math.log(max(2, n * 0.15))
    return scores


def draw(v, g, seed, t, owner, i, *, prior=None):
    scores = profile_logits(v, v.candidates, i) if prior is None else prior(v, profile=i)
    key = hashlib.sha256(f"landscape-v1/{seed}/{t}/{owner}/{i}".encode()).digest()
    request = decode(v, g, 0, scores, key)
    return body(v, request, i), request.draws


def body(v, request, i):
    parties = {int(k.split(":")[1]) for k, e in v.entities.items() if e.kind == K.PARTY}
    hunts = {}
    for order in request.orders:
        if order["Entity"] not in parties:
            continue
        if order["Kind"] == "Hunt":
            hunts[order["Entity"]] = "NamedOnly"
        if order["Kind"] in ("NoOp", "Move"):
            hunts[order["Entity"]] = "Opportunistic" if i % len(PROFILES) >= 6 else "Abstain"
    return dict(orders=request.orders, plans=request.plans, hunts=hunts)


def proposals(v, seed, t, owner, *, prior=None):
    """Diverse fixed proposal priors. No fitted policy or oracle assistance."""
    g = pack([v], Registry.fit([v]))
    seen = set()
    requests = []
    for i in range(len(PROFILES)):
        body, _ = draw(v, g, seed, t, owner, i, prior=prior)
        canonical = json.dumps(body, sort_keys=True, allow_nan=False)
        if canonical not in seen:
            seen.add(canonical)
            requests.append(body)
    return requests


def collect(probe, out, seed, shape, ages, limit):
    start = time.time()
    cmd = [
        "dotnet",
        str(probe),
        "--landscape",
        str(seed),
        shape,
        ",".join(map(str, ages)),
        str(limit),
    ]
    with (
        gzip.open(out, "xt", compresslevel=2) as file,
        subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc,
    ):
        try:
            for line in proc.stdout:
                row = json.loads(line)
                plans = proposals(Observation.decode(row["view"]), seed, row["t"], row["owner"])
                print(
                    json.dumps(plans, allow_nan=False, separators=(",", ":")),
                    file=proc.stdin,
                    flush=True,
                )
                answer = proc.stdout.readline()
                if not answer:
                    raise RuntimeError(f"no native response at {row['t']} {row['owner']}")
                result = json.loads(answer)
                if len(result["labels"]) != len(plans):
                    raise ValueError("missing native branch")
                file.write(
                    json.dumps(
                        dict(**row, requests=plans, **result),
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
                file.flush()
                print(row["t"], row["owner"], len(plans), round(time.time() - start, 2), flush=True)
            if proc.wait() != 0:
                raise RuntimeError("native search terminated early")
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int, choices=(73, 79, 83))
    parser.add_argument("shape", choices=SHAPES)
    parser.add_argument("--ages", nargs="+", type=int, default=AGES)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(1)
    collect(args.probe, args.out, args.seed, args.shape, args.ages, args.limit)
