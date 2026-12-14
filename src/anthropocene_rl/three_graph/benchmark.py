"""CPU inference microbenchmark on repeated public frames. No stepping or optimization."""

import argparse
import json
import time

import torch

from anthropocene_rl.decision_interface import DecisionClient

from .graph import Registry, pack
from .model import Elder


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(11)
    with DecisionClient(["dotnet", args.host]) as client:
        v = client.observe(client.reset(11, "fixture"), 0)
    registry = Registry.fit([v])
    actor = Elder(registry).eval()
    print(
        json.dumps(
            {
                "nodes": len(v.entities),
                "directed_native_edges": len(v.edges),
                "candidates": len(v.candidates),
                "parameters": sum(p.numel() for p in actor.parameters()),
            }
        )
    )
    for n in (32, 100, 600, 1000):
        packing = inference = 0.0
        for start in range(0, n, 32):
            count = min(32, n - start)
            before = time.perf_counter()
            batch = pack([v] * count, registry)
            packed = time.perf_counter()
            context = actor.observe(batch)
            actor.scores(batch, context, torch.full((count, 2), 0.5))
            end = time.perf_counter()
            packing += packed - before
            inference += end - packed
        if n > 32:
            print(
                json.dumps(
                    {"copies": n, "pack_seconds": packing, "encode_score_seconds": inference}
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
