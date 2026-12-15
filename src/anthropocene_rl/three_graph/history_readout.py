"""Linear diagnostics on frozen encodings of market and food states."""

import argparse
import json
from pathlib import Path

import torch

from .history_probe import TEST, TRAIN, Forecast, Registry, avg, batch, read, targets


def differences(rows):
    production = targets(rows)[..., 3:].sum(-1).mean(2)
    return production - production[:, :1]


def linear(x, y, test):
    train = x.double()
    mean = train.mean(0)
    sd = train.std(0).clamp_min(1e-6)
    norm = (train - mean) / sd
    center = y.double().mean(0)
    coef = torch.linalg.solve(
        norm.T @ norm + 0.1 * torch.eye(norm.shape[1]), norm.T @ (y.double() - center)
    )
    return ((test.double() - mean) / sd @ coef + center).float()


def summarize(rows, predictions):
    y = differences(rows)
    out = {}
    for name, raw in predictions.items():
        p = torch.tensor(raw)
        choice = p.argmax(1)
        out[name] = dict(
            accuracy=avg(choice == y.argmax(1)),
            foregone=avg(y.amax(1) - y.gather(1, choice[:, None]).squeeze(1)),
            error=avg((p[:, 1:] - y[:, 1:]).abs()),
        )
    return out


@torch.no_grad()
def extract(m, batches):
    before, after = [], []

    def capture(module, args, result):
        before.append(args[0])
        after.append(result)

    hook = m.state.register_forward_hook(capture)
    try:
        for b in batches:
            m(b)
    finally:
        hook.remove()
    return {"features": torch.cat(before), "state": torch.cat(after)}


def run(path, out):
    train = [r for seed in TRAIN for r in read(path, seed)]
    held = read(path, TEST)
    reg = Registry.fit(r["view"] for r in train)
    all_rows = [*train, *held]
    batches = [batch(all_rows[i : i + 16], reg) for i in range(0, len(all_rows), 16)]
    y = differences(train)

    def predict(x):
        return linear(x[: len(train)], y, x[len(train) :]).tolist()

    predictions = {"public": predict(torch.cat([b[3] for b in batches]))}
    for name in ("history", "food"):
        saved = torch.load(path / f"{name}.pt", weights_only=True)
        if saved["names"] != reg.names:
            raise ValueError("different registry")
        for arm, state in saved["states"].items():
            m = Forecast(arm.split("_")[0], reg, saved["width"])
            m.load_state_dict(state)
            for stage, x in extract(m.eval(), batches).items():
                predictions[f"{arm}_{stage}"] = predict(x)
    out.mkdir(exist_ok=True, parents=True)
    stats = summarize(held, predictions)
    with (out / "history-readout.json").open("x") as f:
        json.dump(dict(summary=stats, predictions=predictions), f, allow_nan=False)
        f.write("\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=Path("evidence/three-graph-elder"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.path, args.out)
