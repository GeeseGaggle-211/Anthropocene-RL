"""Isolate the readout on the existing paired supplier and workforce panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import history_probe as lab

# Physical reference units. All contrasts are at a fixed decision and horizon.
UNITS = (20, 25, 16)
FOOD = 30


def contrasts(y):
    """Local production relative to farming, exchange relative to no bid."""
    food = y[..., 3:].sum(-1)
    trade = y[..., :3]
    return food - food[..., :1, :], trade - trade[..., :1, :]


class Margins(nn.Module):
    def __init__(self):
        super().__init__()
        self.meals = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 2 * 6))
        self.exchange = nn.Sequential(nn.Linear(53, 64), nn.GELU(), nn.Linear(64, 3 * 5 * 3))

    def forward(self, z, history):
        n, m, _ = history.shape
        # This controlled diagnostic asks whether the state *alone* encodes the
        # production contrast. The price contrasts also receive offer history.
        food = self.meals(z).reshape(n, 1, 2, 6).expand(-1, m, -1, -1)
        x = torch.cat((z[:, None].expand(-1, m, -1), history), -1)
        trade = self.exchange(x).reshape(n, m, 3, 5, 3)
        return (
            torch.cat((torch.zeros_like(food[:, :, :1]), food), 2) * FOOD,
            torch.cat((torch.zeros_like(trade[..., :1, :]), trade), 3) * z.new_tensor(UNITS),
        )


def cost_loss(deltas, y):
    food, trade = deltas
    f, t = contrasts(y[:, None])
    return ((food - f) / FOOD).square().mean() + ((trade - t) / y.new_tensor(UNITS)).square().mean()


def fit(path, work):
    rows = [r for seed in lab.TRAIN for r in lab.read(path, seed)]
    reg = lab.Registry.fit(r["view"] for r in rows)
    gen = torch.Generator().manual_seed(73)
    chunks = []
    for group in torch.randperm(len(rows), generator=gen).split(16):
        block = [rows[j] for j in group]
        b = lab.batch(block, reg)
        chunks.append(((*b[:-1], b[-1][:, :4]), lab.targets(block)))
    order = [i for _ in range(8) for i in torch.randperm(len(chunks), generator=gen).tolist()]
    width = chunks[0][0][3].size(1)
    saved = torch.load(path / "history.pt", weights_only=True)
    if saved["names"] != reg.names or saved["width"] != width:
        raise ValueError("original registry changed")
    work.mkdir(exist_ok=True, parents=True)
    for treatment in ("detached", "joint"):
        for seed in lab.TRAIN:
            for arm in lab.ARMS:
                torch.manual_seed(seed)
                m = lab.Forecast(arm, reg, width)
                margins = Margins()
                opt = torch.optim.AdamW([*m.parameters(), *margins.parameters()], lr=0.003)
                for i in order:
                    b, y = chunks[i]
                    z = m.encode(b)
                    shared = lab.objective(m.decode(z, b[-1]), y)
                    other = cost_loss(
                        margins(z.detach() if treatment == "detached" else z, b[-1]), y
                    )
                    opt.zero_grad(set_to_none=True)
                    (shared + other).backward()
                    for module in (m, margins):
                        nn.utils.clip_grad_norm_(module.parameters(), 1, error_if_nonfinite=True)
                    opt.step()
                if treatment == "detached":
                    old = saved["states"][f"{arm}_{seed}"]
                    if any(not torch.equal(tensor, old[k]) for k, tensor in m.state_dict().items()):
                        raise ValueError("shared forecast changed under detached readout")
                name = f"{arm}_{treatment}_{seed}"
                with (work / f"{name}.pt").open("xb") as f:
                    torch.save(dict(shared=m.state_dict(), margins=margins.state_dict()), f)
                print(name, flush=True)


def score(truth, food, trade):
    f, t = contrasts(truth)
    chosen = f.gather(1, food.argmax(1, keepdim=True)).squeeze(1)
    d = f.amax(1) - chosen
    return {
        "food_correct": lab.avg(d <= 1e-5),
        "food_gap": lab.avg(d),
        "food_contrast_mae": lab.avg((food[:, 1:] - f[:, 1:]).abs()),
        "trade_gap": lab.avg(lab.regret(t, trade)),
        "novel_charge_gap": lab.avg(lab.regret(t, trade, lab.HELD)),
        "import_contrast_mae": lab.avg((trade[..., 1:, 0] - t[..., 1:, 0]).abs()),
    }


def summary(truth, predictions):
    return {
        name: {
            mode: score(truth, f, t)
            for mode, f, t in zip(lab.MODES, food.unbind(1), trade.unbind(1), strict=True)
        }
        for name, (food, trade) in predictions.items()
    }


@torch.no_grad()
def evaluate(path, work, out):
    rows = lab.read(path, lab.TEST)
    predictions = {k: contrasts(p) for k, p in lab.predict(path, rows).items()}
    saved = torch.load(path / "history.pt", weights_only=True)
    reg = lab.Registry(saved["names"])
    batches = [lab.batch(rows[i : i + 16], reg) for i in range(0, len(rows), 16)]
    for arm in lab.ARMS:
        for treatment in ("detached", "joint"):
            for seed in lab.TRAIN:
                name = f"{arm}_{treatment}_{seed}"
                state = torch.load(work / f"{name}.pt", weights_only=True)
                m = lab.Forecast(arm, reg, saved["width"]).eval()
                margins = Margins().eval()
                m.load_state_dict(state["shared"])
                margins.load_state_dict(state["margins"])
                encoded = [(m.encode(b), b[-1]) for b in batches]
                if treatment == "joint":
                    p = torch.cat([m.decode(*pair) for pair in encoded]) * torch.tensor(lab.SCALE)
                    predictions[f"{arm}_aux_{seed}"] = contrasts(p)
                pairs = [margins(*pair) for pair in encoded]
                predictions[name] = tuple(torch.cat(v) for v in zip(*pairs, strict=True))
    for pair in predictions.values():
        for p in pair:
            if not torch.isfinite(p).all() or not torch.allclose(
                p[::6, :3], p[3::6, :3], atol=1e-5, rtol=1e-5
            ):
                raise ValueError("publicly identical decision produced conflicting predictions")
    out.mkdir(exist_ok=True, parents=True)
    report = summary(lab.targets(rows), predictions)
    with (out / "opportunity-readout.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    # Earlier profiled forecasts are already recorded in history.npz.
    with (out / "opportunity-readout.npz").open("xb") as f:
        np.savez_compressed(
            f,
            **{
                f"{name}_{field}": x.numpy()
                for name, pair in predictions.items()
                if any(t in name for t in ("detached", "joint", "aux"))
                for field, x in zip(("food", "trade"), pair, strict=True)
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("history", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path, default=Path("evidence/three-graph-elder"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.stage == "fit":
        fit(args.history, args.work)
    else:
        evaluate(args.history, args.work, args.out)
