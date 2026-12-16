"""Cross changing-supplier exposure and typed public receipts with fixed budgets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_predict as predict
from . import transition_supplier_data as data

sup, f, t, d, c = data.sup, data.f, data.t, data.d, data.c
CONDITIONS = {
    k + "-" + v: (k == "mixed", v == "typed")
    for k in ("steady", "mixed")
    for v in ("pooled", "typed")
}


def tag(condition):
    if condition not in CONDITIONS:
        raise ValueError("unknown supplier study")
    return "supplier-" + condition


def runs():
    return [x for x in predict.runs(False) if x.curriculum == "varied" and x.variant == "full"]


def pair_index(config, mixed):
    # For each fitting town, the two mixed histories adjacent in the grid have
    # the same latest price, one with a switch and the other with a steady prior.
    base = np.arange(len(config)).reshape(-1, 4)
    np.testing.assert_equal(
        config[base], np.broadcast_to(list(sup.schedules(False)), (*base.shape, 4))
    )
    return base[:, [0, 2, 3, 1] if mixed else [0, 3]].flatten()


def edges(b, i):
    seq = b["offset"]
    return [f.m.local_edges(b["edges"][seq[j] : seq[j + 1]]) for j in i]


class Panel(f.Panel):
    def __init__(self, out, condition):
        super().__init__(out, False, False)
        mixed, visible = CONDITIONS[condition]
        self.original = self.sha
        self.reference = t.standardizer(self.deltas())
        extra, checksum = data.load(out, self)
        b = self.data
        maps = extra["map_index"]
        menu = super().slots("varied")
        j = pair_index(extra["config"], mixed)
        self.map_count = len(maps)
        self.schedules = extra["config"][j]
        self.names = sup.FIT
        self.n = len(maps) + len(j)
        self.town = np.arange(self.n) >= self.map_count
        self.edges = [self.edges[i] for i in maps] + edges(extra, j)
        self.data = {
            k: np.concatenate((b[k][maps][:, menu], extra[k][j]))
            for k in ("request", "hashes", "y", "years")
        }
        for k in ("state", "scheduled", "key", "owner", "opening"):
            self.data[k] = np.concatenate(
                (b[k][maps], extra["initial" if k == "opening" else k][j])
            )
        if visible:
            receipt = np.concatenate((extra["map_receipts"], extra["receipts"][j]))
            self.data["state"] = sup.typed(self.data["state"], receipt)
        self.units = t.units(self.data["opening"], self.data["scheduled"], self.horizons, False)
        self.sha = sup.w.pc.signature(
            [self.original, checksum, tag(condition), "buyer-v1", j.tolist()]
        )
        if any(not key.startswith(("73-", "79-")) for key in self.data["key"]):
            raise ValueError("non-fit example")
        if self.town.sum() != (288 if mixed else 144):
            raise ValueError("wrong coverage")

    def samples(self, seed):
        idx = super().samples(seed)
        # Verify both conditions use the same town, current terms and map draws at each update.
        town_index = idx[:, -4:] - self.map_count
        rng = np.random.default_rng(seed)
        expected = rng.choice(self.map_count, size=(f.STEPS, f.BATCH - 4))
        pairs = rng.choice(144, size=(f.STEPS, 4))
        np.testing.assert_equal(expected, idx[:, :-4])
        np.testing.assert_equal(pairs % 2, self.schedules[town_index, 2])
        np.testing.assert_equal(pairs // 2, town_index // (self.town.sum() // 72))
        return idx

    def supervision(self, curriculum):
        if curriculum != "varied":
            raise ValueError("frozen varied programs only")
        return (self.deltas() / self.reference).astype(np.float32), self.reference


def train(path, out, chosen, part, parts):
    for condition in chosen:
        panel = Panel(out, condition)
        for seed in f.SEEDS:
            panel.samples(seed)
        for run in runs()[part::parts]:
            fit = f.fit if run.kind in f.m.ARCHES else predict.ctl.fit
            fit(panel, path / "fits" / tag(condition), run)
        del panel


def predict_batch(net, state, orders, links):
    result = []
    for i in range(0, len(state), 8):
        q = slice(i, i + 8)
        x = f.m.assemble(state[q], orders[q])
        result.append(net.score(x, links[q]))
    return np.concatenate(result)


def town_forecasts(model, state, b, links):
    # Recompute the reference displacement for the three exact schedules separately.
    values = np.concatenate(
        [predict_batch(model, state, b["request"][:, k], links) for k in (data.BASE, data.FIXED)],
        axis=1,
    )
    reverse = np.flatnonzero(b["config"][:, 3])
    if len(reverse) != 144:
        raise ValueError("hidden supplier pair count")
    np.testing.assert_equal(b["key"][reverse], b["key"][reverse - 1])
    np.testing.assert_equal(b["config"][reverse, :3], b["config"][reverse - 1, :3])
    for a in (state, b["request"], b["hashes"]):
        np.testing.assert_equal(a[reverse], a[reverse - 1])
    for i in reverse:
        np.testing.assert_equal(links[i].endpoints, links[i - 1].endpoints)
    np.testing.assert_allclose(values[reverse], values[reverse - 1], atol=1e-5, rtol=1e-5)
    values[reverse] = values[reverse - 1]
    return values


def evaluate(path, out, chosen, part, parts):
    maps = f.Panel(out, False, True)
    b, sha = data.load(out, maps)
    i = b["map_index"]
    links = edges(b, range(len(b["key"])))
    map_edges = [maps.edges[h] for h in i]
    for condition in chosen:
        train_panel = Panel(out, condition)
        _, visible = CONDITIONS[condition]
        folder = path / "predictions" / tag(condition)
        folder.mkdir(parents=True, exist_ok=True)
        states = b["state"]
        map_state = maps.data["state"][i]
        if visible:
            states = sup.typed(states, b["receipts"])
            map_state = sup.typed(map_state, b["map_receipts"])
        for run in runs()[part::parts]:
            model = predict.Frozen(path / "fits" / tag(condition), run, train_panel.sha)
            np.testing.assert_equal(model.scale, train_panel.reference)
            z = town_forecasts(model, states, b, links)
            z0 = predict_batch(model, map_state, maps.data["request"][i], map_edges)
            if not np.isfinite(z).all() or not np.isfinite(z0).all():
                raise ValueError("nonfinite forecast")
            np.savez(
                folder / (run.name + ".npz"),
                inspection=sha,
                fit=model.meta["sha256"],
                towns=z,
                maps=z0,
            )
            print(condition, run.name, flush=True)
        del train_panel


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    a.add_argument("--mode", required=True, choices=("train", "predict"))
    a.add_argument("--condition", choices=tuple(CONDITIONS), nargs="+", default=list(CONDITIONS))
    a.add_argument("--part", type=int, default=0)
    a.add_argument("--parts", type=int, default=1)
    args = a.parse_args()
    if not 0 <= args.part < args.parts:
        a.error("invalid partition")
    f.setup()
    method = train if args.mode == "train" else evaluate
    method(args.path, args.out, args.condition, args.part, args.parts)
