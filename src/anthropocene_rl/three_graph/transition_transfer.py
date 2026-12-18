"""Score the unmodified earlier preview menus with current one-decision population models."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import preview_data as previous
from . import transition_predict as predict

f = predict.f
d = f.data
c = d.c
m = f.m
r = f.r


def materialize(path, out):
    source = path.parent / "reviewed"
    file = out.parent / "preview.npz"
    with np.load(file, allow_pickle=False) as archive:
        panel = {
            k: archive[k]
            for k in (
                "raw",
                "sizes",
                "owner",
                "population",
                "truth",
                "native",
                "time",
                "panel",
                "slots",
                "menu",
                "old",
                "fields",
            )
        }
    order = previous.q.crews.HELD
    if [previous.checksum(previous.q.crews.filename(source, *key)) for key in order] != panel[
        "raw"
    ].tolist():
        raise ValueError("different prior collection")
    states = []
    edges = []
    requests = []
    offset = 0
    pop = list(panel["fields"]).index("first_people")
    for seed, shape in order:
        for view, data, world in previous.panel(source, seed, shape):
            j = len(states)
            programs = data["requests"]
            n = len(programs)
            actor = r.Public(view)
            if (data["owner"], data["t"], actor.people, n, world, data["old"]) != tuple(
                panel[k][j] for k in ("owner", "time", "population", "sizes", "panel", "old")
            ):
                raise ValueError("different decision")
            np.testing.assert_equal(panel["slots"][j], [data["slots"][k] for k in panel["menu"]])
            y = [z["firstPeople"] / z["initial"] for z in data["labels"]]
            np.testing.assert_allclose(
                panel["truth"][offset : offset + n, pop], y, rtol=2e-7, atol=1e-8
            )
            np.testing.assert_allclose(
                panel["native"][j, pop], data["native"]["firstPeople"] / data["native"]["initial"]
            )
            raw, links = actor.encode(programs, data["outlook"])
            states.append(raw[0, :, : r.STATIC])
            requests.append(raw[:, :, r.STATIC :])
            edges.append(links)
            offset += n
            if j % 50 == 0:
                print(j, world, n, flush=True)
    if offset != len(panel["truth"]) or len(states) != 384:
        raise ValueError("incomplete prior decisions")
    np.savez_compressed(
        out / "prior-inputs.npz",
        state=np.stack(states),
        request=np.concatenate(requests),
        edges=np.concatenate(edges),
        offset=np.cumsum([0] + [len(k) for k in edges]),
        prior=np.array(d.digest(file)),
    )


def inputs(panel, raw):
    reference = panel["slots"][:, list(panel["menu"]).index("keep-3")]
    by_size = defaultdict(list)
    start = np.cumsum(np.r_[0, panel["sizes"][:-1]])
    for j, n in enumerate(panel["sizes"]):
        by_size[n].append(j)
    for n, rows in sorted(by_size.items()):
        batch = max(1, 112 // n)
        for ix in range(0, len(rows), batch):
            select = rows[ix : ix + batch]
            coord = np.stack([np.roll(np.arange(n), -reference[j]) + start[j] for j in select])
            if not np.array_equal(coord[:, 0], start[select] + reference[select]):
                raise ValueError("wrong reference")
            x = m.assemble(raw["state"][select], raw["request"][coord])
            links = [
                m.local_edges(raw["edges"][raw["offset"][j] : raw["offset"][j + 1]]) for j in select
            ]
            yield x, links, coord


def transfer(path, out, part, parts):
    name = out.parent / "preview.npz"
    holder = out / "prior-inputs.npz"
    with np.load(name, allow_pickle=False) as source:
        panel = {k: source[k] for k in ("slots", "menu", "sizes")}
    with np.load(holder, allow_pickle=False) as source:
        raw = dict(source)
    if str(raw["prior"]) != d.digest(name):
        raise ValueError("wrong input snapshot")
    fit = c.read(out / "decision-fit.json.gz")["sha256"]
    directory = path / "predictions" / "prior"
    directory.mkdir(parents=True, exist_ok=True)
    scheduled = [j for j in predict.runs(False) if j.variant == "full"]
    stream = list(inputs(panel, raw))
    for run in scheduled[part::parts]:
        model = predict.Frozen(path / "fits" / "decision", run, fit)
        scores = np.full(int(panel["sizes"].sum()), np.nan, dtype=np.float32)
        for x, edges, ix in stream:
            scores[ix] = model.score(x, edges)[:, :, 0, f.t.INDEX["people"]]
        if not np.isfinite(scores).all():
            raise ValueError("unscored action")
        np.savez(
            directory / (run.name + ".npz"),
            values=scores,
            actor=model.meta["sha256"],
            data=d.digest(holder),
        )
        print(run.name, flush=True)


def rank(y, scores, native):
    rows = np.flatnonzero(scores == scores.max())
    value = float(y[rows].mean())
    return [
        value,
        float(np.max(y)) - value,
        float(value - native),
        len(rows),
        np.mean(y[rows] == np.max(y)),
    ]


def summarize(path, out):
    original = out.parent / "preview.npz"
    with np.load(out / "prior-inputs.npz", allow_pickle=False) as inputs:
        if str(inputs["prior"]) != d.digest(original):
            raise ValueError("prior transfer archive changed")
    with np.load(original, allow_pickle=False) as archive:
        raw = dict(archive)
    j = list(raw["fields"]).index("first_people")
    extra = raw["slots"][:, list(raw["menu"]).index("keep-3")] >= raw["old"]
    prefix = "decision"
    metadata = c.read(out / (prefix + "-scores.json.gz"))["metadata"]
    input_hash = d.digest(out / "prior-inputs.npz")
    new = {}
    for run in predict.runs(False):
        if run.variant != "full":
            continue
        with np.load(
            path / "predictions" / "prior" / (run.name + ".npz"), allow_pickle=False
        ) as archive:
            if archive["actor"] != metadata[run.name]["sha256"] or archive["data"] != input_hash:
                raise ValueError("unverified transfer")
            new[run.name] = archive["values"]
    for run in predict.paired(False):
        a, b = [new[f.Run(k, run.curriculum, run.seed).name] for k in ("graph", "transformer")]
        new[run.name] = (a + b) / 2
    all_scores = {
        **new,
        **{
            "earlier/" + name: score[:, 0]
            for name, score in zip(raw["names"], raw["score"], strict=True)
            if "_linked_" in name or name == "uniform"
        },
    }
    tables = {}
    for menu in ("original", "extended"):
        groups = defaultdict(lambda: defaultdict(list))
        start = 0
        for i, size in enumerate(raw["sizes"]):
            n = size if menu == "extended" else raw["old"][i]
            where = slice(start, start + n)
            y = raw["truth"][where, j]
            native = raw["native"][i, j]
            categories = ("pooled", "maps" if raw["panel"][i] in c.visits.SHAPES else "towns")
            for label in categories:
                for key, scores in all_scores.items():
                    groups[label][key].append(rank(y, scores[where], native))
                groups[label]["oracle"].append(rank(y, y, native))
                groups[label]["native"].append(
                    [native, np.max(y) - native, 0, 1, float(native >= np.max(y))]
                )
            start += size
        tables[menu] = {
            group: {tag: np.mean(vals, axis=0).tolist() for tag, vals in table.items()}
            for group, table in groups.items()
        }
    save = out / "prior-forecasts.npz"
    np.savez_compressed(save, **new)
    c.dump(
        out / "prior-scores.json.gz",
        dict(
            inputs=input_hash,
            forecasts=d.digest(save),
            prior=d.digest(original),
            referenceOutsideOriginal=int(extra.sum()),
            fields=["peoplePerInitial", "regret", "minusNative", "tiedMaxima", "optimalShare"],
            results=tables,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--mode", choices=("extract", "predict", "score"), required=True)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("invalid shard")
    f.setup()
    if args.mode == "extract":
        materialize(args.path, args.out)
    elif args.mode == "predict":
        transfer(args.path, args.out, args.part, args.parts)
    else:
        summarize(args.path, args.out)
