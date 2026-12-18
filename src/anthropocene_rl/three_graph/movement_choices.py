"""Bind realized outcomes to conditional menus, ties and independently selected programs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import movement_probe as p
from . import score_precision as precision

data, d = p.data, p.d
r = p.r
KEY = "movement-returns"
Q = len(p.FIELDS)
NAMES = (*p.BASES, *(f"{practice}/{view}/{a}" for practice, view in p.CELLS for a in p.names()))
POLICY = np.array(["_policy_" in k for k in NAMES])
SIGN = np.array([1, 1, 1, 1, 1, -1])
SUBSETS = {
    "home": {"move": "Move", "dispatch": "Dispatch"},
    "party": {"fish": "Fish", "hunt": "Hunt", "travel": "Move"},
}
SAME = ("time", "owner", "panel", "population", "native", "stream", "fields", "source")
DISTINCT = ("truth", "rule", "digest", "sizes", "original")


class Case(NamedTuple):
    task: str
    opening: int
    subject: str
    rows: np.ndarray


def menus(item, n, old):
    if not item:
        if n != old:
            raise ValueError("unexplained additions")
        return
    stay = item["stay"]
    if not (
        0 <= stay < n and item["control"] == 0 and old + item["submitted"] - item["overlap"] == n
    ):
        raise ValueError("invalid intervention accounting")
    if not item["groups"]:
        raise ValueError("missing home")
    seen = set()
    who = set()
    for j, group in enumerate(item["groups"]):
        subject = group["subject"]
        main = "party" if j else "home"
        if subject in who or not subject.startswith("party:" if j else "settlement:"):
            raise ValueError("wrong decision subject")
        who.add(subject)
        rows = group["rows"]
        ids = np.array([x["index"] for x in rows], dtype=int)
        if (
            not len(ids)
            or len(set(ids)) != len(ids)
            or min(ids) < 0
            or max(ids) >= n
            or stay not in ids
            or (seen.intersection(ids) - {stay})
            or any(x["kind"] not in data.m.ORDINARY for x in rows)
        ):
            raise ValueError("unbound mobile option")
        fixed = rows[ids.tolist().index(stay)]
        if fixed["kind"] != ("Economy" if not j and item["economy"] else "NoOp") or fixed[
            "mode"
        ] != ("Abstain" if j else None):
            raise ValueError("inconsistent stationary comparison")
        seen.update(ids)
        yield main, subject, ids
        for name, kind in SUBSETS[main].items():
            # The ordinary party Move also offers an incidental hunting mode.
            # Hold that choice stationary when asking about the destination.
            chosen = [
                x["index"]
                for x in rows
                if x["kind"] == kind and (name != "travel" or x["mode"] == "Abstain")
            ]
            if len(chosen) > 1:
                yield name, subject, np.array(chosen)
    if not set(range(old, n)) <= seen or len(seen | {0}) != item["submitted"]:
        raise ValueError("incomplete mobile menu")


def cases(raw):
    cursor = 0
    for key in p.SPLITS:
        for j, (total, old) in enumerate(
            zip(raw[key + "_sizes"], raw[key + "_original"], strict=True)
        ):
            if not 1 <= old <= total:
                raise ValueError("empty comparison")
            if key == "held":
                for task, subject, ids in menus(json.loads(raw["groups"][j]), total, old):
                    yield Case(task, j, subject, ids + cursor)
            elif total - old > 1:
                raise ValueError("multiple extra references")
            yield Case("original" if key == "held" else "wide", j, "", np.arange(old) + cursor)
            cursor += total


def base(tests):
    first, other = tests["held"], tests["wide"]
    if any(not np.array_equal(first[k], other[k]) for k in SAME):
        raise ValueError("inconsistent opening")
    return dict(
        **{k: first[k] for k in (*SAME, "groups")},
        **{key + "_" + k: test[k] for key, test in tests.items() for k in DISTINCT},
        names=np.array(NAMES),
        questions=np.array(p.FIELDS),
    )


def inventory(raw):
    totals = dict(
        openings=len(raw["sizes"]),
        original=int(raw["original"].sum()),
        total=int(raw["sizes"].sum()),
        families={},
        offered={},
        economy=0,
        unserved=0,
        overlap=0,
        submitted=0,
        wire=0,
        reordered=0,
    )
    for blob, n, a in zip(raw["groups"], raw["sizes"], raw["original"], strict=True):
        item = json.loads(blob)
        for key, _, ids in menus(item, n, a):
            totals["families"][key] = totals["families"].get(key, 0) + 1
            totals["offered"][key] = totals["offered"].get(key, 0) + len(ids)
        if item:
            totals["overlap"] += item["overlap"]
            totals["submitted"] += item["submitted"]
            totals["wire"] += item["wire"]
            totals["reordered"] += item["reordered"]
            totals["economy" if item["economy"] else "unserved"] += 1
    return totals


def stack(path, key, test):
    methods = [np.zeros((1, len(test["digest"]), Q)), p.reference(test["rule"])[None]]
    classes = []
    for a, b in p.CELLS:
        scores = data.read(p.folder(path, a, b), key)
        if (
            tuple(scores["names"]) != p.names()
            or tuple(scores["fields"]) != p.FIELDS
            or scores["score"].shape != (len(p.names()), len(test["digest"]), Q)
            or not np.array_equal(scores["digest"], test["digest"])
        ):
            raise ValueError("misaligned scores")
        methods.append(scores["score"])
        classes.append(scores["classes"])
    return np.concatenate(methods), np.vstack(classes)


def summarize(scores, truth):
    if (
        scores.shape != (len(NAMES), len(truth), Q)
        or not np.isfinite(scores).all()
        or not len(truth)
    ):
        raise ValueError("invalid predictions")
    utility = scores * SIGN
    opt = utility == utility.max(1, keepdims=True)
    z = scores[POLICY, :, :4]
    prob = np.exp(z - z.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    expected = (prob * truth[None, :, :4]).sum(1)
    errors = scores[~POLICY] - truth[None]
    mae = np.abs(errors - errors.mean(1, keepdims=True)).mean(1)
    return opt, expected, mae


def control_classes(test):
    # The state is fixed within each opening. Controls can also see the
    # explicit ledger and forecasts even if their role strata ignore them.
    return np.stack(
        [
            p.partitions(r.covariates(data.inputs(test, view), "preview").x, test["sizes"])
            for view in data.VIEWS
        ]
    )


def layout(raw):
    sizes = np.concatenate([raw[k + "_sizes"] for k in p.SPLITS])
    neural = dict(zip(np.array(NAMES)[POLICY], raw["classes"], strict=True))
    controls = {
        f"{practice}/{view}/{tag}": raw["control_classes"][data.VIEWS.index(view)]
        for practice, view in p.CELLS
        for tag in p.SIMPLE
    }
    return sizes, precision.identities(NAMES, sizes, neural, controls)


def attach(raw, scores):
    truth = np.vstack([raw[key + "_truth"][:, p.INDEX] for key in p.SPLITS])
    if scores.shape != (len(NAMES), len(truth), Q) or not np.isfinite(scores).all():
        raise ValueError("invalid scoring dimensions")
    masks, expectations, errors = [], [], []
    for case in cases(raw):
        top, e, mae = summarize(scores[:, case.rows], truth[case.rows])
        masks.append(top)
        expectations.append(e)
        errors.append(mae)
    return dict(
        **raw,
        top=np.packbits(np.concatenate(masks, axis=1), axis=1),
        expected=np.stack(expectations),
        mae=np.stack(errors).astype(np.float32),
    )


def publish(path, out):
    tests = {key: data.read(path, key) for key in p.SPLITS}
    fit = data.read(path, "fit")
    for key, raw in [("fit", fit), *tests.items()]:
        data.verify(raw, key != "fit")
    for key, held in (("fit", False), ("held", True)):
        source = fit if key == "fit" else tests[key]
        original = data.prior(path, held)
        idx = np.concatenate(
            [
                s + np.arange(n)
                for s, n in zip(
                    source["sizes"].cumsum() - source["sizes"], source["original"], strict=True
                )
            ]
        )
        if (
            not np.array_equal(original["sizes"], source["original"])
            or any(not np.array_equal(source[k][idx], original[k]) for k in data.PROGRAM)
            or any(not np.array_equal(source[k], original[k]) for k in data.ROOT if k != "sizes")
        ):
            raise ValueError("original program no longer comparable")
    facts = {k: inventory(x) for k, x in (("fit", fit), ("held", tests["held"]))}
    details = {}
    for a, b in p.CELLS:
        root = p.folder(path, a, b)
        record = json.loads((root / "fit.json").read_text())
        if (
            record["streams"] != list(p.p.SEEDS)
            or record["practice"] != a
            or record["features"] != b
            or record["count"] != facts["fit"]["original" if a == "same" else "total"]
            or record["encoders"] != fit["source"].tolist()
            or record["openings"] != 640
            or len(record["methods"]) != 6
        ):
            raise ValueError("changed pretraining")
        if any(
            z["sha256"] != r.checksum(root / (name + ".pt"))
            for name, z in record["methods"].items()
        ):
            raise ValueError("mismatched frozen adapter")
        details[a + "/" + b] = record
    blocks, classes = zip(*(stack(path, k, v) for k, v in tests.items()), strict=True)
    scores = np.concatenate(blocks, axis=1)
    hashes = {
        str(f.relative_to(path)): r.checksum(f)
        for f in [
            *(path / (k + ".npz") for k in ("fit", "held", "wide", "old-fit", "old-held")),
            *(p.folder(path, a, b) / (key + ".npz") for a, b in p.CELLS for key in p.SPLITS),
        ]
    }
    info = dict(coverage=facts, models=details, source=hashes)
    source = dict(
        **base(tests),
        classes=np.hstack(classes),
        control_classes=np.hstack([control_classes(tests[k]) for k in p.SPLITS]),
    )
    sizes, groups = layout(source)
    raw = precision.paired(scores, groups, sizes, lambda z: attach(source, z))
    data.save(
        out, KEY, dict(**raw, manifest=np.array(json.dumps(info, allow_nan=False, sort_keys=True)))
    )
    print(facts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=r.r.OUTPUT)
    args = parser.parse_args()
    publish(args.path, args.out)
