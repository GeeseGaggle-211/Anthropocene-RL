"""Audit paired supplier histories, preserving actual jobs, public signals and exchange costs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import supplier_recall as recall
from . import supplier_visibility as v

q = v.q
s = q.s
m = s.m
r = s.r
T = s.STEPS
KINDS = ("receipts", "quiet")


def signature(item):
    data = json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def actions(wire):
    """Reconstruct public semantic tokens rather than comparing local addresses."""
    addresses = wire["view"]["Candidates"]
    jobs, terms = [], []
    for branch in wire["branches"]:
        work, quote = [], []
        for row in branch["tokens"]:
            if not 0 <= row["address"] < len(addresses):
                raise ValueError("invalid quote address")
            a = addresses[row["address"]]
            key = (a["Subject"], a["Family"], a["Target"], a["Route"], row["x"])
            (quote if a["Family"] == "value" else work).append(key)
        if len(quote) != 2 or not quote[0][2].endswith("/Wood") or len(quote[0][-1]) != 2:
            raise ValueError("different settlement terms")
        jobs.append(signature(work))
        terms.append(quote)
    if len(jobs) != 24 or any(
        jobs[k] != jobs[3 * (k // 3)] or terms[k] != terms[k % 3] for k in range(24)
    ):
        raise ValueError("unpaired work and quotes")
    closed, low, high = [a[0][-1] for a in terms[:3]]
    price = [a[1][-1][0] for a in terms[:3]]
    if (
        closed != [0, 0]
        or low != high
        or low[0] != 1
        or low[1] < 0
        or price[0] != 0
        or not 0.20 <= price[1] <= 0.35
        or not 3.2 <= price[2] <= 4.1
    ):
        raise ValueError("different price schedule")
    return np.array(jobs[::3]), signature(terms[:3]), np.array(price), low[1]


def audit(source, raw):
    shape = raw["action"].shape
    jobs = np.empty((*shape, 8), "U64")
    terms = np.empty(shape, "U64")
    reserve = np.empty(shape)
    current = np.empty(shape, "U64")
    tools = np.empty(shape)
    with gzip.open(source) as stream:
        for i in range(shape[0]):
            for t in range(T):
                for side in (0, 1):
                    row = json.loads(next(stream))
                    wire, y = row["input"], row["labels"]
                    idx = (i, side, t)
                    if (
                        set(wire) != {"branches", "view", "past", "good"}
                        or (y["i"], y["side"], y["t"]) != idx
                    ):
                        raise ValueError("changed publication")
                    np.testing.assert_array_equal(y["grid"], raw["grid"][idx])
                    if y["choice"] != raw["action"][idx]:
                        raise ValueError("changed decision")
                    jobs[idx], terms[idx], bids, reserve[idx] = actions(wire)
                    np.testing.assert_allclose(bids, raw["bids"][idx], atol=1e-7, rtol=0)
                    current[idx] = signature({k: a for k, a in wire.items() if k != "past"})
                    tools[idx] = y["executed"]["y"]["outputs"][3]
                    if len(wire["past"]) != t:
                        raise ValueError("incorrect tape")
                    for j, evt in enumerate(wire["past"]):
                        np.testing.assert_array_equal(
                            m.data.event(evt["offer"], evt["received"], evt["paid"]),
                            raw["trace"][idx][T - t + j],
                        )
        if stream.read(1):
            raise ValueError("excess history")
    return dict(jobs=jobs, terms=terms, current=current, reserve=reserve, tools=tools)


def selected(a):
    return np.take_along_axis(a["grid"], a["action"][..., None, None], axis=3).squeeze(3)


def schedule(a, quiet):
    action = a["action"]
    n = len(action)
    t = np.arange(T)
    active = ~(a["pause"][:, None] & np.isin(t, [2, 3, 5, 6]))
    expected = np.broadcast_to(np.where(active & (not quiet), 2, 0)[:, None], (n, 2, T))
    if not np.array_equal(action % 3, expected) or not np.array_equal(action[:, 0], action[:, 1]):
        raise ValueError("exploration schedule")
    if not np.array_equal(a["pause"], (np.arange(n) // 4) % 2 == 0):
        raise ValueError("pause schedule")
    if not np.array_equal(a["expensive"], (np.arange(n) // 2) % 2 == 0):
        raise ValueError("supplier schedule")
    y = selected(a)
    x = y[..., s.J["received"]] - 0.75 * y[..., s.J["paid"]]
    np.testing.assert_allclose(x + 0.25 * a["tools"], y[..., s.J["value"]], atol=1.0e-7, rtol=0)
    if (a["reserve"] < 0).any() or not np.isfinite(a["reserve"]).all():
        raise ValueError("invalid reserve")
    for i, date in enumerate(a["change"]):
        np.testing.assert_array_equal(
            a["current"][i, 0, : date + 1], a["current"][i, 1, : date + 1]
        )
        np.testing.assert_array_equal(a["grid"][i, 0, :date], a["grid"][i, 1, :date])
        np.testing.assert_array_equal(a["trace"][i, 0, : date + 1], a["trace"][i, 1, : date + 1])


def matching(a, b):
    schedule(a, False)
    schedule(b, True)
    for k in ("panel", "good", "change", "pause", "expensive"):
        np.testing.assert_array_equal(a[k], b[k])
    for k in ("current", "jobs", "terms", "grid", "trace", "bids", "reserve"):
        np.testing.assert_array_equal(a[k][:, :, 0], b[k][:, :, 0])
    np.testing.assert_array_equal(a["action"] // 3, b["action"] // 3)
    t = np.arange(T)
    result = {}
    for name, u, w in (("paths_active", a, a), ("paths_quiet", b, b), ("strategies", a, b)):

        def equal(key, u=u, w=w):
            x, y = (u[key][:, 0], w[key][:, 1]) if u is w else (u[key], w[key])
            return x == y

        bids = equal("bids").all(-1)
        work = equal("jobs")
        periods = equal("terms")
        choice = (u["action"][:, 0] if u is w else u["action"]) // 3
        selected_same = np.take_along_axis(work, choice[..., None], -1).squeeze(-1)
        result[name] = dict(
            publications=int(bids.size),
            different_quotes=int((~bids).sum()),
            different_reserves=int((~equal("reserve")).sum()),
            different_terms=int((~periods).sum()),
            different_current=int((~equal("current")).sum()),
            different_jobs=int((~work).sum()),
            jobs=int(work.size),
            executing_different_jobs=int((~selected_same).sum()),
            matched_final=int((work & periods[..., None])[..., t == 7, :].sum()),
        )
    return result


def collect(path, quiet, n=m.data.SIZES[83]):
    source = path / "83.jsonl.gz"
    with gzip.open(source, "rt") as stream:
        parts = []
        for i in range(n):
            x = m.data.opening(stream, 83, i)
            parts.append(s.physical([x]))
            del x
        if stream.read(1):
            raise ValueError("extra sequence")
    a = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    a.update(audit(source, a))
    schedule(a, quiet)
    a["digest"] = s.checksum(source)
    return a


def paths(path, kind):
    return path.parent / kind


def prepare(path, kind):
    root = paths(path, kind)
    result = collect(root, kind == "quiet")
    with (root / "audited.npz").open("xb") as f:
        np.savez_compressed(f, **result)
    print(kind, len(result["action"]), result["digest"], flush=True)


def identical(a):
    return np.stack(
        [
            a["current"][:, 0] == a["current"][:, 1],
            (a["trace"][:, 0] == a["trace"][:, 1]).all((-1, -2)),
        ],
        -1,
    )


def outcome(a):
    y = selected(a)

    def field(k):
        return y[..., s.J[k]]

    cost = field("paid")
    imports = field("received")
    need = (field("consumed") + field("missing")).sum(-1)
    if (need <= 0).any():
        raise ValueError("no household meal exposure")
    out = dict(
        total_imports=imports.sum(-1),
        total_payments=cost.sum(-1),
        net=(imports - 0.75 * cost).sum(-1),
        tools=a["tools"].sum(-1),
        score=field("value").sum(-1),
        consumption=field("consumed").sum(-1),
        missing=field("missing").sum(-1),
        last_people=field("people")[..., -1],
        last_animals=field("animals")[..., -1],
        deliveries=(imports > q.EPS).sum(-1),
        open_count=(a["action"] % 3 != 0).sum(-1),
        coverage=field("consumed").sum(-1) / need,
        closed_fraction=(a["action"] % 3 == 0).mean(-1),
    )
    cohorts = dict(all=np.ones(len(y), bool), paused=a["pause"], continuous=~a["pause"])
    for good in np.unique(a["good"]):
        cohorts[str(good)] = a["good"] == good
    z = dict(
        above_eight=int((cost > 8 + q.EPS).sum()),
        paid_closed=int(((cost > q.EPS) & (a["action"] % 3 == 0)).sum()),
        maximum=float(cost.max()),
        maximum_menu=float(s.grid(a)[..., s.J["paid"]].max()),
        menu_above_eight=int((s.grid(a)[..., s.J["paid"]] > 8 + q.EPS).sum()),
        paid_any=int((cost > q.EPS).sum()),
        mean_totals={
            k: {f: s.mean(x[which]) for f, x in out.items()}
            for k, which in cohorts.items()
            if which.any()
        },
    )
    return z, out


def cumulative(a, b):
    left, active = outcome(a)
    right, quiet = outcome(b)
    effect = {}
    for k, x in active.items():
        delta = x - quiet[k]
        root = delta.mean(1)
        effect[k] = dict(
            change=s.mean(delta),
            roots_up=int((root > q.EPS).sum()),
            roots_down=int((root < -q.EPS).sum()),
            matched_differences=delta.round(7).tolist(),
        )
    return dict(active=left, quiet=right, difference=effect)


def contrasts(a):
    """Keep changed quotes or jobs out of the strict paired comparison."""
    rows, t = np.where(s.slices(a)["later"][:, 0])
    y = s.grid(a)[rows, :, t].astype(float)
    bids = a["bids"][rows, :, t]
    np.testing.assert_array_equal(bids[:, 0], bids[:, 1])
    state = identical(a)
    same = state[rows, t, 0]
    public = np.logical_and.accumulate(state.all(-1), axis=1)[rows, t]
    tape = (a["trace"][rows, 0, t] != a["trace"][rows, 1, t]).any(-1)
    recent = tape[:, -2:].any(-1)
    old = tape[:, :-2].any(-1) & ~recent
    jobs = a["jobs"][rows, 0, t] == a["jobs"][rows, 1, t]
    matched = jobs & (a["terms"][rows, 0, t] == a["terms"][rows, 1, t])[:, None]
    masks = dict(
        all=np.ones_like(matched),
        same_work=jobs,
        strict=matched,
        different_work=~jobs,
        same_current=same,
        identical_public=public,
        changed_past_only=same & ~public,
        distinct_now=~same,
        recent=recent,
        any_old=tape[:, :-2].any(-1),
        unchanged_old=~tape[:, :-2].any(-1),
        older_only=old,
        no_receipt_difference=~tape.any(-1),
        eighth=t == 7,
        eighth_paused=(t == 7) & a["pause"][rows],
        eighth_open=(t == 7) & ~a["pause"][rows],
        strict_eighth=matched & (t == 7)[:, None],
        early=a["change"][rows] == 2,
        late=a["change"][rows] == 5,
        cheaper=a["expensive"][rows],
        dearer=~a["expensive"][rows],
    )
    for k in ("Food", "Cloth"):
        masks[k] = a["good"][rows] == k
    for k in (
        "any_old",
        "unchanged_old",
        "recent",
        "older_only",
        "no_receipt_difference",
        "cheaper",
        "dearer",
        "early",
        "late",
        "distinct_now",
        "identical_public",
        "changed_past_only",
    ):
        masks["strict_" + k] = matched & masks[k][:, None]
    prices = dict(s.scripts(a))
    prices.update(recall.scripts(a))
    if "price" in a:
        prices.update(zip(a["methods"], a["price"], strict=True))
    probes = {k: b[rows, :, t].transpose(0, 2, 1).reshape(-1, 2, 1) for k, b in prices.items()}

    def by_value(z):
        short, conflict, bound = q.conflicts(z.transpose(0, 2, 1, 3).reshape(-1, 2, 1, 3))
        ans = {}
        for k, keep in masks.items():
            mask = np.broadcast_to(keep[:, None], matched.shape) if keep.ndim == 1 else keep
            if not mask.any():
                continue
            result = q.category(short, conflict, bound, probes, mask.ravel())
            result["paired_dates"] = int(mask.any(-1).sum())
            result["openings"] = len(set(rows[mask.any(-1)]))
            result["high_optimal"] = s.mean(short[mask.ravel(), :, :, 2] <= q.EPS)
            result["closed_optimal"] = s.mean(short[mask.ravel(), :, :, 0] <= q.EPS)
            result["uniform_loss"] = s.mean(short[mask.ravel()])
            ans[k] = result
        return ans

    value = by_value(y[..., s.J["value"]])
    trade = by_value(y[..., s.J["received"]] - 0.75 * y[..., s.J["paid"]])
    if (
        sum(
            value.get(k, {}).get("comparisons", 0)
            for k in ("recent", "older_only", "no_receipt_difference")
        )
        != matched.size
    ):
        raise ValueError("lost a supplier observation")
    return dict(exchange=value, trade_only=trade)


def swaps(a):
    price = dict(recall.scripts(a))
    if "methods" in a:
        price.update(zip(a["methods"], a["price"], strict=True))
    return recall.compare(a, price.keys(), price, s.grid(a)[..., s.J["value"]], s.mean)


def evidence(path):
    raw = [r.arrays(paths(path, k) / "audited.npz") for k in KINDS]
    return dict(
        inputs={k: str(x["digest"]) for k, x in zip(KINDS, raw, strict=True)},
        matching=matching(*raw),
        history=cumulative(*raw),
        reliance={k: swaps(x) for k, x in zip(KINDS, raw, strict=True)},
        contrasts={k: contrasts(x) for k, x in zip(KINDS, raw, strict=True)},
    )


def score(path, kind):
    root = paths(path, kind)
    a = r.arrays(root / "audited.npz")
    if str(a["digest"]) != s.checksum(root / "83.jsonl.gz"):
        raise ValueError("different inspection stream")
    held = s.read(root, 83)
    for k, x in s.physical(held).items():
        np.testing.assert_array_equal(x, a[k])
    estimates, details = m.predict(path, held, recall=recall)
    estimates.update(m.controls(m.fit_starts(path), held, recall=recall.exchange))
    recall.assert_unchanged(a, estimates)
    s.compress(a, estimates)
    s.validate(a)
    v.report(a, identical(a))
    fit = {str(seed): s.checksum(path / f"{seed}.jsonl.gz") for seed in m.p.SEEDS}
    checkpoints = {x.name: s.checksum(x) for x in sorted(path.glob("*.pt"))}
    with (root / "ranked.npz").open("xb") as f:
        np.savez_compressed(f, **a)
    r.write(root / "ranked.json", dict(history=details, fit=fit, models=checkpoints))


def analyze(a):
    report = s.report(a)
    paired = contrasts(a)
    visibility = v.report(a, identical(a))
    if visibility["incompatible"] != paired["exchange"]["all"]["must_change"]:
        raise ValueError("mismatched paired decisions")
    check = q.report(a)
    for k, z in check.items():
        section = paired["exchange"][
            {"changed_cheaper": "cheaper", "changed_dearer": "dearer"}.get(k, k)
        ]
        if any(section[name] != n for name, n in z.items() if name != "policies") or any(
            section["policies"][name] != values for name, values in z["policies"].items()
        ):
            raise ValueError("inconsistent supplier contrast")
    return dict(**report, **paired, visibility=visibility)


def abridge(doc):
    # Keep all price, job, and error series in NPZ for exact subgroup reconstruction.
    return dict(
        reference=doc["reference"],
        visibility=doc["visibility"],
        later={k: v["sections"]["later"] for k, v in doc["policies"].items()},
        **{
            name: {
                k: x
                if k in ("all", "strict", "eighth", "older_only")
                else {n: r for n, r in x.items() if n != "policies"}
                for k, x in doc[name].items()
            }
            for name in ("exchange", "trade_only")
        },
    )


def report(a, b):
    for key in ("methods", "errors"):
        np.testing.assert_array_equal(a[key], b[key])
    for key in ("price", "work"):
        np.testing.assert_array_equal(a[key][:, :, :, 0], b[key][:, :, :, 0])
    return dict(
        inputs={k: str(x["digest"]) for k, x in zip(KINDS, (a, b), strict=True)},
        matching=matching(a, b),
        history=cumulative(a, b),
        reliance={k: swaps(x) for k, x in zip(KINDS, (a, b), strict=True)},
        contrasts={k: abridge(analyze(x)) for k, x in zip(KINDS, (a, b), strict=True)},
    )


def publish(path, out):
    raw = [r.arrays(paths(path, k) / "ranked.npz") for k in KINDS]
    info = [json.loads((paths(path, k) / "ranked.json").read_text()) for k in KINDS]
    if info[0] != info[1]:
        raise ValueError("changed supplier controls or checkpoints")
    training = info[0].pop("history")
    doc = dict(**report(*raw), training=training, **info[0])
    for k, z in zip(KINDS, raw, strict=True):
        with (out / f"supplier-{k}.npz").open("xb") as f:
            np.savez_compressed(f, **z)
    r.write(out / "supplier-evidence.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("phase", choices=("audit", "evidence", "score", "publish"))
    parser.add_argument("--kind", choices=KINDS, default=KINDS[0])
    parser.add_argument("--out", type=Path, default=r.OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.phase == "audit":
        prepare(args.path, args.kind)
    elif args.phase == "score":
        score(args.path, args.kind)
    elif args.phase == "evidence":
        r.write(args.path / "coverage.json", evidence(args.path))
    else:
        publish(args.path, args.out)
