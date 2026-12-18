"""Post hoc checks of order combinations and missed population on the fields program."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import transition_omit_report as report

f, fit, c, t, d = report.f, report.fit, report.c, report.t, report.d


def directions(request):
    # Changes to order slots only. Do not let forecast or state values define support.
    orders = request[..., : f.r.ORDER]
    gap = orders[:, 1:] - orders[:, :1]
    signs = np.stack((gap < 0, gap > 0), axis=-1)
    return signs.reshape(-1, signs.shape[2] * f.r.ORDER * 2)


def covers(train, probe):
    """Return single-coordinate, pair and complete sign coverage for every probe."""
    used = train.any(0) | probe.any(0)
    a = train[:, used]
    b = probe[:, used]
    x = a.astype(np.float32)
    # Nonnegative counts. Diagonal entries also check the individual directions.
    seen = (x.T @ x) > 0
    y = b.astype(np.float32)
    pairs = ((y @ (~seen).astype(np.float32)) * y).sum(-1) == 0
    words = set(q.tobytes() for q in np.packbits(a, axis=1))
    exact = np.array([q.tobytes() in words for q in np.packbits(b, axis=1)])
    single = ~(b & ~a.any(0)).any(1)
    if np.any((pairs & ~single) | (exact & ~pairs)):
        raise ValueError("non-nested order support")
    return np.stack((single, pairs, exact), axis=-1)


def workers(orders, name):
    v = orders[:, :, f.r.IX[name], 0]
    count = np.sinh(v.astype(float))
    np.testing.assert_allclose(count, np.rint(count), atol=0.025)
    return np.rint(count).astype(int)


def outflow(table, columns):
    orders = table["request"][:, columns]
    s = workers(orders, "Steward")
    f_now = workers(orders, "Farmer")
    lost = s[:, 1:] < s[:, :1]
    paired = lost & (f_now[:, 1:] > f_now[:, :1])
    counts = {}
    for tag, mask in (
        ("withdraw", lost),
        ("toFields", paired),
        ("allToFields", paired & (s[:, 1:] == 0)),
    ):
        counts[tag] = dict(owners=int(mask.any(1).sum()), orders=int(mask.sum()))
    return counts


def inspect(train, test):
    results = {}
    for style in report.STYLES:
        query = directions(test.data["request"][:, [0, test.names.index(style)]])
        cases = {}
        for tag, ix in (
            ("varied", train.slots("varied")),
            ("omitted", fit.columns(train.names, style)),
        ):
            observed = covers(directions(train.data["request"][:, ix]), query)
            cases[tag] = {
                cohort: observed[mask].sum(0).tolist()
                for cohort, mask in (("maps", ~test.town), ("towns", test.town))
            }
        results[style] = cases
    return results


def selection(test, choices, models):
    b = test.data
    idx = test.names.index("fields")
    orders = b["request"][:, [0, idx]]
    old, after = workers(orders, "Steward").T
    from_farm, to_farm = workers(orders, "Farmer").T
    lost = after < old
    np.testing.assert_equal((old - after)[lost], (to_farm - from_farm)[lost])
    full = lost & (after == 0)
    y = b["y"][:, idx, 0] - b["y"][:, 0, 0]
    gap = y[:, t.INDEX["people"]]
    baseline = b["opening"][:, t.INDEX["people"]]
    years = np.array([int(k.split("-")[2]) if "-Towns-" not in k else -1 for k in b["key"]])
    answer = {}
    for tag, subset in (
        ("all", ~test.town),
        ("stewards", lost),
        ("other", ~lost),
        ("emptied", full),
        ("partial", lost & ~full),
        ("young", years == 6),
        ("middle", years == 21),
        ("old", years == 51),
    ):
        mask = subset & ~test.town
        actual = gap[mask]
        if not np.isfinite(actual).all():
            raise ValueError("missing inspection population")
        row = dict(
            n=int(mask.sum()),
            gains=int((actual > 0).sum()),
            losses=int((actual < 0).sum()),
            positive=float(np.maximum(actual, 0).sum()),
            negative=float(np.maximum(-actual, 0).sum()),
            change=report.score.mean(actual),
            coverage=report.score.mean(y[mask, t.INDEX["coverage"]]),
            coverageN=int(np.isfinite(y[mask, t.INDEX["coverage"]]).sum()),
            scores={},
        )
        for mode in ("varied", "narrow", "fields"):
            for name in models[mode]:
                select = choices[mode + "/" + name][mask, report.STYLES.index("fields"), 0]
                err = np.maximum(actual, 0) - actual * select
                row["scores"][mode + "/" + name] = dict(
                    yes=int(select.sum()),
                    wrongYes=int((select & (actual < 0)).sum()),
                    wrongNo=int((~select & (actual > 0)).sum()),
                    total=float(err.sum()),
                    mean=report.score.mean(err),
                    per100=report.score.mean(100 * err / baseline[mask]),
                )
        answer[tag] = row
    return answer


def run(out):
    train = f.Panel(out, False, False)
    test = f.Panel(out, False, True)
    book = c.read(out / "omission-scores.json.gz")
    file = out / "omission-choices.npz"
    if book["inputs"] != [train.sha, test.sha] or book["choices"] != d.digest(file):
        raise ValueError("stale omission data")
    roles = {
        mode: outflow(
            train.data, train.slots(mode) if mode != "fields" else fit.columns(train.names, mode)
        )
        for mode in ("varied", "narrow", "fields")
    }
    with np.load(file, allow_pickle=False) as saved:
        np.testing.assert_equal(saved["programs"], report.STYLES)
        losses = selection(test, dict(saved), book["totals"])
    c.dump(
        out / "omission-support.json.gz",
        dict(
            inputs=book["inputs"],
            choices=book["choices"],
            training=roles,
            directions=inspect(train, test),
            fields=losses,
        ),
    )
    print("fields", losses["all"]["n"], losses["stewards"]["n"], losses["emptied"]["n"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=f.DEFAULT_OUT)
    args = parser.parse_args()
    run(args.out)
