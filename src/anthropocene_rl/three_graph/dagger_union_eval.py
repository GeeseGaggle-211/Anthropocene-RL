"""Do extra unilateral opportunities translate into better choices on fixed development states?"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from . import dagger_inspect as ins
from . import dagger_tables as tables
from . import dagger_union as u

g, m, t, d, c = ins.g, ins.m, ins.t, ins.d, ins.c
BASE = u.a.M
TASKS = (
    (0, "people", 1.0),
    *d.TASKS[1:],
    *((1, k, 1e-6) for k in ("area", "irrigation", "pasture", "traction", "dairy")),
    *((1, k, 1.0) for k in ("Housing", "Kiln", "Weir", "animalsTraded")),
    (1, "stratification", 0.005),
)


def domains(panel):
    return {"maps": ~panel.town, "towns": panel.town}


def select(scores, valid, width):
    return np.where(valid[:, :width], scores[:, :width], -np.inf).argmax(1)


def compare(pop, residents, valid, estimates, width):
    """The same realized choices on the same complete rows, for both weighting schemes."""
    if (
        not np.isfinite(estimates).all()
        or not valid[:, 0].all()
        or np.any(residents <= 0)
        or len(pop) == 0
        or not np.isfinite(pop[valid]).all()
    ):
        raise ValueError("invalid union rows")
    base = select(estimates, valid, BASE)
    taken = select(estimates, valid, width)

    def best(n):
        return np.max(np.where(valid[:, :n], pop[:, :n], -np.inf), 1)

    row = np.arange(len(pop))
    before = pop[row, base]
    after = pop[row, taken]
    more = best(width) - best(BASE)
    realized = after - before
    prev = best(BASE) - before
    gap = best(width) - after
    np.testing.assert_array_equal(gap - prev, more - realized)
    if width >= BASE and (np.any(more < 0) or np.any((taken != base) & (taken < BASE))):
        raise ValueError("inconsistent nested choice")
    menu = valid[:, :width]
    uniform = best(width) - np.sum(np.where(menu, pop[:, :width], 0.0), 1) / menu.sum(1)
    values = dict(
        n=len(pop),
        distinct=int(menu.sum()),
        additionalBest=int((more > 0).sum()),
        changed=int((taken != base).sum()),
        improved=int((realized > 0).sum()),
        harmed=int((realized < 0).sum()),
        switchedNoGain=int(((taken != base) & (realized == 0)).sum()),
        hit=int((gap == 0).sum()),
        scoreGain=float(np.mean(estimates[row, taken] - estimates[row, base])),
    )
    for key, change in (
        ("opportunity", more),
        ("realized", realized),
        ("extraMiss", more - realized),
        ("regret", gap),
        ("uniform", uniform),
        ("hold", best(width) - pop[:, 0]),
    ):
        values[key + "100"] = float(np.mean(100 * change / residents))
        values[key + "Pooled100"] = float(100 * change.sum() / residents.sum())
    return values


def choices(panel, records):
    valid = panel.valid()
    pop = panel.b["y"][:, :, 0, 0]
    residents = panel.b["opening"][:, 0]
    _, complete = d.expert(pop, valid)
    for key, scores, ref in zip(records["runs"], records["scores"], records["base"], strict=True):
        np.testing.assert_allclose(scores[:, :BASE], ref, rtol=2e-5, atol=2e-5)
        different = select(scores, valid, BASE) != select(ref, valid, BASE)
        for domain, mask in domains(panel).items():
            rows = mask & complete
            for width in u.WIDTHS:
                yield dict(
                    run=key,
                    domain=domain,
                    width=width,
                    incomplete=int((mask & ~complete).sum()),
                    numericSwitch=int(different[rows].sum()),
                    **compare(pop[rows], residents[rows], valid[rows], scores[rows], width),
                )


def blocks(panel):
    """Six strategies per group, each deduplicated only against itself and continuity."""
    for i, key in enumerate(u.STYLES):
        slots = np.r_[0, 1 + 6 * i : 7 + 6 * i]
        valid = d.unique(panel.b["hashes"][:, slots])
        yield key, slots, valid


def targets(y):
    return np.stack([y[:, :, h, t.INDEX[k]] for h, k, _ in TASKS], axis=-1)


def impacts(panel, records):
    raw = m.diff(targets(panel.b["y"]))
    for block, slots, valid in blocks(panel):
        actual = raw[:, slots[1:] - 1]
        for domain, mask in domains(panel).items():
            use = valid[:, 1:] & mask[:, None]
            for j, (h, k, tol) in enumerate(TASKS):
                x = actual[..., j]
                active = (np.abs(x) >= tol) & np.isfinite(x) & use
                for name, values in zip(records["runs"], records["differences"], strict=True):
                    y = values[:, slots[1:] - 1, j]
                    yield dict(
                        run=name,
                        domain=domain,
                        block=block,
                        decisions=d.H[h],
                        target=k,
                        affected=int(active.any(1).sum()),
                        **ins.contrast(x, y, use, tol),
                    )


def forecast_errors(panel, rms, z):
    real = panel.deltas() / rms
    err = []
    for name, slots, valid in blocks(panel):
        for domain, mask in domains(panel).items():
            for h in range(2):
                value = m.errors(
                    real[mask][:, slots, h],
                    z[mask][:, slots, h],
                    valid[mask],
                    panel.b["y"][mask][:, slots, h],
                )
                err.append(
                    dict(
                        domain=domain,
                        block=name,
                        decisions=d.H[h],
                        **{
                            k: value[k]
                            for k in (
                                "effect",
                                "effectN",
                                "effectZero",
                                "state",
                                "stateN",
                                "stateZero",
                            )
                        },
                    )
                )
    return err


def evaluate(panel, original, rms, predictor):
    # A larger candidate batch can expose floating-point argmax near-ties.
    z = g.predict(predictor, panel)
    initial = g.predict(predictor, original)
    np.testing.assert_allclose(z[:, :BASE], initial, atol=2e-5, rtol=2e-5)
    values = t.invert(z, panel.b["opening"], panel.units, rms)
    return dict(
        scores=z[:, :, 0, 0],
        base=initial[:, :, 0, 0],
        differences=m.diff(targets(values)).astype(np.float32),
    ), forecast_errors(panel, rms, z)


def score(path, out, part, parts, retain):
    panel, original = u.load(out)
    rms = d.scale(d.old("fit"))
    folder = path / "union/scores"
    for ticket in list(ins.tickets(retain))[part::parts]:
        predict, weights = ins.frozen(path, ticket, rms)
        file = folder / (ticket.name + ".npz")
        arrays, errors = evaluate(panel, original, rms, predict)
        d.save_array(file, **arrays)
        c.dump(
            file.with_suffix(".json.gz"),
            dict(
                run=ticket.name,
                weights=weights,
                errors=errors,
                source=panel.origin,
                sha256=d.f.data.digest(file),
            ),
        )
        print(ticket.name, flush=True)


def errors(records):
    for key, row in records.items():
        for value in row["errors"]:
            yield dict(run=key, **value)


def publish(path, out, retain):
    panel, _ = u.load(out)
    data = []
    info = {}
    rms = d.scale(d.old("fit"))
    for ticket in ins.tickets(retain):
        file = path / "union/scores" / (ticket.name + ".npz")
        rec = c.read(file.with_suffix(".json.gz"))
        _, weights = ins.frozen(path, ticket, rms)
        if (rec["run"], rec["weights"], rec["source"], rec["sha256"]) != (
            ticket.name,
            weights,
            panel.origin,
            d.f.data.digest(file),
        ):
            raise ValueError("inconsistent union evaluation")
        data.append(d.read_array(file))
        info[ticket.name] = rec
    arrays = dict(runs=list(info), **{k: np.stack([z[k] for z in data]) for k in data[0]})
    folder = out / "union"
    d.save_array(folder / "forecasts.npz", **arrays)
    c.dump(folder / "models.json.gz", info)
    tables.write(folder / "choices.csv", choices(panel, arrays))
    tables.write(folder / "effects.csv", impacts(panel, arrays))
    tables.write(folder / "errors.csv", errors(info))


def verify(out, results):
    panel, _ = u.load(out)
    folder = out / "union"
    info = c.read(folder / "models.json.gz")
    data = d.read_array(folder / "forecasts.npz")
    if list(info) != list(results) or list(data["runs"]) != list(results):
        raise ValueError("wrong scope for union")
    if (
        data["differences"].shape != (len(info), panel.rows, panel.arms - 1, len(TASKS))
        or not np.isfinite(data["differences"]).all()
    ):
        raise ValueError("missing competition forecasts")
    for name, rec in info.items():
        if rec["source"] != panel.origin or rec["weights"] != results[name]["weights"]:
            raise ValueError("different weights")
    for label, lines in (
        ("choices", choices(panel, data)),
        ("effects", impacts(panel, data)),
        ("errors", errors(info)),
    ):
        with (folder / (label + ".csv")).open(newline="") as stream:
            for actual, expected in zip(csv.DictReader(stream), lines, strict=True):
                for k, v in expected.items():
                    if isinstance(v, float):
                        if not np.isclose(float(actual[k]), v, rtol=1e-8, atol=1e-9):
                            raise ValueError("different union metrics")
                    elif actual[k] != ("" if v is None else str(v)):
                        raise ValueError("different comparison")
    print("verified joint menu", panel.rows, len(info))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path, default=d.DEFAULT_OUT)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--publish", action="store_true")
    p.add_argument("--no-retain", action="store_true")
    args = p.parse_args()
    if not 0 <= args.part < args.parts or (args.publish and args.parts != 1):
        p.error("bad shard")
    d.f.setup()
    if args.publish:
        publish(args.path, args.out, not args.no_retain)
    else:
        score(args.path, args.out, args.part, args.parts, not args.no_retain)


if __name__ == "__main__":
    main()
