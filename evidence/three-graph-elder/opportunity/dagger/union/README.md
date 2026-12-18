# Which job supplied the fishing crew?

The [wave-two review](../../../../../docs/THREE_GRAPH_DAGGER_DEVELOPMENT.md#two-costly-choices-with-the-same-fish-catch) isolated two expensive staffing decisions on a development path. On the [crossed inspection panel](../../../../../docs/THREE_GRAPH_DAGGER_RESULTS.md), the same program still accounted for 37,391 of 85,574 people missed across the eight DAgger fits. We specified this [follow-up](https://github.com/GeeseGaggle-211/Anthropocene-RL/commit/64dfe2c4dc280c96c1b7db446cc2c0044cbe05c9) **after seeing those errors**. It describes what alternative assignments would have done in the same states. We kept all initial forecasts, labels, selectors and reported scores unchanged.

## Design

Start with every one of the 144 scripted inspection map decisions, regardless of which program a model chose. Replay the original opening, each WEGO submission and its log. Of 51 offers that actually increased the fishing crew by moving stewards, 48 also had enough unreserved farmers to supply the same crew. The remaining three were rows 44, 106 and 108, requiring 181, 6 and 6 workers with 119, 0 and 0 available. We did not downsize those crews. The 48 eligible openings span six starts at ages 21 and 51. Their linked populations range from 229 to 4,269 and the moves range from one to 435 workers. There were no eligible age-six examples.

Use [the existing six contrasts](../../../../../src/anthropocene_rl/three_graph/dagger_coast.py#L27) on each frozen joint. The three pairs, at the original work setting and with the coastal work list, are continuity (`hold`, `tools`), move stewards (`stewards`, `coastal-shift`) and move farmers (`farmers`, `farmers-tools`). The proposed fishing staff, claims and every field outside assignments agree **between donors**. In four cases the proposed work list already matched continuity. This yields 288 rows, 276 distinct orders within menus and zero refusals. All eligible continuity and coastal branches reproduce the original two-step log digests and values.

[Assignments](inspection-donors.csv) sum to current village residents. Nine of these 48 openings have more linked people than residents, so the denominator used for population outcomes would overstate available labor. The first endpoint follows one simultaneous decision with fixed peers. The second includes a common continuation rule applied to the resulting state. The elapsed years are paired exactly, 12.75–17.03 and 25.41–33.90 respectively. Closing population includes daughters. Harvest, production, births and deaths accumulate. Coverage and welfare are endpoint rates. The [ledger](inspection-donors.json.gz) contains order payloads, log digests, the full eligibility screen and exact values, including missing observations.

## Results

Each row compares the first option with the second on all 48 openings. The counts refer to linked population. The final column averages differences divided by opening population, scaled by 100. A positive difference favors the first option.

| Comparison | Decisions | Higher | Equal | Lower | Mean people | Median people | Mean per 100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Farmers vs stewards, coastal work | 1 | 33 | 12 | 3 | 220.83 | 36.5 | 7.76 |
| Farmers vs stewards, original work | 1 | 33 | 12 | 3 | 221.08 | 36.5 | 7.80 |
| Stewards with coastal work vs continuity | 1 | 5 | 9 | 34 | -230.46 | -39 | -8.78 |
| Farmers with coastal work vs continuity | 1 | 11 | 32 | 5 | -9.63 | 0 | -1.01 |
| Farmers vs stewards, coastal work | 2 | 32 | 10 | 6 | 237.63 | 14.5 | 7.80 |
| Farmers vs stewards, original work | 2 | 32 | 10 | 6 | 237.83 | 14.5 | 7.82 |
| Stewards with coastal work vs continuity | 2 | 8 | 7 | 33 | -238.31 | -46.5 | -7.51 |
| Farmers with coastal work vs continuity | 2 | 14 | 27 | 7 | -0.69 | 0 | 0.29 |

With the stewards reassigned, changing only the work list moved first-step population in three of 48 cases. Switching the staffing source at the proposed work setting moved it in 36. With the coastal work list, drawing from farming raised civic coverage by 24.7 percentage points on average at decision one. There were 234.6 fewer deaths and 18.4 fewer births per comparison. The 23 openings with at least 1,000 people account for 10,418 of the 10,600 net additional people. Welfare was observed on both branches in 44 cases. Its mean difference was +.038 at decision one and −.012 at decision two.

**Identical fishing crews can give different harvests.** The first fish catch agreed to within $10^{-6}$ on 37 openings. In the other 11 the farmer-funded crew caught less on nine and more on two. On row 89, age-51 Pangaea, drawing 435 farmers instead of stewards coincided with 44,472 less gross food, 4,345 less fish and 197 fewer deaths. Births fell by 726. Ending population fell by 529, the largest reversal. The staffing source is isolated at submission. The native interactions that follow can change several outputs together. This suggests testing whether the Elder can predict the cost of giving up each job while preserving the Elder's freedom to choose either donor.

### How often did this matter to the policies?

The eight DAgger fits chose `coastal-shift` 80 times across 1,152 decisions. In 58 choices the crew actually grew. Only 52 choices were eligible for an equal-size swap. The comparison below holds that original choice fixed and replaces the source in those eligible cases. The missed population column is against the best of the original 13, restricted to eligible choices. The delta is the sum of farmer-funded minus steward-funded people on those same choices, with the proposed work list held fixed.

| Encoder, two initializations | Named choices | Eligible | Higher / equal / lower | Original miss there | Population delta |
|---|---:|---:|---:|---:|---:|
| Flat MLP | 18 | 7 | 6 / 0 / 1 | 3,406 | +2,847 |
| GNN | 35 | 30 | 26 / 1 / 3 | 20,077 | +18,497 |
| Combined | 21 | 13 | 9 / 1 / 3 | 5,676 | +3,064 |
| Transformer | 6 | 2 | 2 / 0 / 0 | 245 | +182 |
| Total | 80 | 52 | 43 / 2 / 7 | 29,404 | +24,590 |

These are repeated choices on shared snapshots. They cannot be summed into a single village trajectory. In three selections the proposed substitution even exceeds the original menu maximum. This exercise neither estimates how often a selector would pick the new order nor evaluates a rule that forces this change. We did not add the alternative to play or supply it to any fit.

## Verify the follow-up

The [main evidence manifest](../manifest.json) binds the two published files. This supplemental analysis is independent of the main numerical verifier. Run the following blocks from the learner repository root in the [diagnostic environment](../README.md#check-the-results-without-a-simulator), with Python assertions enabled.

<details>
<summary>Check the screened population, order digests, matched original outcomes and policy selections offline</summary>

```python
from pathlib import Path

import numpy as np

from anthropocene_rl.three_graph import dagger_coast as coast

out = Path("evidence/three-graph-elder/opportunity/dagger")
panel = coast.d.visits(out, "rotation", 0, "inspection")
x = panel.b
audit = coast.c.read(out / "union/inspection-donors.json.gz")
assert audit["origin"] == panel.origin and audit["build"] == coast.d.BUILD
seen = []
eligible = {}
for entry in audit["records"]:
    i = entry["index"]
    seen.append(i)
    assert x["joint"][i] == entry["joint"]
    moved = entry["moved"]
    fishers = np.rint(np.sinh(x["request"][i, :, coast.d.r.IX["Fisher"], 0]))
    assert moved == fishers[10] - fishers[0]
    shift = entry["cases"]
    assert bool(shift) == (0 < moved <= entry["free"])
    if not shift:
        continue
    keep, coast_order = shift["hold"], shift["coastal-shift"]
    for slot, arm in ((0, keep), (10, coast_order)):
        assert arm["hash"] == x["hashes"][i, slot]
        assert arm["label"] == x["labels"][i, slot]
        for k, value in arm["values"].items():
            h = int(k[-1]) - 1
            key = k[:-1]
            y = x["years"][i, slot, h] if key == "years" else x["y"][i, slot, h, coast.d.t.INDEX[key]]
            assert value == (float(y) if np.isfinite(y) else None)
    cases = coast.contrasts(keep["request"], coast_order["request"])
    assert list(cases) == list(shift)
    for name, request in cases.items():
        assert shift[name]["request"] == request
        assert shift[name]["hash"] == coast.b.SIGN(request)
        assert shift[name]["error"] is None
    eligible[i] = {name: arm["values"] for name, arm in shift.items()}
assert sorted(seen) == list(np.flatnonzero(~panel.town))
print(len(seen), len(eligible))
for metric in ("people1", "people2"):
    delta = np.array([v["farmers-tools"][metric] - v["coastal-shift"][metric]
                      for v in eligible.values()])
    print(metric, (delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum(), delta.sum())

# Selection is descriptive. Keep the original 13-way scores and no new predictions.
with np.load(out / "inspection.npz") as scores:
    runs = [name for name in scores["runs"]
            if name.startswith("dagger-") and "-attention-" not in name]
    assert len(runs) == 8
    selected = [list(scores["runs"]).index(k) for k in runs]
    z = scores["cross_population"][selected, :, :, 0]
    picks = np.where(panel.valid()[None], z, -np.inf).argmax(2)
uses = [(i, v) for i, v in eligible.items() for choice in picks[:, i] if choice == 10]
print(len(uses), sum(v["farmers-tools"]["people1"] - v["coastal-shift"]["people1"]
                     for i, v in uses))
```

Expect 144 screened and 48 eligible. The two rows give 33/12/3 and 32/10/6, with differences of 10,600 and 11,406 respectively. The 52 eligible choices sum to +24,590. These checks cannot independently validate new native labels.

</details>

<details>
<summary>Reproduce the six contrasts with the original native-prefix snapshots</summary>

First follow [native preparation](../README.md#reproduction-with-local-histories), including `TX`, `DAGGER_DIAGNOSTIC_PROBE` and the scripted inspection visits. Use the archived inputs or set `DGE` to a separate reproduction tree containing those visits. Start with an empty destination for each distinct input set. The block uses no training checkpoints or network access.

```bash
export DGE=evidence/three-graph-elder/opportunity/dagger
export DONOR_WORK="$(mktemp -d)"
```

```python
import os
from pathlib import Path

import numpy as np

from anthropocene_rl.three_graph import dagger_coast as coast

a, b, c, d = coast.a, coast.b, coast.c, coast.d
d.f.setup()
out = Path(os.environ["DGE"])
work = Path(os.environ["DONOR_WORK"])
root = Path(os.environ["TX"])
panel = d.visits(out, "rotation", 0, "inspection")
x = panel.b
original = c.read(out / "visits/inspection/rotation-0.json.gz")
assert panel.origin == original["sha256"]


def replay_job(client, job, history):
    key, info, address, prior = job
    camp, initial = c.load_save(client, info, address, prior)
    assert initial == history["initial"] and info["focal"] is None
    views = {i: client.observe(camp, i) for i in camp.players}
    origins = c.book.founders(views)
    ledger = []
    for turn, old in enumerate(history["log"], 1):
        parents = c.book.founders(views)
        state = c.book.state(views, parents)
        orders, actors, _ = b.propose(
            client, camp, views, None, key, a.CROSS, 0, turn, origins, None, info["index"], []
        )
        joint = b.SIGN(orders)
        assert joint == old["joint"] and b.canonical(actors) == old["actors"]
        nonce = f"agg/{key}/0/{turn}"
        clock = camp.days_per_year
        snap = client.capture(camp)
        try:
            for owner in old["owners"]:
                (j,) = np.flatnonzero(
                    (x["key"] == key) & (x["owner"] == owner) & (x["step"] == turn)
                )
                offers = a.menu(views[owner], a.CROSS)
                assert list(offers) == list(x["names"][j])
                assert list(map(b.SIGN, offers.values())) == list(x["hashes"][j])
                hold, shift = offers["hold"], offers["coastal-shift"]
                item = dict(index=int(j), joint=joint, moved=0, free=0, cases={})
                ledger.append(item)
                if not hold["plans"]:
                    continue
                moved = coast.assigned(shift)["Fisher"] - coast.assigned(hold)["Fisher"]
                free = coast.CREWS.availability(hold["plans"][0]).get("Farmer", 0)
                item.update(moved=moved, free=free)
                if not 0 < moved <= free:
                    continue
                public = d.r.Public(views[owner])
                assert public.people == x["opening"][j, 0]
                assert public.residents == round(np.sinh(x["state"][j, d.r.IX["village"], 0]))
                treatments = coast.contrasts(hold, shift)
                cache = {}
                for name, order in treatments.items():
                    counts = coast.assigned(order)
                    assert sum(counts.values()) == public.residents
                    digest = b.SIGN(order)
                    if digest not in cache:
                        log, err = b.branch(
                            client,
                            snap,
                            state,
                            parents,
                            orders | {owner: order},
                            f"{nonce}/{owner}/{name}",
                            origins,
                            (None, 0, turn + 1, info["index"]),
                        )
                        y, years = d.t.future(log, owner, clock, False)
                        fields = [
                            "people",
                            "coverage",
                            "births",
                            "deaths",
                            "harvest",
                            "produced",
                            "food",
                            "welfare",
                            "splits",
                        ]
                        selected = {}
                        for h in range(2):
                            for field in fields:
                                v = y[h, d.t.INDEX[field]]
                                selected[field + str(h + 1)] = float(v) if np.isfinite(v) else None
                            v = years[h]
                            selected["years" + str(h + 1)] = float(v) if np.isfinite(v) else None
                        cache[digest] = dict(label=b.SIGN(log), error=err, values=selected)
                    result = cache[digest]
                    for idx in np.flatnonzero(x["hashes"][j] == digest):
                        assert result["label"] == x["labels"][j, idx]
                    item["cases"][name] = dict(request=order, hash=digest, **result)
            camp = client.restore(snap)
            data, err = b.attempt(client, camp, orders, nonce + "/commit", state, parents)
            assert not err
            row, camp, views, *_ = data
            assert b.SIGN(b.canonical(row)) == old["log"]
            origins = b.lineage(origins, row)
        finally:
            client.drop(snap)
    return dict(key=key, initial=initial, records=ledger, build=client.build, origin=panel.origin)


def collect():
    with c.w.DecisionClient(
        ["dotnet", os.environ["DAGGER_DIAGNOSTIC_PROBE"]], privileged=True
    ) as cli:
        assert cli.build == d.BUILD
        for job in b.jobs(root, "inspection"):
            key = job[0]
            if "-Towns-" in key:
                continue
            file = work / (key + ".json.gz")
            if not file.exists():
                history = next(n for n in original["entries"] if n["key"] == key)
                c.dump(file, replay_job(cli, job, history))
            result = c.read(file)
            assert result["origin"] == panel.origin and result["build"] == d.BUILD
            print(
                key,
                len(result["records"]),
                sum(bool(i["cases"]) for i in result["records"]),
                flush=True,
            )


def publish():
    destination = work / "inspection-donors"
    entries = []
    table = []
    for saved in original["entries"]:
        if "-Towns-" in saved["key"]:
            continue
        stored = c.read(work / (saved["key"] + ".json.gz"))
        assert (stored["key"], stored["initial"]) == (saved["key"], saved["initial"])
        assert (stored["origin"], stored["build"]) == (panel.origin, d.BUILD)
        for item in stored["records"]:
            entries.append(item)
            j = item["index"]
            assert x["key"][j] == stored["key"] and x["joint"][j] == item["joint"]
            roles = ["Fisher", "Farmer", "Steward"]
            pos = [d.r.IX[k] for k in roles]
            crews = np.rint(np.sinh(x["request"][j, :, :, 0][:, pos])).astype(int)
            assert crews[10, 0] - crews[0, 0] == item["moved"]
            if not 0 < item["moved"] <= item["free"]:
                assert not item["cases"]
                continue
            cases = item["cases"]
            hold, shift = (cases[k]["request"] for k in ("hold", "coastal-shift"))
            for strategy, request in coast.contrasts(hold, shift).items():
                arm = cases[strategy]
                assert request == arm["request"] and b.SIGN(request) == arm["hash"]
                counts = coast.assigned(request)
                residents = round(np.sinh(x["state"][j, d.r.IX["village"], 0]))
                assert sum(counts.values()) == residents
                if strategy in ("hold", "coastal-shift"):
                    slot = 0 if strategy == "hold" else 10
                    assert arm["hash"] == x["hashes"][j, slot]
                    assert arm["label"] == x["labels"][j, slot]
                    for col, value in arm["values"].items():
                        h = int(col[-1]) - 1
                        key = col[:-1]
                        if key == "years":
                            actual = x["years"][j, slot, h]
                        else:
                            actual = x["y"][j, slot, h, d.t.INDEX[key]]
                        assert value == (float(actual) if np.isfinite(actual) else None)
                table.append(
                    dict(
                        row=j,
                        start=str(x["key"][j]),
                        owner=int(x["owner"][j]),
                        step=int(x["step"][j]),
                        opening=int(x["opening"][j, 0]),
                        residents=residents,
                        moved=item["moved"],
                        free=item["free"],
                        strategy=strategy,
                        fisher=counts["Fisher"],
                        farmer=counts["Farmer"],
                        steward=counts["Steward"],
                        work=len(request["plans"][0]["Work"]),
                        refusal=arm["error"],
                        **arm["values"],
                    )
                )
    assert sorted(i["index"] for i in entries) == list(np.flatnonzero(~panel.town))
    archive = dict(origin=panel.origin, build=d.BUILD, records=entries)
    c.dump(destination.with_suffix(".json.gz"), archive)
    coast.tables.write(destination.with_suffix(".csv"), table)
    coast.tables.verify_rows(destination.with_suffix(".csv"), table)
    print(len(entries), len(table), sum(x["refusal"] is not None for x in table))


collect()
publish()
```

With the pinned build and archived inputs the files should match. For a fresh end-to-end reproduction, copy the regenerated pair to the separate reproduction tree's `union` directory before writing its final manifest.

```bash
cmp "$DONOR_WORK/inspection-donors.csv" "$DGE/union/inspection-donors.csv"
cmp "$DONOR_WORK/inspection-donors.json.gz" "$DGE/union/inspection-donors.json.gz"
```

</details>
