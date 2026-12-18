# Economic curriculum and DAgger evidence

Start with the [results](../../../../docs/THREE_GRAPH_DAGGER_RESULTS.md) and [protocol](../../../../docs/THREE_GRAPH_DAGGER.md). The seed roles, teacher, intervention sets and pauses are specific to a local diagnostic. These files contain simulated quantities. They include hindsight labels and privileged audit information. Do not feed entire archives to an actor.

Open the [development](development.csv), [incoming visits](transfer.csv), [inspection](inspection.csv) and [repeated play](live.csv) tables for one row per predictor and comparison group. `regret100` weights decisions equally, `pooled100` weights them by their opening population. The [alarm counts](alarms.csv) split the original comparisons and supplementary collectors. The [collector and loss contrasts](factorial.csv) compare the two learner feedback paths. The [mechanics](mechanics.csv) table checks retained effects on earlier intervention panels. See [quantity-specific choices](QUANTITIES.md) to compare forecasts of each delayed benefit with fixed programs and reassigned choices. The [strategy reassignment](adaptation.csv) and [teacher alignment](teacher.csv) tables isolate state-dependent choices and ambiguous expert labels. In the live table, `native` in the cohort column gives the matched native result on that selector’s completed starts.

## Check the results without a simulator

The end inspection and six-decision play are archived. The [matched queries on learner paths](../../../../docs/THREE_GRAPH_DAGGER.md#how-to-distinguish-memorization-from-transfer), [native substitutions](NATIVE_COMPARISON.md) and [wider play](EXPANDED_PLAY.md) are still running. Until those queries are published, check the development record through wave three. The full numerical command below the reproduction instructions also needs the final queries.

Use the learner checkout at the reported revision and its diagnostic dependencies. Run from the repository root. The [earlier transition data](../transitions/README.md) are also required. The full evidence check does not update weights, contact the simulator or load serialized model objects.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
m=anthropocene_rl.three_graph
python -m "$m.dagger_manifest"
python -m "$m.dagger_verify" --through 3
python -m pytest tests/test_dagger*.py
```

The [manifest](manifest.json) binds code, source inputs and published data. The numerical check reconstructs the train/development split, coverage, sampling matches, generating-policy identities, checkpoint alarms, menu choices, common-start comparisons and repeated-play endpoints. Use `--through 0`, `--through 1`, `--through 2` or `--through 3` on `dagger_verify` to stop at an earlier monitor. Native tests require the original collectors and are otherwise skipped. The learner-only check cannot independently prove that the native host produced an outcome. Regenerate the paths with the original fixtures to test that part.

| Question | Files | How to read them |
|---|---|---|
| What did the learner see? | `visits/{fit,dev,inspection}/*.npz` | Only `state`, `request` and sparse `edges` delimited by `offset` enter the model via `dagger_data.m.assemble`. They represent 56 economic records with 26 opening features, 16 request features and 10 coarse projection features, plus the order's displacement from continuity. |
| Where did the labels come from? | Corresponding `.json.gz` and `support/*.json.gz` | Native prefix digest, roster, selected slots, joint request digest, activity audit, descendants, refusals and replay coverage. Each row of `y` has one alternative axis, then horizons 1, 2, 3 and 6, then the [45 quantities](../../../../src/anthropocene_rl/three_graph/transition_targets.py). New visits supply only the first two horizons. Missing values are NaN. Exact duplicates share a branch. |
| Which controller generated the visits? | `fits.json.gz`, `monitor/wave-*.json.gz` and `visits/fit` | The fit file records parameter file hashes, parents, draw hashes and step traces of old loss, new loss, summed set loss, combined loss and gradient norm. Each visited source names one architecture and one optimizer initialization. The `own-` prefix denotes the additional forecast-only collector at waves two and three. The first-wave data are shared. The fixed source is `rotation`. The initial collector uses Varied. The DAgger stream then uses the previous DAgger checkpoint. The forecast-only stream uses Visited from wave one for the second collection, then Own from wave two for the third. |
| How strong was the teacher signal? | [Training gradient comparisons](gradients.csv) | Compare the same frozen DAgger parent with various coefficients on the same training draws. Norms and cosines are computed from archived gradient inner products in `monitor/visits-K.json.gz`. Zero gradients have no defined cosine. These are local derivatives before AdamW and clipping. |
| Which part of DAgger transfers? | [Factorial](factorial.csv) | DAgger and Visited learn from DAgger trajectories. Relabel and Own learn from Own trajectories. The first in each pair gets extra teaching labels. Positive label or collector effects mean higher error for set supervision or the DAgger collector respectively. In live play, `native100` is the matched native endpoint minus that policy's endpoint per 100 opening people, averaged across starts. `nativePooled100` pools people. Use the same completed starts for all four selectors and native. |
| Did training forget earlier cases? | `monitor/wave-K.json.gz` and `monitor/retention-K.json.gz` | Per-fit results for old fit rows, old development rows and fixed crossed development menus. Alarm comparisons are against each fit's actual parent. Retention branches start from the same parent as DAgger, with identical draws and heavier weight on old loss. Own75 uses the analogous forecast-only parent and data. Neither retention branch collects data. |
| Which cases account for changes? | `monitor/*-influence.json.gz`, `monitor/*-topics.json.gz` and `monitor/visits-K.json.gz` | Unweighted and pooled population costs, small and large openings, individual root contributions, price timing, separate old and crossed alternatives, and before/after forecasts on the incoming labels. In `transfer.csv`, `pair` identifies the architecture and initialization under comparison and `collector` identifies the actual history. New states exclude exact opening and topology repeats from previous scripts, the historical fit panel and the previous data of that collector. For scripted panels the learner exclusions use the original DAgger branch, so a new scripted state could still repeat an earlier Own opening. |
| Do models tailor choices to local conditions? | [Strategy reassignment](adaptation.csv) | `menu=all` includes orders that coincide. `menu=distinct` keeps only menus with 13 distinct requests. `chosen100` is the actual miss. `shuffled100` is the exact mean keeping the selector's mix of strategy names. `withinStage100` also preserves that mix by map age or town decision. `fixedFloor100` takes the lowest mean loss among the 13 constant strategy rules with full hindsight. Columns with `Pooled` weight by opening headcount. |
| Could immediate population supervision identify the right order? | [Teacher alignment](teacher.csv) | Of the later `active` menus, `conflict` means that no immediate winner qualifies for the later question, `aligned` means all qualify, and `ambiguous` covers the remainder. `silent` is a subset of ambiguous with a first-step tie across all orders. Gaps average across **all** complete rows for the target in physical units. |
| Do explicit cattle bids restore missing trade examples? | [Fit](market/fit.csv), [development](market/dev.csv) and [inspection](market/inspection.csv) | Separate diagnostic from the same initial varied weights. Both conditions see the same town histories. `ordinary` adds six labor or price choices. `cattle` adds six bid and draft combinations. A suffix of 75 means 75% historical loss. `repriced-minus-fixed` takes the difference of two buyer effects on a paired town. Stages overlap. `all` counts five rows per town, one first decision and two each at three and four. Training sampling balances dates. [Target counts](market/support.csv) show that the counts of distinct requests and observed outcome cells can differ within equally sampled menus. `higher-minus-lower` pairs the histories by current ask. At decision three, half the paired zero-effect MAE bounds the achievable MAE from below across the two equally weighted paths with identical public inputs. `market/*-summary.json.gz` includes full 19-proposal scores by date and exact repeats of public inputs after repricing. |
| Is the delayed cattle signal in the last-layer features? | [Exposure](market/readout/exposure.csv), [fit](market/readout/fit.csv), [development](market/readout/dev.csv), [inspection](market/readout/inspection.csv) | These are fresh probes of signed contrasts. Each one has seen the five bid or draft differences per fitting town opening. No forecast guides a decision. The `random` encoder uses its initial weights. The raw tree comparator also has the identity contrast of the low bid with itself, anchored to zero. The original multitask forecasts are in the parent directory. `models.json.gz` binds the frozen models and fitted readouts. |
| What happens when all the blocks compete? | [Choices](union/choices.csv), [all channels](union/errors.csv), [selected effects](union/effects.csv) | On the 72 development openings, take the first 7, 13, 25, 37 and 49 offers, dropping duplicate requests. Opportunities, selected changes and extra miss are relative to 13. The first seven include continuity. Block results compare each group of six with continuity, deduplicating within that seven-way set only. `union/dev.json.gz` identifies input collisions. In `union/forecasts.npz`, `scores` holds the full-menu standardized first-step population forecasts. `base` is an independent 13-slot pass. `differences` holds the physical effects versus continuity, excluding continuity itself, in [task order](../../../../src/anthropocene_rl/three_graph/dagger_union_eval.py). |
| Why was a particular coastal choice so costly? | [Paired staffing ledger](union/coastal.csv) | Two development cases selected from wave-two losses. `union/coastal.json.gz` contains the committed history and the public requests. The two additional donor comparisons are unilateral and share the same fishing staff. Compare labor with and without the work orders within each decision. |
| Does the staffing source also matter on other maps? | [Inspection donor replay](union/README.md) · [rows](union/inspection-donors.csv) | A retrospective screen over 144 decisions found 48 eligible equal-size fishing crews. It stores all six comparisons per eligible opening and the screen for ineligible ones. The manifest covers both evidence files. This supplement has its own offline and native checks. |
| What transfers to the final fixtures? | [Inspection metrics](inspection.json.gz) and [crossed scores](inspection.npz), [old scores](inspection-old.npz), [labor scores](inspection-labor.npz) | `old` includes historical joint interventions. `cross` holds contemporaneous peers fixed. `labor` is the previously studied stewardship subset. Its padded entries alias hold for masking. Joint baselines are uniform over recorded profiles. Unilateral baselines are uniform over distinct requests. |
| Are earlier economic mechanisms retained? | [Intervention differences](mechanics.csv), `inspection.json.gz` | `major` minus `minor` at the stated horizon, in physical units after the earlier study's limits on stock, flow and rate forecasts. `inspection-mechanics.npz` has the corresponding `mechanics_*` predicted effects by run, archived opening, [contrast and target](../../../../src/anthropocene_rl/three_graph/dagger_mechanics.py), then horizon. `active` counts effects of at least one unit or .005 on rates. `sign` counts correct nonzero directions. `zero` is error for zero predicted effect. The same production or civic profile applies to peers. Supplier and cattle contrasts hold peers fixed. |
| Does the learner recognize its own mistakes? | `feedback/*` | The three sources per architecture and initialization are initial varied, final DAgger and final Own. Each has visited held-out states through its own choices. Compare selectors within each source. `-choices.npz` and `-scores.json.gz` carry first-population scores and error summaries. |
| What happened in repeated play? | [Paired outcomes](live.json.gz) and `play/*.json.gz` | Each end record has original lineage population, years elapsed, person-years, welfare, own flows, completion and any early termination. Uncovered production flows are missing. Trade counts sum party participations and can count both sides on maps. The fixed and changing town histories have the same opening. Do not count them as independent. |

An archive row identifies a source history `key`, `owner` and `step`. The same camp can appear in multiple rows and related camps share weather and counterparties. `selected` is the actual behavior slot. `scores` are the generating learner's scores, absent on scripted paths. `names` describe the proposed strategies, `hashes` are request digests and `labels` are hashes of the corresponding native logs. None of these columns is an actor feature. The teacher maximizes first-step population on complete menus with all maximizers allowed. The applicable slot mask is `dagger_data.unique(hashes)` for unilateral menus. The time axis in `years` is realized physical time. Forecast scaling uses the duration scheduled at the opening.

### Reconstruct one common-menu comparison

```python
from pathlib import Path
import numpy as np
from anthropocene_rl.three_graph import dagger_data as data

folder = Path("evidence/three-graph-elder/opportunity/dagger")
opening = data.visits(folder, "rotation", 0, "inspection")
choices = data.read_array(folder / "inspection.npz")
run = list(choices["runs"]).index("dagger-graph-73-3")
scores = choices["cross_population"][run, :, :, 0]
valid = opening.valid()
taken = np.where(valid, scores, -np.inf).argmax(axis=1)
population = opening.b["y"][:, :, 0, 0]
_, complete = data.expert(population, valid)
rows = np.flatnonzero(~opening.town & complete)
best = np.where(valid, population, -np.inf).max(1)
missed = best[rows] - population[rows, taken[rows]]
residents = opening.b["opening"][rows, 0]
print("per settlement", np.mean(100 * missed / residents))
print("pooled", 100 * missed.sum() / residents.sum())
```

### Check support for a named investment

The wave-three counts in the [results](../../../../docs/THREE_GRAPH_DAGGER_DEVELOPMENT.md#what-wave-three-added) count a menu once if either new canal order changes irrigation at decision two. The original key, owner and decision identify how often this occurs on related trajectories. For the other capital rows use `KilnConstruction` with `Kiln` or `Housing` with `Housing`, and a one-unit threshold. For the full institution or price block take all six extra slots. These descriptive counts include every collector.

```python
from pathlib import Path
import numpy as np

folder = Path("evidence/three-graph-elder/opportunity/dagger")
labels = np.load(folder.parent / "transitions/decision-fit.npz")["targets"].tolist()
n = active = silent = 0
triples = set()
for file in sorted((folder / "visits/fit").glob("*-3.npz")):
    with np.load(file) as z:
        use = z["group"] == "investment"
        n += int(use.sum())
        y = z["y"][use]
        slot = np.char.startswith(z["names"][use, 7:], "CanalConstruction")
        amounts = y[:, :, 1, labels.index("irrigation")]
        moved = (slot & (np.abs(amounts[:, 7:] - amounts[:, :1]) >= 1e-6)).any(1)
        active += int(moved.sum())
        silent += int((moved & (np.ptp(y[:, :, 0, 0], axis=1) == 0)).sum())
        triples.update(zip(*(z[k][use][moved] for k in ("key", "owner", "step"))))
print(n, active, silent, len(triples))  # 595 19 3 3
```

## Reproduction with local histories

Use the same environment variables as above and the [previous native preparation instructions](../../../../docs/THREE_GRAPH_STATE_PREDICTION.md#regenerate-the-native-panels). Keep the original `roots`, `prefix`, learner evidence, simulator revision and build. The recorded TransitionProbe identifier is `491ddb76902b4533af378e3ce6774395`. An incompatible build or generating checkpoint fails the binding check. Exact file hashes can also depend on the processor and numerical libraries. Do not change the stored hashes to accept another run.

The commands below describe a fresh diagnostic run with a new output directory. Publication here means assembling local files. The main `dagger_visits`, `dagger_fit`, `dagger_guard`, `dagger_transfer`, `dagger_union`, `dagger_union_eval`, `dagger_inspect`, `dagger_live` and `dagger_feedback` computations support `--part I --parts N`, using zero-based, non-overlapping shards. Run their publication steps once, without shard arguments. Run every shard and wait for completion before a `--publish` or subsequent phase. Four local CPU shards were used for main collection. The comparison uses the same two optimizer initializations irrespective of shard count.

```bash
export DOTNET_PROCESSOR_COUNT=1
export TX=artifacts/three_graph/opportunity/transitions
export DAGGER_DIAGNOSTIC_PROBE="$TX/build/TransitionProbe.dll"
probe="$DAGGER_DIAGNOSTIC_PROBE"
work=artifacts/three_graph/opportunity/dagger-reproduction
out="$work/evidence"
python -m "$m.dagger_fit" "$work" 0 --out "$out"
python -m "$m.dagger_controls" "$work" varied --out "$out"
python -m "$m.dagger_visits" "$TX" "$work" 0 --split dev --probe "$probe"
python -m "$m.dagger_visits" "$TX" "$work" 0 --split dev --publish --out "$out"
python -m "$m.dagger_audit" "$work" 0 --split dev --out "$out"
python -m "$m.dagger_guard" "$work" 0 --out "$out"
python -m "$m.dagger_guard" "$work" 0 --out "$out" --publish
python -m "$m.dagger_transfer" "$work" 0 --out "$out" --publish
```

Run the following block for one wave at a time with `k=1`, `k=2`, then `k=3`. Inspect support, failures, replay, exposure and the monitor before starting another collection. The retention diagnostic is prescribed when the monitor raises an alarm. For a wave without alarms skip the three retention commands and pass `--no-retain` to both transfer commands. If final retention is absent pass that option to union evaluation, inspection, live and feedback evaluation as well.

```bash
python -m "$m.dagger_visits" "$TX" "$work" "$k" --probe "$probe"
python -m "$m.dagger_visits" "$TX" "$work" "$k" --publish --out "$out"
python -m "$m.dagger_audit" "$work" "$k" --out "$out"
python -m "$m.dagger_fit" "$work" "$k" --out "$out"
python -m "$m.dagger_guard" "$work" "$k" --out "$out"
python -m "$m.dagger_guard" "$work" "$k" --out "$out" --publish
python -m "$m.dagger_fit" "$work" "$k" --out "$out" --retain
python -m "$m.dagger_guard" "$work" "$k" --out "$out" --retain
python -m "$m.dagger_guard" "$work" "$k" --out "$out" --retain --publish
python -m "$m.dagger_transfer" "$work" "$k" --out "$out"
python -m "$m.dagger_transfer" "$work" "$k" --out "$out" --publish
python -m "$m.dagger_verify" --out "$out" --through "$k"
```

The supplementary cattle check needs wave one and the original varied weights. Fit and develop separately before inspecting. It never affects the next main collection. Seven shared options and both sets of six are recorded together. The split grids and the distinction between a repeated order and the continuation used in labels are in the protocol. Run the two `--retain` commands only on an alarm. Only the `fit` step supports parallelism in `dagger_market_fit`.

```bash
for split in fit dev
do
  python -m "$m.dagger_market" "$TX" "$work" "$split" --probe "$probe"
  python -m "$m.dagger_market" "$TX" "$work" "$split" --out "$out" --publish
done
python -m "$m.dagger_market_fit" "$work" fit --out "$out"
python -m "$m.dagger_market_fit" "$work" guard --out "$out"
python -m "$m.dagger_market_fit" "$work" fit --out "$out" --retain
python -m "$m.dagger_market_fit" "$work" guard --out "$out" --retain
python -m "$m.dagger_market_fit" "$work" evaluate --out "$out"
python -m "$m.dagger_market_fit" "$work" verify --out "$out"
python -m "$m.dagger_market_readout" "$work" fit --out "$out"
python -m "$m.dagger_market_readout" "$work" verify --out "$out"
```

To reproduce the coastal staffing audit after the second monitor, run

```bash
python -m "$m.dagger_coast" "$TX" --out "$out" --probe "$probe"
```

The additional union study replays development openings after the original development visits are available. The order of committed proposals stays unchanged. Collect and publish, then wait for the final freeze to evaluate.

```bash
python -m "$m.dagger_union" "$TX" "$work" --out "$out" --probe "$probe"
python -m "$m.dagger_union" "$TX" "$work" --out "$out" --publish
```

Freeze the models and complete the exogenous controls before evaluating the union and end panels.

```bash
python -m "$m.dagger_controls" "$work" expanded --out "$out"
python -m "$m.dagger_union_eval" "$work" --out "$out"
python -m "$m.dagger_union_eval" "$work" --out "$out" --publish
python -m "$m.dagger_visits" "$TX" "$work" 0 --split inspection --probe "$probe"
python -m "$m.dagger_visits" "$TX" "$work" 0 --split inspection --out "$out" --publish
python -m "$m.dagger_audit" "$work" 0 --split inspection --out "$out"
python -m "$m.dagger_market" "$TX" "$work" inspection --probe "$probe"
python -m "$m.dagger_market" "$TX" "$work" inspection --publish --out "$out"
python -m "$m.dagger_market_fit" "$work" inspection --out "$out"
python -m "$m.dagger_market_readout" "$work" inspection --out "$out"
python -m "$m.dagger_inspect" "$work" --out "$out"
python -m "$m.dagger_inspect" "$work" --out "$out" --publish
python -m "$m.dagger_live" "$TX" "$work" --probe "$probe"
python -m "$m.dagger_live" "$TX" "$work" --out "$out" --publish
python -m "$m.dagger_feedback" "$TX" "$work" --probe "$probe"
python -m "$m.dagger_feedback" "$TX" "$work" --out "$out" --publish
python -m "$m.dagger_feedback" "$TX" "$work" --out "$out" --evaluate
python -m "$m.dagger_tables" --out "$out"
```

For a full reproduction including supplemental files, regenerate the [inspection donor contrasts](union/README.md#verify-the-follow-up) from the new `$out` and place the two results in its `union` directory. Then bind the sources and check numerical consistency.

```bash
python -m "$m.dagger_manifest" --out "$out" --write-from "$work"
python -m "$m.dagger_verify" --out "$out"
```

DAgger and Own use their own selectors to generate new training distributions. The support audit compares stored decisions with their generating checkpoint. The corresponding replay arms use exactly their recorded distributions. The replay compares joint orders, elapsed time and native checkpoints against repeated play at every queried decision.

## What the additional cattle curriculum taught

A support audit found zero live-animal trades in the original fit panel and in the first 2,376 unilateral visits over their available horizons. There was no example of choosing how much food to offer for cattle and seeing an induced delivery. The [paired cattle study](../../../../docs/THREE_GRAPH_DAGGER.md#separate-coverage-check-for-livestock-exchange) uses the same 60 training towns, 12 development towns and the final 36. The seller agrees to trade under two different asks. The focal program renews bids and asks for draft work. Each town contributes a common opening plus stable and repriced histories at decisions three and four.

Two distinctions matter. First, there can be deliveries on the first step of a query because someone bid earlier. The contrast between **the new** high and low bids changes deliveries only on the second step in these fit and development examples. Second, the buyer can learn an unconditional response to price without identifying where the seller actually switches. The high price always clears both asks and the low one clears neither on price alone. Other rules can still prevent a sale. The medium price separates the asks.

The [two exposures](market/support.csv) use the same villages, initial weights, map batches, dates and draws. The six additional slots offer either donor and ordinary pricing programs, or three cattle bids each with and without requesting traction. Keeping more distinct programs increases the number of supervised values. The unweighted fit panel has 3,596 distinct requests out of 3,900 in ordinary and 3,900 in cattle. Neither is a pure head ablation. The base 16 neural fits raised nine development flags, all from choice quality. The 75% historical siblings also raised nine, on a different combination of tests. On the common map crossing, mean missed population per 100 was 4.19 initially, 3.67 ordinary, 3.85 cattle, 3.56 ordinary with 75% and 3.62 cattle with 75%. These means conceal individual regressions.

### Why did deliveries stay close to zero?

The [actual draw counts](market/readout/exposure.csv) show that replacing ordinary options with cattle examples changed 30 and 47 informative two-step delivery comparisons against continuity into 686 and 711. There were about 1.5 million action-effect cells per initialization in the incoming loss. Informative delivery cells had only 0.046% and 0.047% of that weight, even before averaging with the historical data and including the state loss. All of their standardized magnitudes exceeded one. At a forecast of zero they reach the constant-slope part of smooth L1. This calculation describes the sampling and objective. It does not measure the actual contribution to an optimizer step.

In development the true high-minus-low effect was 1.43 animals across 60 queries, 3.74 on the 23 active ones. All four neural forecast averages stayed within 0.001 of zero even on the training towns. The combined model got 21 of 23 active signs right on average in development, with mean predicted change just 0.00053 animals. An extra bid can have a correct sign while being economically negligible in the forecast. Extra Trees on the mixed curriculum moved from the zero-effect error of 1.43 to 1.24. This result prompted an [exploratory probe](../../../../docs/THREE_GRAPH_DAGGER.md#where-the-cattle-signal-is-lost) before the final inspection.

The probe fits only a fresh, shared linear readout of physical effects on five bid or draft contrasts against the low bid per training opening. Every encoder is frozen. The raw tree comparison has an extra low-low identity of zero. This changes the question, units, examples and relative weighting. It can establish that information about different outcomes was accessible to a new regression, with no implication that the original learner could use it. The same probe works with randomized encoders.

| Two-decision delivery MAE in animals | High vs low, fit | High vs low, dev | Middle vs low, dev |
|---|---:|---:|---:|
| Zero effect | 1.580 | 1.433 | 0.700 |
| Existing cattle neural forecasts | 1.580 | 1.434 | 0.700 |
| Probe on bid and draft fields only | 1.811 | 1.848 | 1.266 |
| Probe on terms interacting with the opening | 0.587 | 0.931 | 0.852 |
| Raw terms and state using dedicated trees | 0.674 | 1.034 | 0.747 |
| Probe on random encoder features | 0.707 | 0.809 | 0.826 |
| Probe on initial varied features | 0.703 | 0.885 | 0.874 |
| Probe on ordinary features | 0.658 | 0.851 | 0.847 |
| Probe on cattle features | 0.638 | 0.825 | 0.842 |

The cattle probe improved over ordinary on six of eight high-bid development pairs and over random initialization on two. It reduced food-stock effect error from 239 for zero to 140, while a random encoder readout gave 132. For traction at the high price, the cattle probe gave 0.187 error against 0.044 for zero, on a panel with only four active cases. The cattle probe also missed the population effect more than zero. These are useful limits on the interpretation of a rare-output improvement.

On the unannounced change, identical actor inputs force identical predictions. The medium-bid effect changed in three of 12 cases at the switch, with 0.417 mean absolute difference. Half of that, 0.208, is a lower bound on average error over the paired individual forecasts at that date. Even on the next date **all 12** development histories had identical paired public inputs. Two effects still differed, with 0.250 mean absolute difference and a bound of 0.125. This is a reason to audit which exchange events reach the actor and its memory before trying to predict revealed trade conditions. An unannounced simultaneous ask must remain hidden.

[Mixed fit](market/fit.csv) · [development](market/dev.csv) · [inspection](market/inspection.csv) · [readout fit](market/readout/fit.csv) · [development](market/readout/dev.csv) · [inspection](market/readout/inspection.csv).

### What survived the inspection

The inspection had 180 menus from 36 towns, including new bids and asks. All 3,234 distinct requests within menus executed. The high versus low bid led to 1.494 more animals traded on average at the second decision. In the 87 responsive cases the mean was 3.092. There was no immediate delivery difference. The combined network got an average of 81 of 87 signs right on the active examples. Its mean predicted difference across all 180 was only 0.00062 animals.

| Two-decision animal trade MAE | High vs low | Middle vs low |
|---|---:|---:|
| Zero effect | 1.494 | 0.728 |
| Ordinary multitask networks | 1.495 | 0.728 |
| Cattle multitask networks | 1.495 | 0.728 |
| Cattle ridge | 1.384 | 0.955 |
| Cattle Extra Trees | 1.277 | 0.731 |
| Probe on terms only | 1.757 | 1.381 |
| Probe on terms interacting with state | 0.926 | 0.924 |
| Dedicated raw trees | 0.933 | 0.782 |
| Probe on random encoder | 0.776 | 0.900 |
| Probe on initial varied encoder | 0.853 | 0.923 |
| Probe on ordinary encoder | 0.820 | 0.912 |
| Probe on cattle encoder | 0.809 | 0.897 |

The high-bid cattle readout beat its matched ordinary readout on five of eight pairs and the random readout on three. Errors on food stocks were 139 versus 252 for zero, with 128 on the random readout. Error on traction from requesting draft at the high price was .6415 versus .569 for zero, and on population from raising the price it was .330 versus .150. There are 48 active traction and 11 active population examples for these respective comparisons. The large gain is specific to a dedicated task. It does not imply better staffing or trade choices.

The middle bid is a different problem. It clears the lower seller threshold but fails at the higher one. At the unannounced switch the effect differed between paths in 15 of 36 pairs. At decision four, encoded buyer inputs still matched in **all 36** pairs and the effect differed in nine. The mean absolute paired contrasts, .611 and .389, give MAE lower bounds of .306 and .194 on the corresponding equally weighted individual forecasts. Averaging the signed repriced-minus-fixed differences gives zero at both dates because the direction of the switch varies. Higher minus lower is negative at both dates. These limits apply to the supplied encoding and the specified pairing. They do not grant permission to expose another player's pending simultaneous action.

## Does a wider menu break the forecasts?

We scored 141 frozen predictors on the same 72 **development** menus. The largest panel has 2,813 distinct orders, counting within a menu, with no missing first-step populations or different orders that share one encoded input in a menu. Scoring the original 13 inside a 49-way batch changed no original winner when choices were still restricted to 13. Every order has its own forecast. Adding a candidate can change the choice by outscoring the others. It does not change their economic records or compete with them for neural attention.

The table shows mean missed population per 100 on 48 map decisions for the [nested menus](union/choices.csv). The last column measures the actual population under the 49-way selector minus that under the same predictor using 13, again per 100. Positive is better there. We start with continuity and six base strategies, add the crossed block, then donors and prices, production and subsistence, and finally institutions and investment.

| Training | 7 | 13 | 25 | 37 | 49 | Realized gain vs 13 |
|---|---:|---:|---:|---:|---:|---:|
| Continuity | 12.20 | 12.32 | 12.32 | 20.91 | 20.91 | 0.00 |
| Uniform | 10.91 | 11.32 | 11.69 | 19.73 | 20.10 | -0.19 |
| Narrow | 6.87 | 7.68 | 7.87 | 14.85 | 14.83 | 1.44 |
| Varied | 3.54 | 4.19 | 4.41 | 9.28 | 9.69 | 3.09 |
| Refresh | 2.68 | 3.67 | 3.77 | 8.21 | 8.14 | 4.12 |
| Scripts | 2.83 | 2.89 | 2.87 | 5.73 | 5.68 | 5.80 |
| Expert | 3.19 | 2.71 | 2.73 | 4.19 | 4.27 | 7.04 |
| Visited | 3.26 | 3.34 | 3.41 | 6.19 | 6.16 | 5.77 |
| DAgger | 4.68 | 4.71 | 5.04 | 6.35 | 6.19 | 7.11 |
| Own | 3.42 | 3.62 | 3.56 | 6.34 | 6.48 | 5.73 |
| Relabel | 4.09 | 3.52 | 3.56 | 5.60 | 5.64 | 6.47 |
| Expanded ridge | 3.30 | 5.00 | 5.56 | 3.96 | 3.58 | 10.02 |
| Expanded Extra Trees | 6.43 | 6.22 | 6.80 | 7.15 | 7.15 | 7.66 |

The highest possible gain from wider access **relative to the previous menu's best** was 8.59. Ridge can recover 10.02 because it was also leaving 5.00 on the table with 13. All 23 improved map maxima required a production program. None of the 24 town maxima changed. A lower miss and a larger improvement are different questions. Pooled map miss at 49 was 7.17 for continuity, 7.54 DAgger, 2.92 Expert, 3.55 ridge and 3.69 trees. A pair of catastrophic staffing decisions can offset many small gains.

As a descriptive check, always using the single best program chosen in hindsight on the 48 openings (`all-three`) misses 14.43. Reassigning the expanded ridge's original 49-way choices uniformly across those same menus would miss 17.38. DAgger would miss 17.26. These comparisons use the exact permutation expectation. Average the cost of applying the chosen name on every destination menu, then average across the names originally chosen, including repeats. The local match is doing useful work.

| 49-way miss by encoder | Varied | Scripts | Expert | Visited | DAgger | Own |
|---|---:|---:|---:|---:|---:|---:|
| Flat MLP | 9.68 | 6.31 | 4.58 | 7.19 | 6.69 | 6.79 |
| GNN | 9.49 | 6.15 | 5.00 | 6.56 | 7.57 | 7.33 |
| Combined | 11.38 | 4.30 | 2.88 | 4.30 | 4.83 | 5.72 |
| Transformer | 8.22 | 5.96 | 4.61 | 6.61 | 5.68 | 6.09 |

Some newly available programs affected later quantities even without improving the immediate population maximum. On maps the institution block moved second-step stratification on 46 of 48 openings. Investment programs moved housing stock on eight and kiln stock on four. No map order moved the irrigation target by $10^{-6}$ at decision two. On towns the investment block moved irrigation on just two openings. [Block effects](union/effects.csv) give the individual units and counts. This exercise keeps the node vocabulary fixed, so it cannot adjudicate whether sparse attention resists irrelevant **new nodes**.
